"""M3.3 relational ensembles: guarded dataset integration, member fitting, checkpoints,
inference, validation reporting and the bounded real-data probe.

Information boundary. The guarded loader (devset.load) reads the whole bundle for its
integrity checks. Only labelled training and validation rows are ever batched into
features here: calibration rows are never batched, featurised, scored or exported.
Metadata associates rows with ids and scene counts for reporting and identity binding; it
never reaches build_features, which accepts only devset.batch's model-input dictionary.

Fits are directories written once. An attempt first creates <name>.partial and publishes
its requested identity there (attempt.json, written atomically) before any computation;
fit.json is written last and the directory renamed to <name>. A completed fit is reused
only when its recorded identity (configuration, settings, seeds, experiment,
preprocessing, dataset, selected rows, trainer sources, software and runtime) equals the
requested one exactly. An interrupted or failed attempt is preserved as
<name>.failed-<k>. Recovery is explicit, and it is refused unless every identifiable
earlier attempt (one that published attempt.json) has exactly the requested identity; an
attempt interrupted before publishing its identity started no computation and is recorded
as unidentified. The new attempt records every earlier attempt it supersedes.
"""

from __future__ import annotations

import os
import platform
import resource
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from robot_uncertainty.dataset.files import (
    DatasetError,
    IntegrityError,
    dumps,
    fsync_dir,
    load_npz,
    loads,
    npz_bytes,
    read_bytes,
    sha256,
)
from robot_uncertainty.ensemble import relational as rel
from robot_uncertainty.ensemble import signals as sig
from robot_uncertainty.ensemble.fit import FitResult, fit_model
from robot_uncertainty.ensemble.relational_features import (
    CONTEXT_NAMES,
    COUNT_NAME,
    FEATURE_VERSION,
    RELATION_NAMES,
    Preprocessor,
    RelationalFeatures,
    build_features,
)

SCHEMA = "stochastic_relational_dataset/v1"
# The accepted M3.2 scientific bundle (immutable); open_scientific requires these bindings.
SCIENTIFIC_DATASET = Path.home() / "fyp-data/m3/m3_dev_v1/dataset"
EXPECTED = {
    "schema": SCHEMA,
    "study": "m3_dev_v1",
    "plan_sha256": "39fc8a0b96f32fff358e40a820f66937537fe29681b7592b1ae443202cec2051",
    "run_id": "070a35b6a48be759cc22b15ba121ccf9799080a9baca1390549c3c58c7843f0e",
    "manifest_sha256": "ae14cbde780386c419c5a3979a8464ea8da36cc57fff1714d5c790bccdffdf2f",
    "diagnostic": False,
}
EXPECTED_EXAMPLES = {"training": 21000, "validation": 4500, "calibration": 4500}
EXPECTED_SUBSET_ROOTS = {525: 525, 1050: 1050, 2100: 2100}  # per distractor count
EXPECTED_REPEATS = 60
LABEL_REPORT_SPLITS = ("training", "validation")  # outcome tallies are reported for these only
# Never written into: the whole M3 study tree (plan, run, dataset) and every M2 input/output.
PROTECTED = (Path.home() / "fyp-data/m3/m3_dev_v1",)
FIT_FORMAT = "m3_relational_fit/v1"
FIT_FILE, STATE_FILE, PREP_FILE, VALIDATION_FILE = (
    "fit.json",
    "state.npz",
    "preprocessing.npz",
    "validation.npz",
)
ATTEMPT_FILE, ERROR_FILE = "attempt.json", "error.json"
ATTEMPT_FORMAT = "m3_relational_attempt/v1"
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
TRAINER_SOURCES = (
    "ensemble/fit.py",
    "ensemble/flat.py",
    "ensemble/relational.py",
    "ensemble/relational_cli.py",
    "ensemble/relational_features.py",
    "ensemble/relational_training.py",
    "ensemble/search.py",
    "ensemble/signals.py",
    "stochastic/devset.py",
    "sim/actions.py",
    "dataset/files.py",
)


@dataclass(frozen=True)
class Settings:
    """Early-stopping settings; the optimiser settings live in RelationalConfig."""

    patience: int = 25
    max_epochs: int = 300

    def as_json(self) -> dict:
        return {
            **asdict(self),
            "loss": "BCEWithLogits (unweighted, mean)",
            "optimiser": "Adam",
            "betas": [0.9, 0.999],
            "eps": 1e-8,
            "early_stopping": "strict validation-loss decrease, earliest exact tie kept, best "
            "state restored; stop after `patience` non-improving epochs or at `max_epochs`",
            "minibatches": "fresh permutation each epoch from the order seed, partial last "
            "batch included",
        }


SPEC = Settings()


def settings_from_json(value) -> Settings:
    """Strict inverse of Settings.as_json: positive ints and the fixed declarations."""
    if type(value) is not dict:
        raise ValueError("settings must be a JSON object")
    patience, max_epochs = value.get("patience"), value.get("max_epochs")
    for name, v in (("patience", patience), ("max_epochs", max_epochs)):
        if type(v) is not int or v < 1:
            raise ValueError(f"settings {name} must be a positive int, not {v!r}")
    settings = Settings(patience=patience, max_epochs=max_epochs)
    if loads(dumps(settings.as_json())) != value:
        raise ValueError("settings declare another loss, optimiser or stopping rule")
    return settings


# --- guarded dataset integration --------------------------------------------------------------


def dataset_identity(ds, bundle: Path) -> dict:
    """The producer's identity (never compared with the trainer's)."""
    b = ds.metadata["bindings"]
    marker = loads(read_bytes(Path(bundle) / "FINALISED.json"))
    if sha256(read_bytes(Path(bundle) / "MANIFEST.json")) != marker["manifest_sha256"]:
        raise IntegrityError("FINALISED.json does not seal MANIFEST.json")
    return {
        "schema": b["schema"],
        "study": b["study"],
        "plan_sha256": b["plan_sha256"],
        "run_id": b["run_id"],
        "manifest_sha256": marker["manifest_sha256"],
        "diagnostic": b["diagnostic"],
        "producer_implementation_id": b["implementation_id"],
        "physical_contract_sha256": b["physical_contract_sha256"],
        "observations_sha256": b["observations_sha256"],
    }


def reconcile(ds) -> dict:
    """Split, subset, label and repeat accounting from metadata (reporting and checks).
    Calibration gets counts only (examples, labelled, excluded): none of its outcome
    statuses or labels are tallied."""
    from robot_uncertainty.stochastic import devplan, devset

    spec = devplan.SPECS[ds.metadata["bindings"]["study"]]
    meta = ds.metadata["examples"]
    labelled = ds.labels["labelled"]
    out = {"splits": {}, "training_subsets": {}}
    for split, _ in spec.splits:
        idx = devset.select(ds, split)
        lab = devset.select(ds, split, labelled_only=True)
        counts = np.array([meta[i]["count"] for i in idx], dtype=np.int64)
        out["splits"][split] = {
            "examples": int(idx.size),
            "labelled": int(lab.size),
            "excluded_unlabelled": int(idx.size - lab.size),
            "roots": len({meta[i]["root_id"] for i in idx}),
            "examples_by_count": {str(d): int((counts == d).sum()) for d in spec.counts},
        }
        if split in LABEL_REPORT_SPLITS:  # never calibration outcomes or labels
            out["splits"][split]["status"] = _tally(meta[i]["status"] for i in idx)
            out["splits"][split]["success_prevalence"] = (
                float(ds.labels["y"][lab].mean()) if lab.size else None
            )
    for n in spec.training_subsets:
        lab = devset.select(ds, "training", training_subset=n, labelled_only=True)
        idx = devset.select(ds, "training", training_subset=n)
        roots_by_count = {}
        for i in idx:
            roots_by_count.setdefault(meta[i]["count"], set()).add(meta[i]["root_id"])
        out["training_subsets"][str(n)] = {
            "roots_by_count": {str(d): len(roots_by_count.get(d, ())) for d in spec.counts},
            "examples": int(idx.size),
            "labelled": int(lab.size),
        }
    units = {m["unit_id"] for m in meta}
    repeats = ds.metadata["repeats"]
    out["repeats"] = {
        "rows": len(repeats),
        "supervised": sum(r["unit_id"] in units for r in repeats),
    }
    out["labelled_total"] = int(labelled.sum())
    out["examples_total"] = len(meta)
    return out


def _tally(values) -> dict:
    out = {}
    for v in values:
        out[v] = out.get(v, 0) + 1
    return dict(sorted(out.items()))


def check_scientific(identity: dict, accounting: dict, expected: dict = EXPECTED) -> None:
    """Refuse any departure from the accepted bindings and split accounting."""
    for key, value in expected.items():
        if identity.get(key) != value:
            raise DatasetError(f"dataset {key} is {identity.get(key)!r}, not {value!r}")
    for split, n in EXPECTED_EXAMPLES.items():
        if accounting["splits"][split]["examples"] != n:
            raise DatasetError(f"{split}: {accounting['splits'][split]['examples']} examples")
    for n, roots in EXPECTED_SUBSET_ROOTS.items():
        got = accounting["training_subsets"][str(n)]["roots_by_count"]
        if set(got.values()) != {roots}:
            raise DatasetError(f"training subset {n}: roots per count {got}")
    if accounting["repeats"] != {"rows": EXPECTED_REPEATS, "supervised": 0}:
        raise DatasetError(f"repeats {accounting['repeats']}")


def open_scientific(bundle: Path = SCIENTIFIC_DATASET, expected: dict = EXPECTED):
    """The one guarded load of the scientific bundle (purpose "training", which refuses
    diagnostic bundles), its identity and its accounting, checked against `expected`."""
    from robot_uncertainty.stochastic import devset

    ds = devset.load(Path(bundle), purpose="training")
    identity, accounting = dataset_identity(ds, bundle), reconcile(ds)
    check_scientific(identity, accounting, expected)
    return ds, identity, accounting


def open_acceptance(bundle: Path):
    """Explicit acceptance path for diagnostic fixtures only: loads with purpose
    "diagnostic" and refuses a scientific bundle. The production guards are unchanged."""
    from robot_uncertainty.stochastic import devset

    ds = devset.load(Path(bundle), purpose="diagnostic")
    if ds.metadata["bindings"]["diagnostic"] is not True:
        raise DatasetError("the acceptance path takes diagnostic bundles only")
    return ds, dataset_identity(ds, bundle), reconcile(ds)


@dataclass(frozen=True)
class Population:
    """Labelled rows of one split (or subset): dataset row indices, features, labels and
    the metadata used only for association and reporting."""

    indices: np.ndarray
    features: RelationalFeatures
    y: np.ndarray
    example_id: np.ndarray
    root_id: np.ndarray
    scene_count: np.ndarray  # metadata D, for reporting

    def __len__(self) -> int:
        return len(self.indices)

    def take(self, positions) -> Population:
        p = np.asarray(positions, dtype=np.int64)
        return Population(
            self.indices[p],
            self.features.take(p),
            self.y[p],
            self.example_id[p],
            self.root_id[p],
            self.scene_count[p],
        )

    def rows_identity(self) -> dict:
        return {"n": len(self), "example_ids_sha256": sha256("\n".join(self.example_id).encode())}


def population(ds, indices) -> Population:
    from robot_uncertainty.stochastic import devset

    indices = np.asarray(indices, dtype=np.int64)
    inputs, labels = devset.batch(ds, indices)
    if not np.all(labels["labelled"]):
        raise DatasetError("an unlabelled row reached a supervised population")
    features = build_features(inputs)
    meta = ds.metadata["examples"]
    scene = np.array([meta[i]["count"] for i in indices], dtype=np.int64).reshape(len(indices))
    if not np.array_equal(features.count, scene):
        raise IntegrityError("observed distractor counts disagree with the scene counts")
    return Population(
        indices,
        features,
        np.asarray(labels["y"], dtype=np.float64),
        np.array([meta[i]["example_id"] for i in indices], dtype="<U96").reshape(len(indices)),
        np.array([meta[i]["root_id"] for i in indices], dtype="<U96").reshape(len(indices)),
        scene,
    )


@dataclass
class Prepared:
    """Features of the labelled training split and the labelled validation split, built
    once per invocation; subsets are views by frozen subset rank."""

    training: Population
    validation: Population
    subsets: dict  # n -> positions within training

    def subset(self, n: int) -> Population:
        if n not in self.subsets:
            raise DatasetError(f"training subsets are {sorted(self.subsets)}, not {n}")
        return self.training.take(self.subsets[n])


def prepare(ds) -> Prepared:
    from robot_uncertainty.stochastic import devplan, devset

    spec = devplan.SPECS[ds.metadata["bindings"]["study"]]
    train_idx = devset.select(ds, "training", labelled_only=True)
    val_idx = devset.select(ds, "validation", labelled_only=True)
    subsets = {}
    for n in spec.training_subsets:
        rows = devset.select(ds, "training", training_subset=n, labelled_only=True)
        pos = np.searchsorted(train_idx, rows)
        if not np.array_equal(train_idx[pos], rows):
            raise IntegrityError(f"training subset {n} is not within the training split")
        subsets[n] = pos
    return Prepared(population(ds, train_idx), population(ds, val_idx), subsets)


@dataclass
class SubsetData:
    """One training subset with its own fitted preprocessing (shared by every member) and
    the standardised training and validation tensors."""

    n: int
    train: Population
    validation: Population
    preprocessor: Preprocessor
    train_tensors: rel.Tensors
    validation_tensors: rel.Tensors

    @classmethod
    def build(cls, prepared: Prepared, n: int) -> SubsetData:
        train = prepared.subset(n)
        pre = Preprocessor.fit(train.features)  # training rows of this subset only
        return cls(
            n,
            train,
            prepared.validation,
            pre,
            rel.Tensors.of(pre.transform(train.features)),
            rel.Tensors.of(pre.transform(prepared.validation.features)),
        )


# --- fitting ----------------------------------------------------------------------------------


@dataclass
class MemberResult:
    config: rel.RelationalConfig
    seeds: dict
    fit: FitResult
    state: dict  # parameter name -> float64 array
    validation_logits: np.ndarray  # (n_validation,)
    seconds: float


def train_member(
    data: SubsetData,
    config: rel.RelationalConfig,
    seeds: dict,
    settings: Settings = SPEC,
    *,
    deadline: float | None = None,
    clock=time.perf_counter,
) -> MemberResult:
    """Fit one member from scratch on data.train, early-stopped on the full labelled
    validation population; non-finite training or validation losses fail the fit."""
    import torch

    started = clock()
    model = rel.make_member(config, seeds["init_seed"])
    loss_fn = torch.nn.BCEWithLogitsLoss()
    tt, tv = data.train_tensors, data.validation_tensors
    yt = torch.as_tensor(data.train.y)
    yv = torch.as_tensor(data.validation.y)
    result = fit_model(
        model,
        n_train=len(tt),
        batch_loss=lambda b: loss_fn(model(*tt.rows(b)), yt[b]),
        validation_loss=lambda: loss_fn(model(*tv.rows(slice(None))), yv).item(),
        order_seed=seeds["order_seed"],
        batch_size=config.batch_size,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        patience=settings.patience,
        max_epochs=settings.max_epochs,
        check_finite_training=True,
        deadline=deadline,
        clock=clock,
    )
    model.eval()
    z = rel.member_logits([model], tv)[:, 0]
    return MemberResult(config, dict(seeds), result, rel.state_arrays(model), z, clock() - started)


# --- evaluation -------------------------------------------------------------------------------


def evaluate(z: np.ndarray, population: Population, training_prevalence: float) -> dict:
    """Validation report of member logits z (n, K): ensemble NLL, Brier, failure AUROC and
    AP with failure prevalence, member NLLs and the constant training-prevalence baseline,
    for all rows, per distractor count and for the non-zero counts pooled. NLL, Brier
    and the baseline are always defined; failure AUROC is None when either class is
    absent, and failure average precision is None only when there are no failures (with
    failures only it is defined, 1.0)."""
    z = np.asarray(z, dtype=np.float64)
    y = population.y
    s = sig.signals(z)

    def block(mask) -> dict:
        if not mask.any():
            return {"n": 0}
        zz, yy = z[mask], y[mask]
        return {
            "n": int(mask.sum()),
            "failure_prevalence": float(np.mean(yy == 0)),
            "ensemble_nll": sig.ensemble_nll(zz, yy),
            "brier": sig.brier(s["p_bar"][mask], yy),
            "failure_auroc": sig.failure_auroc(s["p_fail"][mask], yy),
            "failure_average_precision": sig.failure_average_precision(s["p_fail"][mask], yy),
            "member_nll": sig.member_nll(zz, yy).tolist(),
            "constant_baseline_nll": sig.constant_nll(training_prevalence, yy),
            "mean_js_disagreement": float(s["u_epi"][mask].mean()),
        }

    counts = population.scene_count
    return {
        "members": int(z.shape[1]),
        "training_prevalence": float(training_prevalence),
        "all": block(np.ones(len(y), bool)),
        "by_count": {str(d): block(counts == d) for d in sorted(set(counts.tolist()))},
        "nonzero_counts": block(counts > 0),
    }


def signal_arrays(z: np.ndarray) -> dict:
    """Per-row exports (ensemble.signals): individual logits and success probabilities,
    mean success probability, failure probability, predictive entropy (u_tot), expected
    member entropy (u_ale, not a verified aleatoric estimator) and Bernoulli
    Jensen-Shannon disagreement (u_epi, an operational epistemic-disagreement signal)."""
    s = sig.signals(z)
    out = {"member_logits": np.asarray(z, "<f8"), "member_p_success": sig.sigmoid(z)}
    for name in ("p_bar", "p_fail", "u_tot", "u_ale", "u_epi", "sd", "max_fail"):
        out[name] = np.asarray(s[name], "<f8")
    out["u_epi_negative_corrections"] = np.array(s["u_epi_negative_corrections"], "<i8")
    return out


# --- trainer identity ---------------------------------------------------------------------------


def trainer_sources() -> dict:
    root = Path(__file__).resolve().parents[1]
    return {p: sha256(read_bytes(root / p)) for p in TRAINER_SOURCES}


def software() -> dict:
    import torch

    cpu = platform.processor()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "platform": platform.platform(),
        "cpu": cpu,
    }


def configure_runtime() -> dict:
    """Process-wide deterministic single-thread CPU settings; called by command entry
    points only. Refuses unless the thread variables are 1 (set before NumPy loads)."""
    from robot_uncertainty.ensemble import flat

    env = {v: os.environ.get(v) for v in THREAD_VARIABLES}
    if any(value != "1" for value in env.values()):
        raise DatasetError(f"thread variables must all be 1 before NumPy loads: {env}")
    return {**flat.configure_runtime(), "thread_environment": env}


def trainer_identity(runtime: dict) -> dict:
    return {"sources": trainer_sources(), "software": software(), "runtime": runtime}


def features_record() -> dict:
    return {
        "version": FEATURE_VERSION,
        "context": list(CONTEXT_NAMES),
        "relations": list(RELATION_NAMES),
        "count": COUNT_NAME,
    }


def fit_identity(
    *,
    phase: str,
    experiment: dict,
    config: rel.RelationalConfig,
    seeds: dict,
    settings: Settings,
    data: SubsetData,
    dataset: dict,
    trainer: dict,
) -> dict:
    """Everything a completed fit must match to be reused."""
    return loads(
        dumps(
            {
                "format": FIT_FORMAT,
                "phase": phase,
                "experiment": experiment,
                "config_id": config.config_id,
                "config": config.as_json(),
                "parameters": rel.parameter_count(config),
                "seeds": seeds,
                "seed_derivation": rel.seed_record(),
                "settings": settings.as_json(),
                "features": features_record(),
                "training_subset": data.n,
                "preprocessing_sha256": data.preprocessor.sha256(),
                "dataset": dataset,
                "rows": {
                    "training": data.train.rows_identity(),
                    "validation": data.validation.rows_identity(),
                },
                "trainer": trainer,
            }
        )
    )


# --- persistence --------------------------------------------------------------------------------


def _write(directory: Path, name: str, data: bytes) -> str:
    path = directory / name
    with open(path, "xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    return sha256(data)


def write_fit(directory: Path, identity: dict, member: MemberResult, data: SubsetData) -> None:
    """Write a fit into an existing empty directory; fit.json is written last."""
    directory = Path(directory)
    f = member.fit
    files = {
        STATE_FILE: _write(directory, STATE_FILE, npz_bytes(member.state)),
        PREP_FILE: _write(directory, PREP_FILE, data.preprocessor.to_bytes()),
        VALIDATION_FILE: _write(
            directory,
            VALIDATION_FILE,
            npz_bytes(
                {
                    "example_id": data.validation.example_id,
                    "logits": np.asarray(member.validation_logits, "<f8"),
                }
            ),
        ),
    }
    if (directory / ATTEMPT_FILE).exists():  # published before computation (run_fit)
        files[ATTEMPT_FILE] = sha256(read_bytes(directory / ATTEMPT_FILE))
    result = {
        "best_epoch": f.best_epoch,
        "epochs_run": f.epochs_run,
        "stop_reason": f.stop_reason,
        "converged_or_capped": "interrupted" if f.interrupted else f.stop_reason,
        "best_validation_loss": f.best_validation_loss,
        "train_loss": f.train_loss,
        "validation_loss": f.validation_loss,
        "train_seconds": f.train_seconds,
        "validation_seconds": f.validation_seconds,
        "interrupted_batches": f.interrupted_batches,
        "seconds": member.seconds,
        "preprocessing": data.preprocessor.describe(),
    }
    _write(directory, FIT_FILE, dumps({"identity": identity, "result": result, "files": files}))


@dataclass
class FitRecord:
    directory: Path
    identity: dict
    result: dict
    config: rel.RelationalConfig
    preprocessor: Preprocessor
    state: dict
    validation_example_id: np.ndarray
    validation_logits: np.ndarray
    attempt: dict | None = None
    reused: bool = False

    def model(self):
        return rel.load_member(self.config, self.state)


def read_fit(directory: Path, *, require_attempt: bool = False) -> FitRecord:
    """A completed fit, with every file checked against fit.json and the configuration,
    feature version, preprocessing and parameter shapes checked against this code. Its
    attempt record, when bound (always, for fits made by run_fit; require_attempt makes
    it mandatory), must carry exactly the fit's identity."""
    directory = Path(directory)
    try:
        record = loads(read_bytes(directory / FIT_FILE))
        identity, result, files = record["identity"], record["result"], record["files"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise IntegrityError(f"{directory}: not a completed fit ({error})") from error
    if identity.get("format") != FIT_FORMAT:
        raise IntegrityError(f"{directory}: format {identity.get('format')!r}")
    if identity.get("features") != features_record():
        raise IntegrityError(f"{directory}: another feature version or order")
    raw = {}
    bound = (STATE_FILE, PREP_FILE, VALIDATION_FILE)
    if ATTEMPT_FILE in files or require_attempt:
        bound = (*bound, ATTEMPT_FILE)
    if set(files) - {*bound, ATTEMPT_FILE}:
        raise IntegrityError(f"{directory}: unexpected bound files {sorted(files)}")
    for name in bound:
        try:
            raw[name] = read_bytes(directory / name)
        except OSError as error:
            raise IntegrityError(f"{directory}: {name} is missing ({error})") from error
        if sha256(raw[name]) != files.get(name):
            raise IntegrityError(f"{directory}: {name} is not the recorded file")
    config = rel.RelationalConfig.from_json(identity["config"])
    if config.config_id != identity["config_id"]:
        raise IntegrityError(f"{directory}: config_id does not match its configuration")
    pre = Preprocessor.from_arrays(load_npz(raw[PREP_FILE]))
    if pre.sha256() != identity["preprocessing_sha256"]:
        raise IntegrityError(f"{directory}: preprocessing is not the bound one")
    state = load_npz(raw[STATE_FILE])
    rel.load_member(config, state)  # refuses wrong names or shapes
    val = load_npz(raw[VALIDATION_FILE])
    if val["logits"].shape != (identity["rows"]["validation"]["n"],):
        raise IntegrityError(f"{directory}: validation logits are not the bound rows")
    if (
        sha256("\n".join(val["example_id"].tolist()).encode())
        != (identity["rows"]["validation"]["example_ids_sha256"])
    ):
        raise IntegrityError(f"{directory}: validation rows are not the bound rows")
    attempt = None
    if ATTEMPT_FILE in raw:
        attempt = loads(raw[ATTEMPT_FILE])
        if attempt.get("format") != ATTEMPT_FORMAT or attempt.get("identity") != identity:
            raise IntegrityError(f"{directory}: the attempt record is not this fit's identity")
    return FitRecord(
        directory,
        identity,
        result,
        config,
        pre,
        state,
        val["example_id"],
        val["logits"],
        attempt,
    )


def _failed_attempts(directory: Path) -> list[Path]:
    attempts = directory.parent.glob(f"{directory.name}.failed-*")
    return sorted(attempts, key=lambda p: int(p.name.rsplit("-", 1)[1]))


def _preserve(partial: Path, directory: Path) -> Path:
    target = directory.with_name(f"{directory.name}.failed-{len(_failed_attempts(directory))}")
    os.rename(partial, target)
    fsync_dir(directory.parent)
    return target


def _differences(a: dict, b: dict) -> list[str]:
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def earlier_attempt(path: Path, identity: dict) -> dict:
    """Describe one preserved attempt for a recovery under `identity`. An identifiable
    attempt (attempt.json published) must carry exactly `identity`; one without it was
    interrupted before publishing its identity, so no computation had started."""
    path = Path(path)
    error = None
    if (path / ERROR_FILE).exists():
        error = loads(read_bytes(path / ERROR_FILE)).get("error")
    if not (path / ATTEMPT_FILE).exists():
        return {
            "directory": path.name,
            "status": "unidentified: interrupted before its identity was published (no "
            "computation had started)",
            "error": error,
        }
    try:
        attempt = loads(read_bytes(path / ATTEMPT_FILE))
    except ValueError as error_:
        raise IntegrityError(f"{path}: unreadable attempt record ({error_})") from error_
    if attempt.get("format") != ATTEMPT_FORMAT or type(attempt.get("identity")) is not dict:
        raise IntegrityError(f"{path}: malformed attempt record")
    if attempt["identity"] != identity:
        raise DatasetError(
            f"{path} was an attempt under another identity (differs in "
            f"{_differences(attempt['identity'], identity)}); recovery must repeat the "
            "identical request (seeds, settings, configuration, rows and trainer)"
        )
    return {
        "directory": path.name,
        "status": "identified: started under the identical identity",
        "attempt": attempt.get("attempt"),
        "error": error if error is not None else "none recorded (interrupted)",
    }


def _publish_attempt(partial: Path, record: dict) -> None:
    """attempt.json, atomically (a tmp file renamed), before any computation."""
    tmp = partial / f"{ATTEMPT_FILE}.tmp"
    _write(partial, tmp.name, dumps(record))
    os.rename(tmp, partial / ATTEMPT_FILE)
    fsync_dir(partial)


def run_fit(directory: Path, identity: dict, compute, data: SubsetData, *, recover=False):
    """Reuse the completed fit at directory if its identity is identical; otherwise
    publish the requested identity and compute() the fit. A stale partial or failed
    attempt blocks unless recover is set; recovery preserves the partial, then refuses
    unless every identifiable earlier attempt has exactly this identity, and reruns under
    it (same seeds), recording the attempts it supersedes."""
    directory = Path(directory)
    if directory.exists():
        record = read_fit(directory)
        if record.identity != identity:
            changed = _differences(record.identity, identity)
            raise DatasetError(f"{directory} holds a different fit (differs in {changed})")
        record.reused = True
        return record
    partial = directory.with_name(f"{directory.name}.partial")
    if os.path.lexists(partial) or _failed_attempts(directory):
        if not recover:
            raise DatasetError(
                f"{directory}: an earlier attempt failed or was interrupted; rerun with "
                "recovery to retry under the identical settings (the attempt is preserved)"
            )
        if os.path.lexists(partial):
            _preserve(partial, directory)
    earlier = [earlier_attempt(p, identity) for p in _failed_attempts(directory)]
    partial.mkdir(parents=True)
    _publish_attempt(
        partial,
        {
            "format": ATTEMPT_FORMAT,
            "attempt": len(earlier),
            "identity": identity,
            "earlier_attempts": earlier,
        },
    )
    try:
        member = compute()
        if member.fit.interrupted:
            raise DatasetError("the fit was interrupted by a deadline; it is not a completed fit")
        write_fit(partial, identity, member, data)
    except BaseException as error:
        try:
            _write(partial, ERROR_FILE, dumps({"error": f"{type(error).__name__}: {error}"}))
        finally:
            _preserve(partial, directory)
        raise
    os.rename(partial, directory)
    fsync_dir(directory.parent)
    return read_fit(directory, require_attempt=True)


# --- ensembles and inference ----------------------------------------------------------------


@dataclass
class Ensemble:
    """Members of one ensemble rebuilt from fit directories: no refitting."""

    config: rel.RelationalConfig
    preprocessor: Preprocessor
    models: list
    records: list

    def logits(self, features: RelationalFeatures, chunk_size: int | None = 4096) -> np.ndarray:
        return rel.member_logits(self.models, self.preprocessor.transform(features), chunk_size)

    def support(self, features: RelationalFeatures) -> dict:
        return self.preprocessor.support(features)


ENSEMBLE_KEYS = (
    "phase",
    "config_id",
    "training_subset",
    "preprocessing_sha256",
    "dataset",
    "settings",
)


def load_ensemble(directories) -> Ensemble:
    """Refuses members that do not form one ensemble: a different configuration,
    preprocessing, dataset, settings, phase or repetition, or a repeated member."""
    records = [read_fit(d) for d in directories]
    if not records:
        raise DatasetError("an ensemble needs at least one member")
    first = records[0].identity
    for r in records[1:]:
        for key in ENSEMBLE_KEYS:
            if r.identity[key] != first[key]:
                raise IntegrityError(f"{r.directory}: {key} differs from the ensemble's")
        if r.identity["experiment"].get("repetition") != first["experiment"].get("repetition"):
            raise IntegrityError(f"{r.directory}: another repetition")
    members = [r.identity["experiment"].get("member") for r in records]
    seeds = [tuple(r.identity["seeds"]["spawn_key"]) for r in records]
    if len(set(members)) != len(members) or len(set(seeds)) != len(seeds):
        raise IntegrityError("an ensemble member is repeated")
    return Ensemble(
        records[0].config, records[0].preprocessor, [r.model() for r in records], records
    )


# --- the bounded real-data probe ---------------------------------------------------------------

PROBE_CONFIGS = {
    "provisional": rel.DEFAULT_CONFIG,
    "large": rel.RelationalConfig(
        embedding_dim=64, encoder_width=128, head_width=128, layer_norm=True, include_count=True
    ),
}
PROBE_EPOCHS, PROBE_TOTAL_EPOCHS, PROBE_SECONDS = 10, 20, 1200.0


def peak_memory_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # Linux: KiB


def run_probe(
    out_dir: Path,
    *,
    opener=open_scientific,
    dataset: Path = SCIENTIFIC_DATASET,
    runtime: dict,
    max_epochs: int = PROBE_EPOCHS,
    seconds: float = PROBE_SECONDS,
    clock=time.perf_counter,
) -> dict:
    """Integration and throughput probe: one acceptance-seeded member per probe
    configuration on the full training split, scored on the full validation split each
    epoch, at most max_epochs each and PROBE_TOTAL_EPOCHS in total, with one shared
    wall-clock cap on training. Epoch-capped or interrupted fits are never converged."""
    if 2 * max_epochs > PROBE_TOTAL_EPOCHS:
        raise ValueError("probe epochs exceed the total cap")
    out_dir = Path(out_dir)
    timings = {}
    t0 = clock()
    ds, identity, accounting = opener(dataset)
    timings["load_and_check_s"] = clock() - t0
    t0 = clock()
    prepared = prepare(ds)
    timings["features_s"] = clock() - t0
    t0 = clock()
    full = max(prepared.subsets)
    data = SubsetData.build(prepared, full)
    timings["preprocessing_and_tensors_s"] = clock() - t0
    trainer = trainer_identity(runtime)
    settings = Settings(patience=SPEC.patience, max_epochs=max_epochs)
    prevalence = float(data.train.y.mean())
    deadline = clock() + seconds
    probes = {}
    for i, (name, config) in enumerate(PROBE_CONFIGS.items()):
        seeds = rel.model_seeds("acceptance", i, 0)
        member = train_member(data, config, seeds, settings, deadline=deadline, clock=clock)
        f = member.fit
        identity_record = fit_identity(
            phase="acceptance",
            experiment={"kind": "probe", "probe": name, "repetition": i, "member": 0},
            config=config,
            seeds=seeds,
            settings=settings,
            data=data,
            dataset=identity,
            trainer=trainer,
        )
        directory = out_dir / "checkpoints" / name
        directory.mkdir(parents=True)
        write_fit(directory, identity_record, member, data)
        reloaded = read_fit(directory).model()
        z = rel.member_logits([reloaded], data.validation_tensors)
        probes[name] = {
            "config_id": config.config_id,
            "config": config.as_json(),
            "parameters": rel.parameter_count(config),
            "seeds": seeds,
            "status": "interrupted by the wall-clock cap"
            if f.interrupted
            else f"stopped by {f.stop_reason} after {f.epochs_run} epochs; capped probe, "
            "not a converged fit",
            "epochs_run": f.epochs_run,
            "best_epoch": f.best_epoch,
            "train_loss": f.train_loss,
            "validation_loss": f.validation_loss,
            "train_seconds": f.train_seconds,
            "validation_seconds": f.validation_seconds,
            "mean_epoch_seconds": float(np.mean(np.add(f.train_seconds, f.validation_seconds)))
            if f.epochs_run
            else None,
            "seconds": member.seconds,
            "validation": evaluate(member.validation_logits[:, None], data.validation, prevalence),
            "reload_identical_validation_logits": bool(
                np.array_equal(z[:, 0], member.validation_logits)
            ),
            "checkpoint": str(directory.relative_to(out_dir)),
        }
    support = data.preprocessor.support(prepared.validation.features)
    return {
        "dataset": identity,
        "accounting": accounting,
        "timings": timings,
        "training_rows": data.train.rows_identity(),
        "validation_rows": data.validation.rows_identity(),
        "training_prevalence": prevalence,
        "preprocessing": data.preprocessor.describe(),
        "validation_support_departures": {
            k: int(np.asarray(v).reshape(len(v), -1).any(axis=1).sum()) for k, v in support.items()
        },
        "settings": settings.as_json(),
        "wall_clock_cap_s": seconds,
        "probes": probes,
        "peak_memory_mib": peak_memory_mib(),
        "trainer": trainer,
    }
