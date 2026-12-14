"""The frozen prediction instruments: five ensembles of five relational networks and the fitted
geometric reference (protocol sections 5 and 29), and the immutable prediction package.

Model inputs are the canonical pre-action observation and the nominal closing heading, through
the accepted feature contract. Identities, counts as labels, perturbations and outcomes bind
rows outside the computation and never enter it. The 25 members are never pooled: every derived
quantity is per repetition.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from robot_uncertainty.dataset.files import IntegrityError, load_npz, loads, npz_bytes, read_bytes
from robot_uncertainty.dataset.observations import to_arrays
from robot_uncertainty.ensemble import signals as sig
from robot_uncertainty.formal import config
from robot_uncertainty.formal.config import MEMBERS, REPETITIONS
from robot_uncertainty.sim.actions import execution_heading
from robot_uncertainty.sim.scene import BlockSpec, Placement
from robot_uncertainty.stochastic import devplan
from robot_uncertainty.stochastic import plan as planning

PREDICTION_VERSION = 1
CHUNK = 4096
META_FILE, ARRAYS_FILE = "predictions.json", "predictions.npz"
SOURCES = (
    "formal/instruments.py",
    "ensemble/signals.py",
    "ensemble/relational.py",
    "ensemble/relational_features.py",
    "ensemble/relational_training.py",
    "sim/actions.py",
    "sim/layouts.py",
    "sim/perturbation.py",
    "sim/scene.py",
)
# Text columns that identify a row; the numbers are arrays of their own.
ROW_TEXT = ("scene_id", "parent_root_id", "snapshot_id", "observation_digest", "action_id")
SIGNALS = (
    "log_success", "log_failure", "p_bar", "p_fail", "u_tot", "u_ale", "u_epi", "logit_variance",
    "probability_sd", "max_failure",
)  # fmt: skip


# --- the frozen ensembles -----------------------------------------------------------------------


@dataclass(frozen=True)
class Model:
    """member_logits(inputs) -> (logits (n, 5, 5), support {name: (n, ...)}), with identity."""

    identity: dict
    ensembles: tuple
    synthetic: bool = False

    def member_logits(self, inputs: dict) -> tuple[np.ndarray, dict]:
        from robot_uncertainty.ensemble.relational_features import build_features

        features = build_features(inputs)
        logits = np.stack([e.logits(features, CHUNK) for e in self.ensembles], axis=1)
        return logits, self.ensembles[0].support(features)


def member_directories(model_root: Path) -> list[list[Path]]:
    fits = Path(model_root) / "final" / "fits"
    return [[fits / f"r{e}m{k}" for k in range(MEMBERS)] for e in range(REPETITIONS)]


def member_inventory(model_root: Path, filename: str) -> str:
    """Section A4's inventory digest of one file of each of the 25 members."""
    lines = [
        f"{planning.sha256_bytes(read_bytes(d / filename))}  final/fits/{d.name}/{filename}\n"
        for row in member_directories(model_root)
        for d in row
    ]
    return planning.sha256_bytes("".join(lines).encode("utf-8"))


def load_model(model_root: Path) -> Model:
    """All and only the 25 accepted final members, each bound to its repetition and member
    number, configuration, preprocessing and full training subset. Anything missing, additional,
    substituted or incompatible is refused."""
    import torch

    from robot_uncertainty.ensemble import relational_training as rt

    model_root, want = Path(model_root), config.MODEL
    rows = member_directories(model_root)
    names = {d.name for row in rows for d in row}
    present = set(os.listdir(model_root / "final" / "fits"))
    if present != names:
        raise IntegrityError(f"member inventory differs: {sorted(present ^ names)}")
    if torch.__version__ != want["torch"]:
        raise IntegrityError(f"torch {torch.__version__}, not {want['torch']}")
    runtime = rt.configure_runtime()
    found = {
        "final_result_sha256": planning.sha256_bytes(
            read_bytes(model_root / "final" / "result.json")
        ),
        "state_inventory_sha256": member_inventory(model_root, "state.npz"),
        "fit_inventory_sha256": member_inventory(model_root, "fit.json"),
    }
    wrong = sorted(k for k, v in found.items() if v != want[k])
    if wrong:
        raise IntegrityError(f"the frozen model does not verify: {wrong}")
    ensembles, members = [], []
    for e, directories in enumerate(rows):
        ensemble = rt.load_ensemble(directories)
        for k, record in enumerate(ensemble.records):
            identity = record.identity
            experiment = identity["experiment"]
            checks = {
                "repetition": experiment.get("repetition") == e,
                "member": experiment.get("member") == k,
                "phase": identity["phase"] == "final",
                "configuration": identity["config_id"] == want["config_id"],
                "preprocessing": identity["preprocessing_sha256"] == want["preprocessing_sha256"],
                "training subset": identity["training_subset"] == want["training_subset"],
                "preprocessing file": planning.sha256_bytes(
                    read_bytes(record.directory / "preprocessing.npz")
                )
                == want["preprocessing_file_sha256"],
            }
            bad = [name for name, ok in checks.items() if not ok]
            if bad:
                raise IntegrityError(f"{record.directory}: not the frozen member: {bad}")
            members.append(member_identity(record.directory, e, k, identity))
        ensembles.append(ensemble)
    identity = {**want, "runtime": runtime, "members": members}
    check_members(identity)
    return Model(identity, tuple(ensembles))


MEMBER_FILES = {"state.npz": "state_file_sha256", "fit.json": "fit_file_sha256"}
MEMBER_FILES |= {"preprocessing.npz": "preprocessing_file_sha256"}


def member_identity(directory: Path, e: int, k: int, identity: dict) -> dict:
    """Appendix A4's individual identities of one member: its checkpoint, fit record and
    preprocessing files, its configuration and its preprocessing digest."""
    return {
        "repetition": e,
        "member": k,
        "directory": f"final/fits/{directory.name}",
        **{
            key: planning.sha256_bytes(read_bytes(directory / f)) for f, key in MEMBER_FILES.items()
        },
        "config_id": identity["config_id"],
        "preprocessing_sha256": identity["preprocessing_sha256"],
    }


def check_members(identity: dict) -> None:
    """The 25 member identities, in order, reproduce the frozen A4 inventories and carry the
    frozen configuration and preprocessing. Checked offline from a prediction package."""
    members, want = identity.get("members"), config.MODEL
    order = [(e, k) for e in range(REPETITIONS) for k in range(MEMBERS)]
    keys = {"repetition", "member", "directory", "config_id", "preprocessing_sha256"}
    keys |= set(MEMBER_FILES.values())
    if (
        not isinstance(members, list)
        or not all(isinstance(m, dict) and set(m) == keys for m in members)
        or [(m["repetition"], m["member"]) for m in members] != order
    ):
        raise IntegrityError("the predictor inventory lacks the 25 member identities")

    def inventory(filename: str) -> str:
        key = MEMBER_FILES[filename]
        lines = [f"{m[key]}  {m['directory']}/{filename}\n" for m in members]
        return planning.sha256_bytes("".join(lines).encode("utf-8"))

    checks = {
        "directories": [m["directory"] for m in members]
        == [f"final/fits/r{e}m{k}" for e, k in order],
        "checkpoints": inventory("state.npz") == want["state_inventory_sha256"],
        "fit records": inventory("fit.json") == want["fit_inventory_sha256"],
        "preprocessing": all(
            m["preprocessing_file_sha256"] == want["preprocessing_file_sha256"]
            and m["preprocessing_sha256"] == want["preprocessing_sha256"]
            for m in members
        ),
        "configuration": all(m["config_id"] == want["config_id"] for m in members),
    }
    bad = sorted(k for k, ok in checks.items() if not ok)
    if bad:
        raise IntegrityError(f"the member identities do not reproduce the frozen model: {bad}")


# --- the geometric reference --------------------------------------------------------------------


def reference_draws() -> list[tuple[float, float, float]]:
    """The 48 fixed draws every candidate shares; unrelated to any execution perturbation."""
    from robot_uncertainty.sim.perturbation import sample_perturbation

    g = config.GEOMETRIC
    draws = [
        sample_perturbation(
            g["sigma_xy_m"], np.radians(g["sigma_yaw_deg"]), ("geo-baseline", f"k={k}")
        )
        for k in range(g["draws"])
    ]
    return [(p.dx, p.dy, p.dyaw) for p in draws]


def clearances(observation, heading: float, draws) -> np.ndarray:
    """The smallest perturbed hand clearance per reference draw (infinite without a distractor
    within the screening radius)."""
    from robot_uncertainty.sim.layouts import hand_clearance

    g = config.GEOMETRIC
    half = tuple(g["hand_half_extent_m"])
    target = np.asarray(observation.object(planning.TARGET).position[:2], dtype=float)
    out = np.full(len(draws), np.inf)
    for o in observation.objects:
        if o.name == planning.TARGET:
            continue
        if np.hypot(*(np.asarray(o.position[:2]) - target)) > g["screening_radius_m"]:
            continue
        block = BlockSpec("d", size=tuple(float(v) for v in o.size), role="distractor")
        placed = Placement(float(o.position[0]), float(o.position[1]), float(o.yaw))
        for k, (dx, dy, dyaw) in enumerate(draws):
            grasp = target + np.array([dx, dy])
            out[k] = min(out[k], hand_clearance(block, placed, grasp, grasp, heading + dyaw, half))
    return out


def geometric_success(clearance: np.ndarray) -> np.ndarray:
    """The clipped reference success probability of (n, 48) clearances."""
    g = config.GEOMETRIC
    raw = (clearance > g["threshold_m"]).mean(axis=1)
    return np.clip(raw, g["clip"], 1.0 - g["clip"])


# --- rows and inputs ----------------------------------------------------------------------------


def plan_rows(loaded, population: str) -> list[dict]:
    """The candidate rows of a formal plan, in canonical order. population "calibration" is the
    independent OOD calibration families; "evaluation" is every representative parent and every
    admitted step of the removal chains (endpoints included), each scene and action once."""
    by_id = {r["root_id"]: r for r in [*loaded.plan["roots"], *loaded.variants["scenes"]]}

    def row(scene, action):
        return {
            "scene_id": scene["root_id"],
            "parent_root_id": scene["parent_root_id"],
            "count": scene["count"],
            "parent_count": scene["parent_count"],
            "slot": action["slot"],
            "snapshot_id": scene["snapshot"]["snapshot_id"],
            "observation_digest": scene["observation"]["digest"],
            "action_id": action["action_id"],
            "is_baseline": action["is_baseline"],
            "closing_heading": action["closing_heading"],
            "executed_heading": action["executed_heading"],
        }

    if population == "calibration":
        role = "calibration"
    elif population == "evaluation":
        role = "representative"
    else:
        raise IntegrityError(f"unknown prediction population {population!r}")
    rows = [row(r, a) for r in loaded.plan["roots"] if r["role"] == role for a in r["actions"]]
    if population == "evaluation":
        seen = {(r["scene_id"], r["slot"]) for r in rows}
        for c in loaded.variants["candidates"]:
            for step in c["chain"]:
                key = (step["scene_id"], c["slot"])
                if step["status"] == "admitted" and key not in seen:
                    seen.add(key)
                    rows.append(row(by_id[step["scene_id"]], step["action"]))
    return rows


def model_inputs(rows: list[dict], observations: dict) -> dict:
    """The accepted model-input dictionary (devset.batch's) of the rows, after checking every
    observation against the digest and resolved heading its row is bound to."""
    from robot_uncertainty.ensemble import relational_features as rf

    arrays = {}
    for r in rows:
        if r["scene_id"] not in arrays:
            pre = observations.get(r["scene_id"])
            if pre is None:
                raise IntegrityError(f"{r['scene_id']}: no canonical observation")
            if devplan.observation_digest(pre) != r["observation_digest"]:
                raise IntegrityError(f"{r['scene_id']}: the observation is not the bound one")
            arrays[r["scene_id"]] = to_arrays(pre)
        pre = observations[r["scene_id"]]
        resolved = execution_heading(
            r["closing_heading"], float(pre.object(planning.TARGET).yaw), float(pre.eef_yaw)
        )
        if resolved != r["executed_heading"]:
            raise IntegrityError(f"{r['scene_id']}/a{r['slot']}: another resolved heading")
    per_row = [arrays[r["scene_id"]] for r in rows]
    n, m = len(rows), max((len(a["object_name"]) for a in per_row), default=0)
    mask = np.zeros((n, m), dtype=bool)
    objects = {}
    for k in rf.OBJECT_KEYS:
        sample = per_row[0][k]
        objects[k] = np.zeros((n, m, *sample.shape[1:]), dtype=sample.dtype)
    target = np.empty(n, dtype="<i8")
    for i, a in enumerate(per_row):
        here = len(a["object_name"])
        mask[i, :here] = True
        for k in rf.OBJECT_KEYS:
            objects[k][i, :here] = a[k]
        target[i] = int(np.flatnonzero(a["object_name"] == planning.TARGET)[0])
    return {
        "objects": objects,
        "object_mask": mask,
        "roots": {k: np.stack([a[k] for a in per_row]) for k in rf.ROOT_KEYS},
        "action_closing_heading": np.array([r["closing_heading"] for r in rows], dtype="<f8"),
        "action_target_object": target,
    }


# --- predictions --------------------------------------------------------------------------------


def derived_signals(logits: np.ndarray) -> tuple[dict, int]:
    """Every retained per-repetition quantity of (n, 5, 5) member logits, and the number of
    rounding-negative disagreements set to zero."""
    if logits.ndim != 3 or logits.shape[1:] != (REPETITIONS, MEMBERS):
        raise IntegrityError(f"member logits have shape {logits.shape}")
    out = {k: np.empty(logits.shape[:2], dtype="<f8") for k in SIGNALS}
    corrections = 0
    for e in range(REPETITIONS):
        z = logits[:, e]
        s = sig.signals(z)
        out["log_success"][:, e], out["log_failure"][:, e] = sig.log_mean_probabilities(z)
        for name, key in (
            ("p_bar", "p_bar"), ("p_fail", "p_fail"), ("u_tot", "u_tot"), ("u_ale", "u_ale"),
            ("u_epi", "u_epi"), ("probability_sd", "sd"), ("max_failure", "max_fail"),
        ):  # fmt: skip
            out[name][:, e] = s[key]
        out["logit_variance"][:, e] = z.var(axis=1, ddof=0)
        corrections += s["u_epi_negative_corrections"]
    return out, corrections


@dataclass(frozen=True)
class Predictions:
    """A verified prediction package. index maps (scene_id, slot) to its row."""

    meta: dict
    arrays: dict
    sha256: str
    index: dict

    def rows(self, keys) -> np.ndarray:
        """Rows of (scene_id, slot) keys. A missing prediction is an integrity failure."""
        absent = [k for k in keys if k not in self.index]
        if absent:
            raise IntegrityError(f"{len(absent)} predictions are missing: {absent[:3]}")
        return np.array([self.index[k] for k in keys], dtype=np.int64)


# The M3.4c predictor (formal/instruments.py before the M3.4c corrections). The corrections
# changed only validation and the recorded identity: inputs, member logits, derived signals,
# reference draws, clearances and the package arrays are the same code. Its packages remain
# readable (the retained diagnostic evidence); a scientific plan's need the member identities,
# which only the current predictor records.
EARLIER_PREDICTOR = {
    "formal/instruments.py": "83b0699b86f99dd02acbfd6bfc96536ec184367df5f9a36730ee5fe7fa5f8b0e"
}


def accepted_predictor(sources: dict) -> bool:
    current = source_identity()
    return sources == current or sources == {**current, **EARLIER_PREDICTOR}


def source_identity() -> dict:
    root = Path(__file__).resolve().parents[1]
    return {p: planning.sha256_bytes((root / p).read_bytes()) for p in SOURCES}


def predict(rows: list[dict], observations: dict, model: Model, bindings: dict) -> dict[str, bytes]:
    """The two files of a prediction package for rows, in row order. Prediction is once per
    scene and action: physical rollouts reuse it."""
    keys = [(r["scene_id"], r["slot"]) for r in rows]
    if not rows or len(set(keys)) != len(keys):
        raise IntegrityError("prediction rows must be nonempty and distinct")
    logits, support = model.member_logits(model_inputs(rows, observations))
    draws = reference_draws()
    clearance = np.stack(
        [clearances(observations[r["scene_id"]], r["executed_heading"], draws) for r in rows]
    )
    values, corrections = derived_signals(np.asarray(logits, dtype="<f8"))
    arrays = {
        **{k: np.array([r[k] for r in rows]) for k in ROW_TEXT},
        **{
            k: np.array([r[k] for r in rows], dtype="<i8")
            for k in ("slot", "count", "parent_count")
        },
        "is_baseline": np.array([r["is_baseline"] for r in rows], dtype=bool),
        **{
            k: np.array([r[k] for r in rows], dtype="<f8")
            for k in ("closing_heading", "executed_heading")
        },
        "logits": np.asarray(logits, dtype="<f8"),
        "member_success": sig.sigmoid(logits),
        **values,
        **{f"support_{k}": np.asarray(v) for k, v in support.items()},
        "reference_clearance": clearance,
        "p_geometric": geometric_success(clearance),
    }  # fmt: skip
    data = npz_bytes(arrays)
    meta = {
        "prediction_version": PREDICTION_VERSION,
        "protocol_sha256": config.PROTOCOL_SHA256,
        "bindings": bindings,
        "synthetic": model.synthetic,
        "rows": len(rows),
        "rows_sha256": rows_digest(arrays),
        "model": model.identity,
        "geometric": geometric_settings(),
        "sources": source_identity(),
        "negative_disagreement_corrections": corrections,
        "arrays": {"file": ARRAYS_FILE, "sha256": planning.sha256_bytes(data)},
    }
    return {META_FILE: planning.canonical_json(meta), ARRAYS_FILE: data}


def rows_digest(arrays: dict) -> str:
    """The ordered identity of the rows: names, snapshots, observations, actions, headings."""
    columns = [arrays[k].tolist() for k in (*ROW_TEXT, "slot")]
    headings = [
        [float(v).hex() for v in arrays[k]] for k in ("closing_heading", "executed_heading")
    ]
    return planning.sha256_bytes(planning.canonical_json([*columns, *headings]))


def write_predictions(out: Path, files: dict[str, bytes]) -> str:
    """Publish a package into a new directory, read-only. Returns its sha256."""
    out = Path(out)
    out.mkdir(parents=True)
    for name, data in files.items():
        (out / name).write_bytes(data)
        os.chmod(out / name, 0o444)
    return planning.sha256_bytes(files[META_FILE])


def load_predictions(directory: Path, rows: list[dict] | None = None) -> Predictions:
    """A package with its files, protocol, predictor sources and every derived quantity checked
    again from the raw logits and clearances. rows, when given, must be exactly the package's:
    identity, order and headings (a matching shape alone is never enough)."""
    directory = Path(directory)
    if sorted(os.listdir(directory)) != [META_FILE, ARRAYS_FILE]:
        raise IntegrityError(f"{directory} does not hold exactly one prediction package")
    raw = read_bytes(directory / META_FILE)
    meta = loads(raw)
    data = read_bytes(directory / ARRAYS_FILE)
    if planning.sha256_bytes(data) != meta["arrays"]["sha256"]:
        raise IntegrityError(f"{directory}: the arrays are not the recorded ones")
    if meta["prediction_version"] != PREDICTION_VERSION:
        raise IntegrityError(f"{directory}: prediction version {meta['prediction_version']}")
    if meta["protocol_sha256"] != config.PROTOCOL_SHA256:
        raise IntegrityError(f"{directory}: predictions of another protocol")
    if not accepted_predictor(meta["sources"]):
        raise IntegrityError(f"{directory}: predictions of another predictor implementation")
    if not meta["synthetic"]:
        wrong = [k for k, v in config.MODEL.items() if meta["model"].get(k) != v]
        if wrong:
            raise IntegrityError(f"{directory}: not the frozen model's predictions: {wrong}")
    arrays = load_npz(data)
    problems = layout_problems(arrays, meta)
    if problems:
        raise IntegrityError(f"{directory}: the prediction arrays are malformed: {problems[:5]}")
    if meta.get("geometric") != geometric_settings():
        raise IntegrityError(f"{directory}: another geometric comparator or reference draws")
    values, corrections = derived_signals(arrays["logits"])
    same = {
        **values,
        "member_success": sig.sigmoid(arrays["logits"]),
        "p_geometric": geometric_success(arrays["reference_clearance"]),
    }
    bad = [k for k, v in same.items() if not np.array_equal(arrays[k], v)]
    if bad or corrections != meta["negative_disagreement_corrections"]:
        raise IntegrityError(f"{directory}: {bad} do not follow from the logits and clearances")
    if rows_digest(arrays) != meta["rows_sha256"] or len(arrays["slot"]) != meta["rows"]:
        raise IntegrityError(f"{directory}: the rows are not the recorded ones")
    if rows is not None:
        want = {k: np.array([r[k] for r in rows]) for k in (*ROW_TEXT, "slot")}
        want |= {
            k: np.array([r[k] for r in rows], dtype="<f8")
            for k in ("closing_heading", "executed_heading")
        }
        if rows_digest(want) != meta["rows_sha256"]:
            raise IntegrityError(f"{directory}: not the predictions of the planned candidates")
        # every field that pairs, stratifies or interprets a row, against the planned rows
        wrong = [k for k in ROW_FIELDS if [r[k] for r in rows] != arrays[k].tolist()]
        if wrong:
            raise IntegrityError(f"{directory}: rows disagree with the plan in {wrong}")
    keys = list(zip(arrays["scene_id"].tolist(), arrays["slot"].tolist(), strict=True))
    if len(set(keys)) != len(keys):
        raise IntegrityError(f"{directory}: a candidate is predicted twice")
    for a in arrays.values():
        a.setflags(write=False)
    return Predictions(meta, arrays, planning.sha256_bytes(raw), {k: i for i, k in enumerate(keys)})


ROW_FIELDS = (
    *ROW_TEXT, "slot", "count", "parent_count", "is_baseline", "closing_heading",
    "executed_heading",
)  # fmt: skip
UNIT = ("p_bar", "p_fail", "max_failure")
NONNEGATIVE = ("u_tot", "u_ale", "u_epi", "logit_variance", "probability_sd")


def geometric_settings() -> dict:
    draws = reference_draws()
    return {
        **config.GEOMETRIC,
        "draws_sha256": planning.sha256_bytes(planning.canonical_json(draws)),
    }


SUPPORT_PER_ROW = ("count", "relations_without_training_observations", "any",
                   "count_outside_training_range")  # fmt: skip


def production_support(n) -> dict:
    """The support diagnostics of the accepted feature contract (relational_features.support:
    m3_relational_features/v1), by array name and shape."""
    from robot_uncertainty.ensemble import relational_features as rf

    return {
        "support_context": (n, len(rf.CONTEXT_NAMES)),
        "support_relation": (n, len(rf.RELATION_NAMES)),
        **{f"support_{k}": (n,) for k in SUPPORT_PER_ROW},
    }


def layout_problems(arrays: dict, meta: dict) -> list[str]:
    """Exact array names, dtypes, shapes and finite domains of a prediction package. A reference
    clearance may be +inf (no distractor within the screening radius), never NaN or -inf. The
    support diagnostics are exactly the accepted feature contract's unless the package declares
    itself synthetic (test fixtures, whose models report their own)."""
    n, draws = meta.get("rows"), config.GEOMETRIC["draws"]
    support = sorted(k for k in arrays if k.startswith("support_"))
    want = {
        **{k: ("U", (n,)) for k in ROW_TEXT},
        **{k: ("<i8", (n,)) for k in ("slot", "count", "parent_count")},
        "is_baseline": ("|b1", (n,)),
        **{k: ("<f8", (n,)) for k in ("closing_heading", "executed_heading", "p_geometric")},
        **{k: ("<f8", (n, REPETITIONS, MEMBERS)) for k in ("logits", "member_success")},
        **{k: ("<f8", (n, REPETITIONS)) for k in SIGNALS},
        "reference_clearance": ("<f8", (n, draws)),
    }
    names = set(arrays) - set(support)
    if names != set(want) or not support:
        return [f"arrays {sorted(names ^ set(want))}, support {support}"]
    out = []
    for k, (dtype, shape) in want.items():
        a = arrays[k]
        if (a.dtype.kind != "U" if dtype == "U" else a.dtype.str != dtype) or a.shape != shape:
            out.append(f"{k}: {a.dtype.str} {a.shape}")
    for k in support:
        if arrays[k].dtype.str != "|b1" or arrays[k].shape[:1] != (n,):
            out.append(f"{k}: {arrays[k].dtype.str} {arrays[k].shape}")
    if meta.get("synthetic") is not True:
        shapes = {k: arrays[k].shape for k in support}
        if shapes != production_support(n):
            out.append(f"support diagnostics {shapes} are not the feature contract's")
    if out:
        return out
    finite = ["closing_heading", "executed_heading", "logits", *SIGNALS]
    out += [f"{k}: not finite" for k in finite if not np.isfinite(arrays[k]).all()]
    unit = [*UNIT, "member_success", "p_geometric"]
    out += [f"{k}: outside [0, 1]" for k in unit if not ((arrays[k] >= 0) & (arrays[k] <= 1)).all()]
    out += [f"{k}: negative" for k in NONNEGATIVE if (arrays[k] < 0).any()]
    out += [f"{k}: positive" for k in ("log_success", "log_failure") if (arrays[k] > 0).any()]
    c = arrays["reference_clearance"]
    if np.isnan(c).any() or np.isneginf(c).any():
        out.append("reference_clearance: NaN or -inf")
    if not set(arrays["slot"].tolist()) <= {0, 1} or (arrays["count"] < 0).any():
        out.append("slot or count out of range")
    if (arrays["parent_count"] < arrays["count"]).any():
        out.append("parent_count below count")
    return out


def plan_bindings(loaded, population: str) -> dict:
    return {
        "population": population,
        "plan_sha256": loaded.sha256,
        "plan_identity": loaded.plan["plan_identity"],
        "study": loaded.plan["spec"]["study"],
    }


def predict_plan(loaded, population: str, model: Model, out: Path) -> Predictions:
    rows = plan_rows(loaded, population)
    files = predict(rows, loaded.observations, model, plan_bindings(loaded, population))
    write_predictions(out, files)
    return load_plan_predictions(loaded, population, out)


def load_plan_predictions(loaded, population: str, directory: Path) -> Predictions:
    """The package of one population of this plan, row for row."""
    predictions = load_predictions(directory, plan_rows(loaded, population))
    if predictions.meta["bindings"] != plan_bindings(loaded, population):
        raise IntegrityError(f"{directory}: predictions of another plan or population")
    from robot_uncertainty.formal import execution

    if execution.scientific_plan(loaded.plan):  # a scientific plan's (authoritatively)
        if predictions.meta["synthetic"]:
            raise IntegrityError(f"{directory}: a scientific plan takes the frozen model's")
        check_members(predictions.meta["model"])
    return predictions


# --- the development (ID) calibration population ------------------------------------------------


def development_rows(contents: dict, split: str) -> tuple[list[dict], dict]:
    """(rows, observations) of one split of a development bundle (devset.check_bundle's
    contents), outcomes excluded."""
    rows, observations = contents["rows"], dict(contents["observations"])
    roots = {r["root_id"]: r for r in rows["roots"] if r["split"] == split}
    out = [
        {
            "scene_id": e["root_id"],
            "parent_root_id": e["root_id"],
            "count": roots[e["root_id"]]["count"],
            "parent_count": roots[e["root_id"]]["count"],
            "slot": e["slot"],
            "snapshot_id": roots[e["root_id"]]["snapshot"]["snapshot_id"],
            "observation_digest": roots[e["root_id"]]["observation_digest"],
            "action_id": e["action_id"],
            "is_baseline": e["is_baseline"],
            "closing_heading": e["closing_heading"],
            "executed_heading": e["executed_heading"],
        }
        for e in rows["examples"]
        if e["root_id"] in roots
    ]
    return out, {rid: observations[rid] for rid in roots}
