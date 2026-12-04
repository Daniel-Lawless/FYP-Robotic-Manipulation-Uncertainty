"""M3.3 bounded search, deterministic selection, final repetitions and learning curves.

The programme lives in one directory created by `manifest` (the frozen trial manifest,
which declares the methodology executed here) and advanced by separately invoked stages.
Before a stage runs, its whole predecessor chain is validated without refitting: each
frozen record is bound to its manifest and predecessor record by SHA-256, its exact fit
inventory is read and every fit must carry its complete expected identity (configuration,
seeds, settings, rows, preprocessing, dataset and trainer), and its scores, decisions,
reports and prediction export are recomputed from the retained logits and compared:

    screening   12 configurations x 2 members (shared screening seeds), full training
                split; score = validation NLL of the two-member mean probability
    shortlist   three configurations by the selection operator and the diversity rule
    selection   3 shortlisted x 2 repetitions x 5 members (shared selection seeds); score
                = mean over repetitions of each five-member ensemble's validation NLL;
                the chosen configuration is frozen before any final training
    final       5 repetitions x 5 members of the chosen configuration (final seeds)
    curve       the 525 and 1,050 per-count subsets, 5 x 5 each, trained from scratch with
                the final repetitions' seeds and fraction-specific preprocessing; the 100%
                point is the final ensembles (not trained twice)

24 + 30 + 25 + 50 = 129 member fits. Only labelled training and validation rows are
used; no stage reads calibration rows, calibrates or evaluates OOD behaviour. Nothing here
runs the whole programme implicitly.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from robot_uncertainty.dataset.files import (
    DatasetError,
    IntegrityError,
    create_new,
    dumps,
    load_npz,
    loads,
    npz_bytes,
    read_bytes,
    sha256,
)
from robot_uncertainty.ensemble import relational as rel
from robot_uncertainty.ensemble import relational_training as rt
from robot_uncertainty.ensemble import signals as sig

MANIFEST_FORMAT = "m3_relational_search_manifest/v1"
MANIFEST_FILE, RESULT_FILE = "manifest.json", "result.json"
N_ANCHORS, N_RANDOM = 4, 8
TOLERANCE = 0.002  # nats/example
SCREEN_MEMBERS = 2
SELECT_REPETITIONS, SELECT_MEMBERS = 2, 5
FINAL_REPETITIONS, FINAL_MEMBERS = 5, 5
SHORTLIST = 3
FULL_SUBSET = 2100
CURVE_SUBSETS = (525, 1050)
EMBEDDINGS, WIDTHS, WEIGHT_DECAYS = (16, 32, 64), (64, 128), (0.0, 1e-4)
LR_RANGE = (3e-4, 3e-3)
MAX_DRAWS = 1000
BOOTSTRAP_REPLICATES = 2000
SEARCH_SPACE = {
    "anchors": "provisional configuration x (layer_norm, include_count) in "
    "(F,F), (F,T), (T,F), (T,T)",
    "random": {
        "embedding_dim": "uniform choice (16, 32, 64)",
        "encoder_width = head_width": "uniform choice (64, 128), tied",
        "encoder_depth = head_depth": "2 (fixed)",
        "layer_norm": "uniform Boolean",
        "include_count": "uniform Boolean",
        "learning_rate": "log-uniform on [3e-4, 3e-3]",
        "weight_decay": "uniform choice (0, 1e-4)",
        "batch_size": "128",
        "activation": "relu",
        "aggregation": "sum",
        "draw_order": "embedding, width, layer_norm, include_count, learning_rate, "
        "weight_decay, from PCG64(SeedSequence(entropy, (search_manifest, search_seed)))",
        "duplicates": "a draw whose config_id is already present is rejected and redrawn",
    },
}


MANIFEST_FIELDS = frozenset(
    {
        "format",
        "search_seed",
        "seed_derivation",
        "search_space",
        "methodology",
        "draws",
        "rejected_duplicates",
        "tolerance_nats_per_example",
        "settings",
        "schedule",
        "configurations",
    }
)


def methodology() -> dict:
    """The fixed methodology the stages execute, declared in (and checked against) the
    manifest."""
    return {
        "validation_population": "all labelled validation rows (calibration never read)",
        "screening": {
            "members": SCREEN_MEMBERS,
            "training_subset": FULL_SUBSET,
            "seed_phase": "screening (shared by every configuration)",
            "score": "validation NLL of the two-member mean success probability",
        },
        "selection_operator": "within the eligible set: s_min; near-tie set "
        "{s <= s_min + tolerance}; fewest trainable parameters; lexicographic config_id",
        "shortlist": {
            "size": SHORTLIST,
            "rule": "operator on all; operator on the rest; operator on the rest whose "
            "(layer_norm, include_count) differs from the first's, else on all the rest",
        },
        "selection": {
            "repetitions": SELECT_REPETITIONS,
            "members": SELECT_MEMBERS,
            "training_subset": FULL_SUBSET,
            "seed_phase": "selection (shared by every shortlisted configuration)",
            "score": "mean over repetitions of each five-member ensemble's validation NLL",
        },
        "final": {
            "repetitions": FINAL_REPETITIONS,
            "members": FINAL_MEMBERS,
            "training_subset": FULL_SUBSET,
            "seed_phase": "final",
        },
        "curve": {
            "training_subsets": list(CURVE_SUBSETS),
            "seed_phase": "final (paired with the final repetitions)",
            "full_point": "the final ensembles (never refitted)",
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_cluster": "root",
        },
        "never_used_for_selection": [
            "AUROC",
            "disagreement",
            "calibration",
            "out-of-distribution behaviour",
        ],
    }


class IncompleteSearch(DatasetError):
    """A required fit or stage record is missing or failed: no selection is possible."""


# --- the manifest -----------------------------------------------------------------------------


def anchors() -> list[rel.RelationalConfig]:
    return [
        replace(rel.DEFAULT_CONFIG, layer_norm=ln, include_count=count)
        for ln in (False, True)
        for count in (False, True)
    ]


def draw_config(rng: np.random.Generator) -> rel.RelationalConfig:
    embedding = int(EMBEDDINGS[rng.integers(len(EMBEDDINGS))])
    width = int(WIDTHS[rng.integers(len(WIDTHS))])
    layer_norm = bool(rng.integers(2))
    include_count = bool(rng.integers(2))
    lr = float(math.exp(rng.uniform(math.log(LR_RANGE[0]), math.log(LR_RANGE[1]))))
    weight_decay = float(WEIGHT_DECAYS[rng.integers(len(WEIGHT_DECAYS))])
    return rel.RelationalConfig(
        embedding_dim=embedding,
        encoder_width=width,
        encoder_depth=2,
        head_width=width,
        head_depth=2,
        layer_norm=layer_norm,
        include_count=include_count,
        learning_rate=lr,
        weight_decay=weight_decay,
    )


def create_manifest(search_seed: int, settings: rt.Settings = rt.SPEC) -> dict:
    """The frozen 12-configuration manifest: four anchors, then eight unique random draws,
    with every sampled value recorded (replay never regenerates the draws)."""
    if type(search_seed) is not int or search_seed < 0:
        raise ValueError("search_seed must be a non-negative int")
    rng = rel.stream("search_manifest", search_seed)
    configs = [("anchor", c) for c in anchors()]
    seen = {c.config_id for _, c in configs}
    draws = rejected = 0
    while len(configs) < N_ANCHORS + N_RANDOM:
        draws += 1
        if draws > MAX_DRAWS:
            raise RuntimeError("could not draw eight unique configurations")
        c = draw_config(rng)
        if c.config_id in seen:
            rejected += 1
            continue
        seen.add(c.config_id)
        configs.append(("random", c))
    return {
        "format": MANIFEST_FORMAT,
        "search_seed": search_seed,
        "seed_derivation": rel.seed_record(),
        "search_space": SEARCH_SPACE,
        "methodology": methodology(),
        "draws": draws,
        "rejected_duplicates": rejected,
        "tolerance_nats_per_example": TOLERANCE,
        "settings": settings.as_json(),
        "schedule": schedule_summary(),
        "configurations": [
            {
                "index": i,
                "origin": origin,
                "config_id": c.config_id,
                "parameters": rel.parameter_count(c),
                "config": c.as_json(),
            }
            for i, (origin, c) in enumerate(configs)
        ],
    }


def _canonical(value):
    return loads(dumps(value))


def check_manifest(manifest: dict) -> dict[str, rel.RelationalConfig]:
    """Validate a frozen manifest strictly: exactly the known top-level fields; the seed
    derivation, search space, methodology, tolerance and schedule this code executes;
    well-formed settings; integer seed and draw accounting (draws = 8 + rejected); and
    the twelve configurations. Returns config_id -> configuration in order."""
    if type(manifest) is not dict or manifest.get("format") != MANIFEST_FORMAT:
        raise IntegrityError("not a relational search manifest")
    if set(manifest) != MANIFEST_FIELDS:
        raise IntegrityError(
            f"manifest fields: unknown {sorted(set(manifest) - MANIFEST_FIELDS)}, "
            f"missing {sorted(MANIFEST_FIELDS - set(manifest))}"
        )
    seed = manifest["search_seed"]
    if type(seed) is not int or seed < 0:
        raise IntegrityError(f"search_seed {seed!r} is not a non-negative int")
    draws, rejected = manifest["draws"], manifest["rejected_duplicates"]
    if type(draws) is not int or type(rejected) is not int or rejected < 0:
        raise IntegrityError("draw accounting must be non-negative ints")
    if draws != N_RANDOM + rejected or draws > MAX_DRAWS:
        raise IntegrityError(f"draw accounting {draws} draws, {rejected} rejected is inconsistent")
    fixed = {
        "seed_derivation": rel.seed_record(),
        "search_space": SEARCH_SPACE,
        "methodology": methodology(),
        "schedule": schedule_summary(),
    }
    for key, value in fixed.items():
        if manifest[key] != _canonical(value):
            raise IntegrityError(f"the manifest's {key} is not the executed {key}")
    tolerance = manifest["tolerance_nats_per_example"]
    if type(tolerance) is not float or tolerance != TOLERANCE:
        raise IntegrityError(f"tolerance {tolerance!r} is not the executed {TOLERANCE}")
    try:
        rt.settings_from_json(manifest["settings"])
    except ValueError as error:
        raise IntegrityError(f"manifest settings: {error}") from error
    entries = manifest.get("configurations")
    if type(entries) is not list or len(entries) != N_ANCHORS + N_RANDOM:
        raise IntegrityError(f"a manifest holds exactly {N_ANCHORS + N_RANDOM} configurations")
    out = {}
    for i, e in enumerate(entries):
        if set(e) != {"index", "origin", "config_id", "parameters", "config"} or e["index"] != i:
            raise IntegrityError(f"configuration {i}: malformed entry")
        c = rel.RelationalConfig.from_json(e["config"])
        if c.config_id != e["config_id"] or rel.parameter_count(c) != e["parameters"]:
            raise IntegrityError(f"configuration {i}: id or parameter count is not its own")
        if e["origin"] != ("anchor" if i < N_ANCHORS else "random"):
            raise IntegrityError(f"configuration {i}: origin {e['origin']!r}")
        if e["config_id"] in out:
            raise IntegrityError(f"configuration {i} duplicates another")
        if i >= N_ANCHORS:
            in_space = (
                c.embedding_dim in EMBEDDINGS
                and c.encoder_width in WIDTHS
                and c.encoder_width == c.head_width
                and c.encoder_depth == c.head_depth == 2
                and LR_RANGE[0] <= c.learning_rate <= LR_RANGE[1]
                and c.weight_decay in WEIGHT_DECAYS
                and c.batch_size == 128
                and c.layer_norm_eps == rel.DEFAULT_CONFIG.layer_norm_eps
            )
            if not in_space:
                raise IntegrityError(f"configuration {i} is outside the search space")
        out[e["config_id"]] = c
    if list(out.values())[:N_ANCHORS] != anchors():
        raise IntegrityError("the anchors are not the four provisional variants")
    if len({k[:16] for k in out}) != len(out):
        raise IntegrityError("configuration id prefixes collide")
    return out


# --- the selection operator -------------------------------------------------------------------


def select_one(scores: dict, parameters: dict, eligible) -> dict:
    """Within eligible: s_min, the near-tie set {s <= s_min + TOLERANCE}, then the fewest
    trainable parameters, then the lexicographically smallest config_id. A set operation,
    never a pairwise comparator, so it is well defined (transitivity is not needed)."""
    eligible = sorted(set(eligible))
    if not eligible:
        raise ValueError("no eligible configurations")
    values = {c: scores[c] for c in eligible}
    if not all(type(v) is float and math.isfinite(v) for v in values.values()):
        raise IncompleteSearch("every eligible configuration needs a finite score")
    s_min = min(values.values())
    near = sorted(c for c, v in values.items() if v <= s_min + TOLERANCE)
    chosen = min(near, key=lambda c: (parameters[c], c))
    return {
        "eligible": eligible,
        "minimum": s_min,
        "threshold": s_min + TOLERANCE,
        "near_tie": near,
        "near_tie_parameters": {c: parameters[c] for c in near},
        "chosen": chosen,
    }


def shortlist(scores: dict, configs: dict) -> dict:
    """Three distinct configurations: the operator on all, on the rest, then on the rest
    whose (layer_norm, include_count) differs from the first's (all the rest if none)."""
    parameters = {c: rel.parameter_count(configs[c]) for c in configs}
    if set(scores) != set(configs):
        raise IncompleteSearch("screening scores do not cover every manifest configuration")
    remaining = set(configs)
    first = select_one(scores, parameters, remaining)
    remaining.discard(first["chosen"])
    second = select_one(scores, parameters, remaining)
    remaining.discard(second["chosen"])

    def combo(c):
        return (configs[c].layer_norm, configs[c].include_count)

    diverse = {c for c in remaining if combo(c) != combo(first["chosen"])}
    third = select_one(scores, parameters, diverse or remaining)
    third["diversity_rule"] = "applied" if diverse else "no differing combination remained"
    chosen = [first["chosen"], second["chosen"], third["chosen"]]
    assert len(set(chosen)) == SHORTLIST
    return {"shortlist": chosen, "decisions": [first, second, third], "parameters": parameters}


def ensemble_nll_of(member_logits: list, y: np.ndarray) -> float:
    """NLL of the mean member probability (never the mean member NLL)."""
    return sig.ensemble_nll(np.stack(member_logits, axis=1), y)


def screening_scores(logits: dict, configs: dict, y: np.ndarray) -> dict:
    """config_id -> NLL of the two-member mean probability; every configuration needs
    exactly SCREEN_MEMBERS member logit vectors."""
    for c in configs:
        if len(logits.get(c, ())) != SCREEN_MEMBERS:
            raise IncompleteSearch(f"screening of {c[:16]} is incomplete")
    return {c: ensemble_nll_of(logits[c], y) for c in configs}


def selection_scores(logits: dict, shortlisted: list, y: np.ndarray) -> dict:
    """config_id -> {per_repetition: [NLL of each five-member ensemble], mean}."""
    out = {}
    for c in shortlisted:
        reps = logits.get(c, {})
        if sorted(reps) != list(range(SELECT_REPETITIONS)) or any(
            len(reps[r]) != SELECT_MEMBERS for r in reps
        ):
            raise IncompleteSearch(f"selection of {c[:16]} is incomplete")
        per = [ensemble_nll_of(reps[r], y) for r in range(SELECT_REPETITIONS)]
        out[c] = {"per_repetition": per, "mean": float(np.mean(per))}
    return out


# --- the schedule -----------------------------------------------------------------------------


@dataclass(frozen=True)
class FitSpec:
    stage: str
    seed_phase: str
    config: str  # a config_id, or "chosen" for the frozen selected configuration
    training_subset: int
    repetition: int
    member: int

    @property
    def seeds(self) -> dict:
        return rel.model_seeds(self.seed_phase, self.repetition, self.member)


def programme_schedule(config_ids, shortlisted, chosen="chosen") -> list[FitSpec]:
    out = [
        FitSpec("screening", "screening", c, FULL_SUBSET, 0, k)
        for c in config_ids
        for k in range(SCREEN_MEMBERS)
    ]
    out += [
        FitSpec("selection", "selection", c, FULL_SUBSET, r, k)
        for c in shortlisted
        for r in range(SELECT_REPETITIONS)
        for k in range(SELECT_MEMBERS)
    ]
    out += [
        FitSpec(stage, "final", chosen, n, r, k)
        for stage, subsets in (("final", (FULL_SUBSET,)), ("curve", CURVE_SUBSETS))
        for n in subsets
        for r in range(FINAL_REPETITIONS)
        for k in range(FINAL_MEMBERS)
    ]
    return out


def schedule_summary() -> dict:
    s = programme_schedule([f"c{i}" for i in range(N_ANCHORS + N_RANDOM)], ["a", "b", "c"])
    by = {}
    for f in s:
        by[f.stage] = by.get(f.stage, 0) + 1
    return {
        "member_fits": by,
        "total": len(s),
        "provisional": "pending throughput and owner approval",
    }


# --- the programme directory -----------------------------------------------------------------


def _check_location(path: Path, dataset: Path | None = None) -> Path:
    from robot_uncertainty.dataset.cli import PROJECT_ROOT
    from robot_uncertainty.ensemble import training

    resolved = Path(path).resolve()
    guarded = [
        PROJECT_ROOT,
        *rt.PROTECTED,
        *training.IMMUTABLE_DATASETS,
        *training.RETAINED_OUTPUTS,
    ]
    if dataset is not None:
        guarded.append(Path(dataset))
    for p in guarded:
        p = Path(p).resolve()
        if resolved == p or resolved.is_relative_to(p):
            raise DatasetError(f"refusing to write inside the protected location {p}")
    return resolved


def write_manifest(out_dir: Path, search_seed: int, settings: rt.Settings = rt.SPEC) -> dict:
    """Create a programme directory holding only the frozen manifest (no training)."""
    from robot_uncertainty.analysis.outputs import prepare_output_dir

    _check_location(out_dir)
    manifest = create_manifest(search_seed, settings)
    check_manifest(manifest)
    out = prepare_output_dir(out_dir, [])
    create_new(out / MANIFEST_FILE, dumps(manifest))
    return manifest


@dataclass
class Programme:
    root: Path
    manifest: dict
    manifest_sha256: str
    configs: dict

    @classmethod
    def open(cls, root: Path, dataset: Path | None = None) -> Programme:
        root = _check_location(root, dataset)
        data = read_bytes(root / MANIFEST_FILE)
        manifest = loads(data)
        if dumps(manifest) != data:
            raise IntegrityError("the manifest is not in its canonical serialised form")
        return cls(root, manifest, sha256(data), check_manifest(manifest))

    def require(self, stage: str) -> tuple[dict, str]:
        path = self.root / stage / RESULT_FILE
        if not path.exists():
            raise IncompleteSearch(f"the {stage} stage has no frozen record")
        data = read_bytes(path)
        record = loads(data)
        if record.get("manifest_sha256") != self.manifest_sha256:
            raise IntegrityError(f"the {stage} record is for another manifest")
        if record.get("stage") != stage:
            raise IntegrityError(f"{path} is not a {stage} record")
        return record, sha256(data)


class Workspace:
    """The invocation's one guarded dataset load, its features, per-subset preprocessing
    and trainer identity. Fits are computed or reused through rt.run_fit (fit), or read
    and checked against their complete expected identity without refitting (expect)."""

    def __init__(self, ds, dataset_identity: dict, accounting: dict, runtime: dict, settings):
        self.dataset, self.accounting = dataset_identity, accounting
        self.prepared = rt.prepare(ds)
        self.trainer = rt.trainer_identity(runtime)
        self.settings = settings
        self._subsets = {}

    def subset(self, n: int) -> rt.SubsetData:
        if n not in self._subsets:
            self._subsets[n] = rt.SubsetData.build(self.prepared, n)
        return self._subsets[n]

    @property
    def validation(self) -> rt.Population:
        return self.prepared.validation

    def identity(self, spec: FitSpec, config, experiment: dict) -> dict:
        """The complete identity a fit of spec must carry under this invocation."""
        return rt.fit_identity(
            phase=spec.seed_phase,
            experiment={
                "stage": spec.stage,
                "training_subset": spec.training_subset,
                "repetition": spec.repetition,
                "member": spec.member,
                **experiment,
            },
            config=config,
            seeds=spec.seeds,
            settings=self.settings,
            data=self.subset(spec.training_subset),
            dataset=self.dataset,
            trainer=self.trainer,
        )

    def fit(self, directory: Path, spec: FitSpec, config, experiment: dict, recover: bool):
        data = self.subset(spec.training_subset)
        seeds = spec.seeds
        return rt.run_fit(
            directory,
            self.identity(spec, config, experiment),
            lambda: rt.train_member(data, config, seeds, self.settings),
            data,
            recover=recover,
        )

    def expect(self, directory: Path, spec: FitSpec, config, experiment: dict):
        """A retained predecessor fit, read (never refitted) and required to carry exactly
        the expected identity, including its published attempt record."""
        directory = Path(directory)
        if not (directory / rt.FIT_FILE).exists():
            raise IncompleteSearch(f"the required fit {directory} is missing or incomplete")
        record = rt.read_fit(directory, require_attempt=True)
        want = self.identity(spec, config, experiment)
        if record.identity != want:
            changed = rt._differences(record.identity, want)
            raise IntegrityError(f"{directory} is not the expected fit (differs in {changed})")
        return record


def _fit_dir(programme: Programme, spec: FitSpec, config_id: str) -> Path:
    base = programme.root / spec.stage / "fits"
    if spec.stage in ("screening", "selection"):
        base = base / config_id[:16]
    if spec.stage == "curve":
        base = base / f"subset{spec.training_subset}"
    return base / f"r{spec.repetition}m{spec.member}"


def _rel(programme: Programme, path: Path) -> str:
    return os.path.relpath(path, programme.root)


def _check_methodology(programme: Programme, ws: Workspace) -> None:
    """The executed methodology must be the declared one (the manifest's constants are
    checked against this code by check_manifest; the settings are the invocation's)."""
    if loads(dumps(ws.settings.as_json())) != programme.manifest["settings"]:
        raise IntegrityError("the executed settings are not the manifest's declared settings")


def _stage_fits(programme, ws, stage, specs, experiment, *, recover=False, validate=False):
    """{spec: FitRecord} for exactly the stage's planned fits: computed or reused, or
    (validate) read and checked against their expected identities without refitting."""
    out = {}
    for spec in specs:
        if spec.stage != stage:
            continue
        config = programme.configs[spec.config]
        directory = _fit_dir(programme, spec, spec.config)
        if validate:
            out[spec] = ws.expect(directory, spec, config, experiment)
        else:
            out[spec] = ws.fit(directory, spec, config, experiment, recover)
    if validate:
        _check_inventory(programme, stage, {r.directory for r in out.values()})
    return out


def _check_inventory(programme: Programme, stage: str, expected: set) -> None:
    """A validated stage holds exactly its planned fits: no extra completed fit and no
    unfinished attempt; preserved failed attempts are allowed only for planned slots."""
    expected = {Path(d).resolve() for d in expected}
    names = {d.name for d in expected}
    unexpected = []
    for path in sorted((programme.root / stage / "fits").rglob("*")):
        if not path.is_dir() or path.resolve() in expected:
            continue
        stem, sep, k = path.name.rpartition(".failed-")
        if sep and k.isdigit() and path.with_name(stem).resolve() in expected:
            continue
        if path.name.endswith(".partial") or (path / rt.FIT_FILE).exists():
            unexpected.append(_rel(programme, path))
        elif path.name in names or not any(path.iterdir()):
            unexpected.append(_rel(programme, path))
    if unexpected:
        raise IntegrityError(f"the {stage} fits hold unplanned entries: {unexpected}")


def _check_record(stage: str, rebuilt: dict, stored: dict) -> None:
    rebuilt = loads(dumps(rebuilt))
    if rebuilt != stored:
        raise IntegrityError(
            f"the frozen {stage} record is not reproduced by its retained fits (differs in "
            f"{rt._differences(rebuilt, stored)})"
        )


def _freeze(programme: Programme, stage: str, record: dict) -> dict:
    path = programme.root / stage / RESULT_FILE
    if path.exists():
        existing, _ = programme.require(stage)
        _check_record(stage, record, existing)
        return existing
    create_new(path, dumps(record))
    return loads(dumps(record))


# screening ------------------------------------------------------------------------------------


def _screening_record(programme: Programme, ws: Workspace, fits: dict) -> dict:
    y = ws.validation.y
    logits, paths = {}, {}
    for spec, rec in fits.items():
        logits.setdefault(spec.config, []).append(rec.validation_logits)
        paths.setdefault(spec.config, []).append(_rel(programme, rec.directory))
    scores = screening_scores(logits, programme.configs, y)
    return {
        "stage": "screening",
        "manifest_sha256": programme.manifest_sha256,
        "validation_rows": ws.validation.rows_identity(),
        "score": "validation NLL of the two-member mean success probability",
        "scores": scores,
        "member_nll": {
            c: [float(v) for v in sig.member_nll(np.stack(z, 1), y)] for c, z in logits.items()
        },
        "shortlist": shortlist(scores, programme.configs),
        "fits": paths,
    }


def _screening_specs(programme: Programme) -> list[FitSpec]:
    return programme_schedule(list(programme.configs), [])


def run_screening(programme: Programme, ws: Workspace, *, recover=False) -> dict:
    _check_methodology(programme, ws)
    fits = _stage_fits(
        programme,
        ws,
        "screening",
        _screening_specs(programme),
        {"manifest_sha256": programme.manifest_sha256},
        recover=recover,
    )
    return _freeze(programme, "screening", _screening_record(programme, ws, fits))


def validated_screening(programme: Programme, ws: Workspace) -> tuple[dict, str]:
    """The frozen screening record, its exact 24-fit inventory checked against the
    expected identities and its scores and shortlist recomputed from the retained logits."""
    _check_methodology(programme, ws)
    stored, digest = programme.require("screening")
    fits = _stage_fits(
        programme,
        ws,
        "screening",
        _screening_specs(programme),
        {"manifest_sha256": programme.manifest_sha256},
        validate=True,
    )
    _check_record("screening", _screening_record(programme, ws, fits), stored)
    return stored, digest


# selection ------------------------------------------------------------------------------------


def _selection_record(programme, ws, screening_sha, shortlisted, fits) -> dict:
    logits, paths = {}, {}
    for spec, rec in fits.items():
        logits.setdefault(spec.config, {}).setdefault(spec.repetition, []).append(
            rec.validation_logits
        )
        paths.setdefault(spec.config, []).append(_rel(programme, rec.directory))
    scores = selection_scores(logits, shortlisted, ws.validation.y)
    parameters = {c: rel.parameter_count(programme.configs[c]) for c in shortlisted}
    decision = select_one({c: v["mean"] for c, v in scores.items()}, parameters, shortlisted)
    chosen = decision["chosen"]
    return {
        "stage": "selection",
        "manifest_sha256": programme.manifest_sha256,
        "screening_sha256": screening_sha,
        "validation_rows": ws.validation.rows_identity(),
        "score": "mean over repetitions of each five-member ensemble's validation NLL",
        "scores": scores,
        "decision": decision,
        "chosen": {"config_id": chosen, "config": programme.configs[chosen].as_json()},
        "fits": paths,
    }


def _shortlisted(programme: Programme, screening: dict) -> list:
    shortlisted = screening["shortlist"]["shortlist"]
    if len(set(shortlisted)) != SHORTLIST or not set(shortlisted) <= set(programme.configs):
        raise IntegrityError("the screening shortlist is not three manifest configurations")
    return shortlisted


def run_selection(programme: Programme, ws: Workspace, *, recover=False) -> dict:
    screening, screening_sha = validated_screening(programme, ws)
    shortlisted = _shortlisted(programme, screening)
    fits = _stage_fits(
        programme,
        ws,
        "selection",
        programme_schedule([], shortlisted),
        {"manifest_sha256": programme.manifest_sha256},
        recover=recover,
    )
    record = _selection_record(programme, ws, screening_sha, shortlisted, fits)
    return _freeze(programme, "selection", record)


def validated_selection(programme: Programme, ws: Workspace) -> tuple[dict, str]:
    """The validated screening chain, then the frozen selection record bound to it, its
    exact 30-fit inventory checked and its scores and decision recomputed."""
    screening, screening_sha = validated_screening(programme, ws)
    stored, digest = programme.require("selection")
    if stored.get("screening_sha256") != screening_sha:
        raise IntegrityError("the selection record is bound to another screening record")
    shortlisted = _shortlisted(programme, screening)
    fits = _stage_fits(
        programme,
        ws,
        "selection",
        programme_schedule([], shortlisted),
        {"manifest_sha256": programme.manifest_sha256},
        validate=True,
    )
    _check_record(
        "selection", _selection_record(programme, ws, screening_sha, shortlisted, fits), stored
    )
    return stored, digest


# final ----------------------------------------------------------------------------------------

PREDICTIONS_FILE = "validation_predictions.npz"


def _final_experiment(programme: Programme, selection_sha: str) -> dict:
    return {"manifest_sha256": programme.manifest_sha256, "selection_sha256": selection_sha}


def _final_specs(chosen: str, stage: str = "final") -> list[FitSpec]:
    return [s for s in programme_schedule([], [], chosen) if s.stage == stage]


def _by_repetition(fits: dict, subset: int) -> dict:
    out = {}
    for spec, rec in fits.items():
        if spec.training_subset == subset:
            out.setdefault(spec.repetition, []).append(rec)
    return out


def _ensemble_logits(records) -> np.ndarray:
    return np.stack([r.validation_logits for r in records], axis=1)


def final_arrays(ws: Workspace, reps: dict) -> dict:
    """The validation prediction export, reconstructed from the final fits."""
    arrays = {"example_id": ws.validation.example_id, "root_id": ws.validation.root_id}
    for r in range(FINAL_REPETITIONS):
        for name, v in rt.signal_arrays(_ensemble_logits(reps[r])).items():
            arrays[f"rep{r}_{name}"] = v
    arrays["scene_count"] = ws.validation.scene_count.astype("<i8")
    return arrays


def check_export(path: Path, arrays: dict) -> None:
    """An existing export must hold exactly the reconstructed arrays (names, dtypes,
    shapes, values and row associations); anything else is refused."""
    existing = load_npz(read_bytes(path))
    problems = sorted(set(existing) ^ set(arrays))
    for name in sorted(set(existing) & set(arrays)):
        a, b = existing[name], np.asarray(arrays[name])
        if a.dtype.str != b.dtype.str or a.shape != b.shape or not np.array_equal(a, b):
            problems.append(name)
    if problems:
        raise IntegrityError(
            f"{path} is not the export of the validated final fits (differs in {problems})"
        )


def _final_record(programme, ws, selection_sha, chosen, reps, predictions_sha) -> dict:
    prevalence = float(ws.subset(FULL_SUBSET).train.y.mean())
    return {
        "stage": "final",
        "manifest_sha256": programme.manifest_sha256,
        "selection_sha256": selection_sha,
        "config_id": chosen,
        "validation_rows": ws.validation.rows_identity(),
        "repetitions": {
            str(r): rt.evaluate(_ensemble_logits(reps[r]), ws.validation, prevalence)
            for r in range(FINAL_REPETITIONS)
        },
        "note": "five distinct five-member ensembles; never pooled into one",
        "predictions": {"file": PREDICTIONS_FILE, "sha256": predictions_sha, "split": "validation"},
        "fits": {str(r): [_rel(programme, m.directory) for m in reps[r]] for r in sorted(reps)},
    }


def _chosen(programme: Programme, selection: dict) -> str:
    c = selection["chosen"]["config_id"]
    if c != selection["decision"]["chosen"] or c not in programme.configs:
        raise IntegrityError("the chosen configuration contradicts the selection decision")
    if programme.configs[c].as_json() != selection["chosen"]["config"]:
        raise IntegrityError("the chosen configuration is not its manifest configuration")
    return c


def run_final(programme: Programme, ws: Workspace, *, recover=False) -> dict:
    selection, selection_sha = validated_selection(programme, ws)
    chosen = _chosen(programme, selection)
    fits = _stage_fits(
        programme,
        ws,
        "final",
        _final_specs(chosen),
        _final_experiment(programme, selection_sha),
        recover=recover,
    )
    reps = _by_repetition(fits, FULL_SUBSET)
    arrays = final_arrays(ws, reps)
    path = programme.root / "final" / PREDICTIONS_FILE
    if path.exists():
        check_export(path, arrays)
    else:
        create_new(path, npz_bytes(arrays))
    record = _final_record(programme, ws, selection_sha, chosen, reps, sha256(read_bytes(path)))
    return _freeze(programme, "final", record)


def validated_final(programme: Programme, ws: Workspace) -> tuple[dict, str, dict]:
    """The validated selection chain, then the frozen final record bound to it, its exact
    25-fit inventory checked against the complete expected identities, its reports
    recomputed and its prediction export compared with the reconstructed arrays. Returns
    the record, its SHA-256 and the final ensembles by repetition."""
    selection, selection_sha = validated_selection(programme, ws)
    stored, digest = programme.require("final")
    if stored.get("selection_sha256") != selection_sha:
        raise IntegrityError("the final record is bound to another selection record")
    chosen = _chosen(programme, selection)
    fits = _stage_fits(
        programme,
        ws,
        "final",
        _final_specs(chosen),
        _final_experiment(programme, selection_sha),
        validate=True,
    )
    reps = _by_repetition(fits, FULL_SUBSET)
    path = programme.root / "final" / PREDICTIONS_FILE
    if not path.exists():
        raise IncompleteSearch(f"{path} is missing")
    check_export(path, final_arrays(ws, reps))
    rebuilt = _final_record(programme, ws, selection_sha, chosen, reps, sha256(read_bytes(path)))
    _check_record("final", rebuilt, stored)
    return stored, digest, reps


# learning curve ---------------------------------------------------------------------------------


def per_example_nll(z: np.ndarray, y: np.ndarray) -> np.ndarray:
    log_p, log_q = sig.log_mean_probabilities(z)
    return -(y * log_p + (1 - y) * log_q)


def clustered_bootstrap(losses: dict, clusters: np.ndarray, replicates: int, seed_key: int) -> dict:
    """Percentile intervals for mean losses under resampling of whole clusters (roots, so
    a root's two CRN-linked examples move together); one resample is shared by every
    series, so paired differences are resampled consistently."""
    _, cluster_index = np.unique(clusters, return_inverse=True)
    n_clusters = int(cluster_index.max()) + 1
    rng = rel.stream("analysis", seed_key)
    draws = rng.integers(n_clusters, size=(replicates, n_clusters))
    weights = np.stack([np.bincount(d, minlength=n_clusters) for d in draws])[:, cluster_index]
    out = {}
    for name, loss in losses.items():
        values = (weights * loss).sum(axis=1) / weights.sum(axis=1)
        out[name] = {
            "estimate": float(loss.mean()),
            "interval_95": [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))],
        }
    return out


def run_curve(programme: Programme, ws: Workspace, *, recover=False) -> dict:
    final, final_sha, full = validated_final(programme, ws)
    selection_sha, chosen = final["selection_sha256"], final["config_id"]
    fits = _stage_fits(
        programme,
        ws,
        "curve",
        _final_specs(chosen, "curve"),
        _final_experiment(programme, selection_sha),
        recover=recover,
    )
    ensembles = {n: _by_repetition(fits, n) for n in CURVE_SUBSETS}
    ensembles[FULL_SUBSET] = full  # the validated final ensembles are the 100% point
    y, val = ws.validation.y, ws.validation
    losses, nll, per_example = {}, {}, {}
    for n in (FULL_SUBSET, *CURVE_SUBSETS):
        per_example[n] = [
            per_example_nll(_ensemble_logits(ensembles[n][r]), y) for r in range(FINAL_REPETITIONS)
        ]
        nll[n] = [float(v.mean()) for v in per_example[n]]
        losses[f"subset{n}_mean_over_repetitions"] = np.mean(per_example[n], axis=0)
        if n != FULL_SUBSET:
            losses[f"subset{n}_minus_full_mean_over_repetitions"] = np.mean(
                np.subtract(per_example[n], per_example[FULL_SUBSET]), axis=0
            )
    boot = clustered_bootstrap(losses, val.root_id, BOOTSTRAP_REPLICATES, 0)
    record = {
        "stage": "curve",
        "manifest_sha256": programme.manifest_sha256,
        "final_sha256": final_sha,
        "selection_sha256": selection_sha,
        "config_id": chosen,
        "validation_rows": val.rows_identity(),
        "subsets_roots_per_count": [*CURVE_SUBSETS, FULL_SUBSET],
        "ensemble_validation_nll": {str(n): v for n, v in nll.items()},
        "paired_differences_vs_full": {
            str(n): [a - b for a, b in zip(nll[n], nll[FULL_SUBSET], strict=True)]
            for n in CURVE_SUBSETS
        },
        "root_clustered_bootstrap": {
            "replicates": BOOTSTRAP_REPLICATES,
            "cluster": "root (= family): both CRN-linked actions resampled together",
            "seed": "stream('analysis', 0)",
            "conditional_on": "the trained ensembles (validation-sampling uncertainty only); "
            "repetition spread is the per-repetition values",
            "intervals": boot,
        },
        "interpretation": "every fraction uses the configuration selected at the full training "
        "size, trained from scratch with fraction-specific preprocessing and the final "
        "repetitions' seeds; the curve does not estimate the optimally tuned architecture at "
        "each size",
        "fits": {
            str(n): {
                str(r): [_rel(programme, m.directory) for m in ensembles[n][r]]
                for r in sorted(ensembles[n])
            }
            for n in CURVE_SUBSETS
        },
    }
    return _freeze(programme, "curve", record)


STAGES = {
    "screen": run_screening,
    "select": run_selection,
    "final": run_final,
    "curve": run_curve,
}
