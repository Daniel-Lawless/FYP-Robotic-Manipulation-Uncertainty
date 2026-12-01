"""M2.4.1 supervised table, training schedule and saved artifacts for the flat ensemble.

One guarded validation per dataset per invocation (validate.open_for_analysis); the
assembled flat42 rows are the only network inputs. Selection (repetition count, the
contingency grid, early stopping) reads training and validation rows only and is locked
before any other split is predicted. Nothing here calibrates, evaluates shift or uses a
test split.

dev-union (owner-approved fixed refit) trains the same architecture on Dev1 and Dev2,
each validated by the same gate and joined in memory (compose_union); no dataset is
merged, copied or rewritten.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np

from robot_uncertainty.dataset.config import FLAT42_VERSION
from robot_uncertainty.dataset.files import (
    DatasetError,
    create_new,
    dumps,
    load_npz,
    loads,
    loads_lines,
    npz_bytes,
    read_bytes,
    sha256,
)
from robot_uncertainty.dataset.observations import FLAT42_NAMES
from robot_uncertainty.dataset.planning import _unit_hash
from robot_uncertainty.ensemble import flat
from robot_uncertainty.ensemble import signals as sig

LABELS = {"success": 1.0, "failure": 0.0, "abort": 0.0}  # technical: unlabelled
SPLITS = ("train", "validation", "calibration", "dev_shift")
FRACTIONS = (Fraction(1, 4), Fraction(1, 2), Fraction(1))
DEFAULT_CONFIG = (64, 0.0)  # (width, weight decay)
GRID = ((32, 0.0), (32, 1e-4), (64, 0.0), (64, 1e-4), (128, 0.0), (128, 1e-4))
TIMING_LIMIT_S = 600.0
DELTA = 0.01  # nats/example; owner-confirmed (spec 13)
REPRESENTATION = f"flat42/v{FLAT42_VERSION}"
# The two accepted immutable dataset bundles (each holds its generation root at dataset/).
# Every scientific mode protects both, whichever one it reads.
IMMUTABLE_DATASETS = (
    Path.home() / "fyp-data/m2/pilot-v1.h3TpoT",
    Path.home() / "fyp-data/m2/dev1-v1.MBZjkR",
    Path.home() / "fyp-data/m2/dev2-v1.vH246rAT",
)
# Retained outputs a scientific run may never write into, besides the inputs.
RETAINED_OUTPUTS = (
    Path.home() / "fyp-data/m2/dev1-novelty-v1.WNYJ0A",
    Path.home() / "fyp-data/m2/acceptance.81UuG7",
    Path.home() / "fyp-data/m2/models/flat42-dev1.0Bsb8prD",
    Path.home() / "fyp-data/m2/models/flat42-pilot-smoke.NFJnW3JQ",
)
RUN_MARKER = "run_config.json"  # every completed trainer run holds one at its root
UNION_KIND = "dev-union"
KINDS = ("pilot-smoke", "dev1", UNION_KIND)
# The frozen development union: each pool and the predecessors it must be validated with,
# in the canonical union order (dataset id order; the caller's order never matters).
UNION_POOLS = {"dev1": ("pilot",), "dev2": ("dev1", "pilot")}
UNION_ROW_ORDER = (
    "pools in dataset-id order (dev1, then dev2); within a pool, its stored flat42 projection order"
)
UNION_REPETITIONS = 5
# Identity fields a reproduction must match (the path may legitimately differ).
DETERMINISTIC_IDENTITY = (
    "dataset_id",
    "config_id",
    "role",
    "split_salt",
    "manifest_deterministic_sha256",
    "predecessors",
)
ALLOWED_REPETITIONS = {"dev1": (3, 5), UNION_KIND: (UNION_REPETITIONS,)}
# A union pool's record also names its plan and declared predecessors.
UNION_IDENTITY = (*DETERMINISTIC_IDENTITY, "plan_sha256", "declared_predecessors")
EXIT_ERROR, EXIT_CHECK_FAILED = 1, 2
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


@dataclass(frozen=True)
class Settings:
    """Spec 8.1's fitting settings. Only tests shrink them."""

    members: int = flat.N_MEMBERS
    batch_size: int = 128
    lr: float = 1e-3
    patience: int = 25
    max_epochs: int = 300


SPEC = Settings()


def fitting_record(settings: Settings, kind: str = "dev1") -> dict:
    """The effective fitting settings and fixed protocol constants, as recorded."""
    record = {
        **asdict(settings),
        "loss": "BCEWithLogits",
        "optimiser": "Adam",
        "betas": list(flat.ADAM_BETAS),
        "eps": flat.ADAM_EPS,
        "early_stopping": "strict decrease (min_delta 0), earliest tie, best state "
        "restored; stop after `patience` non-improving epochs or at `max_epochs`",
    }
    if kind == UNION_KIND:
        record["schedule"] = (
            "fixed refit: 5 independent repetitions of 5 members at the default "
            "configuration; no learning curve, timing rule, grid or expansion decision"
        )
        record["configuration"] = list(DEFAULT_CONFIG)
        record["repetitions"] = UNION_REPETITIONS
    else:
        record["default_config"] = list(DEFAULT_CONFIG)
        record["grid"] = [list(c) for c in GRID]
        record["fractions"] = [str(f) for f in FRACTIONS]
        record["timing_limit_s"] = TIMING_LIMIT_S
        record["delta"] = DELTA
    return loads(dumps(record))


def seed_record() -> dict:
    return {
        "entropy_label": flat.ENTROPY_LABEL.decode(),
        "ensemble_entropy": str(flat.ENSEMBLE_ENTROPY),
        "architecture_code": flat.ARCH_FLAT,
        "spawn_key": "(architecture_code, repetition, member)",
        "children": "spawn(2): child 0 initialisation, child 1 minibatch order",
    }


# --- guarded reading and the supervised table -------------------------------------------------


def read_validated(dataset: Path, predecessor_paths: dict) -> dict:
    """The one full validation of this invocation, then only the fields the table needs."""
    from robot_uncertainty.dataset.config import load_config
    from robot_uncertainty.dataset.validate import open_for_analysis

    dataset = Path(dataset)
    directory = open_for_analysis(dataset, predecessor_paths=predecessor_paths)
    config = load_config(read_bytes(dataset / "config.json"))

    def keep(name, keys):
        return [{k: r[k] for k in keys} for r in loads_lines(read_bytes(directory / name))]

    return {
        "flat42": load_npz(read_bytes(directory / "flat42.npz")),
        "examples": keep("examples.jsonl", ("example_id", "root_id", "slot", "projection_row")),
        "outcomes": keep("outcomes.jsonl", ("example_id", "root_id", "slot", "status", "y")),
        "roots": keep("roots.jsonl", ("root_id", "family_id", "split", "admitted")),
        "identity": {
            "path": str(dataset),
            "dataset_id": config["dataset_id"],
            "config_id": config["config_id"],
            "role": config["role"],
            "split_salt": config["splits"]["salt"],
            "manifest_deterministic_sha256": loads(read_bytes(directory / "MANIFEST.json"))[
                "deterministic_sha256"
            ],
            "predecessors": sorted(predecessor_paths),
            "plan_sha256": sha256(read_bytes(dataset / "plan" / "plan.json")),
            "declared_predecessors": config["predecessors"],
        },
    }


@dataclass(frozen=True)
class Table:
    """One row per assembled example, in stored projection order."""

    x: np.ndarray
    example_id: np.ndarray
    root_id: np.ndarray
    family_id: np.ndarray
    split: np.ndarray
    slot: np.ndarray
    y: np.ndarray  # 1 success, 0 failure or abort, NaN technical
    report: dict = field(default_factory=dict)
    source: np.ndarray | None = None  # union only: each row's dataset id
    source_row: np.ndarray | None = None  # union only: its row in that dataset's flat42

    @property
    def labelled(self) -> np.ndarray:
        return ~np.isnan(self.y)


def _unique(rows, key, what):
    out = {}
    for r in rows:
        if r[key] in out:
            raise DatasetError(f"duplicate {key} {r[key]!r} in {what}")
        out[r[key]] = r
    return out


def build_table(raw: dict) -> Table:
    """Join flat42, examples, outcomes and roots by explicit ids; raise on any disagreement."""
    f = raw["flat42"]
    if int(f["version"]) != FLAT42_VERSION or tuple(str(n) for n in f["names"]) != FLAT42_NAMES:
        raise DatasetError("flat42 is not version 1 in FLAT42_NAMES order")
    x, ids = f["x"], [str(e) for e in f["example_id"]]
    if x.dtype != np.float64 or x.shape != (len(ids), flat.N_FEATURES):
        raise DatasetError(f"flat42 x is {x.dtype} {x.shape}")
    if not np.all(np.isfinite(x)):
        raise DatasetError("flat42 holds non-finite inputs")
    if len(set(ids)) != len(ids):
        raise DatasetError("flat42 example ids repeat")
    examples = _unique(raw["examples"], "example_id", "examples")
    outcomes = _unique(raw["outcomes"], "example_id", "outcomes")
    roots = _unique(raw["roots"], "root_id", "roots")
    if set(examples) != set(ids) or set(outcomes) != set(ids):
        raise DatasetError("flat42, examples and outcomes cover different example ids")
    family_split, slots, rows = {}, {}, []
    for row, eid in enumerate(ids):
        e, o = examples[eid], outcomes[eid]
        if e["projection_row"] != row:
            raise DatasetError(f"{eid}: projection_row {e['projection_row']} is not row {row}")
        if (o["root_id"], o["slot"]) != (e["root_id"], e["slot"]):
            raise DatasetError(f"{eid}: outcome root/slot disagree with the example")
        root = roots.get(e["root_id"])
        if root is None or not root["admitted"]:
            raise DatasetError(f"{eid}: root {e['root_id']} is missing or inadmissible")
        if family_split.setdefault(root["family_id"], root["split"]) != root["split"]:
            raise DatasetError(f"family {root['family_id']} spans several splits")
        slots.setdefault(e["root_id"], []).append(e["slot"])
        status, y = o["status"], o["y"]
        expected = LABELS.get(status) if status != "technical" else None
        if (
            status not in (*LABELS, "technical")
            or (y is None if expected is not None else y is not None)
            or (expected is not None and float(y) != expected)
        ):
            raise DatasetError(f"{eid}: status {status!r} with label {y!r}")
        rows.append((eid, e["root_id"], root["family_id"], root["split"], e["slot"], status))
    admitted = {r for r, v in roots.items() if v["admitted"]}
    if set(slots) != admitted or any(sorted(s) != list(range(len(s))) for s in slots.values()):
        raise DatasetError("admitted roots and their action slots do not match the examples")
    statuses = np.array([r[5] for r in rows])
    table = Table(
        x=np.array(x, dtype=np.float64),
        example_id=np.array(ids),
        root_id=np.array([r[1] for r in rows]),
        family_id=np.array([r[2] for r in rows]),
        split=np.array([r[3] for r in rows]),
        slot=np.array([r[4] for r in rows], dtype=np.int64),
        y=np.array([LABELS.get(s, np.nan) for s in statuses], dtype=np.float64),
    )
    table.report.update(reconciliation(table, statuses, roots))
    return table


def reconciliation(table: Table, statuses: np.ndarray, roots: dict) -> dict:
    out = {}
    for split in SPLITS:
        m = table.split == split
        labelled = m & table.labelled
        technical_roots = set(table.root_id[m & ~table.labelled].tolist())
        out[split] = {
            "admitted_roots": len(set(table.root_id[m].tolist())),
            "inadmissible_roots": sum(
                1 for r in roots.values() if r["split"] == split and not r["admitted"]
            ),
            "examples": int(m.sum()),
            "labelled": int(labelled.sum()),
            "technical": int((m & ~table.labelled).sum()),
            "incomplete_pairs": len(technical_roots),
            "status": {str(s): int((m & (statuses == s)).sum()) for s in sorted(set(statuses[m]))},
            "success_prevalence": float(table.y[labelled].mean()) if labelled.any() else None,
        }
    return out


# --- the development union (dev1 ∪ dev2) --------------------------------------------------------


def compose_union(raws) -> tuple[Table, dict]:
    """Dev1 ∪ Dev2 in memory. Each pool is joined and checked by build_table exactly as a
    single dataset is; the union then requires the two development pools, their validated
    predecessors, Dev2 planned on this Dev1 and both on the same pilot, one split salt,
    and disjoint example, root and family ids. Rows follow UNION_ROW_ORDER. Splits, labels,
    slots and inputs are copied unchanged; nothing is resplit, deduplicated or rewritten."""
    by_id = {}
    for raw in raws:
        name = raw["identity"]["dataset_id"]
        if name in by_id:
            raise DatasetError(f"{name} is supplied twice")
        by_id[name] = raw
    if set(by_id) != set(UNION_POOLS):
        raise DatasetError(f"the development union is {sorted(UNION_POOLS)}, not {sorted(by_id)}")
    ids = {name: by_id[name]["identity"] for name in UNION_POOLS}
    declared = {
        name: {p["dataset_id"]: p for p in identity["declared_predecessors"]}
        for name, identity in ids.items()
    }
    for name, required in UNION_POOLS.items():
        if ids[name]["role"] != "development":
            raise DatasetError(f"{name} has role {ids[name]['role']!r}, not development")
        if ids[name]["predecessors"] != sorted(required) or sorted(declared[name]) != sorted(
            required
        ):
            raise DatasetError(f"{name} must be validated with predecessors {sorted(required)}")
    dev1, planned_on = ids["dev1"], declared["dev2"]["dev1"]
    if (planned_on["config_id"], planned_on["plan_sha256"]) != (
        dev1["config_id"],
        dev1["plan_sha256"],
    ):
        raise DatasetError("dev2 was not planned on this dev1")
    if declared["dev2"]["pilot"] != declared["dev1"]["pilot"]:
        raise DatasetError("dev1 and dev2 declare different pilots")
    if len({identity["split_salt"] for identity in ids.values()}) != 1:
        raise DatasetError("dev1 and dev2 use different split salts")
    tables = {name: build_table(by_id[name]) for name in UNION_POOLS}
    for key in ("example_id", "root_id", "family_id"):
        owner = {}
        for name, table in tables.items():
            for value in sorted(set(getattr(table, key).tolist())):
                if owner.setdefault(value, name) != name:
                    raise DatasetError(f"{key} {value!r} occurs in both {owner[value]} and {name}")

    def cat(attr):
        return np.concatenate([getattr(t, attr) for t in tables.values()])

    union = Table(
        x=cat("x"),
        example_id=cat("example_id"),
        root_id=cat("root_id"),
        family_id=cat("family_id"),
        split=cat("split"),
        slot=cat("slot"),
        y=cat("y"),
        source=np.concatenate([np.full(len(t.y), name) for name, t in tables.items()]),
        source_row=np.concatenate([np.arange(len(t.y), dtype=np.int64) for t in tables.values()]),
    )
    union.report.update(
        pools={name: t.report for name, t in tables.items()},
        combined=_merge_reconciliation(union, [t.report for t in tables.values()]),
    )
    identity = {
        "union": list(UNION_POOLS),
        "pools": [ids[name] for name in UNION_POOLS],
        "pilot": declared["dev1"]["pilot"],
        "row_order": UNION_ROW_ORDER,
    }
    return union, identity


def _merge_reconciliation(union: Table, reports: list) -> dict:
    out = {}
    for split in SPLITS:
        parts = [r[split] for r in reports]
        status = {}
        for part in parts:
            for name, count in part["status"].items():
                status[name] = status.get(name, 0) + count
        labelled = (union.split == split) & union.labelled
        counts = ("admitted_roots", "inadmissible_roots", "examples", "labelled", "technical")
        out[split] = {
            **{k: sum(p[k] for p in parts) for k in (*counts, "incomplete_pairs")},
            "status": dict(sorted(status.items())),
            "success_prevalence": float(union.y[labelled].mean()) if labelled.any() else None,
        }
    return out


# --- fractions --------------------------------------------------------------------------------


def fraction_size(fraction: Fraction, n: int) -> int:
    """Families kept: fraction * n rounded half up in exact rational arithmetic, at least
    one (362, 724 and 1,448 of Dev1's 1,448 training families)."""
    return max(1, math.floor(Fraction(fraction) * n + Fraction(1, 2)))


def ordered_training_families(table: Table, salt: str) -> list[str]:
    """Training families by the spec 7.2 salted hash u, ties broken by family id."""
    families = sorted(set(table.family_id[table.split == "train"].tolist()))
    return sorted(families, key=lambda f: (_unit_hash(salt, f), f))


def fraction_rows(table: Table, order: list[str], fraction: Fraction) -> np.ndarray:
    """Labelled training rows of the nested prefix of families (both actions kept)."""
    chosen = set(order[: fraction_size(fraction, len(order))])
    member = np.array([f in chosen for f in table.family_id])
    return np.flatnonzero(member & (table.split == "train") & table.labelled)


# --- fitting ----------------------------------------------------------------------------------


@dataclass
class EnsembleFit:
    fraction: Fraction
    repetition: int
    width: int
    weight_decay: float
    members: list  # flat.MemberFit
    models: list
    validation_logits: np.ndarray  # every validation row, this fraction's scaler
    seconds: float


def fit_ensemble(table, train_rows, scaler, fraction, repetition, config, settings, val_rows):
    width, decay = config
    started = time.perf_counter()
    x_train = scaler.transform(table.x[train_rows])
    x_val = scaler.transform(table.x[val_rows])
    members = [
        flat.train_member(
            x_train,
            table.y[train_rows],
            x_val,
            table.y[val_rows],
            flat.member_seeds(repetition, k),
            width=width,
            weight_decay=decay,
            batch_size=settings.batch_size,
            lr=settings.lr,
            patience=settings.patience,
            max_epochs=settings.max_epochs,
        )
        for k in range(settings.members)
    ]
    models = [flat.load_member(m.state_dict, width) for m in members]
    all_val = np.flatnonzero(table.split == "validation")
    z_val = flat.ensemble_logits(models, scaler.transform(table.x[all_val]))
    return EnsembleFit(
        fraction,
        repetition,
        width,
        decay,
        members,
        models,
        z_val,
        time.perf_counter() - started,
    )


def _val_scores(fit: EnsembleFit, table: Table, rows: np.ndarray) -> dict:
    """Ensemble and member validation scores on given validation rows."""
    all_val = np.flatnonzero(table.split == "validation")
    position = {r: i for i, r in enumerate(all_val)}
    z = fit.validation_logits[[position[r] for r in rows]]
    y = table.y[rows]
    return {"ensemble_nll": sig.ensemble_nll(z, y), "member_nll": sig.member_nll(z, y).tolist()}


def evaluation_rows(table: Table, scaler: flat.Standardiser, split: str) -> np.ndarray:
    """Labelled rows of a split that the scaler supports (primary population)."""
    supported = ~scaler.unsupported(table.x).any(axis=1)
    rows = np.flatnonzero((table.split == split) & table.labelled & supported)
    if rows.size == 0:
        raise ValueError(f"empty supported labelled {split} population")
    return rows


def describe_fit(fit: EnsembleFit, retained: bool = False) -> dict:
    return {
        "retained_100_percent_ensemble": retained,
        "fraction": str(fit.fraction),
        "repetition": fit.repetition,
        "width": fit.width,
        "weight_decay": fit.weight_decay,
        "seconds": fit.seconds,
        "members": [
            {
                "member": k,
                **m.seeds,
                "best_epoch": m.best_epoch,
                "epochs_run": m.epochs_run,
                "stop_reason": m.stop_reason,
                "best_validation_loss": m.best_validation_loss,
                "train_loss": m.train_loss,
                "validation_loss": m.validation_loss,
            }
            for k, m in enumerate(fit.members)
        ],
    }


def retained_metrics(fit: EnsembleFit, table: Table, scaler) -> dict:
    """Member and ensemble NLL/Brier and ensemble failure AUROC/AP on eligible train and
    validation rows (labelled and supported). No other split is scored."""
    out = {}
    for split in ("train", "validation"):
        rows = evaluation_rows(table, scaler, split)
        z = flat.ensemble_logits(fit.models, scaler.transform(table.x[rows]))
        y, s = table.y[rows], sig.signals(z)
        p = sig.sigmoid(z)
        out[split] = {
            "n": int(rows.size),
            "failure_prevalence": float(np.mean(y == 0)),
            "ensemble_nll": sig.ensemble_nll(z, y),
            "ensemble_brier": sig.brier(s["p_bar"], y),
            "member_nll": sig.member_nll(z, y).tolist(),
            "member_brier": [sig.brier(p[:, k], y) for k in range(z.shape[1])],
            "failure_auroc": sig.failure_auroc(s["p_fail"], y),
            "failure_average_precision": sig.failure_average_precision(s["p_fail"], y),
        }
    return out


# --- schedules -------------------------------------------------------------------------------


def select_config(mean_nll: dict) -> tuple:
    """Lowest mean validation NLL over paired repetitions; exact ties go to the default
    (64, 0), then the fixed GRID order."""
    best = min(mean_nll.values())
    return next(c for c in (DEFAULT_CONFIG, *GRID) if c in mean_nll and mean_nll[c] == best)


def run_dev1(raw: dict, settings=SPEC, *, repetitions=None, clock=time.perf_counter):
    """The real-data schedule (owner-confirmed before use): timed first 100% ensemble ->
    repetition count; base-rate comparison; the contingency grid only on failure; the
    25%/50% learning curve with the selected configuration; then, selection locked, the
    retained 100% ensembles' predictions for every split."""
    table = build_table(raw)
    order = ordered_training_families(table, raw["identity"]["split_salt"])
    rows = {f: fraction_rows(table, order, f) for f in FRACTIONS}
    scalers = {f: flat.Standardiser.fit(table.x[rows[f]]) for f in FRACTIONS}
    val = {f: evaluation_rows(table, scalers[f], "validation") for f in FRACTIONS}
    full = Fraction(1)

    def fit(fraction, repetition, config):
        return fit_ensemble(
            table,
            rows[fraction],
            scalers[fraction],
            fraction,
            repetition,
            config,
            settings,
            val[fraction],
        )

    forced = repetitions is not None
    started = clock()
    first = fit(full, 0, DEFAULT_CONFIG)
    timed = clock() - started
    if repetitions is None:
        repetitions = 5 if timed < TIMING_LIMIT_S else 3
    cells = {
        DEFAULT_CONFIG: [first] + [fit(full, r, DEFAULT_CONFIG) for r in range(1, repetitions)]
    }
    nll = {
        c: [_val_scores(e, table, val[full])["ensemble_nll"] for e in f] for c, f in cells.items()
    }
    prevalence = float(table.y[rows[full]].mean())
    comparator = sig.constant_nll(prevalence, table.y[val[full]])
    beats = float(np.mean(nll[DEFAULT_CONFIG])) < comparator
    selected = DEFAULT_CONFIG
    if not beats:
        for config in GRID:
            if config not in cells:
                cells[config] = [fit(full, r, config) for r in range(repetitions)]
                nll[config] = [
                    _val_scores(e, table, val[full])["ensemble_nll"] for e in cells[config]
                ]
        selected = select_config({c: float(np.mean(v)) for c, v in nll.items()})
    curve = {full: cells[selected]}
    for fraction in FRACTIONS[:-1]:
        curve[fraction] = [fit(fraction, r, selected) for r in range(repetitions)]
    half = Fraction(1, 2)

    def common_rows(fractions, what):
        rows = np.array(sorted(set.intersection(*(set(val[f].tolist()) for f in fractions))))
        if rows.size == 0:
            raise ValueError(f"empty {what} validation population")
        return rows

    # The delta decision compares 50% with 100% only, so its population is the labelled
    # validation rows both of those scalers support; 25% eligibility does not enter it.
    delta_rows = common_rows((half, full), "50%/100% common supported")
    three = common_rows(FRACTIONS, "three-fraction common supported")

    def curve_nll(fraction, population):
        return [_val_scores(e, table, population)["ensemble_nll"] for e in curve[fraction]]

    nll_50, nll_100 = curve_nll(half, delta_rows), curve_nll(full, delta_rows)
    half_minus_full = float(np.mean(nll_50) - np.mean(nll_100))
    # Selection is locked; only now are the retained ensembles' other splits predicted.
    retained = cells[selected]
    logits = np.stack(
        [flat.ensemble_logits(e.models, scalers[full].transform(table.x)) for e in retained]
    )
    selection = {
        "timed_first_ensemble_seconds": timed,
        "timed_scope": "five members of repetition 0 at 100%, default configuration, "
        "training including per-epoch validation; excludes loading and assembly",
        "repetitions": repetitions,
        "repetition_rule": "taken from the reproduced configuration"
        if forced
        else f"5 if the timed ensemble took < {TIMING_LIMIT_S:.0f} s, else 3",
        "base_rate": {
            "training_prevalence": prevalence,
            "comparator_validation_nll": comparator,
            "mean_ensemble_validation_nll": float(np.mean(nll[DEFAULT_CONFIG])),
            "per_repetition_validation_nll": nll[DEFAULT_CONFIG],
            "beats_comparator": beats,
            "validation_rows": int(val[full].size),
        },
        "grid": {
            "invoked": not beats,
            "mean_validation_nll": {f"{w}/{d}": float(np.mean(v)) for (w, d), v in nll.items()},
            "selected": {"width": selected[0], "weight_decay": selected[1]},
            "tie_rule": "lowest mean validation NLL over paired repetitions; exact ties go to "
            "the default (64, 0), then the fixed grid order",
        },
        "learning_curve": {
            str(f): {
                "families": fraction_size(f, len(order)),
                "training_rows": int(rows[f].size),
                "masked": [n for n, m in zip(FLAT42_NAMES, scalers[f].mask, strict=True) if m],
                "validation_rows": int(val[f].size),
                "ensemble_validation_nll": curve_nll(f, val[f]),
                "ensemble_validation_nll_three_fraction_common": curve_nll(f, three),
            }
            for f in FRACTIONS
        },
        "three_fraction_common_validation_rows": int(three.size),
        "validation_eligibility_differs_by_fraction": any(
            not np.array_equal(val[f], val[full]) for f in FRACTIONS
        ),
        "delta_decision": {
            "population": "labelled validation rows supported by both the 50% and the 100% "
            "scalers (25% eligibility not required)",
            "denominator": int(delta_rows.size),
            "ensemble_validation_nll_50": nll_50,
            "ensemble_validation_nll_100": nll_100,
            "nll_50_minus_nll_100": half_minus_full,
            "delta": DELTA,
            "delta_status": "confirmed",
            "dev2_recommended": half_minus_full >= DELTA,
        },
    }
    return {
        "table": table,
        "families": order,
        "scalers": scalers,
        "fits": [e for c in cells.values() for e in c]
        + [e for f in FRACTIONS[:-1] for e in curve[f]],
        "retained": retained,
        "logits": logits,
        "selection": selection,
        "metrics": [retained_metrics(e, table, scalers[full]) for e in retained],
    }


def run_pilot_smoke(raw: dict, settings=SPEC) -> dict:
    """Spec 11.3: one five-member ensemble on pilot train, checked on pilot validation
    against the pilot training-prevalence predictor. Isolated from Dev1."""
    table = build_table(raw)
    train = np.flatnonzero((table.split == "train") & table.labelled)
    scaler = flat.Standardiser.fit(table.x[train])
    val = evaluation_rows(table, scaler, "validation")
    fit = fit_ensemble(table, train, scaler, Fraction(1), 0, DEFAULT_CONFIG, settings, val)
    nll = _val_scores(fit, table, val)
    prevalence = float(table.y[train].mean())
    comparator = sig.constant_nll(prevalence, table.y[val])
    return {
        "table": table,
        "scalers": {Fraction(1): scaler},
        "fits": [fit],
        "retained": [fit],
        "check": {
            "ensemble_validation_nll": nll["ensemble_nll"],
            "member_validation_nll": nll["member_nll"],
            "training_prevalence": prevalence,
            "comparator_validation_nll": comparator,
            "validation_rows": int(val.size),
            "passes": nll["ensemble_nll"] < comparator,
        },
        "metrics": [retained_metrics(fit, table, scaler)],
    }


def run_union(table: Table, identity: dict, settings=SPEC) -> dict:
    """The owner-approved fixed refit on the composed union: a fresh scaler on labelled
    union train rows; UNION_REPETITIONS independent ensembles at the default configuration,
    fresh weights, checkpoints chosen on supported labelled union validation rows. No
    learning curve, timing rule, grid or expansion decision. The base-rate comparison is
    descriptive only. Every split is predicted after all fitting has finished."""
    train = np.flatnonzero((table.split == "train") & table.labelled)
    scaler = flat.Standardiser.fit(table.x[train])
    val = evaluation_rows(table, scaler, "validation")
    fits = [
        fit_ensemble(table, train, scaler, Fraction(1), r, DEFAULT_CONFIG, settings, val)
        for r in range(UNION_REPETITIONS)
    ]
    nll = [_val_scores(e, table, val)["ensemble_nll"] for e in fits]
    prevalence = float(table.y[train].mean())
    comparator = sig.constant_nll(prevalence, table.y[val])
    logits = np.stack([flat.ensemble_logits(e.models, scaler.transform(table.x)) for e in fits])

    def by_pool(rows):
        return {name: int((table.source[rows] == name).sum()) for name in UNION_POOLS}

    labelled_val = np.flatnonzero((table.split == "validation") & table.labelled)
    refit = {
        "procedure": fitting_record(settings, UNION_KIND)["schedule"],
        "repetitions": UNION_REPETITIONS,
        "configuration": {"width": DEFAULT_CONFIG[0], "weight_decay": DEFAULT_CONFIG[1]},
        "training_rows": int(train.size),
        "training_rows_by_pool": by_pool(train),
        "masked": [n for n, m in zip(FLAT42_NAMES, scaler.mask, strict=True) if m],
        "checkpoint_validation_rows": int(val.size),
        "checkpoint_validation_rows_by_pool": by_pool(val),
        "validation_unsupported_excluded": int(labelled_val.size - val.size),
        "base_rate_descriptive": {
            "training_prevalence": prevalence,
            "comparator_validation_nll": comparator,
            "per_repetition_validation_nll": nll,
            "mean_ensemble_validation_nll": float(np.mean(nll)),
            "beats_comparator": float(np.mean(nll)) < comparator,
            "note": "descriptive; no selection or action depends on it",
        },
    }
    return {
        "table": table,
        "identity": identity,
        "scalers": {Fraction(1): scaler},
        "fits": fits,
        "retained": fits,
        "logits": logits,
        "union_refit": refit,
        "metrics": [retained_metrics(e, table, scaler) for e in fits],
    }


# --- outputs and reloading --------------------------------------------------------------------


def _software() -> dict:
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
        "thread_environment": {v: os.environ.get(v) for v in THREAD_VARIABLES},
    }


def write_outputs(
    out_dir: Path, result: dict, identity: dict, runtime: dict, kind: str, settings=SPEC
) -> dict:
    """run_config.json, summary.json, preprocessing, checkpoints of the retained 100%
    ensembles, histories, predictions (retained ensembles, every split) and one figure."""
    import torch

    out_dir = Path(out_dir)
    table, full = result["table"], Fraction(1)
    scaler = result["scalers"][full]
    (out_dir / "preprocessing").mkdir()
    for f, s in result["scalers"].items():
        create_new(
            out_dir / "preprocessing" / f"fraction_{f.numerator}_{f.denominator}.npz",
            npz_bytes(s.to_arrays()),
        )
    checkpoints = []
    for fit in result["retained"]:
        directory = out_dir / "checkpoints" / f"rep{fit.repetition}"
        directory.mkdir(parents=True)
        for k, m in enumerate(fit.members):
            path = directory / f"member{k}.pt"
            torch.save(m.state_dict, path)
            checkpoints.append(str(path.relative_to(out_dir)))
    retained_ids = {id(f) for f in result["retained"]}
    histories = [describe_fit(f, id(f) in retained_ids) for f in result["fits"]]
    create_new(out_dir / "histories.json", dumps(histories))
    unsupported = scaler.unsupported(table.x)
    arrays = {
        "example_id": table.example_id.astype("<U96"),
        "root_id": table.root_id.astype("<U96"),
        "family_id": table.family_id.astype("<U96"),
        "split": table.split.astype("<U16"),
        "slot": table.slot.astype("<i8"),
        "labelled": table.labelled,
        "unsupported": unsupported.any(axis=1),
        "unsupported_columns": unsupported,
        "representation": np.array(REPRESENTATION, dtype="<U16"),
        "repetitions": np.array([f.repetition for f in result["retained"]], dtype="<i8"),
        "member_order": np.array([f"member{k}" for k in range(len(result["retained"][0].members))]),
    }
    if table.source is not None:  # union: each row's dataset and its row there
        arrays["source_dataset"] = table.source.astype("<U16")
        arrays["source_row"] = table.source_row.astype("<i8")
    if "logits" in result:
        arrays["logits"] = result["logits"]  # (repetitions, examples, members)
        for name, values in _signal_arrays(result["logits"]).items():
            arrays[name] = values
    create_new(out_dir / "predictions.npz", npz_bytes(arrays))
    figure = _loss_figure(out_dir / "loss_curves.png", result["retained"][0])
    width = result["retained"][0].width
    config = {
        "kind": kind,
        "dataset": identity,
        "representation": {"name": REPRESENTATION, "names": list(FLAT42_NAMES)},
        "architecture": {
            "layers": [flat.N_FEATURES, width, width, 1],
            "activation": "relu",
            "width": width,
            "weight_decay": result["retained"][0].weight_decay,
            "parameters_per_member": flat.parameter_count(flat.make_member(0, width)),
        },
        "training": fitting_record(settings, kind),
        "seeds": seed_record(),
        "fractions": {
            "order": "training families by (salted hash u, family id); each fraction is "
            "the prefix of floor(fraction * n + 1/2) families (at least one), both actions",
            "ordered_training_families": result.get("families"),
            "family_counts": {str(f): fraction_size(f, len(result["families"])) for f in FRACTIONS}
            if "families" in result
            else None,
        },
        "repetitions": len(result["retained"]),
        "runtime": runtime,
        "software": _software(),
        "checkpoints": checkpoints,
    }
    create_new(out_dir / "run_config.json", dumps(config))
    summary = {
        "kind": kind,
        "dataset": identity,
        "reconciliation": table.report,
        "unsupported": {
            s: {
                "rows": int(unsupported[table.split == s].any(axis=1).sum()),
                "denominator": int((table.split == s).sum()),
            }
            for s in SPLITS
        },
        "selection": result.get("selection"),
        "pilot_check": result.get("check"),
        **({"union_refit": result["union_refit"]} if "union_refit" in result else {}),
        **(
            {"unsupported_by_pool": _unsupported_by_pool(table, unsupported)}
            if table.source is not None
            else {}
        ),
        "retained_metrics": result["metrics"],
        "selected_epochs": {
            f"rep{f.repetition}": [m.best_epoch for m in f.members] for f in result["retained"]
        },
        "artifacts": {
            "run_config": "run_config.json",
            "histories": "histories.json",
            "predictions": "predictions.npz",
            "figure": figure,
            "checkpoints": checkpoints,
        },
    }
    create_new(out_dir / "summary.json", dumps(summary))
    return summary


def _unsupported_by_pool(table: Table, unsupported: np.ndarray) -> dict:
    out = {}
    for name in UNION_POOLS:
        pool = table.source == name
        out[name] = {
            s: {
                "rows": int(unsupported[(table.split == s) & pool].any(axis=1).sum()),
                "denominator": int(((table.split == s) & pool).sum()),
            }
            for s in SPLITS
        }
    return out


def _signal_arrays(logits: np.ndarray) -> dict:
    out = {}
    per_rep = [sig.signals(z) for z in logits]
    for name in ("p_bar", "p_fail", "u_tot", "u_ale", "u_epi", "sd", "max_fail", "r1"):
        out[name] = np.stack([s[name] for s in per_rep])
    out["u_epi_negative_corrections"] = np.array(
        [s["u_epi_negative_corrections"] for s in per_rep], dtype="<i8"
    )
    return out


def _loss_figure(path: Path, fit: EnsembleFit) -> str | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    fig, ax = plt.subplots(figsize=(7, 4))
    for k, m in enumerate(fit.members):
        epochs = range(1, len(m.train_loss) + 1)
        ax.plot(epochs, m.train_loss, color=f"C{k}", alpha=0.5, label=f"member {k} train")
        ax.plot(epochs, m.validation_loss, color=f"C{k}", ls="--", label=f"member {k} val")
        ax.axvline(m.best_epoch, color=f"C{k}", lw=0.5)
    ax.set_xlabel("epoch")
    ax.set_ylabel("mean BCE (nats/example)")
    ax.set_title(f"repetition {fit.repetition}, fraction {fit.fraction}")
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path.name


@dataclass
class FlatEnsemble:
    """A retained ensemble rebuilt from saved files: no training, data or simulator."""

    scaler: flat.Standardiser
    models: list

    def logits(self, x_raw) -> np.ndarray:
        return flat.ensemble_logits(self.models, self.scaler.transform(x_raw))

    def signals(self, x_raw) -> dict:
        return sig.signals(self.logits(x_raw))

    def unsupported(self, x_raw) -> np.ndarray:
        return self.scaler.unsupported(x_raw).any(axis=1)


def load_ensemble(out_dir: Path, repetition: int = 0) -> FlatEnsemble:
    import torch

    out_dir = Path(out_dir)
    config = loads(read_bytes(out_dir / "run_config.json"))
    scaler = flat.Standardiser.from_arrays(
        load_npz(read_bytes(out_dir / "preprocessing" / "fraction_1_1.npz"))
    )
    width = config["architecture"]["width"]
    prefix = f"checkpoints/rep{repetition}/"
    paths = sorted(p for p in config["checkpoints"] if p.startswith(prefix))
    if not paths:
        raise DatasetError(f"no retained checkpoints for repetition {repetition}")
    models = [flat.load_member(torch.load(out_dir / p, weights_only=True), width) for p in paths]
    return FlatEnsemble(scaler, models)


# --- command line -----------------------------------------------------------------------------


def check_record(recorded: dict, settings: Settings, kind: str = "dev1") -> None:
    """Refuse, before reading or fitting, a record this replay could not reproduce."""
    if not isinstance(recorded, dict):
        raise DatasetError("the reproduced record is not a run configuration")
    expected = {
        "kind": kind,
        "representation": {"name": REPRESENTATION, "names": list(FLAT42_NAMES)},
        "training": fitting_record(settings, kind),
        "seeds": seed_record(),
    }
    for key, value in expected.items():
        if recorded.get(key) != value:
            raise DatasetError(f"the reproduced record's {key} differs from this replay")
    repetitions = recorded.get("repetitions")
    if type(repetitions) is not int or repetitions not in ALLOWED_REPETITIONS[kind]:
        raise DatasetError(f"the reproduced record's repetitions {recorded.get('repetitions')!r}")


def check_identity(recorded: dict, identity: dict) -> None:
    dataset = recorded.get("dataset") or {}
    if "pools" in identity:  # a union: every pool, in order, plus its plan and predecessors
        pools = dataset.get("pools") or []
        if len(pools) != len(identity["pools"]) or any(
            a.get(key) != b[key]
            for a, b in zip(pools, identity["pools"], strict=False)
            for key in UNION_IDENTITY
        ):
            raise DatasetError("the reproduced record is for another development union")
        for key in ("union", "pilot", "row_order"):
            if dataset.get(key) != identity[key]:
                raise DatasetError(
                    f"the reproduced record is for another development union ({key})"
                )
        return
    for key in DETERMINISTIC_IDENTITY:
        if dataset.get(key) != identity[key]:
            raise DatasetError(f"the reproduced record is for another dataset ({key})")


def refuse_inside_trainer_run(out_dir) -> None:
    """Refuse an output inside any completed trainer run, listed or not: no resolved
    ancestor (symlinks followed) may hold the run marker. Nothing is created here."""
    resolved = Path(out_dir).resolve()
    for directory in (resolved, *resolved.parents):
        if (directory / RUN_MARKER).is_file():
            raise DatasetError(f"refusing to write inside the protected trainer run {directory}")


def _compare_reproduction(original: Path, out_dir: Path) -> dict:
    def epochs(directory):
        return [
            [m["best_epoch"] for m in f["members"]]
            for f in loads(read_bytes(directory / "histories.json"))
        ]

    def selected(directory):
        architecture = loads(read_bytes(directory / "run_config.json"))["architecture"]
        return [architecture["width"], architecture["weight_decay"]]

    a = load_npz(read_bytes(original / "predictions.npz"))
    b = load_npz(read_bytes(out_dir / "predictions.npz"))
    checks = {
        "selected_configuration_equal": selected(original) == selected(out_dir),
        "example_ids_identical": bool(np.array_equal(a["example_id"], b["example_id"])),
        "selected_epochs_equal": epochs(original) == epochs(out_dir),
        "logits_identical": bool(
            a["logits"].shape == b["logits"].shape and np.array_equal(a["logits"], b["logits"])
        ),
        # The logits' axis labels, compared exactly and in order.
        "member_order_identical": a["member_order"].tolist() == b["member_order"].tolist(),
        "repetitions_identical": a["repetitions"].tolist() == b["repetitions"].tolist(),
    }
    if "source_dataset" in a or "source_dataset" in b:  # union row provenance
        checks["source_rows_identical"] = all(
            k in a and k in b and a[k].tolist() == b[k].tolist()
            for k in ("source_dataset", "source_row")
        )
    return {"original": str(original), **checks, "identical": all(checks.values())}


def run_command(
    kind,
    dataset,
    out_dir,
    *,
    pilot=None,
    dev2=None,
    reproduce=None,
    reader=read_validated,
    settings=SPEC,
    protect=RETAINED_OUTPUTS,
    immutable=IMMUTABLE_DATASETS,
) -> dict:
    """Check the request, protect the outputs, validate once per dataset, fit and write.
    kind: 'pilot-smoke', 'dev1' or 'dev-union' (dataset is then dev1, with dev2 given).
    Every known dataset bundle and retained output is protected in every mode."""
    from robot_uncertainty.analysis.outputs import prepare_output_dir
    from robot_uncertainty.dataset.cli import PROJECT_ROOT

    if kind not in KINDS:
        raise ValueError(f"unknown command {kind!r}")
    if kind == "pilot-smoke" and reproduce is not None:
        raise DatasetError("only a dev1 run can be reproduced; pilot-smoke takes no record")
    if kind != "pilot-smoke" and pilot is None:
        raise DatasetError(f"{kind} needs the pilot predecessor")
    if (kind == UNION_KIND) != (dev2 is not None):
        raise DatasetError("dev-union, and only dev-union, takes dev2")
    recorded = None
    if reproduce is not None:
        recorded = loads(read_bytes(Path(reproduce)))
        check_record(recorded, settings, kind)
    dataset = Path(dataset)
    original = Path(reproduce).parent if reproduce is not None else None
    protected = [PROJECT_ROOT, dataset, pilot, dev2, original, *immutable, *protect]
    refuse_inside_trainer_run(out_dir)
    out_dir = prepare_output_dir(out_dir, protected)
    runtime = flat.configure_runtime()
    if kind == "pilot-smoke":
        raw = reader(dataset, {})
        result, identity = run_pilot_smoke(raw, settings), raw["identity"]
    elif kind == "dev1":
        raw = reader(dataset, {"pilot": Path(pilot)})
        if recorded is not None:
            check_identity(recorded, raw["identity"])
        repetitions = recorded["repetitions"] if recorded is not None else None
        result, identity = run_dev1(raw, settings, repetitions=repetitions), raw["identity"]
    else:
        raws = [
            reader(dataset, {"pilot": Path(pilot)}),
            reader(Path(dev2), {"pilot": Path(pilot), "dev1": dataset}),
        ]
        table, identity = compose_union(raws)
        if recorded is not None:
            check_identity(recorded, identity)
        result = run_union(table, identity, settings)
    summary = write_outputs(out_dir, result, identity, runtime, kind, settings)
    if original is not None:
        summary["reproduction"] = _compare_reproduction(original, out_dir)
        create_new(out_dir / "reproduction.json", dumps(summary["reproduction"]))
    return summary


def exit_status(summary: dict) -> int:
    """Nonzero, after the report is written, for a pilot that misses the comparator or a
    replay that differs from its original."""
    if summary.get("pilot_check") is not None and not summary["pilot_check"]["passes"]:
        print("check failed: the pilot ensemble does not beat the comparator", file=sys.stderr)
        return EXIT_CHECK_FAILED
    if summary.get("reproduction") is not None and not summary["reproduction"]["identical"]:
        print("check failed: the replay differs from the original run", file=sys.stderr)
        return EXIT_CHECK_FAILED
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="train_m2_flat", description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=KINDS)
    parser.add_argument("--dataset", type=Path, help="generation root (pilot-smoke, dev1)")
    parser.add_argument("--pilot", type=Path, help="pilot generation root (a predecessor)")
    parser.add_argument("--dev1", type=Path, help="dev1 generation root (dev-union)")
    parser.add_argument("--dev2", type=Path, help="dev2 generation root (dev-union)")
    parser.add_argument("--out-dir", type=Path, required=True, help="fresh external directory")
    parser.add_argument(
        "--reproduce-config", type=Path, help="an earlier dev1 or dev-union run_config.json"
    )
    args = parser.parse_args(argv)
    if args.command == UNION_KIND:
        missing = [f"--{n}" for n in ("pilot", "dev1", "dev2") if getattr(args, n) is None]
        if missing or args.dataset is not None:
            parser.error("dev-union takes --pilot, --dev1 and --dev2 (not --dataset)")
        dataset = args.dev1
    else:
        if args.dataset is None or args.dev1 is not None or args.dev2 is not None:
            parser.error(f"{args.command} takes --dataset (not --dev1 or --dev2)")
        dataset = args.dataset
    try:
        summary = run_command(
            args.command,
            dataset,
            args.out_dir,
            pilot=args.pilot,
            dev2=args.dev2,
            reproduce=args.reproduce_config,
            reader=read_validated,
            settings=SPEC,
        )
    except (DatasetError, OSError, ValueError) as error:
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr)
        return EXIT_ERROR
    keys = ("selection", "union_refit", "pilot_check", "reproduction")
    print(json.dumps({k: summary[k] for k in keys if k in summary}, indent=1, default=str))
    return exit_status(summary)
