from __future__ import annotations

import argparse
import math
import os
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

from robot_uncertainty.dataset.config import COMPONENTS, QUOTA_BANDS
from robot_uncertainty.dataset.files import (
    DatasetError,
    create_new,
    dumps,
    load_npz,
    loads,
    loads_lines,
    read_bytes,
)
from robot_uncertainty.sim.actions import wrap_angle
from robot_uncertainty.sim.layouts import hand_clearance
from robot_uncertainty.sim.scene import BlockSpec, Placement, cross_section_symmetry

# The M2.3 scientific pilot audit (spec 4.6, 4.7, 7.5, 10.2, 11.1, 11.2). Read-only: it opens
# a finalised dataset through the guarded analysis gate (full validation first), computes
# descriptive statistics and the spec's stop/revise gates, and writes a report elsewhere.
# It never changes a dataset, a configuration or a sampling parameter, and its
# recommendation never authorises further generation.

# Budgets as exact fractions, so k = floor(b n) never suffers from 0.1 * n rounding.
BUDGETS = (Fraction(1, 20), Fraction(1, 10), Fraction(1, 5))
PRIMARY_BUDGET = Fraction(1, 10)  # spec 10.2, fixed
TECHNICAL_STOP = 0.02  # spec 11.2: stop when the technical rate is above 2%
PREVALENCE_RANGE = (0.15, 0.65)  # revise when ID failure prevalence is outside [15%, 65%]
DOMINANT_STAGE_LIMIT = 0.90  # revise when one stage accounts for more than 90%
ID_DISCORDANCE_MIN = 0.10  # revise when discordant pairs are below 10% of ID roots
GRASP_DISCORDANCE_MIN = 0.25  # ... or below 25% of G roots
HEADROOM_MIN_PP = 5.0  # revise when exactly-k oracle headroom at 10% is below 5 points
CELL_LIMIT = 0.10  # revise when an inadmissible rate or shortfall is above 10% in a cell
OOD_REVISION_LIMIT = 0.10  # spec 7.5: OOD cell inadmissible or technical rate above 10%
OOD_SUBBAND_EDGE = 0.0125  # spec 4.7: descriptive OOD sub-bands 5-12.5 and 12.5-20 mm
GEOMETRIC_REASONS = (
    "target_tries_exhausted",
    "distractor_outside_region",
    "overlap",
    "below_support",
    "guard",
)
LABELLED = ("success", "failure", "abort")
QUANTILES = (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)
PASS, FAIL, NOT_ESTIMABLE = "PASS", "FAIL", "NOT ESTIMABLE"
RECOMMENDATIONS = {
    "proceed": "Suitable to proceed to dev1 (subject to separate user authorisation)",
    "investigate": "Implementation investigation required",
    "insufficient_implementation": ("Insufficient evidence to establish implementation validity"),
    "revise": "Experimental design revision required",
    "insufficient": "Insufficient evidence to decide",
}
HISTORY_VERSION = 1
GATE_NOTE = (
    "Gates are descriptive feasibility decisions on a finite development pilot, not "
    "population-level statistical conclusions."
)


class AuditError(DatasetError):
    """The audit's inputs contradict each other; nothing is computed from them."""


@dataclass
class AuditInput:
    """Everything the audit reads, already loaded. load_audit_input fills it from a finalised
    dataset through the guarded gate; tests build it synthetically (validated False)."""

    config: dict
    provenance: dict
    proposals: list[dict]
    planned: list[dict]
    accounting: dict
    roots: list[dict]  # dataset/roots.jsonl: every attempted root
    examples: list[dict]
    outcomes: list[dict]
    observations: dict[str, dict]  # root_id -> {objects: {name: {...}}, goal_position, eef_yaw}
    timing: list[dict]
    storage: dict | None = None
    validated: bool = False
    verification: dict | None = None  # regeneration.check_verification of a runner report
    history: dict | None = None  # load_history: reviewed generation logs and conclusion


# --- small numeric helpers ----------------------------------------------------------------


def ratio(numerator: float, denominator: float) -> float | None:
    return None if denominator == 0 else numerator / denominator


def describe(values) -> dict:
    """n, mean and the QUANTILES of finite values, as plain floats (None when empty)."""
    data = np.asarray([v for v in values if v is not None and math.isfinite(v)], dtype=float)
    if data.size == 0:
        return {"n": 0, "mean": None, "quantiles": None}
    return {
        "n": int(data.size),
        "mean": float(data.mean()),
        "quantiles": {f"{q:g}": float(np.quantile(data, q)) for q in QUANTILES},
    }


def key(*parts) -> str:
    return "|".join(str(p) for p in parts)


# --- loading ---------------------------------------------------------------------------------


def _per_root_observations(arrays: dict) -> dict[str, dict]:
    out = {}
    offsets = arrays["object_offset"]
    for i, rid in enumerate(arrays["root_id"]):
        a, b = int(offsets[i]), int(offsets[i + 1])
        objects = {
            str(arrays["object_name"][j]): {
                "role": str(arrays["object_role"][j]),
                "position": np.array(arrays["object_position"][j], dtype=float),
                "yaw": float(arrays["object_yaw"][j]),
                "size": np.array(arrays["object_size"][j], dtype=float),
            }
            for j in range(a, b)
        }
        out[str(rid)] = {
            "objects": objects,
            "goal_position": np.array(arrays["goal_position"][i], dtype=float),
            "eef_yaw": float(arrays["eef_yaw"][i]),
        }
    return out


def storage_sizes(out: Path) -> dict:
    """Bytes on disk by artifact kind (regular files only; symlinks are never followed)."""
    out = Path(out)
    totals = Counter()
    per_root = []
    retained = 0
    for current, _dirs, names in os.walk(out, followlinks=False):
        rel = Path(current).relative_to(out)
        top = rel.parts[0] if rel.parts else ""
        for name in names:
            path = Path(current) / name
            if path.is_symlink():
                continue
            size = path.stat().st_size
            totals["total"] += size
            if top == "roots":
                kind = "retained_replays" if "audit" in rel.parts else "root_artifacts"
                totals[kind] += size
                retained += kind == "retained_replays"
            elif top in ("dataset", "plan", "identities", "abandoned"):
                totals[top] += size
            else:
                totals["top_level"] += size
    roots = out / "roots"
    if roots.is_dir():
        for root_dir in roots.iterdir():
            size = 0
            for current, _, names in os.walk(root_dir, followlinks=False):
                size += sum((Path(current) / n).stat().st_size for n in names)
            per_root.append(size)
    return {
        "bytes": dict(sorted(totals.items())),
        "retained_replay_files": retained,
        "per_root_bytes": describe(per_root),
    }


def _read_dataset(out: Path, dataset_dir: Path) -> dict:
    from robot_uncertainty.dataset.config import load_config

    return {
        "config": load_config(read_bytes(out / "config.json")),
        "provenance": loads(read_bytes(out / "provenance.json")),
        "proposals": loads_lines(read_bytes(out / "plan" / "proposals.jsonl")),
        "planned": loads_lines(read_bytes(out / "plan" / "roots_planned.jsonl")),
        "accounting": loads(read_bytes(dataset_dir / "accounting.json")),
        "roots": loads_lines(read_bytes(dataset_dir / "roots.jsonl")),
        "examples": loads_lines(read_bytes(dataset_dir / "examples.jsonl")),
        "outcomes": loads_lines(read_bytes(dataset_dir / "outcomes.jsonl")),
        "observations": _per_root_observations(
            load_npz(read_bytes(dataset_dir / "observations.npz"))
        ),
        "timing": loads_lines(read_bytes(dataset_dir / "timing.jsonl")),
    }


def load_history(path: Path, config: dict) -> dict:
    """Operator-recorded historical evidence: which generation logs were reviewed and
    whether any fatal integrity error occurred while the dataset was produced. Validation
    of the finished dataset cannot establish this; without this file the gate is not
    estimable."""
    record = loads(read_bytes(Path(path)))
    keys = {
        "evidence_version",
        "dataset_id",
        "config_id",
        "generation_logs",
        "fatal_integrity_errors",
        "operator_conclusion",
        "reviewed_at",
    }
    if type(record) is not dict or set(record) != keys:
        raise AuditError(f"history evidence must have exactly the keys {sorted(keys)}")
    if record["evidence_version"] != HISTORY_VERSION:
        raise AuditError("unsupported history evidence version")
    if (record["dataset_id"], record["config_id"]) != (config["dataset_id"], config["config_id"]):
        raise AuditError("the history evidence is for another dataset or configuration")
    logs, errors = record["generation_logs"], record["fatal_integrity_errors"]
    if (
        type(logs) is not list
        or not logs
        or not all(type(x) is str for x in logs)
        or type(errors) is not list
        or not all(type(x) is str for x in errors)
        or type(record["operator_conclusion"]) is not str
        or not record["operator_conclusion"].strip()
    ):
        raise AuditError("history evidence needs log references, an error list and a conclusion")
    base = Path(path).resolve().parent
    available = {log: (base / log).resolve().is_file() for log in logs}
    return {**record, "path": str(path), "logs_available": available}


def load_audit_input(
    out: Path,
    *,
    predecessor_paths: dict | None = None,
    allow_diagnostic: bool = False,
    verification: Path | None = None,
    history: Path | None = None,
) -> AuditInput:
    """Open a finalised dataset only through validate.open_for_analysis (full semantic
    validation, diagnostic refusal unless explicitly allowed), then read its artifacts and
    any external verification and history evidence."""
    from robot_uncertainty.analysis.regeneration import check_verification
    from robot_uncertainty.dataset.validate import open_for_analysis

    out = Path(out)
    dataset_dir = open_for_analysis(
        out, predecessor_paths=predecessor_paths, allow_diagnostic=allow_diagnostic
    )
    data = _read_dataset(out, dataset_dir)
    evidence = None
    if verification is not None:
        evidence = check_verification(
            verification, out, data["config"], data["examples"], data["outcomes"]
        )
    return AuditInput(
        config=data["config"],
        provenance=data["provenance"],
        proposals=data["proposals"],
        planned=data["planned"],
        accounting=data["accounting"],
        roots=data["roots"],
        examples=data["examples"],
        outcomes=data["outcomes"],
        observations=data["observations"],
        timing=data["timing"],
        storage=storage_sizes(out),
        validated=True,
        verification=evidence,
        history=None if history is None else load_history(history, data["config"]),
    )


# --- reconciliation ---------------------------------------------------------------------------


def reconcile(inp: AuditInput) -> list[str]:
    """Every accounting relation the audit relies on, recomputed from the rows; raises
    AuditError on the first contradiction (the guarded gate should make this impossible,
    so a failure here means the input was not a validated dataset)."""
    checks = []
    quotas = inp.config["quotas"]
    planned_ids = {r["root_id"] for r in inp.planned}
    accepted = [p for p in inp.proposals if p["reason"] == "accepted"]
    if {p["root_id"] for p in accepted} != planned_ids or len(accepted) != len(inp.planned):
        raise AuditError("accepted proposals are not exactly the planned roots")
    checks.append("accepted proposals = planned roots")
    by_cell = defaultdict(list)
    for r in inp.planned:
        by_cell[(r["component"], r["band"])].append(r)
    for component in COMPONENTS:
        for band in QUOTA_BANDS:
            roots = by_cell[(component, band)]
            quota = quotas[component][band]
            if sum(r["slot_role"] == "quota" for r in roots) != quota:
                raise AuditError(f"{component}/{band}: planned quota roots differ from the quota")
    checks.append("planned quota roots = configured quotas")
    attempted = {r["root_id"]: r for r in inp.roots}
    if not set(attempted) <= planned_ids:
        raise AuditError("attempted roots that were never planned")
    planned_by_id = {r["root_id"]: r for r in inp.planned}
    for component in COMPONENTS:
        for band in QUOTA_BANDS:
            cell = inp.accounting["cells"].get(key(component, band).replace("|", "/"))
            rows = [r for r in inp.roots if (r["component"], r["band"]) == (component, band)]
            reserves = [r for r in by_cell[(component, band)] if r["slot_role"] == "reserve"]
            expected = {
                "slots": quotas[component][band],
                "attempts": len(rows),
                "admitted": sum(r["admitted"] for r in rows),
                "inadmissible": sum(not r["admitted"] for r in rows),
                "fulfilled": sum(r["admitted"] for r in rows),
                "reserves_planned": len(reserves),
                "reserves_attempted": sum(r["slot_role"] == "reserve" for r in rows),
            }
            expected["short"] = expected["slots"] - expected["fulfilled"]
            if cell is None or any(cell.get(k) != v for k, v in expected.items()):
                raise AuditError(f"{component}/{band}: accounting.json disagrees with the roots")
            if len(cell["unused_reserves"]) != len(reserves) - expected["reserves_attempted"]:
                raise AuditError(f"{component}/{band}: unused reserves do not reconcile")
            if any(planned_by_id[r]["slot_role"] != "reserve" for r in cell["unused_reserves"]):
                raise AuditError(f"{component}/{band}: an unused 'reserve' is not a reserve")
            if set(cell["unused_reserves"]) & set(attempted):
                raise AuditError(f"{component}/{band}: an unused reserve was attempted")
    checks.append("per-cell slots, attempts, admission, shortfall and reserves reconcile")
    admitted = {r["root_id"] for r in inp.roots if r["admitted"]}
    examples = defaultdict(list)
    for e in inp.examples:
        examples[e["root_id"]].append(e)
    outcomes = {(o["root_id"], o["slot"]): o for o in inp.outcomes}
    if set(examples) != admitted or len(outcomes) != len(inp.outcomes):
        raise AuditError("examples do not belong exactly to the admitted roots")
    for rid, rows in examples.items():
        if sum(bool(e["is_baseline"]) for e in rows) != 1:
            raise AuditError(f"{rid}: not exactly one baseline action")
        for e in rows:
            if (rid, e["slot"]) not in outcomes:
                raise AuditError(f"{rid}: action slot {e['slot']} has no outcome")
    if len(outcomes) != len(inp.examples):
        raise AuditError("outcomes and examples differ in number")
    for o in inp.outcomes:
        if o["status"] in LABELLED:
            if o["y"] not in (0, 1) or (o["y"] == 1) != (o["status"] == "success"):
                raise AuditError(f"{o['example_id']}: label and status disagree")
        elif o["status"] == "technical":
            if o["y"] is not None:
                raise AuditError(f"{o['example_id']}: a technical outcome carries a label")
        else:
            raise AuditError(f"{o['example_id']}: unknown status {o['status']!r}")
    checks.append("one baseline per admitted root; every action has one consistent outcome")
    if set(inp.observations) != admitted:
        raise AuditError("observations do not belong exactly to the admitted roots")
    checks.append("observations = admitted roots")
    return checks


# --- proposals and admission --------------------------------------------------------------------


def proposal_accounting(inp: AuditInput) -> dict:
    planned_by_id = {r["root_id"]: r for r in inp.planned}
    out = {}
    for component in COMPONENTS:
        rows = [p for p in inp.proposals if p["component"] == component]
        reasons = Counter(p["reason"] for p in rows)
        duplicates = Counter()
        for p in rows:
            if p["reason"] != "near_duplicate":
                continue
            ref = planned_by_id.get(p["duplicate_of"])
            if ref is None:
                duplicates["of_a_predecessor"] += 1
            elif dumps(ref["layout"]) == dumps(p["layout"]):
                duplicates["exact"] += 1
            else:
                duplicates["near"] += 1
        total = len(rows)
        accepted = reasons.get("accepted", 0)
        accepted_by_band = Counter(p["band"] for p in rows if p["reason"] == "accepted")
        out[component] = {
            "proposals": total,
            "accepted": accepted,
            "rejected": total - accepted,
            "by_reason": dict(sorted(reasons.items())),
            "proportion_by_reason": {r: ratio(n, total) for r, n in sorted(reasons.items())},
            "geometric_rejections": sum(reasons.get(r, 0) for r in GEOMETRIC_REASONS),
            "duplicate_rejections": dict(sorted(duplicates.items())),
            "quota_full": reasons.get("quota_full", 0),
            "accepted_by_band": dict(sorted(accepted_by_band.items())),
        }
    planned = Counter(
        key(r["component"], r["band"], r["split"], r["slot_role"]) for r in inp.planned
    )
    return {"by_component": out, "planned_roots": dict(sorted(planned.items()))}


def admission_accounting(inp: AuditInput) -> dict:
    cells = {}
    for name, cell in inp.accounting["cells"].items():
        if cell["slots"] == 0 and cell["reserves_planned"] == 0:
            continue
        cells[name] = {
            **{
                k: cell[k]
                for k in (
                    "slots",
                    "fulfilled",
                    "short",
                    "attempts",
                    "admitted",
                    "inadmissible",
                    "reserves_planned",
                    "reserves_attempted",
                )
            },
            "unused_reserves": len(cell["unused_reserves"]),
            "inadmissible_rate": ratio(cell["inadmissible"], cell["attempts"]),
            "shortfall_rate": ratio(cell["short"], cell["slots"]),
        }
    chains = defaultdict(list)
    for r in inp.roots:
        chains[r["quota_slot"]].append(r)
    lengths = Counter(len(v) for v in chains.values())
    by_split = Counter()
    for r in inp.roots:
        by_split[
            key(
                r["component"],
                r["band"],
                r["split"],
                "admitted" if r["admitted"] else "inadmissible",
            )
        ] += 1
    replaced = [
        {
            "quota_slot": slot,
            "attempts": [r["root_id"] for r in rows],
            "fulfilled": any(r["admitted"] for r in rows),
        }
        for slot, rows in sorted(chains.items())
        if len(rows) > 1
    ]
    return {
        "cells": cells,
        "attempted_roots": len(inp.roots),
        "admitted_roots": sum(r["admitted"] for r in inp.roots),
        "inadmissible_roots": sum(not r["admitted"] for r in inp.roots),
        "chain_lengths": {str(k): v for k, v in sorted(lengths.items())},
        "replacement_chains": replaced,
        "by_component_band_split": dict(sorted(by_split.items())),
        "inadmissible_problems": {
            r["root_id"]: r["inadmissible"] for r in inp.roots if not r["admitted"]
        },
    }


# --- outcomes ---------------------------------------------------------------------------------


def example_rows(inp: AuditInput) -> list[dict]:
    """One row per action attempt, joined with its root and its explicit baseline flag."""
    roots = {r["root_id"]: r for r in inp.roots}
    role = {(e["root_id"], e["slot"]): bool(e["is_baseline"]) for e in inp.examples}
    rows = []
    for o in inp.outcomes:
        r = roots[o["root_id"]]
        rows.append(
            {
                "root_id": o["root_id"],
                "slot": o["slot"],
                "component": r["component"],
                "band": r["band"],
                "split": r["split"],
                "role": "baseline" if role[(o["root_id"], o["slot"])] else "alternative",
                "status": o["status"],
                "y": o["y"],
                "technical_cause": o["technical_cause"],
                "failure_stage": o["failure_stage"],
                "flags": list(o["flags"]),
            }
        )
    return rows


def outcome_summary(rows: list[dict]) -> dict:
    """Prevalences use valid labelled examples as the denominator; technical outcomes are
    counted as missing labels, never as failures."""
    labelled = [r for r in rows if r["y"] is not None]
    failed = [r for r in labelled if r["y"] == 0]
    technical = [r for r in rows if r["status"] == "technical"]
    return {
        "attempts": len(rows),
        "labelled": len(labelled),
        "success": sum(r["status"] == "success" for r in rows),
        "failure": sum(r["status"] == "failure" for r in rows),
        "abort": sum(r["status"] == "abort" for r in rows),
        "failed_labelled": len(failed),
        "technical": len(technical),
        "technical_by_cause": dict(
            sorted(Counter(r["technical_cause"] for r in technical).items())
        ),
        "missing_labels": len(rows) - len(labelled),
        "failure_prevalence": ratio(len(failed), len(labelled)),
        "success_rate": ratio(len(labelled) - len(failed), len(labelled)),
        "technical_rate": ratio(len(technical), len(rows)),
    }


def breakdown(rows: list[dict], fields: tuple[str, ...], summarise=outcome_summary) -> dict:
    groups = defaultdict(list)
    for r in rows:
        groups[key(*(r[f] for f in fields))].append(r)
    return {k: summarise(v) for k, v in sorted(groups.items())}


def stage_summary(rows: list[dict]) -> dict:
    """Earliest failure stages are mutually exclusive among labelled failures; flags are
    overlapping diagnostics and counted separately."""
    failed = [r for r in rows if r["y"] == 0]
    stages = Counter(r["failure_stage"] for r in failed)
    flags = Counter(f for r in rows if r["y"] is not None for f in r["flags"])
    dominant = stages.most_common(1)[0] if stages else None
    return {
        "failed_labelled": len(failed),
        "stages": dict(sorted(stages.items())),
        "dominant_stage": None if dominant is None else dominant[0],
        "dominant_proportion": None if dominant is None else dominant[1] / len(failed),
        "flags_among_labelled": dict(sorted(flags.items())),
    }


# --- pairs and oracle intervention -------------------------------------------------------------


def pair_rows(inp: AuditInput) -> list[dict]:
    """Per admitted root: the baseline (by its explicit designation, never by slot) and the
    alternative outcome; complete only if both are valid labels."""
    rows_by_root = defaultdict(list)
    for r in example_rows(inp):
        rows_by_root[r["root_id"]].append(r)
    roots = {r["root_id"]: r for r in inp.roots}
    out = []
    for rid, rows in sorted(rows_by_root.items()):
        base = [r for r in rows if r["role"] == "baseline"]
        alt = [r for r in rows if r["role"] == "alternative"]
        if len(base) != 1 or len(alt) != 1:
            raise AuditError(f"{rid}: a pair needs exactly one baseline and one alternative")
        b, a = base[0], alt[0]
        complete = b["y"] is not None and a["y"] is not None
        causes = [f"{x['role']}={x['technical_cause']}" for x in (b, a) if x["y"] is None]
        root = roots[rid]
        out.append(
            {
                "root_id": rid,
                "component": root["component"],
                "band": root["band"],
                "split": root["split"],
                "separation": root["separation"],
                "complete": complete,
                "y_base": b["y"],
                "y_alt": a["y"],
                "incomplete_cause": ",".join(causes),
            }
        )
    return out


def pair_summary(pairs: list[dict]) -> dict:
    complete = [p for p in pairs if p["complete"]]
    n = len(complete)
    cells = Counter(f"{p['y_base']}{p['y_alt']}" for p in complete)
    discordant = cells["01"] + cells["10"]
    return {
        "admitted_roots": len(pairs),
        "complete_pairs": n,
        "incomplete_pairs": len(pairs) - n,
        "incomplete_causes": dict(
            sorted(Counter(p["incomplete_cause"] for p in pairs if not p["complete"]).items())
        ),
        "categories": {c: cells[c] for c in ("00", "01", "10", "11")},
        "discordant": discordant,
        "discordant_proportion": ratio(discordant, n),
        "beneficial_switches": cells["01"],
        "harmful_switches": cells["10"],
        "neutral_switches": cells["00"] + cells["11"],
        "baseline_success": ratio(sum(p["y_base"] for p in complete), n),
        "alternative_success": ratio(sum(p["y_alt"] for p in complete), n),
        "best_of_two_success": ratio(sum(max(p["y_base"], p["y_alt"]) for p in complete), n),
    }


def oracle(pairs: list[dict], budgets=BUDGETS) -> dict:
    """spec 10.2 on complete pairs: G = Y_alt - Y_base, k = floor(b n) exactly. Headroom
    only: it says nothing about whether a learned policy can realise it."""
    complete = [p for p in pairs if p["complete"]]
    n = len(complete)
    if n == 0:
        return {"n": 0, "estimable": False, "budgets": {}}
    gains = [p["y_alt"] - p["y_base"] for p in complete]
    positive, neutral, negative = gains.count(1), gains.count(0), gains.count(-1)
    base = sum(p["y_base"] for p in complete) / n
    mean_gain = sum(gains) / n
    best = sum(max(p["y_base"], p["y_alt"]) for p in complete) / n
    out = {
        "n": n,
        "estimable": True,
        "n_positive": positive,
        "n_neutral": neutral,
        "n_negative": negative,
        "baseline_success": base,
        "best_of_two_success": best,
        "best_of_two_gain_pp": 100 * (best - base),
        "budgets": {},
    }
    for budget in budgets:
        k = (budget.numerator * n) // budget.denominator
        forced = max(0, k - positive - neutral)
        at_most = min(k, positive) / n
        exactly = (min(k, positive) - forced) / n
        random = (k / n) * mean_gain
        out["budgets"][f"{float(budget):.2f}"] = {
            "k": k,
            "random_gain_pp": 100 * random,
            "random_success": base + random,
            "at_most_k_gain_pp": 100 * at_most,
            "at_most_k_success": base + at_most,
            "exactly_k_gain_pp": 100 * exactly,
            "exactly_k_success": base + exactly,
            "exactly_k_benefits": min(k, positive),
            "exactly_k_forced_harms": forced,
        }
    return out


def subband(separation: float) -> str:
    return "ood_5_12.5mm" if separation < OOD_SUBBAND_EDGE else "ood_12.5_20mm"


# --- geometry (spec 4.6, 4.7) -------------------------------------------------------------------


def geometry_rows(inp: AuditInput) -> list[dict]:
    """One row per planned root, from the constructor layout and the proposal's draws;
    admitted roots add observation-based quantities (wrist turns, ties, axis role and the
    approximate clearance proxies, from the stored pre-action observation and the frozen
    hand half-extents only)."""
    blocks = {b["name"]: b for b in inp.config["scene"]["blocks"]}
    period = max(
        cross_section_symmetry(blocks["target"]["size"]),
        cross_section_symmetry(blocks["distractor"]["size"]),
    )
    he = tuple(inp.config["hand_half_extent"])
    draws = {p["root_id"]: p["draws"] for p in inp.proposals if p["reason"] == "accepted"}
    attempted = {r["root_id"]: r for r in inp.roots}
    examples = defaultdict(list)
    for e in inp.examples:
        examples[e["root_id"]].append(e)
    home_yaws = {round(o["eef_yaw"], 12) for o in inp.observations.values()}
    y0 = next(iter(inp.observations.values()))["eef_yaw"] if len(home_yaws) == 1 else None
    rows = []
    for r in inp.planned:
        t, d = r["layout"]["target"], r["layout"]["distractor"]
        c, s = math.cos(t[2]), math.sin(t[2])
        dx, dy = d[0] - t[0], d[1] - t[1]
        root = attempted.get(r["root_id"])
        row = {
            "root_id": r["root_id"],
            "component": r["component"],
            "band": r["band"],
            "split": r["split"],
            "slot_role": r["slot_role"],
            "attempted": root is not None,
            "admitted": bool(root and root["admitted"]),
            "separation": r["separation"],
            "target_x": t[0],
            "target_y": t[1],
            "distractor_x": d[0],
            "distractor_y": d[1],
            "relative_x": c * dx + s * dy,
            "relative_y": -s * dx + c * dy,
            "relative_yaw": wrap_angle(d[2] - t[2], period),
        }
        draw = draws.get(r["root_id"], {})
        if r["component"] == "grasp":
            row["axis_slot"], row["side"] = draw.get("axis_slot"), draw.get("side")
            axis = wrap_angle(t[2], math.pi / 2) + draw.get("axis_slot", 0) * math.pi / 2
            reference, source = y0, "inferred from the shared home yaw"
            if row["admitted"]:
                reference = inp.observations[r["root_id"]]["eef_yaw"]
                source = "observed gripper yaw"
            if reference is not None:
                row["axis_role_source"] = source
                turn = abs(wrap_angle(axis - reference, math.pi))
                row["axis_role"] = (
                    "tie"
                    if turn == math.pi / 4
                    else ("baseline" if turn < math.pi / 4 else "alternative")
                )
        if r["component"] == "transport":
            row["fraction"], row["lateral"] = draw.get("fraction"), draw.get("lateral")
        if row["admitted"]:
            obs = inp.observations[r["root_id"]]
            target = next(o for o in obs["objects"].values() if o["role"] == "target")
            dist = next(o for o in obs["objects"].values() if o["role"] == "distractor")
            spec = BlockSpec("distractor", size=tuple(float(v) for v in dist["size"]))
            place = Placement(float(dist["position"][0]), float(dist["position"][1]), dist["yaw"])
            txy, gxy = target["position"][:2], obs["goal_position"][:2]
            row["legacy_tie"] = root["legacy_tie"]
            for e in examples[r["root_id"]]:
                role = "baseline" if e["is_baseline"] else "alternative"
                heading = e["executed_heading"]
                row[f"{role}_wrist_turn"] = e["wrist_turn"]
                row[f"{role}_grasp_clearance"] = hand_clearance(spec, place, txy, txy, heading, he)
                row[f"{role}_carry_clearance"] = hand_clearance(spec, place, txy, gxy, heading, he)
        rows.append(row)
    return rows


GEOMETRY_VARIABLES = (
    "separation",
    "target_x",
    "target_y",
    "distractor_x",
    "distractor_y",
    "relative_yaw",
    "fraction",
    "lateral",
    "baseline_wrist_turn",
    "alternative_wrist_turn",
    "baseline_grasp_clearance",
    "alternative_grasp_clearance",
    "baseline_carry_clearance",
    "alternative_carry_clearance",
)
POPULATIONS = {
    "accepted_quota_roots": lambda r: r["slot_role"] == "quota",
    "planned_reserve_roots": lambda r: r["slot_role"] == "reserve",
    "admitted_roots": lambda r: r["admitted"],
}


def geometry_summary(rows: list[dict]) -> dict:
    out = {}
    for population, member in POPULATIONS.items():
        chosen = [r for r in rows if member(r)]
        groups = defaultdict(list)
        for r in chosen:
            groups[key(r["component"], r["band"])].append(r)
            groups[key("all", r["band"])].append(r)
        summary = {}
        for group, members in sorted(groups.items()):
            entry = {"roots": len(members)}
            for variable in GEOMETRY_VARIABLES:
                values = [m[variable] for m in members if m.get(variable) is not None]
                if values:
                    entry[variable] = describe(values)
            grasp = [m for m in members if m["component"] == "grasp"]
            if grasp:
                entry["axis_role"] = dict(Counter(m.get("axis_role", "unknown") for m in grasp))
                entry["side"] = dict(Counter(str(m.get("side")) for m in grasp))
            ties = [m["legacy_tie"] for m in members if "legacy_tie" in m]
            if ties:
                entry["legacy_ties"] = sum(ties)
            summary[group] = entry
        out[population] = summary
    return out


# --- runtime and storage ---------------------------------------------------------------------


def runtime_summary(inp: AuditInput) -> dict:
    technical = {(o["root_id"], o["slot"]) for o in inp.outcomes if o["status"] == "technical"}
    construction, execution, codec, recorded = [], [], [], []
    technical_timed = technical_record_timed = 0
    for t in inp.timing:
        construction.append(t.get("construction_seconds"))
        for slot, s in enumerate(t.get("slots", [])):
            execution.append(s.get("execution_seconds"))
            codec.append(s.get("codec_seconds"))
            recorded.append(s.get("record_execution_seconds"))
            if (t["root_id"], slot) in technical:
                technical_timed += s.get("execution_seconds") is not None
                technical_record_timed += s.get("record_execution_seconds") is not None
    total = sum(v for v in construction + execution + codec if v is not None)
    return {
        "construction_seconds": describe(construction),
        "execution_seconds": describe(execution),
        "codec_seconds": describe(codec),
        "record_execution_seconds": describe(recorded),
        "summed_measured_seconds": total,
        "wall_clock_span": {
            "first_commit": inp.provenance.get("first_commit"),
            "last_commit": inp.provenance.get("last_commit"),
        },
        "technical_outcomes": len(technical),
        "technical_with_measured_time": technical_timed,
        "technical_with_record_time": technical_record_timed,
    }


# --- gates (spec 11.2, 7.5) ---------------------------------------------------------------------
#
# The interpretations below were frozen by the user before any pilot outcome existed:
# grasp discordance and oracle headroom are evaluated on complete ID pairs (pooled and OOD
# values are descriptive), cell inadmissibility is inadmissible attempts over attempts, and
# shortfall is unfulfilled slots over requested slots, as separate gates.

IMPLEMENTATION, EXECUTION, FEASIBILITY = (
    "dataset validity and implementation history",
    "independent execution evidence",
    "scientific feasibility",
)


def gate(
    name,
    kind,
    category,
    status,
    observed,
    threshold,
    numerator,
    denominator,
    population,
    explanation,
    descriptive=None,
) -> dict:
    return {
        "gate": name,
        "kind": kind,
        "category": category,
        "status": status,
        "observed": observed,
        "threshold": threshold,
        "numerator": numerator,
        "denominator": denominator,
        "population": population,
        "explanation": explanation,
        "descriptive": descriptive or {},
    }


def _status(value, fails) -> str:
    return NOT_ESTIMABLE if value is None else (FAIL if fails(value) else PASS)


def _stop_gates(inp: AuditInput, rows: list[dict]) -> list[dict]:
    validated = inp.validated
    out = [
        gate(
            "current dataset validation",
            "stop",
            IMPLEMENTATION,
            PASS if validated else NOT_ESTIMABLE,
            None,
            "passes",
            None,
            None,
            "the dataset now",
            "full validation in the guarded analysis gate (markers, snapshots, witnesses, "
            "records, assembled files); it says nothing about earlier interrupted runs"
            if validated
            else "the input did not come through the guarded validation gate",
        )
    ]
    history = inp.history
    if history is None:
        status, why = NOT_ESTIMABLE, "no reviewed generation-log evidence was supplied"
    elif history["fatal_integrity_errors"]:
        status, why = FAIL, f"recorded fatal integrity errors: {history['fatal_integrity_errors']}"
    elif not all(history["logs_available"].values()):
        status, why = NOT_ESTIMABLE, f"referenced logs are unavailable: {history['logs_available']}"
    else:
        status, why = (
            PASS,
            (
                f"operator conclusion: {history['operator_conclusion']} "
                f"(logs {sorted(history['logs_available'])})"
            ),
        )
    out.append(
        gate(
            "historical fatal integrity errors",
            "stop",
            IMPLEMENTATION,
            status,
            None,
            "none recorded",
            None,
            None,
            "every generation run of this dataset",
            why,
        )
    )
    technical = sum(r["status"] == "technical" for r in rows)
    rate = ratio(technical, len(rows))
    out.append(
        gate(
            "technical failure rate",
            "stop",
            IMPLEMENTATION,
            _status(rate, lambda v: v > TECHNICAL_STOP),
            rate,
            f"> {TECHNICAL_STOP:.0%} stops",
            technical,
            len(rows),
            "every action execution attempt",
            "technical failures (no label) over attempts",
        )
    )
    out.append(
        gate(
            "stored projection consistency",
            "stop",
            IMPLEMENTATION,
            PASS if validated else NOT_ESTIMABLE,
            None,
            "byte-equal",
            None,
            None,
            "every admitted root",
            "validation recomputed every flat42 row from the stored observations"
            if validated
            else "not validated",
        )
    )
    v = inp.verification
    if v is None:
        plan_status, plan_why = NOT_ESTIMABLE, "no verification report (plan regeneration)"
        run_status, run_why, counts = NOT_ESTIMABLE, "no verification report", {}
    else:
        counts = v["counts"]
        plan_status = PASS if v["plan_regenerated"] else FAIL
        plan_why = f"the runner regenerated the plan without simulation ({v['path']})"
        if v["problems"]:
            run_status, run_why = (
                FAIL,
                f"the verification evidence is inconsistent: {v['problems']}",
            )
        elif counts.get("mismatch"):
            run_status, run_why = FAIL, f"{counts['mismatch']} selected actions did not reproduce"
        elif (
            counts.get("unresolved")
            or counts.get("missing_evidence")
            or not (counts.get("approved", 0) + counts.get("approved_provenance_only", 0))
        ):
            run_status, run_why = (
                NOT_ESTIMABLE,
                ("some selected actions could not be established, or none was approved"),
            )
        else:
            run_status, run_why = (
                PASS,
                (
                    "every audit-selected complete execution is R4-identical "
                    f"({counts['approved']} same identity, {counts['approved_provenance_only']} "
                    f"provenance-only identity differences); {counts['matched_incomplete']} "
                    "technical executions reproduced without approval. The sample only."
                ),
            )
    out.append(
        gate(
            "independent plan regeneration",
            "stop",
            EXECUTION,
            plan_status,
            None,
            "byte-equal",
            None,
            None,
            "the frozen scene plan",
            plan_why,
        )
    )
    approved = counts.get("approved", 0) + counts.get("approved_provenance_only", 0)
    out.append(
        gate(
            "execution regeneration of audit-selected actions",
            "stop",
            EXECUTION,
            run_status,
            None,
            "every selected action reproduces",
            approved,
            counts.get("selected"),
            "actions selected by the pre-declared 5% hash rule",
            run_why,
            {"counts": counts},
        )
    )
    return out


def _feasibility_gates(inp: AuditInput, rows: list[dict], pairs: list[dict]) -> list[dict]:
    out = []
    id_rows = [r for r in rows if r["band"] == "id" and r["y"] is not None]
    failed = [r for r in id_rows if r["y"] == 0]
    prevalence = ratio(len(failed), len(id_rows))
    lo, hi = PREVALENCE_RANGE
    out.append(
        gate(
            "ID failure prevalence",
            "revise",
            FEASIBILITY,
            _status(prevalence, lambda v: not lo <= v <= hi),
            prevalence,
            f"inside [{lo:.0%}, {hi:.0%}] (inclusive)",
            len(failed),
            len(id_rows),
            "valid labelled ID examples (both actions; technical excluded)",
            "labelled failures (failure or abort, y = 0) over labelled ID examples",
        )
    )
    stages = stage_summary([r for r in rows if r["band"] == "id"])
    share = stages["dominant_proportion"]
    out.append(
        gate(
            "dominant ID failure stage",
            "revise",
            FEASIBILITY,
            _status(share, lambda v: v > DOMINANT_STAGE_LIMIT),
            share,
            f"> {DOMINANT_STAGE_LIMIT:.0%} revises",
            None if share is None else stages["stages"][stages["dominant_stage"]],
            stages["failed_labelled"],
            "labelled ID failures (earliest failure stage)",
            f"dominant stage {stages['dominant_stage']!r}; flags are not stages",
        )
    )

    def selection(component=None, band=None):
        return [
            p
            for p in pairs
            if (component is None or p["component"] == component)
            and (band is None or p["band"] == band)
        ]

    def discordance_gate(name, chosen, minimum, population, descriptive):
        s = pair_summary(chosen)
        value = s["discordant_proportion"]
        return gate(
            name,
            "revise",
            FEASIBILITY,
            _status(value, lambda v: v < minimum),
            value,
            f"< {minimum:.0%} revises",
            s["discordant"],
            s["complete_pairs"],
            population,
            f"{s['incomplete_pairs']} incomplete pairs excluded ({s['incomplete_causes']})",
            descriptive,
        )

    out.append(
        discordance_gate(
            "ID discordant pairs",
            selection(band="id"),
            ID_DISCORDANCE_MIN,
            "complete valid ID pairs",
            None,
        )
    )
    out.append(
        discordance_gate(
            "grasp-ID discordant pairs",
            selection("grasp", "id"),
            GRASP_DISCORDANCE_MIN,
            "complete valid grasp-component ID pairs",
            {
                "grasp OOD": pair_summary(selection("grasp", "ood"))["discordant_proportion"],
                "grasp pooled": pair_summary(selection("grasp"))["discordant_proportion"],
            },
        )
    )
    budget = f"{float(PRIMARY_BUDGET):.2f}"

    def headroom(chosen):
        o = oracle(chosen)
        return o, (o["budgets"][budget]["exactly_k_gain_pp"] if o["estimable"] else None)

    o_id, value = headroom(selection(band="id"))
    out.append(
        gate(
            "ID exactly-k oracle headroom at 10%",
            "revise",
            FEASIBILITY,
            _status(value, lambda v: v < HEADROOM_MIN_PP),
            value,
            f"< {HEADROOM_MIN_PP:g} percentage points revises",
            o_id["budgets"][budget]["exactly_k_benefits"] if o_id["estimable"] else None,
            o_id["n"],
            "complete valid ID pairs",
            "exactly-k at the primary 10% budget; headroom only, not a learned policy",
            {"OOD pp": headroom(selection(band="ood"))[1], "pooled pp": headroom(pairs)[1]},
        )
    )
    cells = [(name, c) for name, c in sorted(inp.accounting["cells"].items()) if c["slots"]]
    inadmissible = {name: ratio(c["inadmissible"], c["attempts"]) for name, c in cells}
    shortfall = {name: ratio(c["short"], c["slots"]) for name, c in cells}
    for name, values, explanation in (
        (
            "cell initial inadmissibility",
            inadmissible,
            "inadmissible attempted roots over attempted roots, per cell (unused reserves "
            "excluded)",
        ),
        (
            "cell quota shortfall",
            shortfall,
            "unfulfilled quota slots over requested quota slots, per cell",
        ),
    ):
        known = [v for v in values.values() if v is not None]
        worst = max(known) if known else None
        failing = sorted(n for n, v in values.items() if v is not None and v > CELL_LIMIT)
        out.append(
            gate(
                name,
                "revise",
                FEASIBILITY,
                NOT_ESTIMABLE if not known else (FAIL if failing else PASS),
                worst,
                f"> {CELL_LIMIT:.0%} in any cell revises",
                len(failing),
                len(known),
                "every cell with a quota",
                explanation + (f"; failing {failing}" if failing else ""),
                {"per_cell": values},
            )
        )
    return out


def evaluate_gates(inp: AuditInput, rows: list[dict], pairs: list[dict]) -> list[dict]:
    return _stop_gates(inp, rows) + _feasibility_gates(inp, rows, pairs)


def ood_revision(inp: AuditInput, rows: list[dict], gates: list[dict]) -> dict:
    """spec 7.5: report whether the bounded OOD revision criterion is met; never apply it."""
    cells = []
    for name, cell in sorted(inp.accounting["cells"].items()):
        component, band = name.split("/")
        if band != "ood" or cell["slots"] == 0:
            continue
        executions = [r for r in rows if (r["component"], r["band"]) == (component, "ood")]
        technical = sum(r["status"] == "technical" for r in executions)
        inadmissible_rate = ratio(cell["inadmissible"], cell["attempts"])
        technical_rate = ratio(technical, len(executions))
        triggered = any(
            v is not None and v > OOD_REVISION_LIMIT for v in (inadmissible_rate, technical_rate)
        )
        cells.append(
            {
                "cell": name,
                "inadmissible_rate": inadmissible_rate,
                "technical_rate": technical_rate,
                "technical": technical,
                "executions": len(executions),
                "triggered": triggered,
            }
        )
    stop_technical = next(g for g in gates if g["gate"] == "technical failure rate")
    return {
        "cells": cells,
        "criterion_met": any(c["triggered"] for c in cells),
        "stop_rule_takes_precedence": stop_technical["status"] == FAIL,
        "current_ood_band": [
            inp.config["bands"]["below_support_max"],
            inp.config["bands"]["ood_max"],
        ],
        "generator_version": inp.config["generator_version"],
        "rule": "if met (and the technical stop rule does not apply first), the lower OOD "
        "edge may rise once, to at most 10 mm, guard band unchanged, decided before dev1 is "
        "planned, under a new generator_version and a new pilot dataset id and pool code; "
        "never to increase disagreement or model performance; at most two design "
        "revisions before reconsidering with the user. Requires user approval; the audit "
        "changes nothing.",
    }


def recommendation(gates: list[dict]) -> dict:
    """The approved precedence: a known stop failure; then unresolved stop evidence (the
    implementation is not established); then known feasibility failures; then other
    unresolved gates; then proceed. Known feasibility failures are always listed."""
    stop = [g for g in gates if g["kind"] == "stop"]
    revise = [g for g in gates if g["kind"] == "revise"]
    unresolved = [g["gate"] for g in gates if g["status"] == NOT_ESTIMABLE]
    design_failures = [g["gate"] for g in revise if g["status"] == FAIL]
    if any(g["status"] == FAIL for g in stop):
        choice = "investigate"
    elif any(g["status"] == NOT_ESTIMABLE for g in stop):
        choice = "insufficient_implementation"
    elif design_failures:
        choice = "revise"
    elif unresolved:
        choice = "insufficient"
    else:
        choice = "proceed"
    return {
        "recommendation": choice,
        "text": RECOMMENDATIONS[choice],
        "known_stop_failures": [g["gate"] for g in stop if g["status"] == FAIL],
        "known_design_failures": design_failures,
        "unresolved_gates": unresolved,
        "note": "The audit never authorises generation: dev1 requires separate user "
        "authorisation. Oracle headroom shows available intervention opportunity, not that "
        "ensemble uncertainty can realise it. " + GATE_NOTE,
    }


# --- the audit ---------------------------------------------------------------------------------

GEOMETRY_ROW_FIELDS = (
    "root_id",
    "component",
    "band",
    "split",
    "slot_role",
    "attempted",
    "admitted",
    *GEOMETRY_VARIABLES,
    "relative_x",
    "relative_y",
    "axis_slot",
    "side",
    "axis_role",
    "axis_role_source",
    "legacy_tie",
)


def audit(inp: AuditInput) -> dict:
    checks = reconcile(inp)
    rows = example_rows(inp)
    pairs = pair_rows(inp)
    geometry = geometry_rows(inp)
    gates = evaluate_gates(inp, rows, pairs)
    ood_pairs = [p for p in pairs if p["band"] == "ood"]
    for p in ood_pairs:
        p["subband"] = subband(p["separation"])
    root_band = {r["root_id"]: r["separation"] for r in inp.roots}
    subband_rows = [
        {**r, "subband": subband(root_band[r["root_id"]])} for r in rows if r["band"] == "ood"
    ]
    verification = None
    if inp.verification is not None:
        verification = {
            k: inp.verification[k] for k in ("path", "counts", "problems", "plan_regenerated")
        }
        verification["items"] = [
            {
                k: i.get(k)
                for k in (
                    "example_id",
                    "original_status",
                    "regenerated_status",
                    "result",
                    "detail",
                    "identity_differences",
                )
            }
            for i in inp.verification["items"]
        ]
        verification["statement"] = inp.verification["report"].get("statement")
    report = {
        "dataset": {
            "dataset_id": inp.config["dataset_id"],
            "config_id": inp.config["config_id"],
            "role": inp.config["role"],
            "generator_version": inp.config["generator_version"],
            "quotas": inp.config["quotas"],
            "bands": inp.config["bands"],
            "validated_through_guarded_gate": inp.validated,
        },
        "provenance": {
            k: inp.provenance.get(k)
            for k in (
                "diagnostic",
                "git_commit",
                "implementation_ids",
                "identities",
                "versions",
                "platform",
                "first_commit",
                "last_commit",
                "assembled_at",
            )
        },
        "evidence": {
            "technical_dataset_validity": inp.validated,
            "historical_generation_evidence": None
            if inp.history is None
            else {
                k: inp.history[k]
                for k in (
                    "path",
                    "generation_logs",
                    "logs_available",
                    "fatal_integrity_errors",
                    "operator_conclusion",
                    "reviewed_at",
                )
            },
            "independent_execution_evidence": verification,
        },
        "reconciliation": checks,
        "proposals": proposal_accounting(inp),
        "admission": admission_accounting(inp),
        "outcomes": {
            "overall": outcome_summary(rows),
            "by_band": breakdown(rows, ("band",)),
            "by_component_band": breakdown(rows, ("component", "band")),
            "by_role_band": breakdown(rows, ("role", "band")),
            "by_split": breakdown(rows, ("split",)),
            "by_component_band_role": breakdown(rows, ("component", "band", "role")),
            "ood_subbands": breakdown(subband_rows, ("subband",)),
        },
        "failure_stages": {
            "all": stage_summary(rows),
            "by_band": breakdown(rows, ("band",), stage_summary),
            "by_component_band": breakdown(rows, ("component", "band"), stage_summary),
        },
        "pairs": {
            "overall": pair_summary(pairs),
            "by_band": breakdown(pairs, ("band",), pair_summary),
            "by_component_band": breakdown(pairs, ("component", "band"), pair_summary),
            "by_split": breakdown(pairs, ("split",), pair_summary),
            "ood_subbands": breakdown(ood_pairs, ("subband",), pair_summary),
        },
        "oracle": {
            "all": oracle(pairs),
            "by_band": breakdown(pairs, ("band",), oracle),
            "by_component_band": breakdown(pairs, ("component", "band"), oracle),
        },
        "geometry": geometry_summary(geometry),
        "geometry_rows": [{k: g.get(k) for k in GEOMETRY_ROW_FIELDS} for g in geometry],
        "runtime": runtime_summary(inp),
        "storage": inp.storage,
        "gates": gates,
        "ood_revision": ood_revision(inp, rows, gates),
        "missing_or_unverified": [
            g["gate"] + ": " + g["explanation"] for g in gates if g["status"] == NOT_ESTIMABLE
        ]
        + [
            "the nu nearest-neighbour shift diagnostic belongs to dev1 development (spec 7.5) "
            "and is not a pilot gate",
            "clearance proxies are approximate top-down geometry, not proof of obstruction",
            "axis roles of roots without an observation are inferred from the shared home "
            "yaw (axis_role_source)",
        ],
        "recommendation": recommendation(gates),
    }
    return {"report": report, "geometry_rows": geometry, "pairs": pairs, "rows": rows}


# --- report output -------------------------------------------------------------------------


def _fmt(value, pct: bool = False) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{100 * value:.1f}%" if pct else f"{value:.4g}"
    return str(value)


def markdown(report: dict) -> str:
    d, rec = report["dataset"], report["recommendation"]
    lines = [
        f"# Pilot audit: {d['dataset_id']}",
        "",
        f"**Recommendation: {rec['text']}.** {rec['note']}",
        "",
        f"- Known stop failures: {rec['known_stop_failures'] or 'none'}",
        f"- Known design (feasibility) failures: {rec['known_design_failures'] or 'none'}",
        f"- Unresolved: {rec['unresolved_gates'] or 'none'}",
        f"- config_id `{d['config_id']}`, generator_version {d['generator_version']}, "
        f"role {d['role']}; provenance diagnostic={report['provenance']['diagnostic']}",
        "",
    ]
    for category in (IMPLEMENTATION, EXECUTION, FEASIBILITY):
        lines += [
            f"## Gates: {category}",
            "",
            "| Gate | Status | Observed | Threshold | n/N | Population |",
            "|---|---|---|---|---|---|",
        ]
        for g in report["gates"]:
            if g["category"] != category:
                continue
            pct = isinstance(g["observed"], float) and "percentage points" not in g["threshold"]
            nn = "" if g["denominator"] is None else f"{g['numerator']}/{g['denominator']}"
            lines.append(
                f"| {g['gate']} | **{g['status']}** | {_fmt(g['observed'], pct)} | "
                f"{g['threshold']} | {nn} | {g['population']} |"
            )
        lines += (
            [""]
            + [
                f"- {g['gate']}: {g['explanation']}"
                for g in report["gates"]
                if g["category"] == category
            ]
            + [""]
        )
    o = report["outcomes"]["overall"]
    lines += [
        "## Outcomes",
        "",
        f"{o['attempts']} action attempts: {o['labelled']} labelled ({o['success']} success, "
        f"{o['failure']} failure, {o['abort']} abort), {o['technical']} technical "
        f"{o['technical_by_cause']}. Failure prevalence {_fmt(o['failure_prevalence'], True)} "
        "of labelled examples.",
        "",
        "| Component/band | Attempts | Labelled | Failure prevalence | Technical |",
        "|---|---|---|---|---|",
    ]
    for k, v in report["outcomes"]["by_component_band"].items():
        lines.append(
            f"| {k} | {v['attempts']} | {v['labelled']} | "
            f"{_fmt(v['failure_prevalence'], True)} | {v['technical']} |"
        )
    lines += [
        "",
        "## Paired outcomes (complete pairs)",
        "",
        "| Group | Pairs | 00 | 01 | 10 | 11 | Discordant | Incomplete |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for k, v in {"all": report["pairs"]["overall"], **report["pairs"]["by_component_band"]}.items():
        c = v["categories"]
        lines.append(
            f"| {k} | {v['complete_pairs']} | {c['00']} | {c['01']} | {c['10']} | "
            f"{c['11']} | {_fmt(v['discordant_proportion'], True)} | "
            f"{v['incomplete_pairs']} |"
        )
    lines += [
        "",
        "## Oracle headroom (percentage points over baseline success)",
        "",
        "| Group | n | Budget | k | Random | At most k | Exactly k (forced harms) |",
        "|---|---|---|---|---|---|---|",
    ]
    for k, v in {"all": report["oracle"]["all"], **report["oracle"]["by_band"]}.items():
        for b, x in v.get("budgets", {}).items():
            lines.append(
                f"| {k} | {v['n']} | {b} | {x['k']} | {x['random_gain_pp']:.2f} | "
                f"{x['at_most_k_gain_pp']:.2f} | {x['exactly_k_gain_pp']:.2f} "
                f"({x['exactly_k_forced_harms']}) |"
            )
    r = report["ood_revision"]
    lines += [
        "",
        "## OOD revision criterion (spec 7.5)",
        "",
        f"Criterion met: **{r['criterion_met']}** (technical stop takes precedence: "
        f"{r['stop_rule_takes_precedence']}). {r['rule']}",
        "",
        "## Missing or unverified evidence",
        "",
    ]
    lines += [f"- {m}" for m in report["missing_or_unverified"]]
    lines += ["", "Every table and the per-root geometry behind the plots are in audit.json.", ""]
    return "\n".join(lines)


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return None if not math.isfinite(float(value)) else float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def run_audit(
    dataset: Path, out_dir: Path, *, loader=load_audit_input, plots: bool = True, **loader_options
) -> dict:
    """Validate the output location against every supplied input before anything is read
    or created, then audit and write audit.json, audit.md and the plots."""
    from robot_uncertainty.analysis.outputs import prepare_output_dir

    dataset = Path(dataset)
    protected = [
        dataset,
        loader_options.get("verification"),
        *(loader_options.get("predecessor_paths") or {}).values(),
    ]
    out_dir = prepare_output_dir(out_dir, protected)
    result = audit(loader(dataset, **loader_options))
    report = _plain(result["report"])
    report["plots"] = {"skipped": "--no-plots"}
    if plots:
        from robot_uncertainty.analysis.pilot_plots import write_plots

        report["plots"] = write_plots(out_dir / "plots", result)
    create_new(out_dir / "audit.json", dumps(report))
    create_new(out_dir / "audit.md", markdown(report).encode())
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="audit_m2_pilot",
        description="Read-only scientific audit of a finalised M2 pilot dataset.",
    )
    parser.add_argument("dataset", type=Path, help="the finalised dataset directory")
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="a fresh directory outside every input for the report",
    )
    parser.add_argument("--predecessor", action="append", default=[], metavar="ID=PATH")
    parser.add_argument(
        "--allow-diagnostic",
        action="store_true",
        help="audit a diagnostic (non-clean provenance) dataset",
    )
    parser.add_argument(
        "--verification", type=Path, help="the verify_m2_regeneration output directory"
    )
    parser.add_argument("--history", type=Path, help="the reviewed generation-log evidence (JSON)")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)
    try:
        from robot_uncertainty.dataset.cli import _predecessors

        report = run_audit(
            args.dataset,
            args.out_dir,
            plots=not args.no_plots,
            predecessor_paths=_predecessors(args.predecessor),
            allow_diagnostic=args.allow_diagnostic,
            verification=args.verification,
            history=args.history,
        )
    except (DatasetError, OSError, ValueError) as error:
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    rec = report["recommendation"]
    print(f"{rec['text']}. Unresolved: {rec['unresolved_gates'] or 'none'}")
    print(f"report: {args.out_dir / 'audit.md'}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
