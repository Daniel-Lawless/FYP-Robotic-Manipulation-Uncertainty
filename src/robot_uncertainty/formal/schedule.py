"""Perturbation draws, execution stages, audits, operational repeats and the exact inventory of a
formal plan (protocol sections 12, 13, 31). Reads identifiers and eligibility only.

Stages, executed by robot_uncertainty.stochastic.run in this order:
  C  the independent OOD calibration families, rollout 0
  R  every representative parent, rollout 0
  K  the second full-scene draws (D6 to D8), both draws of the controlled endpoints and the D4
     placebo extension (full scenes' second draw, reduced scenes' both draws)
A stage entry names a scene, its action slots and its rollouts. The perturbation key names the
parent root and the rollout alone, so every action and scene of a family shares each draw.
"""

from __future__ import annotations

from collections import Counter

from robot_uncertainty.dataset.files import IntegrityError
from robot_uncertainty.formal import config
from robot_uncertainty.formal.config import FormalSpec, Namespace
from robot_uncertainty.stochastic import plan as planning

STAGES = {
    "C": "independent OOD calibration",
    "R": "representative first draw",
    "K": "second draws, controlled endpoints and D4 placebo",
}


def planned_draw(namespace: Namespace, parent_root_id: str, rollout: int) -> dict:
    p = planning.draw(namespace, parent_root_id, rollout)
    return {
        "rollout": rollout,
        "perturbation_id": p.perturbation_id,
        "dx": p.dx,
        "dy": p.dy,
        "dyaw": p.dyaw,
        "seed_key": list(planning.seed_key(namespace, parent_root_id, rollout)),
    }


def _by_count(rows) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    for r in rows:
        out.setdefault(r["count"], []).append(r)
    return dict(sorted(out.items()))


def build(spec: FormalSpec, roots: list[dict], controlled: list[dict]) -> dict:
    """{"stages", "audits", "shortfalls", "counts"} of the plan's scenes."""
    parents = {r["root_id"]: r for r in roots if r["role"] == "representative"}
    calibration = {r["root_id"]: r for r in roots if r["role"] == "calibration"}
    endpoint = {r["root_id"]: r for r in roots if r["role"] == "endpoint"}
    scenes_of: dict[str, dict[int, str]] = {}  # parent -> slot -> endpoint scene
    for c in controlled:
        scenes_of.setdefault(c["parent_root_id"], {})[c["slot"]] = c["scene_id"]
    doubly: dict[int, list[str]] = {}
    for rid, slots in scenes_of.items():
        if len(slots) == 2:
            doubly.setdefault(parents[rid]["count"], []).append(rid)

    pools: dict[tuple[str, int], list[str]] = {}
    for count, rows in _by_count(parents.values()).items():
        pools["representative", count] = [r["root_id"] for r in rows]
        if count in spec.controlled_counts:
            pools["full-second", count] = [r["root_id"] for r in rows]
            pools["controlled", count] = doubly.get(count, [])
        if count == spec.placebo_count:
            pools["placebo", count] = doubly.get(count, [])
    for count, rows in _by_count(calibration.values()).items():
        pools["calibration", count] = [r["root_id"] for r in rows]

    audits, shortfalls = {}, []
    for (block, count), names in pools.items():
        study = (spec.calibration if block == "calibration" else spec.evaluation).study
        audits[block, count] = config.ranked(names, study, f"audit-{block}")[: spec.audits]
        if len(audits[block, count]) < spec.audits:
            shortfalls.append(_short("audit", block, count, spec.audits, audits[block, count]))

    repeated: dict[str, dict[str, dict]] = {"C": {}, "R": {}, "K": {}}

    def repeat(stage, block, scene, count, rollout, order):
        if scene in repeated[stage]:
            raise IntegrityError(f"{scene}: two operational repeats in stage {stage}")
        repeated[stage][scene] = {
            "root_id": scene,
            "block": block,
            "count": count,
            "rollout": rollout,
            "order": order,
        }

    def reduced(block, rid, count, rollout):
        """Both nominal actions of one reduced pair: one shared scene in reversed order, or
        one action in each of the two scenes."""
        slots = scenes_of[rid]
        if slots[0] == slots[1]:
            repeat("K", block, slots[0], count, rollout, [1, 0])
        else:
            for slot in (1, 0):
                repeat("K", block, slots[slot], count, rollout, [slot])

    blocks = (
        ("representative", spec.representative_repeats),
        ("calibration", spec.calibration_repeats),
        ("full-second", spec.second_repeats),
        ("controlled", spec.controlled_repeats),
    )
    for block, counts in blocks:
        for count in counts:
            study = (spec.calibration if block == "calibration" else spec.evaluation).study
            order = config.ranked(audits.get((block, count), []), study, f"repeat-{block}")
            chosen = order[: spec.repeats_per_count]
            if len(chosen) < spec.repeats_per_count:
                shortfalls.append(_short("repeat", block, count, spec.repeats_per_count, chosen))
            for i, rid in enumerate(chosen):
                if block == "controlled":
                    reduced(block, rid, count, i % spec.rollouts)
                else:
                    stage, rollout = {
                        "representative": ("R", 0),
                        "calibration": ("C", 0),
                        "full-second": ("K", 1),
                    }[block]
                    repeat(stage, block, rid, count, rollout, [1, 0])
    order = config.ranked(
        audits.get(("placebo", spec.placebo_count), []), spec.evaluation.study, "repeat-placebo"
    )
    if len(order) < len(spec.placebo_repeats):
        shortfalls.append(
            _short("repeat", "placebo", spec.placebo_count, len(spec.placebo_repeats), order)
        )
    for rid, (scene, rollout) in zip(order, spec.placebo_repeats, strict=False):
        if scene == "full":
            repeat("K", "placebo", rid, spec.placebo_count, rollout, [1, 0])
        else:
            reduced("placebo", rid, spec.placebo_count, rollout)

    def audited(block, parent):
        return parent["root_id"] in audits.get((block, parent["count"]), ())

    def entry(r, block, slots, rollouts, retain):
        return {
            "root_id": r["root_id"],
            "block": block,
            "slots": slots,
            "rollouts": rollouts,
            "references": False,
            "audit_rollouts": retain,
        }

    stage_c = [
        entry(r, "calibration", [0, 1], [0, 1], [0] if audited("calibration", r) else [])
        for r in _ordered(calibration.values(), spec.calibration.study, "calibration-order")
    ]
    stage_r = [
        # The first draw of an audited comparison is executed here, so it is retained here.
        entry(
            r,
            "representative",
            [0, 1],
            [0, 1],
            [0] if any(audited(b, r) for b in ("representative", "controlled", "placebo")) else [],
        )
        for r in _ordered(parents.values(), spec.evaluation.study, "representative-order")
    ]
    stage_k = []
    second = [r for r in parents.values() if r["count"] in spec.controlled_counts]
    placebo_full = [r for r in parents.values() if r["count"] == spec.placebo_count]
    for rows, block, purpose in (
        (second, "full-second", "full-second-order"),
        (placebo_full, "placebo", "placebo-order"),
    ):
        for r in _ordered(rows, spec.evaluation.study, purpose):
            keep = audited(block, r) or audited("controlled", r)
            stage_k.append(entry(r, block, [0, 1], [1, 2], [1] if keep else []))
    for r in _ordered(endpoint.values(), spec.evaluation.study, "controlled-order"):
        parent = parents[r["parent_root_id"]]
        block = "placebo" if parent["count"] == spec.placebo_count else "controlled"
        slots = [a["slot"] for a in r["actions"]]
        stage_k.append(entry(r, block, slots, [0, 2], [0, 1] if audited(block, parent) else []))
    counts_of = {r["root_id"]: r["count"] for r in roots}
    stage_k.sort(key=lambda e: counts_of[e["root_id"]])  # stable: one environment at a time

    stages = {}
    for name, rows in (("C", stage_c), ("R", stage_r), ("K", stage_k)):
        stages[name] = {
            "stage": name,
            "description": STAGES[name],
            "roots": rows,
            "repeats": [
                repeated[name][e["root_id"]] for e in rows if e["root_id"] in repeated[name]
            ],
        }
    return {
        "stages": stages,
        "audits": [
            {"block": b, "count": c, "roots": names} for (b, c), names in sorted(audits.items())
        ],
        "shortfalls": shortfalls,
        "counts": inventory(spec, stages, controlled),
    }


def _short(kind, block, count, need, have) -> dict:
    return {"kind": kind, "block": block, "count": count, "required": need, "available": len(have)}


def _ordered(rows, study, purpose) -> list[dict]:
    return [
        r
        for _, here in _by_count(rows).items()
        for r in sorted(
            here, key=lambda r: (config.select_hash(study, purpose, r["root_id"]), r["root_id"])
        )
    ]


def inventory(spec: FormalSpec, stages: dict, controlled: list[dict]) -> dict:
    """The exact execution inventory, counted from the stages and checked against section 13's
    formula."""
    units: Counter = Counter()
    for s in stages.values():
        for e in s["roots"]:
            units[e["block"]] += len(e["slots"]) * (e["rollouts"][1] - e["rollouts"][0])
    repeats = sum(len(r["order"]) for s in stages.values() for r in s["repeats"])
    c_o = sum(c["parent_count"] in spec.controlled_counts for c in controlled)
    c_p = sum(c["parent_count"] == spec.placebo_count for c in controlled)
    quotas = dict(spec.representative)
    second = sum(quotas.get(c, 0) for c in (*spec.controlled_counts, spec.placebo_count))
    fixed = 2 * (sum(quotas.values()) + sum(n for _, n in spec.calibration_roots) + second)
    scientific = sum(units.values())
    if scientific != fixed + 2 * c_o + 2 * c_p:
        raise IntegrityError(
            f"{scientific} scientific executions, not {fixed} + 2 x {c_o} + 2 x {c_p}"
        )
    if scientific > config.SCIENTIFIC_CEILING or repeats > config.OPERATIONAL_REPEATS:
        raise IntegrityError(f"{scientific} + {repeats} exceeds the approved ceiling")
    return {
        "by_block": dict(sorted(units.items())),
        "fixed": fixed,
        "controlled_candidates": c_o,
        "placebo_candidates": c_p,
        "scientific": scientific,
        "repeats": repeats,
        "planned": scientific + repeats,
    }


def eligibility(candidates: list[dict]) -> list[dict]:
    """Controlled and placebo eligibility by original count: candidates and reasons per action,
    roots with one and two eligible actions, and the available chain steps."""
    out = []
    for count in sorted({c["count"] for c in candidates if c["required_depth"] is not None}):
        here = [c for c in candidates if c["count"] == count]
        per_root = Counter(c["parent_root_id"] for c in here if c["eligible"])
        steps = [s for c in here for s in c["chain"]]
        out.append(
            {
                "count": count,
                "candidates": len(here),
                "eligible": sum(c["eligible"] for c in here),
                "status_by_slot": {
                    str(slot): dict(
                        sorted(Counter(c["status"] for c in here if c["slot"] == slot).items())
                    )
                    for slot in (0, 1)
                },
                "roots_one_action": sum(n == 1 for n in per_root.values()),
                "roots_two_actions": sum(n == 2 for n in per_root.values()),
                "chain_steps": dict(sorted(Counter(s["status"] for s in steps).items())),
            }
        )
    return out


def execution_id(plan: dict, root: dict, action: dict, rollout: int, *, repeat=False) -> str:
    """The identity of one scientific execution (section 12.2), or of its operational repeat."""
    fields = {
        "plan_identity": plan["plan_identity"],
        "physical_sha256": plan["physical_sha256"],
        "compatibility_id": root["snapshot"]["compatibility_id"],
        "parent_root_id": root["parent_root_id"],
        "scene_id": root["root_id"],
        "snapshot_id": root["snapshot"]["snapshot_id"],
        "slot": action["slot"],
        "action_id": action["action_id"],
        "rollout": rollout,
        "perturbation_id": root["perturbations"][rollout]["perturbation_id"],
    }
    if repeat:
        fields["repeat"] = 1
    return planning.sha256_bytes(planning.canonical_json(fields))


def scientific_units(plan: dict) -> list[dict]:
    """Every planned scientific execution: {execution_id, scene_id, parent_root_id, slot,
    rollout, stage, block}. The authoritative planned inventory of the analysis."""
    by_id = {r["root_id"]: r for r in plan["roots"]}
    out = []
    for name, stage in plan["stages"].items():
        for e in stage["roots"]:
            root = by_id[e["root_id"]]
            actions = {a["slot"]: a for a in root["actions"]}
            for j in range(*e["rollouts"]):
                for slot in e["slots"]:
                    out.append(
                        {
                            "execution_id": execution_id(plan, root, actions[slot], j),
                            "scene_id": root["root_id"],
                            "parent_root_id": root["parent_root_id"],
                            "slot": slot,
                            "rollout": j,
                            "stage": name,
                            "block": e["block"],
                        }
                    )
    ids = {u["execution_id"] for u in out}
    if len(ids) != len(out):
        raise IntegrityError("a scientific execution is planned twice")
    return out
