"""The outcome-blind, prefix-nested master plan of the stochastic pilot.

Geometry is clutter-geometry-v3's Configuration B (probe geometry_probe.py, plan v3),
ported unchanged except for the population: broad and focused_grasp only (no
focused_transport), fresh seeds, and counts D = 0..8. The functions _broad, _grasp,
propose and near_duplicate are the probe's, line for line; the acceptance check compares
them with the probe on the probe's own seeds.

A root is planned in three steps, none of which reads a manipulation outcome:
1. geometry: propose(count, component, index) from the study's own generator, then the
   first whole-layout rejection; an accepted proposal is checked against the count's
   earlier accepted roots for near duplicates;
2. admission: R3 prepare_decision builds the decision state from the exact poses; a state
   that fails R3's static admission (InadmissibleDecision) is recorded and skipped;
3. actions: both explicit top-grasp candidates of the target, read from the restored
   observation as dataset.execution.action_rows reads them, with carry_clearance 0.13.
Roots are taken in proposal-index order within each (count, component) cell, so any prefix
of a cell is the plan a smaller quota would have produced (prefix nesting): Stage A is the
first STAGE_A_PREFIX roots of every cell.

Every planned perturbation (MASTER_DRAWS per root, Stage B's) is drawn here, through the
public perturbation.sample_perturbation, and frozen with the plan. The seed key carries no
action slot, so the two actions of a root share each draw (common random numbers).

plan.json holds only deterministic content (an independent re-plan is byte-identical);
times, runtime and implementation identity are in planning_meta.json.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from robot_uncertainty.sim.actions import (
    QUARTER,
    execution_heading,
    grasp_candidates,
    legacy_equivalent,
    wrap_angle,
)
from robot_uncertainty.sim.layouts import hand_clearance
from robot_uncertainty.sim.perturbation import (
    OPTION_C_TRUNCATION_SIGMA,
    PERTURBATION_VERSION,
    sample_perturbation,
)
from robot_uncertainty.sim.pick_place import HELD_RADIUS, PlaceParams
from robot_uncertainty.sim.scene import (
    DISTRACTOR_TALL,
    BlockSpec,
    Placement,
    Region,
    TabletopConfig,
    footprint_circle_distance,
    footprint_corners,
    footprint_distance,
    place_beside,
)

PLAN_VERSION = 1
TARGET = "target"

# --- geometry: clutter-geometry-v3 Configuration B (unchanged) ------------------------------

TARGET_SPEC = BlockSpec(TARGET)  # 4 x 4 x 8 cm, 128 g, default friction
DISTRACTOR_SPEC = DISTRACTOR_TALL  # 5 x 5 x 11 cm, 275 g
TARGET_REGION = Region((-0.10, 0.10), (-0.20, 0.06))  # W (= TabletopConfig().workspace)
DISTRACTOR_REGION = Region((-0.15, 0.25), (-0.26, 0.25))  # R'
GOAL_CENTRE = np.array(TabletopConfig().goal.center, dtype=float)  # (0.0, 0.18)
GOAL_EXCLUSION_RADIUS = 0.14  # no distractor footprint may intersect this disc
HALF_SIDE = DISTRACTOR_SPEC.size[0] / 2
# Broad proposals: centre uniform in R' inset by the half side (the union of valid centres
# over all yaws), yaw uniform; a draw whose exact footprint leaves R' or meets the goal
# exclusion is redrawn. These constraints involve one block and the broad draws are
# independent, so per-block redraw is exactly whole-layout rejection on them.
BROAD_PROPOSAL_BOX = Region(
    (DISTRACTOR_REGION.x_range[0] + HALF_SIDE, DISTRACTOR_REGION.x_range[1] - HALF_SIDE),
    (DISTRACTOR_REGION.y_range[0] + HALF_SIDE, DISTRACTOR_REGION.y_range[1] - HALF_SIDE),
)
MAX_BROAD_TRIES = 1000
MIN_SEPARATION = 0.005  # every pair of footprints
GRASP = {"gap": (0.0, 0.12), "lateral": (-0.02, 0.02), "yaw_jitter": (-math.pi / 12, math.pi / 12)}
MAX_TARGET_TRIES = 1000
MAX_PROPOSALS = 200_000  # per (count, component) cell; planning fails explicitly beyond it
NEAR_DUPLICATE = (0.002, math.radians(2.0))
COMPONENT_CODES = {"broad": 0, "focused_grasp": 1}  # v3's codes; focused_transport removed
PLACE_PARAMS = PlaceParams(carry_clearance=0.13)  # Configuration B; defaults otherwise
TASK = {"decision_index": 0, "targets_remaining": 1, "decisions_remaining": 1}


@dataclasses.dataclass(frozen=True)
class StudySpec:
    """Everything that defines a plan apart from the code: population, quotas, prefix,
    draws and seed domains. Two specs exist: the study and the acceptance check."""

    study: str  # first element of every perturbation seed key (the seed domain)
    noise_label: str  # second element of every seed key
    entropy_label: str  # geometry generator domain
    root_prefix: str
    quotas: tuple[tuple[int, tuple[tuple[str, int], ...]], ...]  # count -> component quotas
    stage_a_prefix: tuple[tuple[str, int], ...]  # first n roots of each cell
    master_draws: int  # rollouts planned per root (Stage B's M)
    stage_a_draws: int  # rollouts 0..stage_a_draws-1 executed in Stage A
    sigma_xy: float
    sigma_yaw: float

    def quota(self, count: int) -> dict[str, int]:
        return dict(dict(self.quotas)[count])

    def counts(self) -> list[int]:
        return [c for c, _ in self.quotas]

    def as_json(self) -> dict:
        return json.loads(json.dumps(dataclasses.asdict(self)))


STUDY = StudySpec(
    study="stoch_pilot_v1",
    noise_label="s1_5mm_3deg",
    entropy_label="robot_uncertainty/stochastic pilot v1/master plan",
    root_prefix="sp1",
    quotas=((0, (("broad", 8),)),)
    + tuple((d, (("broad", 12), ("focused_grasp", 4))) for d in range(1, 9)),
    stage_a_prefix=(("broad", 4), ("focused_grasp", 2)),
    master_draws=50,
    stage_a_draws=20,
    sigma_xy=0.005,
    sigma_yaw=math.radians(3.0),
)
# Bounded acceptance verification: separate roots (own geometry domain) and its own
# perturbation seed domain, never the study's.
ACCEPTANCE = StudySpec(
    study="stoch_pilot_v1_acceptance",
    noise_label="s1_5mm_3deg",
    entropy_label="robot_uncertainty/stochastic pilot v1/acceptance (diagnostic)",
    root_prefix="acc",
    quotas=((0, (("broad", 1),)), (4, (("focused_grasp", 1),)), (8, (("broad", 1),))),
    stage_a_prefix=(("broad", 1), ("focused_grasp", 1)),
    master_draws=4,
    stage_a_draws=3,
    sigma_xy=0.005,
    sigma_yaw=math.radians(3.0),
)
SPECS = {s.study: s for s in (STUDY, ACCEPTANCE)}


def entropy(spec: StudySpec) -> int:
    return int.from_bytes(hashlib.sha256(spec.entropy_label.encode()).digest()[:16], "big")


def distractor_name(i: int) -> str:
    return f"distractor_{i}"


def scene_for(count: int) -> TabletopConfig:
    """Count-conditioned configuration: the target and count copies of the distractor."""
    blocks = (TARGET_SPEC,) + tuple(
        dataclasses.replace(DISTRACTOR_SPEC, name=distractor_name(i)) for i in range(count)
    )
    return TabletopConfig(blocks=blocks)


def inside(region: Region, corners: np.ndarray) -> bool:
    return all(region.contains(c) for c in corners)


def clear_of_goal(corners: np.ndarray) -> bool:
    return footprint_circle_distance(corners, GOAL_CENTRE, GOAL_EXCLUSION_RADIUS) > 0.0


# --- proposals (the probe's, line for line) --------------------------------------------------


def _broad(rng) -> tuple[Placement | None, dict]:
    for tries in range(1, MAX_BROAD_TRIES + 1):
        p = Placement(
            float(rng.uniform(*BROAD_PROPOSAL_BOX.x_range)),
            float(rng.uniform(*BROAD_PROPOSAL_BOX.y_range)),
            float(rng.uniform(-math.pi, math.pi)),
        )
        corners = footprint_corners(DISTRACTOR_SPEC, p)
        if inside(DISTRACTOR_REGION, corners) and clear_of_goal(corners):
            return p, {"rule": "broad", "tries": tries}
    return None, {"rule": "broad", "tries": MAX_BROAD_TRIES}


def _grasp(rng, target: Placement) -> tuple[Placement, dict]:
    k, side = int(rng.integers(2)), int(rng.integers(2))
    gap = float(rng.uniform(*GRASP["gap"]))
    lateral = float(rng.uniform(*GRASP["lateral"]))
    jitter = float(rng.uniform(*GRASP["yaw_jitter"]))
    axis = wrap_angle(target.yaw, QUARTER) + k * QUARTER
    theta = axis + side * math.pi
    yaw = wrap_angle(target.yaw + jitter)
    base = place_beside(target, TARGET_SPEC, DISTRACTOR_SPEC, gap, theta, yaw)
    x, y = base.xy + lateral * np.array([-math.sin(theta), math.cos(theta)])
    draws = {"rule": "grasp", "axis_slot": k, "side": side, "gap": gap, "lateral": lateral}
    return Placement(float(x), float(y), yaw), draws


def propose(count: int, component: str, index: int, seed_entropy: int) -> dict:
    """Fixed draw order from the proposal's own generator, then the first whole-layout
    rejection. Nothing is moved, clipped or redrawn in place except a broad block's own
    region/exclusion redraw; outcomes are never read."""
    rng = np.random.default_rng(
        np.random.SeedSequence(seed_entropy, spawn_key=(count, COMPONENT_CODES[component], index))
    )
    target, tries = None, 0
    while tries < MAX_TARGET_TRIES:
        tries += 1
        candidate = Placement(
            float(rng.uniform(*TARGET_REGION.x_range)),
            float(rng.uniform(*TARGET_REGION.y_range)),
            float(rng.uniform(-math.pi, math.pi)),
        )
        if inside(TARGET_REGION, footprint_corners(TARGET_SPEC, candidate)):
            target = candidate
            break
    out = {"count": count, "component": component, "index": index, "target_tries": tries}
    if target is None:
        return {**out, "reason": "target_tries_exhausted"}
    placements, draws = {TARGET: target}, []
    for i in range(count):
        if component == "focused_grasp" and i == 0:
            p, d = _grasp(rng, target)
        else:
            p, d = _broad(rng)
            if p is None:
                return {**out, "draws": draws + [d], "reason": "broad_tries_exhausted"}
        placements[distractor_name(i)] = p
        draws.append(d)
    out["layout"] = {n: [p.x, p.y, p.yaw] for n, p in placements.items()}
    out["draws"] = draws
    specs = {TARGET: TARGET_SPEC, **{distractor_name(i): DISTRACTOR_SPEC for i in range(count)}}
    corners = {n: footprint_corners(specs[n], p) for n, p in placements.items()}
    # Only the focused distractor can fail these (broad ones are drawn inside them).
    if any(not inside(DISTRACTOR_REGION, corners[distractor_name(i)]) for i in range(count)):
        return {**out, "reason": "distractor_outside_region"}
    if any(not clear_of_goal(corners[distractor_name(i)]) for i in range(count)):
        return {**out, "reason": "distractor_in_goal_exclusion"}
    names = list(placements)
    worst = None
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            # Exact-preserving prefilter: footprints whose enclosing circles are more than
            # MIN_SEPARATION apart cannot decide the reason, so the exact test is skipped.
            pa, pb = placements[names[a]], placements[names[b]]
            reach = specs[names[a]].footprint_radius + specs[names[b]].footprint_radius
            if float(np.hypot(*(pa.xy - pb.xy))) - reach > MIN_SEPARATION:
                continue
            d = footprint_distance(corners[names[a]], corners[names[b]])
            kind = "target" if names[a] == TARGET else "distractor"
            if worst is None or d < worst[0]:
                worst = (d, kind)
    if worst is not None and worst[0] < 0.0:
        return {**out, "reason": f"overlap_{worst[1]}_distractor"}
    if worst is not None and worst[0] < MIN_SEPARATION:
        return {**out, "reason": f"below_min_separation_{worst[1]}_distractor"}
    return {**out, "reason": "accepted"}


def _sym_diff(a: float, b: float, period: float) -> float:
    return abs((a - b + period / 2) % period - period / 2)


def near_duplicate(a: dict, b: dict) -> bool:
    """Permutation-insensitive near duplicate: same count, target within tolerance, and a
    perfect matching of distractors with every matched pair within tolerance (both blocks
    are square, so yaw is compared modulo pi/2)."""
    from scipy.optimize import linear_sum_assignment

    la, lb = a["layout"], b["layout"]
    if len(la) != len(lb):
        return False
    pos, yaw = NEAR_DUPLICATE
    ta, tb = la[TARGET], lb[TARGET]
    if math.hypot(ta[0] - tb[0], ta[1] - tb[1]) > pos or _sym_diff(ta[2], tb[2], QUARTER) > yaw:
        return False
    da = [v for k, v in la.items() if k != TARGET]
    db = [v for k, v in lb.items() if k != TARGET]
    if not da:
        return True
    cost = np.ones((len(da), len(db)))
    for i, p in enumerate(da):
        for j, q in enumerate(db):
            close = math.hypot(p[0] - q[0], p[1] - q[1]) <= pos
            if close and _sym_diff(p[2], q[2], QUARTER) <= yaw:
                cost[i, j] = 0.0
    rows, cols = linear_sum_assignment(cost)
    return float(cost[rows, cols].sum()) == 0.0


def layout_descriptors(layout: dict) -> dict:
    """Geometric descriptors of a planned layout (diagnostics only; never select roots)."""
    placements = {n: Placement(*v) for n, v in layout.items()}
    t = placements[TARGET]
    ds = [p for n, p in placements.items() if n != TARGET]
    tc = footprint_corners(TARGET_SPEC, t)
    seps = [footprint_distance(tc, footprint_corners(DISTRACTOR_SPEC, p)) for p in ds]
    dd = [
        footprint_distance(
            footprint_corners(DISTRACTOR_SPEC, ds[i]), footprint_corners(DISTRACTOR_SPEC, ds[j])
        )
        for i in range(len(ds))
        for j in range(i + 1, len(ds))
    ]
    centre = [float(np.hypot(*(p.xy - t.xy))) for p in ds]
    return {
        "min_target_separation_mm": 1000 * min(seps) if seps else None,
        "min_distractor_pair_separation_mm": 1000 * min(dd) if dd else None,
        "within_12cm": sum(c <= 0.12 for c in centre),
        "target_goal_distance_m": float(np.hypot(*(GOAL_CENTRE - t.xy))),
    }


# --- seeds and predetermined selections ------------------------------------------------------


def seed_key(spec: StudySpec, root_id: str, rollout: int) -> tuple[str, ...]:
    """The agreed seed key; no action slot, so both actions of a root share each draw."""
    return (spec.study, spec.noise_label, root_id, f"rollout={rollout}")


def draw(spec: StudySpec, root_id: str, rollout: int):
    return sample_perturbation(spec.sigma_xy, spec.sigma_yaw, seed_key(spec, root_id, rollout))


def selection_hash(spec: StudySpec, purpose: str, key: str) -> int:
    """A fixed, outcome-blind pseudo-random choice (sha256 of the study, purpose and key)."""
    text = f"{spec.study}|{purpose}|{key}".encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "big")


def stage_a_selections(spec: StudySpec, roots: list[dict]) -> tuple[dict, list[dict]]:
    """(audit rollout per Stage A root, reproducibility repeats). Audit: one rollout per
    root, both actions retained. Repeats: one Stage A root and rollout per count, both
    actions, repeated at the end of the root's shard in reversed action order."""
    stage_a = [r for r in roots if r["stage_a"]]
    audit = {
        r["root_id"]: selection_hash(spec, "audit", r["root_id"]) % spec.stage_a_draws
        for r in stage_a
    }
    repeats = []
    for count in spec.counts():
        here = [r for r in stage_a if r["count"] == count]
        if not here:
            continue
        root = here[selection_hash(spec, "repeat-root", str(count)) % len(here)]
        rollout = selection_hash(spec, "repeat-rollout", str(count)) % spec.stage_a_draws
        repeats.append(
            {"count": count, "root_id": root["root_id"], "rollout": rollout, "order": [1, 0]}
        )
    return audit, repeats


# --- planning ---------------------------------------------------------------------------------


def geometry_cells(spec: StudySpec, inadmissible: dict[tuple[int, str], set[int]] | None = None):
    """Yield, per (count, component) cell in plan order, the geometric proposals until the
    quota is met: (cell, proposal, reason). reason "accepted" proposals are the candidates
    for admission; inadmissible maps a cell to the indices R3 refused (they do not count
    towards the quota or the near-duplicate set). Pure: no simulator."""
    seed_entropy = entropy(spec)
    inadmissible = inadmissible or {}
    for count in spec.counts():
        accepted_here: list[dict] = []
        for component, quota in spec.quota(count).items():
            refused = inadmissible.get((count, component), set())
            index, taken = 0, 0
            while taken < quota:
                if index >= MAX_PROPOSALS:
                    raise RuntimeError(
                        f"planning failed: D={count} {component}: {taken}/{quota} roots after "
                        f"{MAX_PROPOSALS} proposals (quota not met; geometry unchanged)"
                    )
                p = propose(count, component, index, seed_entropy)
                reason = p["reason"]
                if reason == "accepted" and any(near_duplicate(p, q) for q in accepted_here):
                    reason = "near_duplicate"
                if reason == "accepted" and index in refused:
                    reason = "inadmissible"
                yield (count, component), p, reason
                if reason == "accepted":
                    accepted_here.append(p)
                    taken += 1
                index += 1


def nominal_actions(env, snapshot, layout: dict) -> tuple[list[dict], dict]:
    """Both explicit top-grasp candidates from the restored decision observation (as
    dataset.execution.action_rows), with Configuration B's PlaceParams, and the palm
    footprint clearance c_grasp of each (a geometric descriptor, diagnostics only)."""
    from robot_uncertainty.sim import decision, replay
    from robot_uncertainty.sim.tabletop import hand_footprint_half_extent

    obs = decision.restore_decision(env, snapshot)
    target = obs.object(TARGET)
    candidates = grasp_candidates(target)
    baseline = legacy_equivalent(candidates, obs.eef_yaw)
    half = hand_footprint_half_extent(env)
    tp = target.position[:2]
    rows = []
    for slot, c in enumerate(candidates):
        spec = replay.make_action_spec(target=TARGET, grasp=c, params=PLACE_PARAMS)
        executed = execution_heading(c.closing_heading, float(target.yaw), float(obs.eef_yaw))
        clearances = []
        for o in (x for x in obs.objects if x.name != TARGET):
            block = BlockSpec("d", size=tuple(float(v) for v in o.size), role="distractor")
            place = Placement(float(o.position[0]), float(o.position[1]), float(o.yaw))
            clearances.append(hand_clearance(block, place, tp, tp, executed, half))
        rows.append(
            {
                "slot": slot,
                "closing_heading": c.closing_heading,
                "executed_heading": executed,
                "wrist_turn": executed - float(obs.eef_yaw),
                "is_baseline": c is baseline,
                "action_id": spec.action_id,
                "c_grasp_mm": 1000 * min(clearances) if clearances else None,
            }
        )
    observed = {
        "target_yaw": float(target.yaw),
        "eef_yaw": float(obs.eef_yaw),
        "hand_half_extent": [float(v) for v in half],
    }
    return rows, observed


def make_env(count: int, layout: dict):
    """The production constructor: make_decision_env with the layout's exact poses."""
    from robot_uncertainty.sim import decision

    config = scene_for(count)
    poses = decision.layout_object_poses(config, {n: Placement(*v) for n, v in layout.items()})
    return decision.make_decision_env(config, seed=0, initial_object_poses=poses)


def build_plan(spec: StudySpec, log=print) -> tuple[dict, dict[str, bytes], dict]:
    """(plan, snapshot payloads by root_id, planning metadata). Builds every root's R3
    decision state; reads no outcome."""
    from robot_uncertainty.sim import decision, replay

    started = time.perf_counter()
    roots: list[dict] = []
    snapshots: dict[str, bytes] = {}
    accounting: dict[tuple[int, str], dict] = {}
    inadmissible: dict[tuple[int, str], set[int]] = {}
    refusals: list[dict] = []
    env, env_count, env_builds = None, None, {}
    evaluation = replay.make_evaluation()
    # Admission is decided as proposals arrive, so the generator is re-driven with the
    # refusals known so far: restart the cell's walk whenever R3 refuses a proposal.
    cells = {}
    for count in spec.counts():
        for component, quota in spec.quota(count).items():
            cells[(count, component)] = quota
    position: dict[tuple[int, str], int] = {}
    done = False
    while not done:
        done = True
        for cell, p, reason in geometry_cells(spec, inadmissible):
            accounting.setdefault(
                cell,
                {"count": cell[0], "component": cell[1], "quota": cells[cell], "reasons": {}},
            )
            if reason != "accepted":
                continue
            root_id = f"{spec.root_prefix}-d{cell[0]}-{cell[1]}-{p['index']:07d}"
            if root_id in snapshots:
                continue
            count = cell[0]
            if env is None or env_count != count:
                if env is not None:
                    env.close()
                t0 = time.perf_counter()
                env, env_count = make_env(count, p["layout"]), count
                env_builds[str(count)] = time.perf_counter() - t0
            config = scene_for(count)
            poses = decision.layout_object_poses(
                config, {n: Placement(*v) for n, v in p["layout"].items()}
            )
            try:
                snapshot = decision.prepare_decision(
                    env, object_poses=poses, lineage=decision.DecisionLineage(label=root_id)
                )
            except decision.InadmissibleDecision as error:
                inadmissible.setdefault(cell, set()).add(p["index"])
                refusals.append(
                    {
                        "root_id": root_id,
                        "count": count,
                        "component": cell[1],
                        "index": p["index"],
                        "problems": list(error.problems),
                    }
                )
                log(f"inadmissible {root_id}: {list(error.problems)}")
                done = False
                break  # re-walk: the refusal changes the near-duplicate set and quota
            actions, observed = nominal_actions(env, snapshot, p["layout"])
            payload = decision.encode_snapshot(snapshot)
            snapshots[root_id] = payload
            n = position.get(cell, 0)
            position[cell] = n + 1
            roots.append(
                {
                    "root_id": root_id,
                    "count": count,
                    "component": cell[1],
                    "index": p["index"],
                    "position": n,
                    "layout": p["layout"],
                    "proposal": {"target_tries": p["target_tries"], "draws": p["draws"]},
                    "geometry": layout_descriptors(p["layout"]),
                    "snapshot": {
                        "file": f"snapshots/{root_id}.snapshot",
                        "sha256": hashlib.sha256(payload).hexdigest(),
                        "bytes": len(payload),
                        "snapshot_id": snapshot.snapshot_id,
                        "state_id": snapshot.state_id,
                        "compatibility_id": snapshot.compatibility_id,
                    },
                    "observed": observed,
                    "actions": actions,
                }
            )
            log(f"planned {root_id} ({n + 1}/{cells[cell]})")
    if env is not None:
        env.close()
    # Final accounting from one clean walk with every refusal known.
    for cell, _p, reason in geometry_cells(spec, inadmissible):
        a = accounting[cell]
        a["reasons"][reason] = a["reasons"].get(reason, 0) + 1
    for a in accounting.values():
        a["reasons"] = dict(sorted(a["reasons"].items()))
        a["proposals"] = sum(a["reasons"].values())
        a["planned"] = a["reasons"].get("accepted", 0)
        a["acceptance"] = a["planned"] / a["proposals"]
    order = {cell: i for i, cell in enumerate(cells)}
    roots.sort(key=lambda r: (order[(r["count"], r["component"])], r["position"]))
    prefix = dict(spec.stage_a_prefix)
    for r in roots:
        r["stage_a"] = r["position"] < prefix.get(r["component"], 0)
        r["perturbations"] = [
            _planned_draw(spec, r["root_id"], k) for k in range(spec.master_draws)
        ]
    audit, repeats = stage_a_selections(spec, roots)
    for r in roots:
        r["audit_rollout"] = audit.get(r["root_id"])
    plan = {
        "plan_version": PLAN_VERSION,
        "spec": spec.as_json(),
        "geometry": geometry_constants(),
        "noise": {
            "law": "option_c_truncated_gaussian_v1",
            "perturbation_version": PERTURBATION_VERSION,
            "sigma_xy": spec.sigma_xy,
            "sigma_yaw": spec.sigma_yaw,
            "truncation_sigma": OPTION_C_TRUNCATION_SIGMA,
            "seed_key": [spec.study, spec.noise_label, "<root_id>", "rollout=<r>"],
        },
        "place_params": dataclasses.asdict(PLACE_PARAMS),
        "held_radius": HELD_RADIUS,
        "evaluation_id": evaluation.evaluation_id,
        "roots": roots,
        "inadmissible": sorted(refusals, key=lambda x: x["root_id"]),
        "accounting": [accounting[c] for c in cells],
        "stage_a": {
            "draws": spec.stage_a_draws,
            "roots": [r["root_id"] for r in roots if r["stage_a"]],
            "references": True,
            "repeats": repeats,
        },
    }
    meta = {
        "seconds": time.perf_counter() - started,
        "env_build_seconds": env_builds,
    }
    return plan, snapshots, meta


def _planned_draw(spec: StudySpec, root_id: str, rollout: int) -> dict:
    p = draw(spec, root_id, rollout)
    return {
        "rollout": rollout,
        "perturbation_id": p.perturbation_id,
        "dx": p.dx,
        "dy": p.dy,
        "dyaw": p.dyaw,
    }


def geometry_constants() -> dict:
    return {
        "target_spec": dataclasses.asdict(TARGET_SPEC),
        "distractor_spec": dataclasses.asdict(DISTRACTOR_SPEC),
        "target_region": [list(TARGET_REGION.x_range), list(TARGET_REGION.y_range)],
        "distractor_region": [list(DISTRACTOR_REGION.x_range), list(DISTRACTOR_REGION.y_range)],
        "goal_centre": [float(v) for v in GOAL_CENTRE],
        "goal_exclusion_radius": GOAL_EXCLUSION_RADIUS,
        "broad_proposal_box": [
            list(BROAD_PROPOSAL_BOX.x_range),
            list(BROAD_PROPOSAL_BOX.y_range),
        ],
        "min_separation": MIN_SEPARATION,
        "grasp_rule": {k: list(v) for k, v in GRASP.items()},
        "near_duplicate": list(NEAR_DUPLICATE),
        "max_broad_tries": MAX_BROAD_TRIES,
        "max_target_tries": MAX_TARGET_TRIES,
        "max_proposals": MAX_PROPOSALS,
        "component_codes": COMPONENT_CODES,
    }


# --- the frozen plan on disk ------------------------------------------------------------------


def canonical_json(value) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=1, allow_nan=False) + "\n").encode()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def source_hashes() -> dict[str, str]:
    here = Path(__file__).resolve().parent
    return {
        f"robot_uncertainty/stochastic/{p.name}": sha256_bytes(p.read_bytes())
        for p in sorted(here.glob("*.py"))
    }


def write_plan(out: Path, spec: StudySpec, log=print) -> str:
    """Plan into a new directory and freeze it (files read-only, SHA256SUMS). Returns the
    plan's sha256. Refuses an existing plan."""
    from robot_uncertainty.sim import replay

    out = Path(out)
    if (out / "plan.json").exists():
        raise SystemExit(f"{out}/plan.json exists: the plan is frozen; plan into a new directory")
    out.mkdir(parents=True, exist_ok=True)
    plan, snapshots, meta = build_plan(spec, log=log)
    (out / "snapshots").mkdir()
    for root_id, payload in snapshots.items():
        (out / "snapshots" / f"{root_id}.snapshot").write_bytes(payload)
    data = canonical_json(plan)
    (out / "plan.json").write_bytes(data)
    first = plan["roots"][0]["snapshot"]["compatibility_id"]
    identity = replay.execution_identity(first)
    import mujoco
    import robosuite

    meta.update(
        plan_sha256=sha256_bytes(data),
        planner_sources=source_hashes(),
        implementation_id=identity.implementation_id,
        identity_status=identity.status,
        identity_problems=list(identity.problems),
        git_commit=identity.git_commit,
        versions={
            "numpy": np.__version__,
            "mujoco": mujoco.__version__,
            "robosuite": robosuite.__version__,
        },
        threads={k: os.environ.get(k) for k in replay.THREAD_VARIABLES},
    )
    (out / "planning_meta.json").write_bytes(canonical_json(meta))
    files = ["plan.json", "planning_meta.json"] + sorted(
        f"snapshots/{p.name}" for p in (out / "snapshots").iterdir()
    )
    (out / "SHA256SUMS").write_text(
        "".join(f"{sha256_bytes((out / f).read_bytes())}  {f}\n" for f in files)
    )
    for f in files + ["SHA256SUMS"]:
        os.chmod(out / f, 0o444)
    return meta["plan_sha256"]


class PlanError(RuntimeError):
    """The plan directory does not verify: never execute from it."""


def load_plan(plan_dir: Path) -> tuple[dict, str]:
    data = (Path(plan_dir) / "plan.json").read_bytes()
    return json.loads(data), sha256_bytes(data)


def verify_plan(plan_dir: Path, rebuild: int = 0, log=print) -> tuple[dict, str]:
    """Check a frozen plan completely without executing an action: checksums, the spec
    being the code's, the geometry re-derived from its generator (every accepted and
    refused index), every snapshot decoded with its ids, every planned perturbation re-drawn,
    Stage A membership and the predetermined selections recomputed. rebuild > 0 also
    rebuilds the first `rebuild` roots of every count with R3 and requires byte-identical
    snapshots and identical actions (simulator). Returns (plan, plan_sha256)."""
    from robot_uncertainty.sim import decision

    plan_dir = Path(plan_dir)
    problems = []
    for line in (plan_dir / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if sha256_bytes((plan_dir / name).read_bytes()) != digest:
            problems.append(f"checksum: {name}")
    if problems:
        raise PlanError(f"the plan does not verify: {problems}")
    plan, plan_sha = load_plan(plan_dir)
    if plan.get("plan_version") != PLAN_VERSION:
        raise PlanError(f"plan_version {plan.get('plan_version')} is not {PLAN_VERSION}")
    spec = SPECS.get(plan["spec"]["study"])
    if spec is None or spec.as_json() != plan["spec"]:
        raise PlanError("the plan's study spec is not this code's")
    if plan["geometry"] != json.loads(json.dumps(geometry_constants())):
        raise PlanError("the plan's geometry constants are not this code's")
    if (
        plan["place_params"] != dataclasses.asdict(PLACE_PARAMS)
        or plan["held_radius"] != HELD_RADIUS
    ):
        raise PlanError("the plan's PlaceParams or HELD_RADIUS are not this code's")
    roots = plan["roots"]
    ids = [r["root_id"] for r in roots]
    if len(set(ids)) != len(ids):
        raise PlanError("duplicate root ids")
    # Geometry: re-derive every cell from the generator with the recorded refusals.
    refused: dict[tuple[int, str], set[int]] = {}
    for x in plan["inadmissible"]:
        refused.setdefault((x["count"], x["component"]), set()).add(x["index"])
    expected = []
    for cell, p, reason in geometry_cells(spec, refused):
        if reason == "accepted":
            expected.append((cell, p["index"], p["layout"]))
    found = [((r["count"], r["component"]), r["index"], r["layout"]) for r in roots]
    if json.dumps(expected, sort_keys=True) != json.dumps(found, sort_keys=True):
        raise PlanError("the roots are not the generator's accepted proposals in order")
    for x in plan["inadmissible"]:  # a refusal must be a geometrically accepted proposal
        p = propose(x["count"], x["component"], x["index"], entropy(spec))
        if p["reason"] != "accepted":
            raise PlanError(f"refused {x['root_id']} was not geometrically accepted")
    prefix = dict(spec.stage_a_prefix)
    for cell, quota in [((c, k), q) for c, cq in spec.quotas for k, q in cq]:
        here = [r for r in roots if (r["count"], r["component"]) == cell]
        if len(here) != quota or [r["position"] for r in here] != list(range(quota)):
            raise PlanError(f"cell {cell}: {len(here)} roots, not the quota {quota}")
        if [r["stage_a"] for r in here] != [i < prefix.get(cell[1], 0) for i in range(quota)]:
            raise PlanError(f"cell {cell}: Stage A is not the prefix")
    for r in roots:
        payload = (plan_dir / r["snapshot"]["file"]).read_bytes()
        if sha256_bytes(payload) != r["snapshot"]["sha256"]:
            raise PlanError(f"{r['root_id']}: snapshot bytes")
        snap = decision.decode_snapshot(payload)
        if (snap.snapshot_id, snap.state_id, snap.compatibility_id) != (
            r["snapshot"]["snapshot_id"],
            r["snapshot"]["state_id"],
            r["snapshot"]["compatibility_id"],
        ):
            raise PlanError(f"{r['root_id']}: snapshot ids")
        if snap.lineage.label != r["root_id"]:
            raise PlanError(f"{r['root_id']}: snapshot lineage label")
        planned = [_planned_draw(spec, r["root_id"], k) for k in range(spec.master_draws)]
        if json.dumps(planned, sort_keys=True) != json.dumps(r["perturbations"], sort_keys=True):
            raise PlanError(f"{r['root_id']}: planned perturbations")
        if (
            sorted(a["slot"] for a in r["actions"]) != [0, 1]
            or sum(a["is_baseline"] for a in r["actions"]) != 1
        ):
            raise PlanError(f"{r['root_id']}: nominal actions")
    audit, repeats = stage_a_selections(spec, roots)
    if any(r["audit_rollout"] != audit.get(r["root_id"]) for r in roots):
        raise PlanError("audit selections")
    stage = plan["stage_a"]
    if stage != {
        "draws": spec.stage_a_draws,
        "roots": [r["root_id"] for r in roots if r["stage_a"]],
        "references": True,
        "repeats": repeats,
    }:
        raise PlanError("Stage A definition")
    if rebuild:
        _rebuild_check(plan_dir, plan, rebuild, log)
    return plan, plan_sha


def _rebuild_check(plan_dir: Path, plan: dict, per_count: int, log) -> None:
    from robot_uncertainty.sim import decision

    by_count: dict[int, list[dict]] = {}
    for r in plan["roots"]:
        by_count.setdefault(r["count"], []).append(r)
    for count, roots in sorted(by_count.items()):
        env = make_env(count, roots[0]["layout"])
        try:
            for r in roots[:per_count]:
                config = scene_for(count)
                poses = decision.layout_object_poses(
                    config, {n: Placement(*v) for n, v in r["layout"].items()}
                )
                snap = decision.prepare_decision(
                    env, object_poses=poses, lineage=decision.DecisionLineage(label=r["root_id"])
                )
                payload = decision.encode_snapshot(snap)
                if payload != (plan_dir / r["snapshot"]["file"]).read_bytes():
                    raise PlanError(f"{r['root_id']}: the rebuilt snapshot differs")
                actions, _ = nominal_actions(env, snap, r["layout"])
                if json.dumps(actions, sort_keys=True) != json.dumps(r["actions"], sort_keys=True):
                    raise PlanError(f"{r['root_id']}: the rebuilt nominal actions differ")
                log(f"rebuilt {r['root_id']}: snapshot and actions identical")
        finally:
            env.close()
