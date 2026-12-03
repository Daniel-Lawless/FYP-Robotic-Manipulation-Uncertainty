"""The frozen plan of a stochastic development dataset (stochastic_relational_dataset/v1):
the named configuration m3_dev_v1 and its diagnostic acceptance configuration.

Population: broad clutter only, D = 0..4 distractors, Configuration B geometry and the v3
physical contract unchanged (plan.py's constants, PlaceParams and constructor; replay's
outcome rules 3). Each admitted root is one canonical R3 decision with its two explicit
nominal top grasps; each action is executed once, from the root's own snapshot, under one
Option C draw shared by both actions (seed key without the action slot). There is no
deterministic reference.

A root is planned without reading any manipulation outcome, per count, in proposal-index
order of the count's own generator stream (a fresh geometry namespace):
1. geometry: plan.propose(count, "broad", index) unchanged, then its first whole-layout
   rejection (no repair, no resampling);
2. exclusion: an accepted layout that is a near duplicate (plan.near_duplicate, 2 mm / 2
   degrees, permutation-insensitive) of an earlier admitted root of the same count (any
   split) or of declared predecessor geometry (frozen into the plan) is rejected;
3. admission: R3 prepare_decision from the exact poses; a refusal is recorded and skipped;
   the decision observation is persisted as a PreActionObservation, checked against the
   restored decision and the R3 witness, and both nominal actions are derived from it (and
   checked against the actions derived from the restored simulator observation).
Proposals are bounded per count (max_proposals): planning fails explicitly beyond it.
Only after all roots are admitted are splits, training subsets, audits and repeats chosen,
by salted sha256 rankings of identifiers alone (each purpose its own namespace), with exact
per-count split quotas. Every perturbation is drawn here and frozen with the plan.

plan.json is deterministic (an independent re-plan is byte-identical); planning_meta.json
holds times, runtime and the implementation identity. The plan is executed by run.py as
stage "D" (its stage definition is part of the plan); see devset.py for assembly.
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

from robot_uncertainty.dataset.files import list_files, load_npz, npz_bytes
from robot_uncertainty.dataset.observations import (
    NPZ_KEYS,
    PreActionObservation,
    differences,
    from_arrays,
    from_observation,
    to_arrays,
)
from robot_uncertainty.sim.actions import execution_heading, grasp_candidates, legacy_equivalent
from robot_uncertainty.sim.layouts import hand_clearance
from robot_uncertainty.sim.perturbation import OPTION_C_TRUNCATION_SIGMA, PERTURBATION_VERSION
from robot_uncertainty.sim.primitives import HELD_SLIP
from robot_uncertainty.sim.scene import BlockSpec, Placement
from robot_uncertainty.stochastic import plan as planning

DEV_PLAN_VERSION = 1
PLAN_KIND = "stochastic_development_dataset"
SCHEMA = "stochastic_relational_dataset/v1"
STAGE = "D"
ROLLOUT = 0  # the one planned draw per root
TARGET = planning.TARGET
OBSERVATIONS_FILE = "observations.npz"
PREDECESSOR_FILE = "predecessor_geometry.json"
# Predecessor geometry formats (planned populations only; nothing is decoded or relabelled):
#   stochastic_plan   a stochastic master plan.json: every planned root
#   m2_roots_planned  an M2 dataset's plan/roots_planned.jsonl: every planned root,
#                     quota and reserve slots alike
#   probe_plan        a geometry probe's plan.jsonl: its accepted roots
PREDECESSOR_FORMATS = ("stochastic_plan", "m2_roots_planned", "probe_plan")


class PlanningError(RuntimeError):
    """Planning failed explicitly (quota not met within the bound, or an integrity check)."""


@dataclasses.dataclass(frozen=True)
class DevSpec:
    """Everything that defines a development plan apart from the code."""

    study: str  # first element of every perturbation seed key; selection-hash domain
    noise_label: str  # second element of every seed key
    entropy_label: str  # geometry generator namespace
    root_prefix: str
    counts: tuple[int, ...]
    component: str
    splits: tuple[tuple[str, int], ...]  # exact per-count quotas, in assignment order
    training_subsets: tuple[int, ...]  # nested training-subset sizes per count
    audit_per_cell: int  # audit roots per (split, count) cell, both actions retained
    repeat_per_cell: int  # of those, roots whose two actions are repeated
    repeat_splits: tuple[str, ...]  # splits whose cells carry repeats
    sigma_xy: float
    sigma_yaw: float
    max_proposals: int  # per count
    predecessors: tuple[tuple[str, str, str], ...]  # (name, format, sha256)
    diagnostic: bool

    def quota(self) -> int:
        return sum(n for _, n in self.splits)

    def as_json(self) -> dict:
        return json.loads(json.dumps(dataclasses.asdict(self)))


# Declared predecessor geometry: every planned population this project has produced (files
# under the owner's data directory; the plan freezes the extracted layouts with these hashes).
PREDECESSORS = (
    (
        "stoch_pilot_v1",
        "stochastic_plan",
        "d6a5f4d811f058178554cb59306e4c842d2549a9ea274f47e8d53215a9567245",
    ),
    (
        "m2_pilot_v1",
        "m2_roots_planned",
        "4969a6c2d6f7a02c316f1c5874f8c2c9c72ecf850ff4299e5bfa6f5165e4d1da",
    ),
    (
        "m2_dev1_v1",
        "m2_roots_planned",
        "926cbac26f630c8e3d3390f12814595cbeb75b3e10b121a94da30269f4b42cea",
    ),
    (
        "m2_dev2_v1",
        "m2_roots_planned",
        "640993eac11353fb514f1ae37e03b139b0fa7221191f10707cc08d12bce3020a",
    ),
    (
        "clutter_geometry_v3",
        "probe_plan",
        "53d55897381a2605f7218c0dc92025bcba0a4ba7f4f1fa5da318235ee3cdf803",
    ),
    (
        "clutter_feasibility_v2",
        "probe_plan",
        "95a262c69cfaa5b11be98c82088f67414e5f3335258f11b06aeff346ca21da59",
    ),
)

M3_DEV = DevSpec(
    study="m3_dev_v1",
    noise_label="s1_5mm_3deg",
    entropy_label="robot_uncertainty/m3_dev_v1/geometry",
    root_prefix="m3d1",
    counts=(0, 1, 2, 3, 4),
    component="broad",
    splits=(("training", 2100), ("validation", 450), ("calibration", 450)),
    training_subsets=(525, 1050, 2100),
    audit_per_cell=10,
    repeat_per_cell=2,
    repeat_splits=("training", "validation", "calibration"),
    # Option C scales, bit for bit the accepted pilot's (0.005 m; radians(3.0), which is
    # pi/60 to within one ulp).
    sigma_xy=planning.STUDY.sigma_xy,
    sigma_yaw=planning.STUDY.sigma_yaw,
    max_proposals=planning.MAX_PROPOSALS,
    predecessors=PREDECESSORS,
    diagnostic=False,
)
# Bounded diagnostic acceptance: its own geometry, seed, selection and root-id namespaces;
# never a scientific plan, and refused by the training loader.
M3_ACCEPTANCE = DevSpec(
    study="m3_dev_v1_acceptance",
    noise_label="s1_5mm_3deg",
    entropy_label="robot_uncertainty/m3_dev_v1/acceptance (diagnostic)",
    root_prefix="m3acc",
    counts=(0, 1, 2, 3, 4),
    component="broad",
    splits=(("training", 1), ("validation", 1), ("calibration", 1)),
    training_subsets=(1,),
    audit_per_cell=1,
    repeat_per_cell=1,
    repeat_splits=("validation",),
    sigma_xy=planning.STUDY.sigma_xy,
    sigma_yaw=planning.STUDY.sigma_yaw,
    max_proposals=5_000,
    predecessors=PREDECESSORS,
    diagnostic=True,
)
SPECS = {s.study: s for s in (M3_DEV, M3_ACCEPTANCE)}


def root_id(spec: DevSpec, count: int, index: int) -> str:
    return f"{spec.root_prefix}-d{count}-{index:07d}"


# --- the resolved physical configuration -------------------------------------------------


def physical_configuration(spec: DevSpec) -> dict:
    """The complete resolved physical configuration the plan is executed under, from the
    code (verified equal on every load). Model and controller are bound through each
    count's R3 compatibility_id (plan.json), sources, semantic versions, dependencies and
    runtime through the execution identities (run and records)."""
    from robot_uncertainty.dataset.observations import OBSERVATION_MODELS
    from robot_uncertainty.sim import replay
    from robot_uncertainty.sim.pick_place import HELD_RADIUS

    return json.loads(
        json.dumps(
            {
                "configuration": "B",
                "geometry": planning.geometry_constants(),
                "population": {"component": spec.component, "counts": list(spec.counts)},
                "place_params": dataclasses.asdict(planning.PLACE_PARAMS),
                "task": planning.TASK,
                "observation": {
                    "schema": "PreActionObservation",
                    "models": list(OBSERVATION_MODELS),
                    "arrays": list(NPZ_KEYS),
                },
                "noise": {
                    "law": "option_c_truncated_gaussian_v1",
                    "perturbation_version": PERTURBATION_VERSION,
                    "sigma_xy": spec.sigma_xy,
                    "sigma_yaw": spec.sigma_yaw,
                    "truncation_sigma": OPTION_C_TRUNCATION_SIGMA,
                    "seed_key": [spec.study, spec.noise_label, "<root_id>", "rollout=<r>"],
                    "rollouts_per_root": 1,
                    "shared_by_actions": True,
                },
                "outcome": {
                    "semantic_versions": [list(x) for x in replay.SEMANTIC_VERSIONS],
                    "outcome_rules_version": replay.OUTCOME_RULES_VERSION,
                    "held_criterion": {
                        "grasp": "close, lift and gap; bilateral finger-target contact; no "
                        "external support; grip-frame slip since the end of closing "
                        "below held_slip",
                        "transport": "carry and lower steps: lost if not bilateral or "
                        "grip-frame slip since the end of the grasp >= held_slip "
                        "(inclusive); release excluded",
                        "contact_sampling": "control-step endpoint",
                        "held_slip": HELD_SLIP,
                    },
                    "held_radius": HELD_RADIUS,
                    "held_radius_role": "diagnostic proximity and continuation holding only",
                },
                "evaluation_id": replay.make_evaluation().evaluation_id,
            }
        )
    )


# --- predecessor geometry and the exact-preserving index ---------------------------------


def predecessor_layouts(fmt: str, data: bytes) -> list[dict]:
    """[{id, count, layout}] of one declared predecessor file (planned geometry only)."""
    if fmt == "stochastic_plan":
        rows = json.loads(data)["roots"]
        return [{"id": r["root_id"], "count": r["count"], "layout": r["layout"]} for r in rows]
    lines = [json.loads(x) for x in data.decode().splitlines() if x.strip()]
    if fmt == "m2_roots_planned":
        return [
            {"id": r["root_id"], "count": len(r["layout"]) - 1, "layout": r["layout"]}
            for r in lines
        ]
    if fmt == "probe_plan":
        return [
            {"id": r["root_id"], "count": r["count"], "layout": r["layout"]}
            for r in lines
            if r["reason"] == "accepted"
        ]
    raise PlanningError(f"unknown predecessor format {fmt!r}")


def load_predecessors(spec: DevSpec, paths: dict[str, Path]) -> dict:
    """The declared predecessors' geometry, each file checked against its declared hash."""
    declared = {name: (fmt, sha) for name, fmt, sha in spec.predecessors}
    if set(paths) != set(declared):
        raise PlanningError(
            f"predecessor files {sorted(paths)} are not the declared {sorted(declared)}"
        )
    sources = []
    for name, fmt, sha in spec.predecessors:
        data = Path(paths[name]).read_bytes()
        if planning.sha256_bytes(data) != sha:
            raise PlanningError(f"predecessor {name}: sha256 is not the declared {sha}")
        rows = predecessor_layouts(fmt, data)
        sources.append({"name": name, "format": fmt, "sha256": sha, "layouts": rows})
    return {"predecessors": sources}


def predecessor_index_rows(geometry: dict) -> dict[int, list[tuple[str, dict]]]:
    out: dict[int, list[tuple[str, dict]]] = {}
    for s in geometry["predecessors"]:
        for r in s["layouts"]:
            out.setdefault(r["count"], []).append((f"{s['name']}:{r['id']}", r["layout"]))
    return out


class GeometryIndex:
    """An exact-preserving prefilter for plan.near_duplicate. Layouts are bucketed by
    object count and the target's grid cell of side 2 x the position tolerance; a near
    duplicate has the same object count and a target within the tolerance, so its cell
    differs by at most one in each axis (|dx| <= tol is half a cell, which floating-point
    division cannot turn into two cells). Candidates from the 3 x 3 neighbourhood are tried
    in insertion order with the exact predicate, so find() returns exactly what an
    exhaustive scan in insertion order returns (exhaustive_find)."""

    CELL = 2 * planning.NEAR_DUPLICATE[0]

    def __init__(self) -> None:
        self.cells: dict[tuple[int, int, int], list[tuple[int, str, dict]]] = {}
        self.n = 0

    @classmethod
    def cell(cls, layout: dict) -> tuple[int, int, int]:
        t = layout[TARGET]
        return len(layout), math.floor(t[0] / cls.CELL), math.floor(t[1] / cls.CELL)

    def add(self, key: str, layout: dict) -> None:
        self.cells.setdefault(self.cell(layout), []).append((self.n, key, layout))
        self.n += 1

    def find(self, layout: dict) -> str | None:
        n, cx, cy = self.cell(layout)
        candidates = sorted(
            (
                item
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
                for item in self.cells.get((n, cx + dx, cy + dy), ())
            ),
            key=lambda item: item[0],
        )
        for _, key, other in candidates:
            if planning.near_duplicate({"layout": layout}, {"layout": other}):
                return key
        return None


def exhaustive_find(rows: list[tuple[str, dict]], layout: dict) -> str | None:
    """The accepted exhaustive predicate in insertion order (the index's reference)."""
    for key, other in rows:
        if planning.near_duplicate({"layout": layout}, {"layout": other}):
            return key
    return None


# --- the geometry walk ----------------------------------------------------------------------


def geometry_walk(spec: DevSpec, predecessors: dict[int, list[tuple[str, dict]]], admit):
    """Yield (count, proposal, reason, duplicate_of) for every proposal of every count in
    plan order until the count's quota is admitted. admit(count, proposal, root_id) -> bool
    decides R3 admission of a geometrically accepted, non-duplicate proposal (the planner
    executes R3; verification replays recorded refusals). Pure apart from admit."""
    seed_entropy = planning.entropy(spec)
    quota = spec.quota()
    for count in spec.counts:
        index = GeometryIndex()
        for key, layout in predecessors.get(count, []):
            index.add(key, layout)
        admitted, i = 0, 0
        while admitted < quota:
            if i >= spec.max_proposals:
                raise PlanningError(
                    f"planning failed: D={count}: {admitted}/{quota} roots admitted after "
                    f"{spec.max_proposals} proposals (quota not met; geometry unchanged)"
                )
            p = planning.propose(count, spec.component, i, seed_entropy)
            reason, duplicate_of = p["reason"], None
            if reason == "accepted":
                duplicate_of = index.find(p["layout"])
                if duplicate_of is not None:
                    new = duplicate_of.startswith("new:")
                    reason = "near_duplicate" if new else "near_duplicate_predecessor"
            rid = root_id(spec, count, i)
            if reason == "accepted" and not admit(count, p, rid):
                reason = "inadmissible"
            yield count, p, reason, duplicate_of
            if reason == "accepted":
                index.add(f"new:{rid}", p["layout"])
                admitted += 1
            i += 1


# --- observations and actions -----------------------------------------------------------------


def observation_digest(pre: PreActionObservation) -> str:
    """sha256 over every stored array (name, dtype, shape, bytes) in codec order."""
    arrays = to_arrays(pre)
    h = hashlib.sha256()
    for name in NPZ_KEYS:
        a = arrays[name]
        h.update(f"{name}|{a.dtype.str}|{a.shape}|".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def actions_from_observation(pre: PreActionObservation, half_extent) -> list[dict]:
    """Both nominal actions from the stored observation alone, exactly as
    plan.nominal_actions derives them from the restored simulator observation."""
    from robot_uncertainty.sim import replay

    target = pre.object(TARGET)
    candidates = grasp_candidates(target)
    baseline = legacy_equivalent(candidates, pre.eef_yaw)
    tp = target.position[:2]
    rows = []
    for slot, c in enumerate(candidates):
        spec = replay.make_action_spec(target=TARGET, grasp=c, params=planning.PLACE_PARAMS)
        executed = execution_heading(c.closing_heading, float(target.yaw), float(pre.eef_yaw))
        clearances = []
        for o in (x for x in pre.objects if x.name != TARGET):
            block = BlockSpec("d", size=tuple(float(v) for v in o.size), role="distractor")
            place = Placement(float(o.position[0]), float(o.position[1]), float(o.yaw))
            clearances.append(hand_clearance(block, place, tp, tp, executed, tuple(half_extent)))
        rows.append(
            {
                "slot": slot,
                "closing_heading": c.closing_heading,
                "executed_heading": executed,
                "wrist_turn": executed - float(pre.eef_yaw),
                "is_baseline": c is baseline,
                "action_id": spec.action_id,
                "c_grasp_mm": 1000 * min(clearances) if clearances else None,
            }
        )
    return rows


def block_names(count: int) -> list[str]:
    return [b.name for b in planning.scene_for(count).blocks]


def ragged_bytes(observations: list[tuple[str, PreActionObservation]]) -> bytes:
    """The shared ragged object-array representation (dataset.storage), in root order."""
    from robot_uncertainty.dataset.storage import _ragged

    return npz_bytes(_ragged([(rid, to_arrays(pre)) for rid, pre in observations]))


def ragged_observations(data: bytes) -> list[tuple[str, PreActionObservation]]:
    """Strict inverse of ragged_bytes through the shared codec (from_arrays)."""
    arrays = load_npz(data)
    per_root = {k for k in NPZ_KEYS if not k.startswith("object_")}
    want = {"root_id", "object_offset", *NPZ_KEYS}
    if set(arrays) != want:
        raise PlanningError(f"observation arrays {sorted(arrays)} are not {sorted(want)}")
    ids, offsets = arrays["root_id"], arrays["object_offset"]
    n = len(ids)
    if (
        offsets.dtype.str != "<i8"
        or offsets.shape != (n + 1,)
        or offsets[0] != 0
        or np.any(np.diff(offsets) < 1)
        or offsets[-1] != len(arrays["object_name"])
    ):
        raise PlanningError("object_offset does not partition the object rows")
    for k in per_root:
        if arrays[k].shape[:1] != (n,):
            raise PlanningError(f"{k} is not one row per root")
    out = []
    for i in range(n):
        lo, hi = int(offsets[i]), int(offsets[i + 1])
        part = {k: arrays[k][lo:hi] for k in NPZ_KEYS if k.startswith("object_")}
        part.update({k: arrays[k][i : i + 1].reshape(arrays[k].shape[1:]) for k in per_root})
        out.append((str(ids[i]), from_arrays(part)))
    return out


def witness_problems(pre: PreActionObservation, snapshot, count: int) -> list[str]:
    from robot_uncertainty.dataset.evidence import witness_mismatches

    return witness_mismatches(pre, snapshot.witness, block_names(count))


# --- selections and the stage -----------------------------------------------------------------


def assign_selections(spec: DevSpec, roots: list[dict]) -> None:
    """Exact split quotas per count by salted family ranking, frozen nested training-subset
    ranks, audit roots per (split, count) cell and repeat roots among them. Reads only
    identifiers (never geometry or outcomes); each purpose has its own hash namespace."""
    rank = planning.selection_hash
    for count in spec.counts:
        here = [r for r in roots if r["count"] == count]
        if len(here) != spec.quota():
            raise PlanningError(f"D={count}: {len(here)} roots, not the quota {spec.quota()}")
        ordered = sorted(here, key=lambda r: (rank(spec, "split", r["family_id"]), r["root_id"]))
        start = 0
        for split, n in spec.splits:
            for k, r in enumerate(ordered[start : start + n]):
                r["split"], r["split_rank"] = split, k
            start += n
        training = [r for r in here if r["split"] == "training"]
        subset = sorted(
            training, key=lambda r: (rank(spec, "training-subset", r["family_id"]), r["root_id"])
        )
        for r in here:
            r["subset_rank"] = None
        for k, r in enumerate(subset):
            r["subset_rank"] = k
        for split, _ in spec.splits:
            cell = [r for r in here if r["split"] == split]
            audit = sorted(cell, key=lambda r: (rank(spec, "audit", r["root_id"]), r["root_id"]))
            chosen = audit[: spec.audit_per_cell]
            for r in cell:
                r["audit"], r["repeat"] = False, False
            for r in chosen:
                r["audit"] = True
            if split in spec.repeat_splits:
                rep = sorted(
                    chosen, key=lambda r: (rank(spec, "repeat", r["root_id"]), r["root_id"])
                )
                for r in rep[: spec.repeat_per_cell]:
                    r["repeat"] = True


def stage_definition(roots: list[dict]) -> dict:
    """The development stage: one stochastic draw (rollout 0) of both actions per root, no
    references, the audit rollout on audit roots and the predetermined repeats (both
    actions, reversed order, at the end of the root's shard)."""
    return {
        "stage": STAGE,
        "roots": [
            {
                "root_id": r["root_id"],
                "rollouts": [ROLLOUT, ROLLOUT + 1],
                "references": False,
                "audit_rollout": ROLLOUT if r["audit"] else None,
            }
            for r in roots
        ],
        "repeats": [
            {"count": r["count"], "root_id": r["root_id"], "rollout": ROLLOUT, "order": [1, 0]}
            for r in roots
            if r["repeat"]
        ],
    }


def planned_draw(spec: DevSpec, rid: str) -> dict:
    p = planning.draw(spec, rid, ROLLOUT)
    return {
        "rollout": ROLLOUT,
        "perturbation_id": p.perturbation_id,
        "dx": p.dx,
        "dy": p.dy,
        "dyaw": p.dyaw,
        "seed_key": list(planning.seed_key(spec, rid, ROLLOUT)),
    }


def scene_id(count: int, layout: dict) -> str:
    return planning.sha256_bytes(planning.canonical_json({"count": count, "layout": layout}))


# --- planning -----------------------------------------------------------------------------------


def _base_pose(env) -> tuple[np.ndarray, np.ndarray]:
    body = env.robots[0].robot_model.root_body
    return (
        np.array(env.sim.data.get_body_xpos(body), dtype=np.float64),
        np.array(env.sim.data.get_body_xmat(body), dtype=np.float64).reshape(3, 3),
    )


def build_plan(spec: DevSpec, geometry: dict, log=print) -> tuple[dict, dict, bytes, dict]:
    """(plan, snapshot payloads by root_id, ragged observation bytes, planning metadata).
    Builds every admitted root's R3 decision state and observation; reads no outcome."""
    from robot_uncertainty.sim import decision

    started = time.perf_counter()
    snapshots: dict[str, bytes] = {}
    admitted: dict[str, dict] = {}
    observations: dict[str, PreActionObservation] = {}
    refusals: list[dict] = []
    state = {"env": None, "count": None, "builds": {}, "admission_seconds": 0.0}

    def admit(count: int, p: dict, rid: str) -> bool:
        t0 = time.perf_counter()
        if state["env"] is None or state["count"] != count:
            if state["env"] is not None:
                state["env"].close()
            state["env"] = planning.make_env(count, p["layout"])
            state["count"] = count
            state["builds"][str(count)] = time.perf_counter() - t0
        env = state["env"]
        config = planning.scene_for(count)
        poses = decision.layout_object_poses(
            config, {n: Placement(*v) for n, v in p["layout"].items()}
        )
        try:
            snapshot = decision.prepare_decision(
                env, object_poses=poses, lineage=decision.DecisionLineage(label=rid)
            )
        except decision.InadmissibleDecision as error:
            refusals.append(
                {
                    "root_id": rid,
                    "count": count,
                    "index": p["index"],
                    "problems": list(error.problems),
                }
            )
            log(f"inadmissible {rid}: {list(error.problems)}")
            state["admission_seconds"] += time.perf_counter() - t0
            return False
        pre = from_observation(env.observe(), *_base_pose(env), planning.TASK)
        restored = decision.restore_decision(env, snapshot)
        again = from_observation(restored, *_base_pose(env), planning.TASK)
        changed = differences(pre, again)
        if changed:
            raise PlanningError(f"{rid}: the restored observation differs in {changed}")
        unwitnessed = witness_problems(pre, snapshot, count)
        if unwitnessed:
            raise PlanningError(
                f"{rid}: the observation disagrees with the R3 witness: {unwitnessed}"
            )
        actions, observed = planning.nominal_actions(env, snapshot, p["layout"])
        derived = actions_from_observation(pre, observed["hand_half_extent"])
        if planning.canonical_json(derived) != planning.canonical_json(actions):
            raise PlanningError(f"{rid}: the stored observation does not give the nominal actions")
        payload = decision.encode_snapshot(snapshot)
        snapshots[rid] = payload
        observations[rid] = pre
        admitted[rid] = {
            "root_id": rid,
            "family_id": rid,  # one canonical decision per family
            "scene_id": scene_id(count, p["layout"]),
            "count": count,
            "component": spec.component,
            "index": p["index"],
            "layout": p["layout"],
            "proposal": {"target_tries": p["target_tries"], "draws": p["draws"]},
            "geometry": planning.layout_descriptors(p["layout"]),
            "snapshot": {
                "file": f"snapshots/{rid}.snapshot",
                "sha256": planning.sha256_bytes(payload),
                "bytes": len(payload),
                "snapshot_id": snapshot.snapshot_id,
                "state_id": snapshot.state_id,
                "compatibility_id": snapshot.compatibility_id,
            },
            "observed": observed,
            "actions": actions,
            "observation": {"digest": observation_digest(pre)},
        }
        state["admission_seconds"] += time.perf_counter() - t0
        log(f"admitted {rid}")
        return True

    walk_rows = list(geometry_walk(spec, predecessor_index_rows(geometry), admit))
    if state["env"] is not None:
        state["env"].close()
    plan = assemble_plan(spec, geometry, walk_rows, admitted, refusals)
    obs_bytes = ragged_bytes([(r["root_id"], observations[r["root_id"]]) for r in plan["roots"]])
    plan["observations"] = {"file": OBSERVATIONS_FILE, "sha256": planning.sha256_bytes(obs_bytes)}
    meta = {
        "seconds": time.perf_counter() - started,
        "admission_seconds": state["admission_seconds"],
        "env_build_seconds": state["builds"],
        "proposals": len(walk_rows),
        "admitted": len(plan["roots"]),
    }
    return plan, snapshots, obs_bytes, meta


def assemble_plan(spec, geometry, walk_rows, admitted: dict, refusals: list[dict]) -> dict:
    """The deterministic plan from the walk, the admitted roots and the refusals (shared by
    planning and verification)."""
    accounting: dict[int, dict] = {}
    exclusions = []
    order = []
    for count, p, reason, duplicate_of in walk_rows:
        a = accounting.setdefault(count, {"count": count, "quota": spec.quota(), "reasons": {}})
        a["reasons"][reason] = a["reasons"].get(reason, 0) + 1
        if duplicate_of is not None:
            exclusions.append(
                {
                    "count": count,
                    "index": p["index"],
                    "reason": reason,
                    "duplicate_of": duplicate_of,
                }
            )
        if reason == "accepted":
            order.append(root_id(spec, count, p["index"]))
    for a in accounting.values():
        a["reasons"] = dict(sorted(a["reasons"].items()))
        a["proposals"] = sum(a["reasons"].values())
        a["admitted"] = a["reasons"].get("accepted", 0)
        a["acceptance"] = a["admitted"] / a["proposals"]
    roots = [admitted[rid] for rid in order]
    positions: dict[int, int] = {}
    for r in roots:
        r["position"] = positions.get(r["count"], 0)
        positions[r["count"]] = r["position"] + 1
    assign_selections(spec, roots)
    for i, r in enumerate(roots):
        r["observation"]["row"] = i
        r["perturbations"] = [planned_draw(spec, r["root_id"])]
    compat: dict[str, str] = {}
    for r in roots:
        cid = compat.setdefault(str(r["count"]), r["snapshot"]["compatibility_id"])
        if cid != r["snapshot"]["compatibility_id"]:
            raise PlanningError(f"D={r['count']}: roots with different compatibility ids")
    return {
        "plan_kind": PLAN_KIND,
        "dev_plan_version": DEV_PLAN_VERSION,
        "schema": SCHEMA,
        "spec": spec.as_json(),
        "physical": physical_configuration(spec),
        "compatibility_ids": compat,
        "evaluation_id": physical_configuration(spec)["evaluation_id"],
        "predecessors": [
            {k: s[k] for k in ("name", "format", "sha256")} | {"layouts": len(s["layouts"])}
            for s in geometry["predecessors"]
        ],
        "predecessor_geometry_sha256": planning.sha256_bytes(planning.canonical_json(geometry)),
        "roots": roots,
        "inadmissible": sorted(refusals, key=lambda x: x["root_id"]),
        "exclusions": exclusions,
        "accounting": [accounting[c] for c in sorted(accounting)],
        "stage": stage_definition(roots),
    }


# --- the frozen plan on disk ------------------------------------------------------------------


def write_plan(out: Path, spec: DevSpec, predecessor_paths: dict[str, Path], log=print) -> str:
    """Plan into a new directory and freeze it (read-only files, SHA256SUMS). Returns the
    plan's sha256. Refuses an existing plan."""
    from robot_uncertainty.sim import replay

    out = Path(out)
    if (out / "plan.json").exists() or (out.exists() and any(out.iterdir())):
        raise PlanningError(f"{out} is not empty: plan into a new directory")
    geometry = load_predecessors(spec, predecessor_paths)
    out.mkdir(parents=True, exist_ok=True)
    plan, snapshots, obs_bytes, meta = build_plan(spec, geometry, log=log)
    (out / "snapshots").mkdir()
    for rid, payload in snapshots.items():
        (out / "snapshots" / f"{rid}.snapshot").write_bytes(payload)
    (out / PREDECESSOR_FILE).write_bytes(planning.canonical_json(geometry))
    (out / OBSERVATIONS_FILE).write_bytes(obs_bytes)
    data = planning.canonical_json(plan)
    (out / "plan.json").write_bytes(data)
    identity = replay.execution_identity(plan["roots"][0]["snapshot"]["compatibility_id"])
    meta.update(
        plan_sha256=planning.sha256_bytes(data),
        predecessor_files={k: str(v) for k, v in sorted(predecessor_paths.items())},
        implementation_id=identity.implementation_id,
        identity_status=identity.status,
        identity_problems=list(identity.problems),
        git_commit=identity.git_commit,
        threads={k: os.environ.get(k) for k in replay.THREAD_VARIABLES},
    )
    (out / "planning_meta.json").write_bytes(planning.canonical_json(meta))
    files = ["plan.json", "planning_meta.json", PREDECESSOR_FILE, OBSERVATIONS_FILE] + sorted(
        f"snapshots/{p.name}" for p in (out / "snapshots").iterdir()
    )
    (out / "SHA256SUMS").write_text(
        "".join(f"{planning.sha256_bytes((out / f).read_bytes())}  {f}\n" for f in files)
    )
    for f in files + ["SHA256SUMS"]:
        os.chmod(out / f, 0o444)
    return meta["plan_sha256"]


def is_dev_plan(plan: dict) -> bool:
    return plan.get("plan_kind") == PLAN_KIND


def verify_plan(plan_dir: Path, rebuild: int = 0, log=print) -> tuple[dict, str]:
    """Check a frozen development plan completely without executing an action: checksums
    and inventory; the spec, physical configuration and schema being the code's; the
    predecessor geometry being the declared files' (by hash); the whole geometry walk,
    accounting, exclusions and refusals re-derived from the generator; every snapshot
    decoded with its ids and lineage; every stored observation decoded through the shared
    codec, equal to its digest and to its snapshot's R3 witness, and giving exactly the
    planned nominal actions; every perturbation re-drawn; the selections and the stage
    recomputed. rebuild > 0 also rebuilds the first `rebuild` roots of every count with R3
    and requires byte-identical snapshots and observations (simulator). Returns (plan,
    plan_sha256)."""
    from robot_uncertainty.sim import decision

    plan_dir = Path(plan_dir)
    # as the evidence validators do: a real directory, no symlinked or special entry
    if os.path.islink(plan_dir) or not plan_dir.is_dir():
        raise planning.PlanError(f"{plan_dir} is not a real plan directory")
    files, unsafe = list_files(plan_dir)
    if unsafe:
        raise planning.PlanError(f"unsafe plan entries (symlinks or special files): {unsafe[:10]}")
    sums = (plan_dir / "SHA256SUMS").read_text().splitlines()
    listed = {}
    for line in sums:
        digest, name = line.split("  ", 1)
        listed[name] = digest
    present = set(files)
    if present != set(listed) | {"SHA256SUMS"}:
        raise planning.PlanError(
            f"the plan inventory differs: {sorted(present ^ (set(listed) | {'SHA256SUMS'}))[:10]}"
        )
    bad = [n for n, d in listed.items() if planning.sha256_bytes((plan_dir / n).read_bytes()) != d]
    if bad:
        raise planning.PlanError(f"the plan does not verify: checksum {bad[:10]}")
    plan, plan_sha = planning.load_plan(plan_dir)
    if not is_dev_plan(plan) or plan.get("dev_plan_version") != DEV_PLAN_VERSION:
        raise planning.PlanError("not a development plan of this version")
    if plan.get("schema") != SCHEMA:
        raise planning.PlanError(f"schema {plan.get('schema')!r} is not {SCHEMA}")
    spec = SPECS.get(plan["spec"]["study"])
    if spec is None or spec.as_json() != plan["spec"]:
        raise planning.PlanError("the plan's development spec is not this code's")
    if plan["physical"] != physical_configuration(spec):
        raise planning.PlanError("the plan's physical configuration is not this code's")
    geometry_bytes = (plan_dir / PREDECESSOR_FILE).read_bytes()
    geometry = json.loads(geometry_bytes)
    if planning.sha256_bytes(geometry_bytes) != plan["predecessor_geometry_sha256"]:
        raise planning.PlanError("predecessor_geometry.json is not the plan's")
    declared = [list(x) for x in spec.predecessors]
    if [[s["name"], s["format"], s["sha256"]] for s in geometry["predecessors"]] != declared:
        raise planning.PlanError("the frozen predecessor geometry is not the declared sources")
    refused: dict[int, set[int]] = {}
    for x in plan["inadmissible"]:
        refused.setdefault(x["count"], set()).add(x["index"])
    by_id = {r["root_id"]: r for r in plan["roots"]}
    if len(by_id) != len(plan["roots"]):
        raise planning.PlanError("duplicate root ids")
    misplaced = [
        rid for rid, r in by_id.items() if r["snapshot"]["file"] != f"snapshots/{rid}.snapshot"
    ]
    if misplaced:
        raise planning.PlanError(f"snapshot files outside snapshots/<root_id>: {misplaced[:5]}")

    def admit(count, p, rid):
        if p["index"] in refused.get(count, set()):
            return False
        r = by_id.get(rid)
        if r is None or r["layout"] != p["layout"]:
            raise planning.PlanError(f"{rid}: the admitted root is not the generator's proposal")
        return True

    walk_rows = list(geometry_walk(spec, predecessor_index_rows(geometry), admit))
    admitted = {
        rid: {k: v for k, v in r.items() if k not in DERIVED_ROOT_KEYS}
        | {"observation": {"digest": r["observation"]["digest"]}}
        for rid, r in by_id.items()
    }
    again = assemble_plan(spec, geometry, walk_rows, admitted, plan["inadmissible"])
    again["observations"] = plan.get("observations")
    if planning.canonical_json(again) != planning.canonical_json(plan):
        diff = sorted(k for k in plan if again.get(k) != plan.get(k))
        raise planning.PlanError(f"the plan is not its re-derivation: {diff}")
    obs_bytes = (plan_dir / OBSERVATIONS_FILE).read_bytes()
    if planning.sha256_bytes(obs_bytes) != plan["observations"]["sha256"]:
        raise planning.PlanError("observations.npz is not the plan's")
    observations = ragged_observations(obs_bytes)
    if [rid for rid, _ in observations] != [r["root_id"] for r in plan["roots"]]:
        raise planning.PlanError("observation rows are not the roots in order")
    for (rid, pre), r in zip(observations, plan["roots"], strict=True):
        payload = (plan_dir / r["snapshot"]["file"]).read_bytes()
        snap = decision.decode_snapshot(payload)
        if (snap.snapshot_id, snap.state_id, snap.compatibility_id) != tuple(
            r["snapshot"][k] for k in ("snapshot_id", "state_id", "compatibility_id")
        ) or snap.lineage.label != rid:
            raise planning.PlanError(f"{rid}: snapshot ids or lineage")
        if observation_digest(pre) != r["observation"]["digest"]:
            raise planning.PlanError(f"{rid}: the stored observation is not the planned one")
        problems = witness_problems(pre, snap, r["count"])
        if problems:
            raise planning.PlanError(
                f"{rid}: the observation disagrees with its snapshot: {problems}"
            )
        derived = actions_from_observation(pre, r["observed"]["hand_half_extent"])
        if planning.canonical_json(derived) != planning.canonical_json(r["actions"]):
            raise planning.PlanError(f"{rid}: the observation does not give the planned actions")
    if rebuild:
        _rebuild_check(plan_dir, plan, dict(observations), rebuild, log)
    return plan, plan_sha


# Root keys assemble_plan derives (verification recomputes them).
DERIVED_ROOT_KEYS = (
    "position", "split", "split_rank", "subset_rank", "audit", "repeat", "perturbations",
)  # fmt: skip


def _rebuild_check(plan_dir: Path, plan: dict, observations: dict, per_count: int, log) -> None:
    from robot_uncertainty.sim import decision

    for count in plan["spec"]["counts"]:
        roots = [r for r in plan["roots"] if r["count"] == count][:per_count]
        env = planning.make_env(count, roots[0]["layout"])
        try:
            for r in roots:
                poses = decision.layout_object_poses(
                    planning.scene_for(count), {n: Placement(*v) for n, v in r["layout"].items()}
                )
                snap = decision.prepare_decision(
                    env, object_poses=poses, lineage=decision.DecisionLineage(label=r["root_id"])
                )
                if (
                    decision.encode_snapshot(snap)
                    != (plan_dir / r["snapshot"]["file"]).read_bytes()
                ):
                    raise planning.PlanError(f"{r['root_id']}: the rebuilt snapshot differs")
                pre = from_observation(env.observe(), *_base_pose(env), planning.TASK)
                if differences(pre, observations[r["root_id"]]):
                    raise planning.PlanError(f"{r['root_id']}: the rebuilt observation differs")
                actions, _ = planning.nominal_actions(env, snap, r["layout"])
                if planning.canonical_json(actions) != planning.canonical_json(r["actions"]):
                    raise planning.PlanError(f"{r['root_id']}: the rebuilt actions differ")
                log(f"rebuilt {r['root_id']}: snapshot, observation and actions identical")
        finally:
            env.close()
