"""Formal population planning, variant construction and the frozen plan (protocol sections 9 to 13).

derive() is the whole planner: a deterministic function of the specification, the predecessor
inventory and an admitter, which turns a layout into a canonical decision state. Planning uses
the simulator (SimulatorAdmitter); verification replays the frozen evidence (FrozenAdmitter) and
must reproduce the plan byte for byte, so every mask, order, conflict, eligibility decision,
selection and count is re-derived, not trusted. No model and no outcome is read.

Order (section 10.7): representative parents, calibration parents, required endpoint scenes of
every family, then the optional inference-only scenes. A scene is a family and the set of original
distractors it keeps; both actions' reductions to the same objects share one canonical scene.

A plan directory holds plan.json (what is executed), variants.json (masks, chains and the
inference-only scenes), observations.npz, predecessors.json, snapshots/, planning_meta.json and
SHA256SUMS, all read-only.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from robot_uncertainty.dataset.files import IntegrityError, list_files, read_bytes
from robot_uncertainty.formal import config, geometry, predecessors, schedule
from robot_uncertainty.formal.config import FormalSpec, Namespace
from robot_uncertainty.sim.actions import execution_heading, grasp_candidates, wrap_angle
from robot_uncertainty.sim.scene import Placement
from robot_uncertainty.stochastic import devplan
from robot_uncertainty.stochastic import plan as planning
from robot_uncertainty.stochastic.plan import PlanError

PLAN_KIND = "formal_evaluation"
FORMAL_PLAN_VERSION = 1
PLAN_FILE, VARIANTS_FILE = "plan.json", "variants.json"
OBSERVATIONS_FILE, INVENTORY_FILE = "observations.npz", "predecessors.json"
HEADING_TOLERANCE = 1e-6  # rad; a reduced scene resolves the parent's grasp to the same face


class PlanningError(RuntimeError):
    """Planning stopped explicitly: nothing is repaired, relaxed or replaced."""


def is_formal_plan(plan: dict) -> bool:
    return plan.get("plan_kind") == PLAN_KIND


# --- admission ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Admission:
    """One canonical decision state. payload is the encoded snapshot (None on replay)."""

    observation: object
    snapshot: dict
    hand_half_extent: list
    payload: bytes | None = None


@dataclass(frozen=True)
class Refusal:
    kind: str  # "inadmissible", or "fixture" in a diagnostic plan
    problems: list


class SimulatorAdmitter:
    """R3 construction, the observation, its restoration and the witness checks, as the
    development planner does them. One environment per distractor count is kept open."""

    def __init__(self) -> None:
        self.envs: dict[int, object] = {}
        self.seconds = 0.0
        self.admitted = 0

    def __call__(self, scene_id: str, count: int, layout: dict) -> Admission | Refusal:
        from robot_uncertainty.dataset.observations import differences, from_observation
        from robot_uncertainty.sim import decision
        from robot_uncertainty.sim.tabletop import hand_footprint_half_extent

        started = time.perf_counter()
        if count not in self.envs:
            self.envs[count] = planning.make_env(count, layout)
        env = self.envs[count]
        poses = decision.layout_object_poses(
            planning.scene_for(count), {n: Placement(*v) for n, v in layout.items()}
        )
        try:
            snapshot = decision.prepare_decision(
                env, object_poses=poses, lineage=decision.DecisionLineage(label=scene_id)
            )
        except decision.InadmissibleDecision as error:
            return Refusal("inadmissible", list(error.problems))
        base = devplan._base_pose(env)
        pre = from_observation(env.observe(), *base, planning.TASK)
        restored = decision.restore_decision(env, snapshot)
        changed = differences(pre, from_observation(restored, *base, planning.TASK))
        problems = devplan.witness_problems(pre, snapshot, count)
        if changed or problems:
            raise PlanningError(f"{scene_id}: restoration {changed}, witness {problems}")
        payload = decision.encode_snapshot(snapshot)
        self.seconds += time.perf_counter() - started
        self.admitted += 1
        return Admission(
            pre,
            {
                "file": f"snapshots/{scene_id}.snapshot",
                "sha256": planning.sha256_bytes(payload),
                "bytes": len(payload),
                "snapshot_id": snapshot.snapshot_id,
                "state_id": snapshot.state_id,
                "compatibility_id": snapshot.compatibility_id,
            },
            [float(v) for v in hand_footprint_half_extent(env)],
            payload,
        )

    def close(self) -> None:
        for env in self.envs.values():
            env.close()
        self.envs = {}


class FrozenAdmitter:
    """The admissions recorded in a frozen plan; anything the plan does not hold is refused as
    an integrity failure."""

    def __init__(self, plan: dict, variants: dict, observations: dict) -> None:
        self.scenes = {r["root_id"]: r for r in [*plan["roots"], *variants["scenes"]]}
        self.refusals = {r["scene_id"]: r for r in plan["refusals"]}
        self.observations = observations

    def __call__(self, scene_id: str, count: int, layout: dict) -> Admission | Refusal:
        refused = self.refusals.get(scene_id)
        if refused is not None:
            return Refusal(refused["kind"], refused["problems"])
        r = self.scenes.get(scene_id)
        if r is None or r["count"] != count or r["layout"] != layout:
            raise PlanError(f"{scene_id}: the frozen plan does not hold this scene's admission")
        return Admission(
            self.observations[scene_id], r["snapshot"], r["observed"]["hand_half_extent"]
        )


# --- actions ------------------------------------------------------------------------------------


def bound_actions(parent_actions: list[dict], observation, half_extent) -> list[dict]:
    """The parent's nominal grasps on a reduced scene: the same closing heading and action_id,
    resolved against the reduced scene's own observation. bound is False when that does not
    select the same physical face pair and wrist orientation unambiguously. The baseline
    designation stays the parent's."""
    own = {r["slot"]: r for r in devplan.actions_from_observation(observation, half_extent)}
    target = observation.object(planning.TARGET)
    out = []
    for a in parent_actions:
        closing = a["closing_heading"]
        resolved = execution_heading(closing, float(target.yaw), float(observation.eef_yaw))
        same = [
            c
            for c in grasp_candidates(target)
            if abs(wrap_angle(c.closing_heading - closing, 2 * planning.QUARTER))
            <= HEADING_TOLERANCE
        ]
        match = next(
            (r for r in own.values() if same and r["closing_heading"] == same[0].closing_heading),
            None,
        )
        out.append(
            {
                **{k: a[k] for k in ("slot", "closing_heading", "is_baseline", "action_id")},
                "executed_heading": resolved,
                "wrist_turn": resolved - float(observation.eef_yaw),
                "c_grasp_mm": None if match is None else match["c_grasp_mm"],
                "bound": bool(
                    len(same) == 1
                    and geometry.angles_agree(resolved, a["executed_heading"], HEADING_TOLERANCE)
                ),
            }
        )
    return out


# --- the physical configuration -----------------------------------------------------------------


def physical_configuration(spec: FormalSpec) -> dict:
    """devplan.physical_configuration resolved for the formal populations. Only the population
    and the perturbation namespace differ from the development dataset's."""
    counts = sorted({c for c, _ in (*spec.representative, *spec.calibration_roots)})
    adapter = SimpleNamespace(
        component=spec.component,
        counts=counts,
        sigma_xy=spec.evaluation.sigma_xy,
        sigma_yaw=spec.evaluation.sigma_yaw,
        study="<study>",
        noise_label=spec.evaluation.noise_label,
    )
    out = devplan.physical_configuration(adapter)
    out["noise"]["seed_key"] = ["<study>", spec.evaluation.noise_label, "<parent>", "rollout=<j>"]
    out["noise"]["rollouts_per_root"] = spec.rollouts
    out["noise"]["shared_by_variants"] = True
    return out


# --- derivation ---------------------------------------------------------------------------------


def _parents(spec, namespace: Namespace, quotas, role, index, admitter, state) -> list[dict]:
    seed = planning.entropy(namespace)
    out = []
    for count, quota in quotas:
        reasons: dict[str, int] = {}
        taken = i = 0
        while taken < quota:
            if i >= spec.max_proposals:
                raise PlanningError(
                    f"planning failed: {namespace.study} D={count}: {taken}/{quota} roots after "
                    f"{spec.max_proposals} proposals (quota not met; geometry unchanged)"
                )
            p = planning.propose(count, spec.component, i, seed)
            rid = f"{namespace.root_prefix}-d{count}-{i:07d}"
            reason = p["reason"]
            if reason == "accepted":
                other = index.find(p["layout"])
                if other is not None:
                    formal = other.startswith("formal:")
                    reason = "near_duplicate" if formal else "near_duplicate_predecessor"
                    state["exclusions"].append(
                        {"scene_id": rid, "count": count, "duplicate_of": other, "kind": role}
                    )
            if reason == "accepted":
                row, refusal = _admit_parent(spec, namespace, role, rid, count, p, admitter)
                if refusal is not None:
                    reason = refusal.kind
                    state["refusals"].append(_refusal(rid, count, p["layout"], role, refusal))
                else:
                    out.append(row)
                    state["admissions"][rid] = row.pop("_admission")
                    index.add(f"formal:{rid}", p["layout"], family=rid)
                    taken += 1
            reasons[reason] = reasons.get(reason, 0) + 1
            i += 1
        state["accounting"].append(
            {
                "study": namespace.study,
                "count": count,
                "quota": quota,
                "proposals": i,
                "reasons": dict(sorted(reasons.items())),
            }
        )
    return out


def _refusal(scene, count, layout, role, refusal) -> dict:
    return {
        "scene_id": scene,
        "count": count,
        "layout": layout,
        "role": role,
        "kind": refusal.kind,
        "problems": refusal.problems,
    }


def _required(spec: FormalSpec, count: int) -> int | None:
    """Removals of the physical endpoint of a representative parent, or None."""
    if count in spec.controlled_counts:
        return count - spec.reduced_count
    return spec.placebo_removed if count == spec.placebo_count else None


def _masks(spec, row: dict, observation) -> list[dict]:
    out = []
    for a in row["actions"]:
        mask = geometry.removal_mask(observation, a["executed_heading"])
        names = [d["name"] for d in mask["distractors"] if d["removable"]]
        out.append(
            {
                "parent_root_id": row["root_id"],
                "count": row["count"],
                "slot": a["slot"],
                "mask": mask,
                "mask_sha256": geometry.mask_digest(row["root_id"], a["slot"], mask),
                "order": geometry.removal_order(spec.evaluation.study, row["root_id"], names),
            }
        )
    return out


def _admit_parent(spec, namespace, role, rid, count, p, admitter):
    admission = admitter(rid, count, p["layout"])
    if isinstance(admission, Refusal):
        return None, admission
    pre = admission.observation
    row = {
        "root_id": rid,
        "parent_root_id": rid,
        "family_id": rid,
        "seed_study": namespace.study,
        "seed_root_id": rid,
        "role": role,
        "count": count,
        "parent_count": count,
        "component": spec.component,
        "index": p["index"],
        "layout": p["layout"],
        "geometry_sha256": geometry.geometry_sha256(p["layout"]),
        "removed": [],
        "original_names": {n: n for n in geometry.distractors(p["layout"])},
        "proposal": {"target_tries": p["target_tries"], "draws": p["draws"]},
        "snapshot": admission.snapshot,
        "observed": {"hand_half_extent": admission.hand_half_extent},
        "observation": {"digest": devplan.observation_digest(pre)},
        "actions": devplan.actions_from_observation(pre, admission.hand_half_extent),
    }
    need = _required(spec, count) if role == "representative" else None
    if spec.require_eligible and need is not None:
        sizes = [len(m["order"]) for m in _masks(spec, row, pre)]
        if min(sizes) < need:
            return None, Refusal("fixture", [f"removable {sizes}, required {need} for both"])
    rollouts = spec.rollouts if need is not None else 1
    row["perturbations"] = [schedule.planned_draw(namespace, rid, j) for j in range(rollouts)]
    row["_admission"] = admission
    return row, None


def derive(spec: FormalSpec, inventory: dict, admitter, log=lambda m: None) -> dict:
    """{"plan", "variants", "observations": [(scene_id, observation)], "admissions"}."""
    index = geometry.FamilyIndex()
    for key, layout in predecessors.index_rows(inventory):
        index.add(key, layout)
    state = {"accounting": [], "exclusions": [], "refusals": [], "admissions": {}}
    representative = _parents(
        spec, spec.evaluation, spec.representative, "representative", index, admitter, state
    )
    log(f"{len(representative)} representative parents")
    calibration = _parents(
        spec, spec.calibration, spec.calibration_roots, "calibration", index, admitter, state
    )
    log(f"{len(calibration)} calibration parents")

    # One mask per representative parent and action, from the stored observation; from here on
    # it is read, never recomputed.
    parents = {r["root_id"]: r for r in representative}
    candidates = [
        m
        for r in representative
        for m in _masks(spec, r, state["admissions"][r["root_id"]].observation)
    ]
    scenes: dict[str, dict] = {}

    def resolve(candidate: dict, depth: int, required: bool) -> dict:
        """The chain step of one candidate, resolving its scene once for the family."""
        parent = parents[candidate["parent_root_id"]]
        removed = candidate["order"][:depth]
        sid = geometry.scene_id(parent["root_id"], parent["layout"], removed)
        if sid not in scenes:
            scenes[sid] = _resolve_scene(parent, sid, removed, required, index, admitter, state)
        scene = scenes[sid]
        step = {
            "depth": depth,
            "count": scene["count"],
            "scene_id": sid,
            "required": required,
            "status": scene["status"],
        }
        if scene["status"] == "admitted":
            action = next(a for a in scene["bound"] if a["slot"] == candidate["slot"])
            step["action"] = {k: v for k, v in action.items() if k != "bound"}
            if not action["bound"]:
                step["status"] = "action_binding"
        return step

    for c in candidates:
        need = _required(spec, c["count"])
        c["required_depth"] = need
        c["chain"] = []
        c["endpoint"] = None
        if need is None:
            c["status"] = "not controlled"
        elif len(c["order"]) < need:
            c["status"] = "too few removable distractors"
        else:
            c["endpoint"] = resolve(c, need, True)
            ok = c["endpoint"]["status"] == "admitted"
            c["status"] = "eligible" if ok else f"endpoint {c['endpoint']['status']}"
        c["eligible"] = c["status"] == "eligible"
    endpoints = list(scenes)
    log(f"{len(endpoints)} endpoint scenes resolved")
    for c in candidates:
        if c["required_depth"] is not None:
            for depth in range(1, len(c["order"]) + 1):
                if depth == c["required_depth"]:
                    c["chain"].append(c["endpoint"])
                else:
                    c["chain"].append(resolve(c, depth, False))
    log(f"{len(scenes) - len(endpoints)} intermediate scenes resolved")

    # The eligible actions of each endpoint scene, in candidate order: an index of the decisions
    # above, which are final; both actions may share one reduced scene.
    eligible_slots: dict[str, list[int]] = {}
    for c in candidates:
        if c["eligible"]:
            eligible_slots.setdefault(c["endpoint"]["scene_id"], []).append(c["slot"])
    executed, inference_only = [], []
    for sid, scene in scenes.items():
        if scene["status"] != "admitted":
            continue
        parent = parents[scene["parent_root_id"]]
        slots = eligible_slots.get(sid, [])
        row = {k: v for k, v in scene.items() if k not in ("status", "bound")}
        row["actions"] = [
            {k: v for k, v in a.items() if k != "bound"}
            for a in scene["bound"]
            if a["slot"] in slots
        ]
        if slots:
            row["role"] = "endpoint"
            row["perturbations"] = parent["perturbations"]
            executed.append(row)
        else:
            row["role"] = "intermediate"
            inference_only.append(row)

    roots = [*representative, *calibration, *executed]
    plan = _assemble(spec, inventory, roots, candidates, inference_only, state)
    order = [*roots, *inference_only]
    variants = {
        "formal_plan_version": FORMAL_PLAN_VERSION,
        "study": spec.study,
        "candidates": candidates,
        "scenes": inference_only,
        "unresolved_scenes": [
            {k: v for k, v in s.items() if k != "bound"}
            for s in scenes.values()
            if s["status"] != "admitted"
        ],
    }
    plan["variants"] = {
        "file": VARIANTS_FILE,
        "sha256": planning.sha256_bytes(planning.canonical_json(variants)),
    }
    return {
        "plan": plan,
        "variants": variants,
        "observations": [
            (r["root_id"], state["admissions"][r["root_id"]].observation) for r in order
        ],
        "admissions": state["admissions"],
    }


def _resolve_scene(parent, sid, removed, required, index, admitter, state) -> dict:
    layout, mapping = geometry.reduced_layout(parent["layout"], removed)
    count = len(layout) - 1
    scene = {
        "root_id": sid,
        "parent_root_id": parent["root_id"],
        "family_id": parent["family_id"],
        "seed_study": parent["seed_study"],
        "seed_root_id": parent["seed_root_id"],
        "count": count,
        "parent_count": parent["count"],
        "component": parent["component"],
        "layout": layout,
        "geometry_sha256": geometry.geometry_sha256(layout),
        "removed": sorted(removed),
        "original_names": mapping,
    }
    role = "endpoint" if required else "intermediate"
    other = index.find(layout, family=parent["family_id"])
    if other is not None:
        state["exclusions"].append(
            {"scene_id": sid, "count": count, "duplicate_of": other, "kind": role}
        )
        return {**scene, "status": "conflict", "duplicate_of": other}
    admission = admitter(sid, count, layout)
    if isinstance(admission, Refusal):
        state["refusals"].append(_refusal(sid, count, layout, role, admission))
        return {**scene, "status": admission.kind}
    index.add(f"formal:{sid}", layout, family=parent["family_id"])
    state["admissions"][sid] = admission
    pre = admission.observation
    before = state["admissions"][parent["root_id"]].observation.object(planning.TARGET)
    after = pre.object(planning.TARGET)
    return {
        **scene,
        "status": "admitted",
        "snapshot": admission.snapshot,
        "observed": {
            "hand_half_extent": admission.hand_half_extent,
            # How far the settled target is from the parent's (evidence, not a criterion).
            "target_shift_m": float(max(abs(after.position - before.position))),
            "target_yaw_shift_rad": float(after.yaw - before.yaw),
        },
        "observation": {"digest": devplan.observation_digest(pre)},
        "bound": bound_actions(parent["actions"], pre, admission.hand_half_extent),
    }


def _assemble(spec, inventory, roots, candidates, inference_only, state) -> dict:
    for i, r in enumerate([*roots, *inference_only]):
        r["observation"]["row"] = i
    compat: dict[str, str] = {}
    for r in [*roots, *inference_only]:
        cid = compat.setdefault(str(r["count"]), r["snapshot"]["compatibility_id"])
        if cid != r["snapshot"]["compatibility_id"]:
            raise PlanningError(f"D={r['count']}: scenes with different compatibility ids")
    ids = [r["root_id"] for r in [*roots, *inference_only]]
    if len(set(ids)) != len(ids):
        raise PlanningError("a scene identity is repeated")
    controlled = [
        {
            "parent_root_id": c["parent_root_id"],
            "parent_count": c["count"],
            "slot": c["slot"],
            "scene_id": c["endpoint"]["scene_id"],
            "mask_sha256": c["mask_sha256"],
        }
        for c in candidates
        if c["eligible"]
    ]
    physical = physical_configuration(spec)
    built = schedule.build(spec, roots, controlled)
    plan = {
        "plan_kind": PLAN_KIND,
        "formal_plan_version": FORMAL_PLAN_VERSION,
        "configuration": config.scientific_configuration(spec),
        "spec": spec.as_json(),
        "physical": physical,
        "physical_sha256": planning.sha256_bytes(planning.canonical_json(physical)),
        "compatibility_ids": dict(sorted(compat.items())),
        "evaluation_id": physical["evaluation_id"],
        "inventory": {
            "file": INVENTORY_FILE,
            "sha256": planning.sha256_bytes(planning.canonical_json(inventory)),
            "entries": inventory["entries"],
        },
        "roots": roots,
        "controlled": controlled,
        "refusals": state["refusals"],
        "exclusions": state["exclusions"],
        "accounting": state["accounting"],
        "eligibility": schedule.eligibility(candidates),
        **built,
    }
    return plan


def seal(plan: dict) -> dict:
    """plan with plan_identity, the digest of everything else; execution identities bind it."""
    body = {k: v for k, v in plan.items() if k != "plan_identity"}
    return {**body, "plan_identity": planning.sha256_bytes(planning.canonical_json(body))}


# --- the frozen plan on disk --------------------------------------------------------------------


def write_plan(
    out: Path, spec: FormalSpec, inventory: dict, protocol: Path, admitter=None, log=print
) -> str:
    """Plan into a new, empty directory and freeze it. Returns the sha256 of plan.json. Nothing
    is executed and no outcome or model is read."""
    from robot_uncertainty.sim import replay

    config.check_protocol(protocol)
    if spec in (config.FORMAL, config.SMOKE):
        predecessors.check_complete(inventory, scientific=not spec.diagnostic)
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise PlanningError(f"{out} is not empty: plan into a new directory")
    started = time.perf_counter()
    own = admitter is None
    admitter = SimulatorAdmitter() if own else admitter
    try:
        derived = derive(spec, inventory, admitter, log)
    finally:
        if own:
            admitter.close()
    plan = derived["plan"]
    observations = devplan.ragged_bytes(derived["observations"])
    plan["observations"] = {
        "file": OBSERVATIONS_FILE,
        "sha256": planning.sha256_bytes(observations),
    }
    plan = seal(plan)
    out.mkdir(parents=True, exist_ok=True)
    (out / "snapshots").mkdir()
    held = {rid for rid, _ in derived["observations"]}
    for rid, admission in derived["admissions"].items():
        if rid in held:
            (out / "snapshots" / f"{rid}.snapshot").write_bytes(admission.payload)
    data = planning.canonical_json(plan)
    (out / INVENTORY_FILE).write_bytes(planning.canonical_json(inventory))
    (out / VARIANTS_FILE).write_bytes(planning.canonical_json(derived["variants"]))
    (out / OBSERVATIONS_FILE).write_bytes(observations)
    (out / PLAN_FILE).write_bytes(data)
    identity = replay.execution_identity(plan["roots"][0]["snapshot"]["compatibility_id"])
    meta = {
        "plan_sha256": planning.sha256_bytes(data),
        "plan_identity": plan["plan_identity"],
        "seconds": time.perf_counter() - started,
        "implementation_id": identity.implementation_id,
        "identity_status": identity.status,
        "identity_problems": list(identity.problems),
        "git_commit": identity.git_commit,
        "threads": {k: os.environ.get(k) for k in replay.THREAD_VARIABLES},
    }
    (out / "planning_meta.json").write_bytes(planning.canonical_json(meta))
    names = [PLAN_FILE, VARIANTS_FILE, OBSERVATIONS_FILE, INVENTORY_FILE, "planning_meta.json"]
    names += sorted(f"snapshots/{p.name}" for p in (out / "snapshots").iterdir())
    (out / "SHA256SUMS").write_text(
        "".join(f"{planning.sha256_bytes((out / n).read_bytes())}  {n}\n" for n in names)
    )
    for n in [*names, "SHA256SUMS"]:
        os.chmod(out / n, 0o444)
    return meta["plan_sha256"]


def check_files(plan_dir: Path) -> dict:
    """The directory holds exactly the files SHA256SUMS lists, unchanged; plan.json is returned."""
    plan_dir = Path(plan_dir)
    if os.path.islink(plan_dir) or not plan_dir.is_dir():
        raise PlanError(f"{plan_dir} is not a real plan directory")
    files, unsafe = list_files(plan_dir)
    if unsafe:
        raise PlanError(f"unsafe plan entries: {unsafe[:5]}")
    listed = {}
    for line in (plan_dir / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        listed[name] = digest
    if set(files) != {*listed, "SHA256SUMS"}:
        raise PlanError(f"the plan inventory differs: {sorted(set(files) ^ set(listed))[:5]}")
    bad = [n for n, d in listed.items() if planning.sha256_bytes(read_bytes(plan_dir / n)) != d]
    if bad:
        raise PlanError(f"the plan does not verify: checksum {bad[:5]}")
    return json.loads((plan_dir / PLAN_FILE).read_bytes())


@dataclass(frozen=True)
class LoadedPlan:
    """A frozen plan with everything bound to it."""

    plan: dict
    sha256: str
    variants: dict
    observations: dict


def load(plan_dir: Path) -> LoadedPlan:
    """The plan and its companions, each checked against the plan's digests (files only; use
    verify_plan for the complete re-derivation)."""
    plan_dir = Path(plan_dir)
    data = read_bytes(plan_dir / PLAN_FILE)
    plan = json.loads(data)
    if not is_formal_plan(plan) or plan.get("formal_plan_version") != FORMAL_PLAN_VERSION:
        raise PlanError("not a formal plan of this version")
    if seal(plan)["plan_identity"] != plan.get("plan_identity"):
        raise PlanError("plan_identity is not the plan's content")
    companions = {}
    for key in ("variants", "observations", "inventory"):
        raw = read_bytes(plan_dir / plan[key]["file"])
        if planning.sha256_bytes(raw) != plan[key]["sha256"]:
            raise PlanError(f"{plan[key]['file']} is not the plan's")
        companions[key] = raw
    return LoadedPlan(
        plan,
        planning.sha256_bytes(data),
        json.loads(companions["variants"]),
        dict(devplan.ragged_observations(companions["observations"])),
    )


def verify_plan(plan_dir: Path, log=lambda m: None) -> tuple[dict, str]:
    """Complete verification without executing an action: files and checksums, the configuration
    being this code's, every snapshot decoded and equal to its observation through the R3
    witness, and the whole plan re-derived from the generator, the inventory and the recorded
    admissions, byte for byte. Returns (plan, plan sha256)."""
    from robot_uncertainty.sim import decision

    plan_dir = Path(plan_dir)
    check_files(plan_dir)
    loaded = load(plan_dir)
    plan = loaded.plan
    try:
        spec = config.check_configuration(plan["configuration"])
    except IntegrityError as error:
        raise PlanError(str(error)) from error
    if plan["spec"] != spec.as_json():
        raise PlanError("the plan's specification is not its configuration's")
    for r in [*plan["roots"], *loaded.variants["scenes"]]:
        rid = r["root_id"]
        if r["snapshot"]["file"] != f"snapshots/{rid}.snapshot":
            raise PlanError(f"{rid}: snapshot file outside snapshots/")
        payload = read_bytes(plan_dir / r["snapshot"]["file"])
        snap = decision.decode_snapshot(payload)
        if (
            planning.sha256_bytes(payload) != r["snapshot"]["sha256"]
            or (snap.snapshot_id, snap.state_id, snap.compatibility_id)
            != tuple(r["snapshot"][k] for k in ("snapshot_id", "state_id", "compatibility_id"))
            or snap.lineage.label != rid
        ):
            raise PlanError(f"{rid}: snapshot bytes, ids or lineage")
        pre = loaded.observations.get(rid)
        if pre is None or devplan.observation_digest(pre) != r["observation"]["digest"]:
            raise PlanError(f"{rid}: the stored observation is not the planned one")
        problems = devplan.witness_problems(pre, snap, r["count"])
        if problems:
            raise PlanError(f"{rid}: the observation disagrees with its snapshot: {problems}")
    inventory = json.loads(read_bytes(plan_dir / INVENTORY_FILE))
    if spec in (config.FORMAL, config.SMOKE):  # as at creation: completeness is re-established
        try:
            predecessors.check_complete(inventory, scientific=not spec.diagnostic)
        except IntegrityError as error:
            raise PlanError(f"the plan's predecessor inventory: {error}") from error
    again = derive(spec, inventory, FrozenAdmitter(plan, loaded.variants, loaded.observations), log)
    if planning.canonical_json(again["variants"]) != planning.canonical_json(loaded.variants):
        raise PlanError("variants.json is not its re-derivation")
    again["plan"]["observations"] = plan["observations"]
    rebuilt = seal(again["plan"])
    if planning.canonical_json(rebuilt) != planning.canonical_json(plan):
        bad = sorted(k for k in rebuilt if rebuilt[k] != plan.get(k))
        raise PlanError(f"the plan is not its re-derivation: {bad}")
    if [rid for rid, _ in again["observations"]] != list(loaded.observations):
        raise PlanError("observation rows are not the scenes in order")
    return plan, loaded.sha256


def rebuild_check(plan_dir: Path, scenes: int, log=print) -> int:
    """Rebuild the first `scenes` scenes of every distractor count in the simulator and require
    byte-identical snapshots and observations."""
    loaded = load(plan_dir)
    admitter, done = SimulatorAdmitter(), 0
    seen: dict[int, int] = {}
    try:
        for r in [*loaded.plan["roots"], *loaded.variants["scenes"]]:
            if seen.get(r["count"], 0) >= scenes:
                continue
            seen[r["count"]] = seen.get(r["count"], 0) + 1
            a = admitter(r["root_id"], r["count"], r["layout"])
            if (
                isinstance(a, Refusal)
                or a.payload != read_bytes(Path(plan_dir) / r["snapshot"]["file"])
                or devplan.observation_digest(a.observation) != r["observation"]["digest"]
            ):
                raise PlanError(f"{r['root_id']}: the rebuilt scene differs")
            done += 1
            log(f"rebuilt {r['root_id']}: snapshot and observation identical")
    finally:
        admitter.close()
    return done
