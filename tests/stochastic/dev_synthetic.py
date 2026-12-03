"""Synthetic development datasets for simulator-free tests: a development plan built by
devplan's own assemble_plan from synthetic decision observations (no R3), real plan files
(plan.json, observations.npz), a stage-D run created and executed by run.py's own code with
scripted attempts (stochastic_synthetic.Script), and records whose identity is a real
ExecutionIdentity (replay._new_identity), so assembly, check_bundle and load run unchanged.
Substituted: plan verification (verify_any_plan), the implementation identity, R4 decoding
and comparison, _prepare/_attempt, free disk space, and the retained-record witness check
(which needs real R3 snapshots; the physical acceptance covers it)."""

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import stochastic_synthetic as S

from robot_uncertainty.dataset.observations import ObjectRow, PreActionObservation
from robot_uncertainty.sim import replay
from robot_uncertainty.stochastic import devplan, devset, validate
from robot_uncertainty.stochastic import plan as planning
from robot_uncertainty.stochastic import run as running

TEST = dataclasses.replace(
    devplan.M3_ACCEPTANCE,
    study="m3_dev_v1_synthetic_test",
    entropy_label="tests/m3 synthetic",
    root_prefix="syn",
    predecessors=(),
)
HALF = [0.052, 0.016]
REAL = replay._new_identity(
    version=replay.IDENTITY_VERSION,
    semantic_versions=replay.SEMANTIC_VERSIONS,
    sources=(("src/robot_uncertainty/sim/replay.py", "1" * 64),),
    configuration=(("pyproject.toml", "5" * 64),),
    loaded_modules=(),
    versions=(("python", "3.12.3"),),
    dependencies=(("mujoco", "3.3.0", "verified"),),
    runtime=(("OMP_NUM_THREADS", "1"),),
    git_commit="c" * 40,
    git_changes=(),
    compatibility_id="e" * 64,
    problems=(),
)
IDENT = {
    **S.IDENTITY,
    "implementation_id": REAL.implementation_id,
    "identity_id": REAL.identity_id,
    "status": REAL.status,
}


def observation(rng, count: int) -> PreActionObservation:
    objects = [
        ObjectRow(
            "target",
            "target",
            [rng.uniform(-0.1, 0.1), rng.uniform(-0.2, 0.06), 0.86],
            rng.uniform(-math.pi, math.pi),
            [0.04, 0.04, 0.08],
            False,
        )
    ]
    for i in range(count):
        objects.append(
            ObjectRow(
                f"distractor_{i}",
                "distractor",
                [rng.uniform(-0.15, 0.25), rng.uniform(-0.26, 0.25), 0.875],
                rng.uniform(-math.pi, math.pi),
                [0.05, 0.05, 0.11],
                False,
            )
        )
    return PreActionObservation(
        objects=tuple(objects),
        goal_position=[0.0, 0.18, 0.82],
        goal_radius=0.05,
        eef_position=[-0.1, 0.0, 1.0],
        eef_yaw=float(rng.uniform(1.4, 1.7)),
        gripper_width=0.08,
        joint_positions=rng.uniform(-1, 1, 7),
        robot_base_position=[-0.56, 0.0, 0.912],
        robot_base_rotation=np.eye(3),
        decision_index=0,
        targets_remaining=1,
        decisions_remaining=1,
        observation_model="exact",
    )


def build_plan(spec=TEST, seed=0) -> tuple[dict, bytes]:
    """(plan, observations.npz bytes): devplan.assemble_plan on synthetic admitted roots."""
    rng = np.random.default_rng(seed)
    walk, admitted, observations = [], {}, {}
    for count in spec.counts:
        for index in range(spec.quota()):
            pre = observation(rng, count)
            layout = {
                o.name: [float(o.position[0]), float(o.position[1]), o.yaw] for o in pre.objects
            }
            rid = devplan.root_id(spec, count, index)
            walk.append((count, {"index": index, "layout": layout}, "accepted", None))
            observations[rid] = pre
            admitted[rid] = {
                "root_id": rid,
                "family_id": rid,
                "scene_id": devplan.scene_id(count, layout),
                "count": count,
                "component": spec.component,
                "index": index,
                "layout": layout,
                "proposal": {"target_tries": 1, "draws": []},
                "geometry": {},
                "snapshot": {
                    "file": f"snapshots/{rid}.snapshot",
                    "sha256": S.h("bytes", rid),
                    "bytes": 1,
                    "snapshot_id": S.h("snapshot", rid),
                    "state_id": S.h("state", rid),
                    "compatibility_id": S.h("environment", count),
                },
                "observed": {"hand_half_extent": HALF},
                "actions": devplan.actions_from_observation(pre, HALF),
                "observation": {"digest": devplan.observation_digest(pre)},
            }
    plan = devplan.assemble_plan(spec, {"predecessors": []}, walk, admitted, [])
    data = devplan.ragged_bytes([(r["root_id"], observations[r["root_id"]]) for r in plan["roots"]])
    plan["observations"] = {
        "file": devplan.OBSERVATIONS_FILE,
        "sha256": planning.sha256_bytes(data),
    }
    return plan, data


def write_plan(tmp_path: Path, plan: dict, data: bytes, name="plan") -> Path:
    d = tmp_path / name
    d.mkdir()
    (d / "plan.json").write_bytes(planning.canonical_json(plan))
    (d / devplan.OBSERVATIONS_FILE).write_bytes(data)
    return d


def decode(payload: bytes):
    record = S.to_record(json.loads(payload))
    record.identity = REAL
    record.snapshot = None
    return record


def install(monkeypatch, plan: dict, plan_dir: Path, script):
    """Substitutions for create_run, execute, aggregate and assemble on a synthetic plan."""
    sha = planning.sha256_bytes((plan_dir / "plan.json").read_bytes())
    monkeypatch.setitem(devplan.SPECS, TEST.study, TEST)
    monkeypatch.setattr(running, "verify_any_plan", lambda d: (plan, sha))
    monkeypatch.setattr(planning, "load_plan", lambda d: (plan, sha))
    monkeypatch.setattr(running.replay, "execution_identity", lambda c: REAL)
    monkeypatch.setattr(validate, "decode", decode)
    monkeypatch.setattr(validate, "compare", S.compare)
    monkeypatch.setitem(running._W, "plan", None)

    def prepare(task):  # as run._prepare: the worker's cached plan view and stage index
        plan_view = running._plan(task)
        idx = running._W["plan"][2]
        return {
            "units": validate.root_units(plan_view, idx.by_id[task["root_id"]], idx),
            "env_build_seconds": 0.0,
        }

    monkeypatch.setattr(running, "_prepare", prepare)
    monkeypatch.setattr(running, "_attempt", script.attempt)
    monkeypatch.setattr(running, "free_bytes", lambda path: script.free)
    monkeypatch.setattr(devset, "_check_retained_witness", lambda *a: None)


def script(outcomes=None, **kw):
    return S.Script(outcomes=outcomes, ident=IDENT, **kw)


def run_to_bundle(tmp_path, monkeypatch, outcomes=None, plan=None, workers=1):
    """Plan files, a complete diagnostic stage-D run and its assembled bundle."""
    if plan is None:
        plan, data = build_plan()
    else:
        plan, data = plan
    plan_dir = write_plan(tmp_path, plan, data)
    sc = script(outcomes)
    install(monkeypatch, plan, plan_dir, sc)
    run_dir = tmp_path / "run"
    running.create_run(plan_dir, run_dir, "diagnostic", workers, stage="D")
    out = S.execute(run_dir, workers)
    assert out["complete"], out
    bundle = tmp_path / "bundle"
    devset.assemble(plan_dir, run_dir, bundle, diagnostic=True)
    return plan, plan_dir, run_dir, bundle, sc


def scaled_spec(per_count: int, base=devplan.M3_DEV, study=None):
    """m3_dev_v1's design at per_count roots per count: 70/15/15 splits, nested quarter, half
    and full training subsets, the same audits and repeats (per_count == 3000 is M3_DEV)."""
    if per_count == base.quota():
        return base
    tr, va = per_count * 70 // 100, per_count * 15 // 100
    return dataclasses.replace(
        base,
        study=study or f"m3_dev_v1_scaled_{per_count}",
        splits=(("training", tr), ("validation", va), ("calibration", per_count - tr - va)),
        training_subsets=(tr // 4, tr // 2, tr),
        diagnostic=True,
    )


def schedule_plan(spec) -> dict:
    """A development-plan-shaped dict as far as the schedule, tasks and validator need:
    the spec's roots with real selections, stage and planned draws (no observations or
    snapshots; ids are synthetic digests)."""
    roots = []
    for count in spec.counts:
        for index in range(spec.quota()):
            rid = devplan.root_id(spec, count, index)
            roots.append(
                {
                    "root_id": rid,
                    "family_id": rid,
                    "count": count,
                    "component": spec.component,
                    "index": index,
                    "snapshot": {"snapshot_id": S.h("snapshot", rid)},
                    "actions": [
                        {"slot": 0, "is_baseline": False, "action_id": S.h(rid, 0)},
                        {"slot": 1, "is_baseline": True, "action_id": S.h(rid, 1)},
                    ],
                    "perturbations": [devplan.planned_draw(spec, rid)],
                }
            )
    devplan.assign_selections(spec, roots)
    return {
        "plan_kind": devplan.PLAN_KIND,
        "spec": spec.as_json(),
        "roots": roots,
        "stage": devplan.stage_definition(roots),
    }
