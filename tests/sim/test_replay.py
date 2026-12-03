import dataclasses
import hashlib
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("robosuite")
import mujoco  # noqa: E402

from robot_uncertainty.sim import pick_place, primitives, replay  # noqa: E402
from robot_uncertainty.sim.actions import (  # noqa: E402
    GraspAction,
    grasp_candidates,
    legacy_equivalent,
)
from robot_uncertainty.sim.contacts import record_grasp  # noqa: E402
from robot_uncertainty.sim.decision import (  # noqa: E402
    CONTACT_ID_FIELDS,
    CONTACT_VALUE_FIELDS,
    DecisionLineage,
    DecisionMismatch,
    IncompatibleEnvironment,
    SnapshotError,
    decode_snapshot,
    encode_snapshot,
    layout_object_poses,
    make_decision_env,
    prepare_decision,
    read_witness,
    restore_decision,
)
from robot_uncertainty.sim.distractor_trials import beside_scene, carry_path_scenes  # noqa: E402
from robot_uncertainty.sim.outcome import OutcomeThresholds, PlacementTolerances  # noqa: E402
from robot_uncertainty.sim.pick_place import PlaceParams, StepMonitor, pick_and_place  # noqa: E402
from robot_uncertainty.sim.primitives import GRIPPER_OPEN, settle  # noqa: E402
from robot_uncertainty.sim.replay import (  # noqa: E402
    ExecutionFailed,
    IncompleteTrace,
    ReplayAction,
    ReplayError,
    compare_replays,
    decode_action,
    decode_replay,
    encode_action,
    encode_replay,
    execute_from_snapshot,
    make_action_spec,
    make_evaluation,
)
from robot_uncertainty.sim.scene import DISTRACTOR_TALL, BlockSpec, TabletopConfig  # noqa: E402
from robot_uncertainty.utils.datasets import read_rows  # noqa: E402

TARGET = "target"
WITH_DISTRACTOR = TabletopConfig(blocks=(BlockSpec("target"), DISTRACTOR_TALL))
ROOT = Path(__file__).resolve().parents[2]
FROZEN = ROOT / "data" / "validation" / "abort_termination"
M1_2_CSV = ROOT / "data" / "validation" / "pick_place_m1_2.csv"
M1_2_QPOS = Path(__file__).parent / "data" / "m1_2_reference_qpos.npz"
# MjData arrays that differ between equivalent states (see tests/sim/test_decision.py).
SOLVER_SCRATCH = {"efc_AR_rowadr", "efc_AR_rownnz", "efc_Y_rowadr", "efc_Y_rownnz"}
HOOKS = (("env", "step"), ("env", "observe"), *(("sim", n) for n in replay._SIM_HOOKS))


@pytest.fixture(scope="module")
def denv():
    env = make_decision_env(WITH_DISTRACTOR, seed=0)
    yield env
    env.close()


@pytest.fixture(scope="module")
def beside(denv):
    """The beside0 tall-distractor decision (data/validation/abort_termination/beside.csv)."""
    scene, _ = beside_scene(denv, 0, axis_candidate=0)
    poses = layout_object_poses(WITH_DISTRACTOR, scene.layout)
    return prepare_decision(denv, object_poses=poses, lineage=DecisionLineage(label="beside0"))


@pytest.fixture(scope="module")
def actions(denv, beside):
    """Candidates A (descend timeout, withdraw) and B (success) of beside0, from the
    restored observation, as the experiment chose them."""
    a, b = grasp_candidates(restore_decision(denv, beside).object(TARGET))
    return make_action_spec(target=TARGET, grasp=a), make_action_spec(target=TARGET, grasp=b)


@pytest.fixture(scope="module")
def base(denv, beside, actions):
    """The reference records of A and B, executed in that order."""
    return tuple(execute_from_snapshot(denv, beside, a) for a in actions)


@pytest.fixture(scope="module")
def carry(denv):
    """The carry8 decision and its experiment action (legacy_equivalent, explicit)."""
    scene = next(s for s in carry_path_scenes() if s.config == "carry8")
    poses = layout_object_poses(WITH_DISTRACTOR, scene.layout)
    snapshot = prepare_decision(denv, object_poses=poses, lineage=DecisionLineage(label="carry8"))
    obs = restore_decision(denv, snapshot)
    grasp = legacy_equivalent(grasp_candidates(obs.object(TARGET)), obs.eef_yaw)
    return snapshot, make_action_spec(target=TARGET, grasp=grasp)


def frozen_row(name: str, config: str, choice: str) -> dict:
    return next(
        r for r in read_rows(FROZEN / name) if r["config"] == config and r["choice"] == choice
    )


def assert_matches_frozen(record, row: dict) -> None:
    """The outcome columns the frozen abort/termination experiment recorded."""
    o = record.outcome
    assert str(o.success) == row["success"] and o.failure_reason == row["failure_reason"]
    assert str(o.y) == row["y"] and o.failure_stage == row["failure_stage"]
    assert ";".join(n for n, _ in o.flags) == row["flags"]
    assert str(o.control_steps) == row["steps"] and o.abort == row["abort"]
    assert ";".join(f"{p[0]}:{p[2]}" for p in o.phases) == row["phases"]
    withdraw = ("", "") if o.withdraw is None else tuple(str(v) for v in o.withdraw)
    assert withdraw == (row["withdraw_reached"], row["withdraw_steps"])
    assert ("open" if o.settle_gripper == GRIPPER_OPEN else "closed") == row["settle_gripper"]
    assert o.holding == row["holding"]
    assert ";".join(o.readiness_problems) == row["readiness_problems"]


def assert_uninstrumented(env) -> None:
    for owner, name in HOOKS:
        obj = env if owner == "env" else env.sim
        assert name not in vars(obj), f"{owner}.{name} is still replaced"


def data_arrays(env) -> dict:
    data = env.sim.data._data
    out = {}
    for name in dir(data):
        value = getattr(data, name, None) if not name.startswith("_") else None
        if isinstance(value, np.ndarray) and name not in SOLVER_SCRATCH:
            out[name] = value.copy()
    return out


def witness_id(env) -> str:
    from robot_uncertainty.sim import decision

    return decision._state_id(decision._witness(read_witness(env)))


def rebuild(record, **changes):
    """record with changed fields and recomputed ids (for corrupted-record tests)."""
    return replay._new_record(**{**replay._fields(record, "record_id"), **changes})


def rebuild_trace(trace, **changes):
    return replay._new_trace(**{**replay._fields(trace, "trace_id"), **changes})


def rebuild_outcome(outcome, **changes):
    return replay._new_outcome(**{**replay._fields(outcome, "outcome_id"), **changes})


def frozen(array: np.ndarray) -> np.ndarray:
    array = np.ascontiguousarray(array)
    return np.frombuffer(array.tobytes(), array.dtype).reshape(array.shape)


def fail_on_call(monkeypatch, owner, name: str, call: int) -> None:
    """Make owner.name raise on its call-th call (counted from 1)."""
    original, count = getattr(owner, name), [0]

    def failing(*args, **kwargs):
        count[0] += 1
        if count[0] == call:
            raise RuntimeError(f"injected failure in {name}")
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, failing)


# --- R4.1: action and evaluation records ------------------------------------------------------


def test_action_spec_records_exact_inputs_and_every_default() -> None:
    heading = 0.1 + 0.2  # not exactly 0.3: the bits are kept
    spec = make_action_spec(target=TARGET, grasp=GraspAction(TARGET, np.float64(heading)))
    assert (spec.grasp_mode, spec.placement_mode) == ("explicit_heading", "goal_centre")
    assert type(spec.closing_heading) is float and spec.closing_heading == heading
    assert spec.place_at is None and spec.grasp_action() == GraspAction(TARGET, heading)
    defaults = PlaceParams()
    assert spec.params == tuple(
        (f.name, getattr(defaults, f.name)) for f in dataclasses.fields(PlaceParams)
    )
    assert spec.place_params() == defaults
    # No normalisation: h + pi grips the same faces but is a different action.
    turned = make_action_spec(target=TARGET, grasp=GraspAction(TARGET, heading + np.pi))
    assert turned.action_id != spec.action_id
    nudged = make_action_spec(target=TARGET, grasp=GraspAction(TARGET, np.nextafter(heading, 1)))
    assert nudged.action_id != spec.action_id
    placed = make_action_spec(target=TARGET, grasp=GraspAction(TARGET, heading), place_at=[0, -0.1])
    assert placed.placement_mode == "explicit_xy" and placed.place_at == (0.0, -0.1)
    assert placed.action_id != spec.action_id
    slower = make_action_spec(
        target=TARGET, grasp=GraspAction(TARGET, heading), params=PlaceParams(lower_speed=0.011)
    )
    assert dict(slower.params)["lower_speed"] == 0.011 and slower.action_id != spec.action_id
    # Same inputs, same id, wherever and whenever the spec is made; no snapshot involved.
    again = make_action_spec(target=TARGET, grasp=GraspAction(TARGET, heading))
    assert again == spec and decode_action(encode_action(spec)) == spec


def test_legacy_alignment_is_a_mode_of_its_own() -> None:
    legacy = make_action_spec(target=TARGET)
    assert legacy.grasp_mode == "legacy_alignment" and legacy.closing_heading is None
    assert legacy.grasp_action() is None
    explicit = make_action_spec(target=TARGET, grasp=GraspAction(TARGET, 0.0))
    assert explicit.action_id != legacy.action_id


INVALID_ACTIONS = {
    "bool heading": dict(grasp=GraspAction(TARGET, True)),
    "nan heading": dict(grasp=GraspAction(TARGET, float("nan"))),
    "inf heading": dict(grasp=GraspAction(TARGET, float("inf"))),
    "str heading": dict(grasp=GraspAction(TARGET, "0.5")),
    "array heading": dict(grasp=GraspAction(TARGET, np.array([0.5]))),
    "other object": dict(grasp=GraspAction("distractor", 0.5)),
    "not a GraspAction": dict(grasp=(TARGET, 0.5)),
    "short place_at": dict(place_at=(0.1,)),
    "str place_at": dict(place_at="xy"),
    "nan place_at": dict(place_at=(0.1, float("nan"))),
    "bool place_at": dict(place_at=(True, 0.0)),
    "params type": dict(params={"carry_speed": 0.03}),
    "bool step count": dict(params=PlaceParams(carry_steps=True)),
    "negative step count": dict(params=PlaceParams(release_steps=-1)),
    "float step count": dict(params=PlaceParams(carry_steps=150.0)),
    "nan speed": dict(params=PlaceParams(carry_speed=float("nan"))),
    "no target": dict(target=""),
    "target type": dict(target=1),
}


@pytest.mark.parametrize("case", INVALID_ACTIONS)
def test_invalid_actions_are_rejected(case) -> None:
    kwargs = {"target": TARGET, **INVALID_ACTIONS[case]}
    with pytest.raises(ReplayError):
        make_action_spec(**kwargs)


def test_evaluation_records_every_default_and_validates() -> None:
    evaluation = make_evaluation()
    tolerances, thresholds = PlacementTolerances(), OutcomeThresholds()
    assert evaluation.placement_tolerances() == tolerances
    assert evaluation.outcome_thresholds() == thresholds
    assert all(type(v) is float for _, v in evaluation.tolerances + evaluation.thresholds)
    changed = make_evaluation(thresholds=OutcomeThresholds(disturbance_threshold=0.05))
    assert changed.evaluation_id != evaluation.evaluation_id
    for bad in (
        dict(tolerances=PlacementTolerances(max_tilt=float("nan"))),
        dict(thresholds=OutcomeThresholds(significant_tilt=True)),
        dict(tolerances=OutcomeThresholds()),
    ):
        with pytest.raises(ReplayError):
            make_evaluation(**bad)


def test_records_are_immutable_and_their_ids_are_checked() -> None:
    spec = make_action_spec(target=TARGET, grasp=GraspAction(TARGET, 0.5))
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.closing_heading = 0.6
    with pytest.raises(ReplayError, match="action_id"):
        ReplayAction(
            **{
                **replay._fields(spec, "action_id"),
                "closing_heading": 0.6,
                "action_id": spec.action_id,
            }
        )
    planted = make_action_spec(target=TARGET, grasp=GraspAction(TARGET, 0.5))
    object.__setattr__(planted, "closing_heading", 0.6)
    with pytest.raises(ReplayError, match="action_id"):
        planted.validate()


# --- R4.2: the passive trace --------------------------------------------------------------------


class Reference:
    """An independent observer, written separately from the tracer: the commands, every
    substep's time, qpos, qvel and ctrl, the state and contact digests of chosen substeps
    (contacts read one by one, the documented encoding recomputed here), and the
    observations. Installed only for an untraced execution."""

    def __init__(self, env, chosen=range(0, 10**6, 37)) -> None:
        self.env, self.chosen = env, set(chosen)
        self.commands, self.substeps, self.digests, self.observations = [], [], {}, []
        self.step2_calls = 0

    def __enter__(self):
        env, sim = self.env, self.env.sim
        model, data = sim.model._model, sim.data._data
        step, step2, observe = env.step, sim.step2, env.observe
        state = np.empty(mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_INTEGRATION))

        def ref_step(action):
            self.commands.append(np.array(action, copy=True))
            return step(action)

        def ref_step2(*args, **kwargs):
            out = step2(*args, **kwargs)
            index = self.step2_calls
            self.step2_calls += 1
            self.substeps.append(
                np.concatenate([[data.time], data.qpos, data.qvel, data.ctrl]).copy()
            )
            if index in self.chosen:
                mujoco.mj_getState(model, data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
                state_digest = hashlib.sha256(state.tobytes() + data.qacc.tobytes()).digest()
                ids, rows, force = [], [], np.zeros(6)
                for i in range(data.ncon):
                    contact = data.contact[i]
                    mujoco.mj_contactForce(model, data, i, force)
                    ids.append([int(getattr(contact, f)) for f in CONTACT_ID_FIELDS])
                    rows.append(
                        np.concatenate(
                            [np.ravel(getattr(contact, f)) for f in CONTACT_VALUE_FIELDS] + [force]
                        )
                    )
                digest = hashlib.sha256(struct.pack("<q", data.ncon))
                digest.update(np.array(ids, "<i8").tobytes())
                digest.update(np.array(rows, "<f8").tobytes())
                digest.update(struct.pack("<q", data.nefc))
                digest.update(np.array(data.efc_force[: data.nefc], "<f8").tobytes())
                self.digests[index] = (state_digest, digest.digest(), data.ncon)
            return out

        def ref_observe():
            obs = observe()
            self.observations.append(obs)
            return obs

        env.step, sim.step2, env.observe = ref_step, ref_step2, ref_observe
        return self

    def __exit__(self, *exc) -> None:
        del self.env.step, self.env.observe, self.env.sim.step2


@pytest.fixture(scope="module")
def reference(denv, beside, actions, base):
    """An untraced execution of A observed by Reference, with its final state and result."""
    restore_decision(denv, beside)
    with Reference(denv) as ref:
        result = pick_and_place(denv, TARGET, action=actions[0].grasp_action())
    return ref, result, witness_id(denv)


def test_tracing_does_not_change_the_execution(denv, beside, actions, base) -> None:
    # Untraced (only pick_and_place's own StepMonitor), then traced, from the same decision.
    restore_decision(denv, beside)
    result = pick_and_place(denv, TARGET, action=actions[1].grasp_action())
    untraced = data_arrays(denv), witness_id(denv), tuple(replay._result_leaves(result))
    record = execute_from_snapshot(denv, beside, actions[1])
    traced = data_arrays(denv)
    assert traced.keys() == untraced[0].keys()
    assert [k for k in traced if not np.array_equal(traced[k], untraced[0][k])] == []
    assert record.final_state_id == untraced[1]
    assert record.outcome.result == untraced[2]  # every deterministic result field
    assert record.outcome.control_steps == result.control_steps
    assert_uninstrumented(denv)
    assert compare_replays(record, base[1]).verdict == "identical"


def test_the_trace_agrees_with_an_independent_reference(base, reference) -> None:
    ref, result, final = reference
    trace = base[0].trace
    sub = dict(trace.substeps)
    assert np.array_equal(trace.commands, np.array(ref.commands))
    assert ref.step2_calls == trace.counter("step2_calls") == 25 * len(ref.commands)
    recorded = np.concatenate([sub["time"][:, None], sub["qpos"], sub["qvel"], sub["ctrl"]], axis=1)
    assert recorded.tobytes() == np.array(ref.substeps).tobytes()
    assert len(ref.digests) > 50 and any(n for _, _, n in ref.digests.values())
    for index, (state_digest, contact_digest, ncon) in ref.digests.items():
        assert sub["state_digest"][index].tobytes() == state_digest, index
        assert sub["contact_digest"][index].tobytes() == contact_digest, index
        assert sub["ncon"][index] == ncon
    obs = dict(trace.observations)["values"]
    assert len(obs) == len(ref.observations) == 2
    for row, o in zip(obs, ref.observations, strict=True):
        packed = [np.concatenate([b.position, [b.yaw], b.size]) for b in o.objects]
        packed += [o.goal_position, [o.goal_radius], o.eef_position, [o.eef_yaw, o.gripper_width]]
        packed += [o.joint_positions]
        assert row.tobytes() == np.concatenate(packed).tobytes()
    assert base[0].final_state_id == final
    assert base[0].outcome.result == tuple(replay._result_leaves(result))


def test_an_invasive_observer_is_detected(monkeypatch, denv, beside, actions, base) -> None:
    # An observer that forwards the live data after every control step changes what the
    # primitive reads (the lagging site_xpos) and so its next command.
    record_control = replay._Tracer._record_control

    def forwarding(self):
        record_control(self)
        mujoco.mj_forward(self.model, self.data)

    monkeypatch.setattr(replay._Tracer, "_record_control", forwarding)
    # The last forward leaves the derived state unlike the last recorded row, so the trace
    # is refused; and against the reference the commands diverge at control step 2.
    with pytest.raises(IncompleteTrace, match="after the last control step") as caught:
        execute_from_snapshot(denv, beside, actions[0])
    comparison = compare_replays(caught.value.record, base[0])
    assert comparison.verdict == "incomplete" and not comparison.approved
    assert (comparison.category, comparison.control_step) == ("commands", 2)
    # Through the MjSim instead, the forward is counted and the trace refused.
    monkeypatch.setattr(
        replay._Tracer, "_record_control", lambda self: (record_control(self), self.sim.forward())
    )
    with pytest.raises(IncompleteTrace, match="forward_calls"):
        execute_from_snapshot(denv, beside, actions[0])
    assert_uninstrumented(denv)


def test_the_trace_layout_and_counters(denv, beside, base) -> None:
    for record in base:
        trace = record.trace
        n, per = record.outcome.control_steps, trace.substeps_per_step
        assert per == replay.substeps_per_step(denv) == 25
        counters = dict(trace.counters)
        assert counters["attempted_steps"] == counters["completed_steps"] == n
        assert counters["step1_calls"] == counters["step2_calls"] == per * n
        for name in ("untracked_physics", "forward_calls", "discontinuities", "mujoco_warnings"):
            assert counters[name] == 0
        control, sub = dict(trace.control), dict(trace.substeps)
        assert np.array_equal(control["timestep"], np.arange(5, 6 + n))  # 5 settle steps
        assert np.array_equal(sub["control"], np.repeat(np.arange(1, n + 1), per))
        assert np.all(np.diff(sub["time"]) > 0) and np.all(np.diff(control["time"]) > 0)
        assert np.array_equal(control["qpos"][1:], sub["qpos"][per - 1 :: per])
        assert len(dict(trace.contacts)["pairs"]) == sub["ncon"].sum()
        # Row 0 is the restored decision state, the snapshot's boundary.
        poses = dict(record.trace.control)["qpos"][0]
        assert record.state_id == beside.state_id and poses.size == denv.sim.model.nq
        assert trace.final_boundary_matches and trace.problems() == []
        assert all(not a.flags.writeable for _, a in trace.control + trace.substeps)
        with pytest.raises(ValueError):
            control["qpos"].setflags(write=True)


def test_untracked_physics_and_discontinuities_are_detected(monkeypatch, denv, beside, actions):
    # A physics step outside env.step, and a state change between recorded substeps.
    record_control = replay._Tracer._record_control

    def stray_step2(self):
        record_control(self)
        if self.counters["completed_steps"] == 2:
            self.sim.step1()
            self.sim.step2()

    monkeypatch.setattr(replay._Tracer, "_record_control", stray_step2)
    with pytest.raises(IncompleteTrace, match="untracked_physics") as caught:
        execute_from_snapshot(denv, beside, actions[0])
    assert caught.value.record.status == "incomplete"

    def nudge(self):
        record_control(self)
        if self.counters["completed_steps"] == 2:
            mujoco.mj_step(self.model, self.data)  # bypasses every wrapper

    monkeypatch.setattr(replay._Tracer, "_record_control", nudge)
    with pytest.raises(IncompleteTrace, match="discontinuities"):
        execute_from_snapshot(denv, beside, actions[0])
    assert_uninstrumented(denv)


def test_the_tracer_composes_with_monitors_and_restores_exactly(denv, beside) -> None:
    command = np.zeros(denv.action_dim)
    command[-1] = GRIPPER_OPEN
    # Tracer outside a StepMonitor (as in pick_and_place), each substep seen once by both.
    restore_decision(denv, beside)
    tracer = replay._Tracer(denv, replay.substeps_per_step(denv))
    tracer.boundary()
    tracer.install()
    try:
        with StepMonitor(denv, TARGET) as monitor:
            for _ in range(3):
                denv.step(command)
        assert len(monitor.substep_pairs) == tracer.counters["step2_calls"] == 75
        assert tracer.counters["completed_steps"] == len(monitor.pairs) == 3
        # And around record_grasp's wrapper.
        _, samples = record_grasp(denv, TARGET)
        assert len(samples) == tracer.counters["completed_steps"] - 3
    finally:
        tracer.uninstall()
    assert_uninstrumented(denv)
    assert tracer.freeze(tracer.summary()).problems() == []
    # Tracer inside a StepMonitor: the monitor's wrappers are put back exactly.
    restore_decision(denv, beside)
    with StepMonitor(denv, TARGET) as monitor:
        outer = (vars(denv)["step"], vars(denv.sim)["step2"])
        tracer = replay._Tracer(denv, 25)
        tracer.boundary()
        tracer.install()
        denv.step(command)
        tracer.uninstall()
        assert (vars(denv)["step"], vars(denv.sim)["step2"]) == outer
        assert "observe" not in vars(denv) and "step1" not in vars(denv.sim)
        assert len(monitor.substep_pairs) == tracer.counters["step2_calls"] == 25
    assert_uninstrumented(denv)


def test_existing_instrumentation_is_refused_before_anything_runs(denv, beside, actions) -> None:
    restore_decision(denv, beside)
    before = witness_id(denv)
    denv.step = lambda action: type(denv).step(denv, action)
    try:
        with pytest.raises(IncompatibleEnvironment, match="replaced"):
            execute_from_snapshot(denv, beside, actions[0])
        assert witness_id(denv) == before
    finally:
        del denv.step


# --- R4.3: execution, outcome and provenance ----------------------------------------------------


def test_success_and_abort_records_match_the_frozen_experiment(base) -> None:
    abort, success = base
    assert abort.status == "abort" and success.status == "success"
    assert abort.outcome.abort == "timeout in descend" and abort.outcome.withdraw == (True, 15)
    assert abort.outcome.resolved_place_at is None
    # The goal centre as the primitive observed it after the grasp.
    goal = dict(success.trace.observations)["values"][1][14:16]
    assert success.outcome.resolved_place_at == tuple(goal)
    assert np.allclose(goal, WITH_DISTRACTOR.goal.center, atol=1e-12)
    assert_matches_frozen(abort, frozen_row("beside.csv", "beside0", "tall-A"))
    assert_matches_frozen(success, frozen_row("beside.csv", "beside0", "tall-B"))
    for record in base:
        assert record.error == "" and record.identity.compatibility_id == record.compatibility_id
        assert dict(record.metadata)["execution_seconds"] > 0


def test_legacy_alignment_reproduces_the_frozen_m1_2_attempt() -> None:
    reference = np.load(M1_2_QPOS)
    seed = int(reference["seeds"][0])
    row = next(r for r in read_rows(M1_2_CSV) if r["config"] == f"seed{seed}")
    env = make_decision_env(seed=0)
    try:
        snapshot = prepare_decision(env, scene_seed=seed)
        legacy = make_action_spec(target=TARGET)
        first = execute_from_snapshot(env, snapshot, legacy)
        assert first.status == "success" and first.outcome.y == 1
        assert np.array_equal(dict(first.trace.control)["qpos"][-1], reference["qpos"][0])
        assert str(first.outcome.control_steps) == row["steps"]
        second = execute_from_snapshot(env, snapshot, legacy)
        assert compare_replays(first, second).verdict == "identical"
    finally:
        env.close()


def test_a_transport_timeout_replays_across_interleaved_decisions(
    denv, beside, actions, base, carry
) -> None:
    snapshot, action = carry
    first = execute_from_snapshot(denv, snapshot, action)
    between = execute_from_snapshot(denv, beside, actions[0])
    second = execute_from_snapshot(denv, snapshot, action)
    assert first.status == "abort" and first.outcome.abort == "timeout in lower"
    assert_matches_frozen(first, frozen_row("carry.csv", "carry8", "legacy"))
    assert compare_replays(first, second).verdict == "identical"
    assert compare_replays(between, base[0]).verdict == "identical"
    assert compare_replays(first, base[0]).prerequisites == ("decision", "action")


def test_evaluation_changes_the_result_only(denv, carry) -> None:
    snapshot, action = carry
    plain = execute_from_snapshot(denv, snapshot, action)
    lenient = make_evaluation(thresholds=OutcomeThresholds(disturbance_threshold=1.0))
    relabelled = execute_from_snapshot(denv, snapshot, action, lenient)
    assert "displaced" in dict(plain.outcome.flags)
    assert "displaced" not in dict(relabelled.outcome.flags)
    comparison = compare_replays(plain, relabelled)
    assert comparison.verdict == "different_evaluation"
    assert comparison.category == "outcome" and comparison.control_step is None
    assert plain.trace.trace_id == relabelled.trace.trace_id
    # An evaluation can also refuse the start (initial_resting_face), before any command.
    strict = make_evaluation(tolerances=PlacementTolerances(max_support_gap=1e-15))
    with pytest.raises(ExecutionFailed, match="initial resting face") as caught:
        execute_from_snapshot(denv, snapshot, action, strict)
    assert caught.value.record.trace.counter("attempted_steps") == 0


def test_invalid_inputs_are_rejected_before_anything_changes(denv, beside, actions) -> None:
    restore_decision(denv, beside)
    before = witness_id(denv)
    other = make_action_spec(target="distractor", grasp=GraspAction("distractor", 0.0))
    planted = make_action_spec(target=TARGET, grasp=GraspAction(TARGET, 0.0))
    object.__setattr__(planted, "closing_heading", 0.5)
    bad_snapshot = decode_snapshot(encode_snapshot(beside))
    object.__setattr__(bad_snapshot, "target", "distractor")
    cases = [
        (TypeError, lambda: execute_from_snapshot(denv, encode_snapshot(beside), actions[0])),
        (TypeError, lambda: execute_from_snapshot(denv, beside, actions[0].grasp_action())),
        (TypeError, lambda: execute_from_snapshot(denv, beside, actions[0], OutcomeThresholds())),
        (ReplayError, lambda: execute_from_snapshot(denv, beside, other)),
        (ReplayError, lambda: execute_from_snapshot(denv, beside, planted)),
        (SnapshotError, lambda: execute_from_snapshot(denv, bad_snapshot, actions[0])),
    ]
    for error, call in cases:
        with pytest.raises(error):
            call()
        assert witness_id(denv) == before
        assert_uninstrumented(denv)


STAGES = {
    "control-step recording": (lambda: replay._Tracer, "_record_control", 3),
    "substep recording": (lambda: replay._Tracer, "_record_substep", 40),
    "observation capture": (lambda: replay._Tracer, "_record_observation", 2),
    "result construction": (lambda: replay, "_outcome_record", 1),
    "primitive execution": (lambda: primitives.OSCArm, "move_to", 3),
}


@pytest.mark.parametrize("stage", STAGES)
def test_failures_are_typed_incomplete_and_leave_no_instrumentation(
    monkeypatch, denv, beside, actions, base, stage
) -> None:
    owner, name, call = STAGES[stage]
    with monkeypatch.context() as patch:
        fail_on_call(patch, owner(), name, call)
        with pytest.raises(ExecutionFailed, match="injected failure") as caught:
            execute_from_snapshot(denv, beside, actions[1])
    record = caught.value.record
    assert record.status == "incomplete" and record.outcome is None
    assert "injected failure" in record.error and isinstance(caught.value.__cause__, RuntimeError)
    trace = record.trace
    assert trace.problems() != [] or stage == "result construction"
    assert trace.counter("completed_steps") <= trace.counter("attempted_steps")
    assert_uninstrumented(denv)
    comparison = compare_replays(record, base[1])
    assert comparison.verdict == "incomplete" and not comparison.approved
    assert compare_replays(decode_replay(encode_replay(record)), record).verdict == "incomplete"
    if stage in ("control-step recording", "primitive execution"):  # the env recovers
        assert compare_replays(execute_from_snapshot(denv, beside, actions[1]), base[1]).approved


def test_provenance_identifies_the_sources_and_its_status(base) -> None:
    identity = base[0].identity
    paths = dict(identity.sources)
    for module in ("pick_place", "primitives", "outcome", "contacts", "decision", "replay"):
        assert f"src/robot_uncertainty/sim/{module}.py" in paths
    assert set(dict(identity.loaded_modules).values()) <= set(paths)
    assert dict(identity.configuration)["pyproject.toml"] != "missing"
    assert [s for _, _, s in identity.dependencies] == ["verified"] * 3
    assert identity.status == ("modified" if identity.git_changes else "clean")
    assert identity.git_commit is not None and len(identity.git_commit) == 40
    assert base[1].identity.implementation_id == identity.implementation_id


def test_source_manifests_follow_file_contents(tmp_path) -> None:
    package = tmp_path / "src" / "pkg"
    package.mkdir(parents=True)
    (package / "a.py").write_text("x = 1\n")
    first = replay._source_manifest(package, tmp_path)
    (package / "a.py").write_text("x = 2\n")
    changed = replay._source_manifest(package, tmp_path)
    (package / "b.py").write_text("")  # an untracked file is part of the sources
    added = replay._source_manifest(package, tmp_path)
    assert first[0][0] == "src/pkg/a.py" and first != changed
    assert [p for p, _ in added] == ["src/pkg/a.py", "src/pkg/b.py"]


def test_an_implementation_change_is_a_different_implementation(base) -> None:
    identity = base[0].identity
    sources = tuple(
        (p, "0" * 64 if p.endswith("primitives.py") else h) for p, h in identity.sources
    )
    changed = replay._new_identity(
        **{
            **replay._fields(identity, "status", "implementation_id", "identity_id"),
            "sources": sources,
        }
    )
    comparison = compare_replays(base[0], rebuild(base[0], identity=changed))
    assert comparison.verdict == "different_implementation" and not comparison.approved
    assert comparison.prerequisites == ("implementation",) and comparison.control_step is None


def test_unverifiable_provenance_is_never_approved(monkeypatch, denv, beside, actions, base):
    with monkeypatch.context() as patch:
        patch.setattr(replay, "_git", lambda *args: None)
        identity = replay.execution_identity(beside.compatibility_id)
    assert identity.status == "unverifiable" and "git is unavailable" in identity.problems[0]
    comparison = compare_replays(base[0], rebuild(base[0], identity=identity))
    assert comparison.verdict == "identical" and not comparison.approved
    # Sources that change while the action runs make the record unverifiable.
    manifest, calls = replay._source_manifest, [0]

    def drifting(*args):
        calls[0] += 1
        found = manifest(*args)
        return found if calls[0] == 1 else found[:-1]

    monkeypatch.setattr(replay, "_source_manifest", drifting)
    record = execute_from_snapshot(denv, beside, actions[0])
    assert record.identity.status == "unverifiable"
    assert "the sources changed during execution" in record.identity.problems
    comparison = compare_replays(record, base[0])
    assert comparison.verdict == "identical" and not comparison.approved


# --- R4.4: records and comparison ---------------------------------------------------------------


def test_records_encode_deterministically_and_reject_tampering(base) -> None:
    payload = encode_replay(base[1])
    decoded = decode_replay(payload)
    assert encode_replay(decoded) == payload and decoded.record_id == base[1].record_id
    assert compare_replays(decoded, base[1]).approved
    header = struct.unpack_from("<Q", payload, len(replay.MAGIC))[0] + len(replay.MAGIC) + 8
    for corrupt in (
        payload[:-1],
        payload + b"\0",
        payload[: header + 100] + bytes([payload[header + 100] ^ 1]) + payload[header + 101 :],
        payload.replace(b'"status":"success"', b'"status":"failure"'),
        b"not a record",
    ):
        with pytest.raises(ReplayError):
            decode_replay(corrupt)


def test_missing_termination_or_trace_evidence_is_rejected(base) -> None:
    abort, success = base
    phases = tuple(p for p in abort.outcome.phases if p[0] != "withdraw")
    with pytest.raises(ReplayError):  # a descend timeout without its withdraw
        rebuild_outcome(abort.outcome, phases=phases, withdraw=None)
    with pytest.raises(ReplayError, match="withdraw"):  # the withdraw evidence dropped
        rebuild_outcome(abort.outcome, withdraw=None)
    with pytest.raises(ReplayError, match="withdraw"):  # a withdraw claimed for a success
        rebuild_outcome(success.outcome, withdraw=(True, 0))
    with pytest.raises(ReplayError):  # the abort reason dropped
        rebuild_outcome(abort.outcome, abort="")
    with pytest.raises(ReplayError):  # an aborted attempt labelled a success
        rebuild_outcome(abort.outcome, y=1, failure_stage="")
    with pytest.raises(ReplayError):  # step counts that do not add up
        rebuild_outcome(success.outcome, control_steps=success.outcome.control_steps + 1)
    # A substep sample removed: the trace no longer accounts for every substep.
    sub = dict(success.trace.substeps)
    keep = np.ones(len(sub["control"]), bool)
    keep[100] = False
    trimmed = tuple((n, frozen(a[keep])) for n, a in success.trace.substeps)
    pairs = np.repeat(np.arange(len(keep)), sub["ncon"])
    contacts = tuple((n, frozen(a[keep[pairs]])) for n, a in success.trace.contacts)
    trace = rebuild_trace(success.trace, substeps=trimmed, contacts=contacts)
    assert any("substeps ran" in p for p in trace.problems())
    with pytest.raises(ReplayError, match="complete trace"):
        rebuild(success, trace=trace)


def test_mismatches_are_located(base) -> None:
    record = base[1]
    trace = record.trace

    def changed(array, row, column):
        copy = np.array(array)
        flat = copy.reshape(len(copy), -1)
        flat[row, column] = np.nextafter(flat[row, column], np.inf)
        return frozen(copy)

    commands = changed(trace.commands, 40, 3)
    found = compare_replays(record, rebuild(record, trace=rebuild_trace(trace, commands=commands)))
    assert (found.verdict, found.category, found.control_step) == ("trace_mismatch", "commands", 41)
    assert found.field == "command[3]"
    substeps = tuple((n, changed(a, 1234, 5) if n == "qvel" else a) for n, a in trace.substeps)
    found = compare_replays(record, rebuild(record, trace=rebuild_trace(trace, substeps=substeps)))
    assert (found.category, found.substep, found.field) == ("substeps", 1234, "qvel[5]")
    assert found.control_step == 1234 // 25 + 1
    observations = tuple(
        (n, changed(a, 1, 0) if n == "values" else a) for n, a in trace.observations
    )
    found = compare_replays(
        record, rebuild(record, trace=rebuild_trace(trace, observations=observations))
    )
    assert (found.category, found.field) == ("observations", "values[0]")
    leaves = list(record.outcome.result)
    index = next(i for i, (p, _) in enumerate(leaves) if p == "result.max_slip")
    leaves[index] = (leaves[index][0], replay.decision._encode(1.0))
    outcome = rebuild_outcome(record.outcome, result=tuple(leaves))
    found = compare_replays(record, rebuild(record, outcome=outcome))
    assert (found.verdict, found.field) == ("outcome_mismatch", "result.max_slip")
    assert found.control_step is None


def test_repeated_execution_is_identical(denv, beside, actions, base) -> None:
    again = execute_from_snapshot(denv, beside, actions[0])
    comparison = compare_replays(base[0], again)
    assert comparison.verdict == "identical" and comparison.approved
    assert comparison.audited == (again.identity.status == "clean")
    assert comparison.differences == () and again.trace.trace_id == base[0].trace.trace_id
    assert again.record_id == base[0].record_id  # nothing but wall-clock metadata differs
    assert again.metadata != base[0].metadata


def test_replay_is_independent_of_order(denv, beside, actions, base) -> None:
    a, b = actions
    # The env has run A then B (base): B, A, B, A now gives A->B->A and B->A->B.
    for action, expected in ((b, base[1]), (a, base[0]), (b, base[1]), (a, base[0])):
        assert compare_replays(execute_from_snapshot(denv, beside, action), expected).approved


def test_replay_is_independent_of_the_environment_history(denv, beside, actions, base) -> None:
    # An env reset to another scene, then one dirtied by an unrelated manipulation.
    denv.reset(scene_seed=4)
    settle(denv)
    assert compare_replays(execute_from_snapshot(denv, beside, actions[0]), base[0]).approved
    denv.reset(scene_seed=5)
    settle(denv)
    pick_and_place(denv, TARGET)
    assert compare_replays(execute_from_snapshot(denv, beside, actions[0]), base[0]).approved
    # A fresh env with differently seeded random streams.
    fresh = make_decision_env(WITH_DISTRACTOR, seed=9)
    try:
        assert compare_replays(execute_from_snapshot(fresh, beside, actions[0]), base[0]).approved
    finally:
        fresh.close()


def test_replay_agrees_in_a_fresh_process(tmp_path, beside, actions, base) -> None:
    (tmp_path / "snapshot").write_bytes(encode_snapshot(beside))
    (tmp_path / "action").write_bytes(encode_action(actions[1]))
    script = (
        "import sys\n"
        "from pathlib import Path\n"
        "from robot_uncertainty.sim.decision import decode_snapshot, make_decision_env\n"
        "from robot_uncertainty.sim.replay import decode_action, encode_replay\n"
        "from robot_uncertainty.sim.replay import execute_from_snapshot\n"
        "from robot_uncertainty.sim.scene import DISTRACTOR_TALL, BlockSpec, TabletopConfig\n"
        "d = Path(sys.argv[1])\n"
        "config = TabletopConfig(blocks=(BlockSpec('target'), DISTRACTOR_TALL))\n"
        "env = make_decision_env(config, seed=5)\n"
        "snapshot = decode_snapshot((d / 'snapshot').read_bytes())\n"
        "action = decode_action((d / 'action').read_bytes())\n"
        "(d / 'record').write_bytes(encode_replay(execute_from_snapshot(env, snapshot, action)))\n"
    )
    child = {**os.environ, "PYTHONHASHSEED": "4321", "PYTHONDONTWRITEBYTECODE": "1"}
    subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)], env=child, check=True, capture_output=True
    )
    record = decode_replay((tmp_path / "record").read_bytes())
    comparison = compare_replays(record, base[1])
    assert comparison.verdict == "identical" and comparison.approved


# --- R4.5: deliberate defects ---------------------------------------------------------------------


def test_a_skipped_restoration_is_detected(monkeypatch, denv, beside, actions) -> None:
    execute_from_snapshot(denv, beside, actions[1])  # the env is now after a placement
    timestep = denv.timestep
    monkeypatch.setattr(replay, "restore_decision", lambda env, snapshot: env.observe())
    with pytest.raises(DecisionMismatch):
        execute_from_snapshot(denv, beside, actions[0])
    assert denv.timestep == timestep  # nothing was executed
    assert_uninstrumented(denv)


def test_changed_actions_are_different_actions(denv, beside, actions, base) -> None:
    a = actions[0]
    turned = make_action_spec(target=TARGET, grasp=GraspAction(TARGET, a.closing_heading + 1e-9))
    comparison = compare_replays(execute_from_snapshot(denv, beside, turned), base[0])
    assert comparison.verdict == "different_action" and comparison.prerequisites == ("action",)
    # actions.execution_heading re-derives the wrist yaw from the observed block yaw, so a
    # heading change within the same face pair moves nothing: only the action id differs.
    assert comparison.control_step is None and comparison.differences == ()
    # The other face pair (candidate B) diverges where the heading first acts, at the
    # pregrasp after the 10 open steps.
    comparison = compare_replays(base[1], base[0])
    assert comparison.verdict == "different_action"
    assert comparison.category == "commands" and comparison.control_step == 11
    # A parameter this attempt never reaches (it aborts before the transport): the trace is
    # the same, the action is not.
    slower = make_action_spec(
        target=TARGET, grasp=a.grasp_action(), params=PlaceParams(lower_speed=0.011)
    )
    comparison = compare_replays(execute_from_snapshot(denv, beside, slower), base[0])
    assert comparison.verdict == "different_action" and comparison.control_step is None


@pytest.mark.parametrize("extra", [1, -1])
def test_an_extra_or_missing_control_step_is_detected(
    monkeypatch, denv, beside, actions, base, extra
) -> None:
    # Only pick_and_place's own arm: R3's constructor settles through primitives.OSCArm.
    class Arm(primitives.OSCArm):
        def hold(self, name, gripper, steps):
            return super().hold(name, gripper, steps + extra if name == "settle" else steps)

    monkeypatch.setattr(pick_place, "OSCArm", Arm)
    record = execute_from_snapshot(denv, beside, actions[0])
    comparison = compare_replays(record, base[0])
    n = base[0].outcome.control_steps
    assert comparison.verdict == "trace_mismatch" and comparison.category == "commands"
    assert comparison.control_step == (n + 1 if extra > 0 else n)
    assert record.identity.implementation_id == base[0].identity.implementation_id


def test_a_recorder_missing_substeps_is_refused(monkeypatch, denv, beside, actions) -> None:
    original = replay._Tracer._record_substep

    def skipping(self):
        if self.counters["step2_calls"] != 100:
            original(self)

    monkeypatch.setattr(replay._Tracer, "_record_substep", skipping)
    with pytest.raises(IncompleteTrace, match="recorded"):
        execute_from_snapshot(denv, beside, actions[0])


def test_a_recorder_missing_contacts_is_caught_by_the_reference(
    monkeypatch, denv, beside, actions, base, reference
) -> None:
    # A consistently defective recorder (drops each substep's first contact) agrees with
    # itself, so self-comparison cannot catch it: the independent reference does.
    rows = replay._Tracer._contact_rows

    def dropping(self):
        ids, values = rows(self)
        return ids[1:], values[1:]

    monkeypatch.setattr(replay._Tracer, "_contact_rows", dropping)
    first = execute_from_snapshot(denv, beside, actions[0])
    second = execute_from_snapshot(denv, beside, actions[0])
    assert compare_replays(first, second).verdict == "identical"
    ref = reference[0]
    sub = dict(first.trace.substeps)
    wrong = [
        i
        for i, (_, digest, n) in ref.digests.items()
        if n and (sub["contact_digest"][i].tobytes() != digest or sub["ncon"][i] != n)
    ]
    assert wrong == [i for i, (_, _, n) in ref.digests.items() if n]
    comparison = compare_replays(first, base[0])  # from the restored state's contacts on
    assert comparison.verdict == "trace_mismatch" and comparison.control_step == 0
    assert comparison.field.startswith("contact_digest")


def test_changed_grasp_timeout_logic_is_detected(monkeypatch, denv, beside, actions, base):
    move_to = primitives.OSCArm.move_to

    def shorter_descend(self, name, *args, **kwargs):
        if name == "descend":
            kwargs["max_steps"] = 79
        return move_to(self, name, *args, **kwargs)

    monkeypatch.setattr(primitives.OSCArm, "move_to", shorter_descend)
    record = execute_from_snapshot(denv, beside, actions[0])
    comparison = compare_replays(record, base[0])
    assert comparison.verdict == "trace_mismatch"
    assert (comparison.category, comparison.control_step) == ("commands", 10 + 19 + 79 + 1)
    # The source manifest cannot see a runtime patch; the trace does.
    assert record.identity.implementation_id == base[0].identity.implementation_id


def test_changed_outcome_interpretation_is_detected(monkeypatch, denv, beside, actions, base):
    outcome = pick_place.outcome

    def extra_flag(evidence, thresholds=None):
        label = outcome(evidence, thresholds)
        return dataclasses.replace(label, flags={**label.flags, "unsettled": ("target",)})

    monkeypatch.setattr(pick_place, "outcome", extra_flag)
    record = execute_from_snapshot(denv, beside, actions[1])
    comparison = compare_replays(record, base[1])
    assert comparison.verdict == "outcome_mismatch" and comparison.control_step is None
    assert record.trace.trace_id == base[1].trace.trace_id
    assert record.outcome.y == base[1].outcome.y == 1


def test_instrumentation_left_behind_is_refused(monkeypatch, denv, beside, actions, base):
    with monkeypatch.context() as patch:
        patch.setattr(replay._Tracer, "uninstall", lambda self: None)
        with pytest.raises(IncompleteTrace, match="instrumentation was left"):
            execute_from_snapshot(denv, beside, actions[0])
    try:
        with pytest.raises(IncompatibleEnvironment, match="replaced"):
            restore_decision(denv, beside)
    finally:
        for owner, name in HOOKS:
            vars(denv if owner == "env" else denv.sim).pop(name, None)
    assert compare_replays(execute_from_snapshot(denv, beside, actions[0]), base[0]).approved


# --- corrective patch: K1-K5 ----------------------------------------------------------------------


def forge(obj, **changes):
    """A copy of a trace, outcome or record with changes and its own id recomputed, built
    without validation (as someone rewriting and rehashing a record would)."""
    cls = type(obj)
    new = object.__new__(cls)
    for f in dataclasses.fields(cls):
        object.__setattr__(new, f.name, changes.get(f.name, getattr(obj, f.name)))
    if cls is replay.ExecutionTrace:
        object.__setattr__(new, "trace_id", replay._trace_id(new))
    elif cls is replay.ReplayOutcome:
        fields = replay._fields(new, "outcome_id")
        object.__setattr__(new, "outcome_id", replay._content_id("outcome", fields))
    else:
        object.__setattr__(new, "record_id", replay._record_id(replay._fields(new, "record_id")))
    return new


def assert_rejected(record) -> None:
    """A forged record: invalid, never comparable, and not decodable once written."""
    with pytest.raises(ReplayError):
        record.validate()
    with pytest.raises(ReplayError):
        compare_replays(record, record)
    with pytest.raises(ReplayError):
        decode_replay(replay._encode_payload(record))


def replaced(group: tuple, name: str, array: np.ndarray) -> tuple:
    return tuple((n, frozen(array) if n == name else a) for n, a in group)


def k1_cases(trace) -> dict:
    control, sub = dict(trace.control), dict(trace.substeps)
    n = len(trace.commands)
    one_block = {"qpos": 9 + 7, "qvel": 9 + 6}  # a consistent structure, for another scene
    return {
        "commands with no columns": dict(commands=frozen(np.zeros((n, 0)))),
        "commands with six columns": dict(commands=frozen(trace.commands[:, :6])),
        "commands with eight columns": dict(
            commands=frozen(np.concatenate([trace.commands, trace.commands[:, :1]], axis=1))
        ),
        "control eef_rot of 8": dict(
            control=replaced(trace.control, "eef_rot", control["eef_rot"][:, :8])
        ),
        "control goal_pos of 4": dict(
            control=replaced(
                trace.control, "goal_pos", np.concatenate([control["goal_pos"]] * 2, axis=1)[:, :4]
            )
        ),
        "control ctrl of 8": dict(control=replaced(trace.control, "ctrl", control["ctrl"][:, :8])),
        "substep qpos unlike control qpos": dict(
            substeps=replaced(trace.substeps, "qpos", sub["qpos"][:, :-1])
        ),
        "substep qvel of 20": dict(substeps=replaced(trace.substeps, "qvel", sub["qvel"][:, :20])),
        "substep digest of 31": dict(
            substeps=replaced(trace.substeps, "state_digest", sub["state_digest"][:, :31])
        ),
        "contact pairs of 3": dict(
            contacts=replaced(
                trace.contacts,
                "pairs",
                np.concatenate([dict(trace.contacts)["pairs"]] * 2, axis=1)[:, :3],
            )
        ),
        "observation values short": dict(
            observations=replaced(
                trace.observations, "values", dict(trace.observations)["values"][:, :-1]
            )
        ),
        "unsupported qpos width everywhere": dict(
            control=replaced(trace.control, "qpos", control["qpos"][:, :22]),
            substeps=replaced(trace.substeps, "qpos", sub["qpos"][:, :22]),
        ),
        "another block count, consistently": dict(
            control=tuple(
                (k, frozen(a[:, : one_block[k]]) if k in one_block else a) for k, a in trace.control
            ),
            substeps=tuple(
                (k, frozen(a[:, : one_block[k]]) if k in one_block else a)
                for k, a in trace.substeps
            ),
        ),
        "substep of an unattempted step": dict(
            substeps=replaced(trace.substeps, "control", sub["control"] + (sub["control"] == n))
        ),
    }


K1_NAMES = (
    "commands with no columns",
    "commands with six columns",
    "commands with eight columns",
    "control eef_rot of 8",
    "control goal_pos of 4",
    "control ctrl of 8",
    "substep qpos unlike control qpos",
    "substep qvel of 20",
    "substep digest of 31",
    "contact pairs of 3",
    "observation values short",
    "unsupported qpos width everywhere",
    "another block count, consistently",
    "substep of an unattempted step",
)


@pytest.mark.parametrize("case", K1_NAMES)
def test_k1_malformed_trace_shapes_are_rejected_even_when_rehashed(base, case) -> None:
    record = base[1]
    changes = k1_cases(record.trace)[case]
    with pytest.raises(ReplayError):
        rebuild_trace(record.trace, **changes)
    assert_rejected(forge(record, trace=forge(record.trace, **changes)))


def test_k1_valid_shapes_follow_the_supported_structure(denv, base) -> None:
    for record in base:
        trace = record.trace
        widths = replay._trace_widths(len(trace.observed_objects))
        assert trace.commands.shape[1] == replay.ACTION_WIDTH == denv.action_dim == 7
        for group in ("control", "substeps", "contacts", "observations"):
            for name, array in getattr(trace, group):
                width = widths[group][name]
                assert array.shape[1:] == (() if width is None else (width,)), (group, name)
    model = denv.sim.model._model
    assert (model.nq, model.nv, model.nu) == (9 + 7 * 2, 9 + 6 * 2, 9)


def test_k1_the_tracer_refuses_an_unsupported_structure(monkeypatch, denv, beside) -> None:
    restore_decision(denv, beside)
    monkeypatch.setattr(type(denv), "action_dim", property(lambda self: 8))
    with pytest.raises(IncompatibleEnvironment, match="structure"):
        replay._Tracer(denv, 25)


@pytest.fixture(scope="module")
def zero_step(denv, beside, actions):
    """A typed incomplete record with no control step attempted (the start is refused)."""
    strict = make_evaluation(tolerances=PlacementTolerances(max_support_gap=1e-15))
    with pytest.raises(ExecutionFailed) as caught:
        execute_from_snapshot(denv, beside, actions[0], strict)
    return caught.value.record


@pytest.fixture(scope="module")
def first_step(denv, beside, actions):
    """A typed incomplete record whose first control step was attempted, not completed."""
    with pytest.MonkeyPatch.context() as patch:
        fail_on_call(patch, replay._Tracer, "_record_control", 1)
        with pytest.raises(ExecutionFailed) as caught:
            execute_from_snapshot(denv, beside, actions[0])
    return caught.value.record


def test_k2_zero_step_records_compare_as_incomplete(base, zero_step, first_step) -> None:
    assert zero_step.status == first_step.status == "incomplete"
    assert zero_step.trace.commands.shape == (0, 7)
    assert zero_step.trace.counter("attempted_steps") == 0
    assert first_step.trace.commands.shape == (1, 7)
    assert first_step.trace.counter("completed_steps") == 0
    decoded = decode_replay(encode_replay(zero_step))
    pairs = [
        (zero_step, zero_step),
        (zero_step, decoded),
        (zero_step, base[0]),
        (base[0], zero_step),
        (first_step, zero_step),
        (zero_step, first_step),
        (first_step, base[0]),
        (base[1], first_step),
    ]
    for left, right in pairs:
        comparison = compare_replays(left, right)
        assert comparison.verdict == "incomplete" and not comparison.approved
        assert not comparison.audited
    # Unequal lengths are still described. The restored rows agree; the first divergence is
    # the observation the completed run made at step 0, before its first command.
    comparison = compare_replays(zero_step, base[0])
    assert (comparison.category, comparison.control_step) == ("observations", 0)
    assert any(d.startswith("command: 0 rows vs 129") for d in comparison.differences)
    comparison = compare_replays(first_step, base[0])
    assert (comparison.category, comparison.control_step) == ("control", 1)


def phase_error(outcome, index: int, value: float, leaf: bool) -> dict:
    """Phase index's pos_error set to value, in the summary and (if leaf) the result."""
    phases = list(outcome.phases)
    name, reached, steps, _, ori = phases[index]
    phases[index] = (name, reached, steps, value, ori)
    path = f"result.phases[{index}].pos_error"
    result = tuple(
        (p, replay.decision._encode(value) if leaf and p == path else b) for p, b in outcome.result
    )
    return dict(phases=tuple(phases), result=result)


def test_k3_a_signed_zero_in_a_phase_is_never_identical(base) -> None:
    record = base[1]
    plus = rebuild(
        record, outcome=rebuild_outcome(record.outcome, **phase_error(record.outcome, 3, 0.0, True))
    )
    minus = rebuild(
        record,
        outcome=rebuild_outcome(record.outcome, **phase_error(record.outcome, 3, -0.0, True)),
    )
    comparison = compare_replays(plus, minus)
    assert comparison.verdict == "trace_mismatch" and not comparison.approved
    assert (comparison.category, comparison.field) == ("phases", "phases[3]")
    assert any("outcome_id" in d for d in comparison.differences)
    # Encoding keeps the sign.
    decoded = decode_replay(encode_replay(minus))
    assert math_copysign(decoded.outcome.phases[3][3]) == -1.0
    assert compare_replays(decoded, minus).approved
    assert compare_replays(decoded, plus).verdict == "trace_mismatch"
    # The reviewed false approval: -0.0 in the summary over a +0.0 result leaf.
    with pytest.raises(ReplayError, match=r"phases\[3\].pos_error"):
        rebuild_outcome(plus.outcome, **phase_error(plus.outcome, 3, -0.0, False))
    forged = forge(plus, outcome=forge(plus.outcome, **phase_error(plus.outcome, 3, -0.0, False)))
    assert_rejected(forged)


def math_copysign(value: float) -> float:
    return float(np.copysign(1.0, value))


CONTRADICTIONS = {
    "grasp_yaw": lambda o: dict(grasp_yaw=float(np.nextafter(o.grasp_yaw, np.inf))),
    "sim_time": lambda o: dict(sim_time=-o.sim_time),
    "settle_gripper": lambda o: dict(settle_gripper=-o.settle_gripper),
    "flags": lambda o: dict(flags=o.flags[:-1]),
    "flag value": lambda o: dict(flags=((o.flags[0][0], ("x",)), *o.flags[1:])),
    "holding": lambda o: dict(holding="held"),
    "readiness_problems": lambda o: dict(readiness_problems=("the robot touches target",)),
    "scene_problems": lambda o: dict(scene_problems=("target is off the table",)),
    "released": lambda o: dict(released=not o.released),
    "drop_phase": lambda o: dict(drop_phase="carry"),
    "phase steps": lambda o: dict(
        phases=((o.phases[0][0], o.phases[0][1], 11, *o.phases[0][3:]), *o.phases[1:]),
        control_steps=o.control_steps + 1,
    ),
}


@pytest.mark.parametrize("field", CONTRADICTIONS)
def test_k3_summaries_contradicting_the_result_are_rejected(base, field) -> None:
    record = base[0]  # the abort: it has flags, a withdraw and nonzero phase errors
    changes = CONTRADICTIONS[field](record.outcome)
    with pytest.raises(ReplayError):
        rebuild_outcome(record.outcome, **changes)
    assert_rejected(forge(record, outcome=forge(record.outcome, **changes)))


def test_k3_outcome_ids_and_destinations_are_checked(base) -> None:
    record = base[1]
    wrong_id = forge(record.outcome)
    object.__setattr__(wrong_id, "outcome_id", "0" * 64)
    with pytest.raises(ReplayError, match="outcome_id"):
        wrong_id.validate()
    # A destination the observations and the action do not give.
    moved = rebuild_outcome(record.outcome, resolved_place_at=(0.0, 0.0))
    with pytest.raises(ReplayError, match="resolved_place_at"):
        rebuild(record, outcome=moved)
    assert_rejected(forge(record, outcome=moved))


def test_k3_a_valid_outcome_difference_is_an_outcome_mismatch(base) -> None:
    record = base[1]

    def leaf(value):
        out = tuple(
            (p, replay.decision._encode(value) if p == "result.max_slip" else b)
            for p, b in record.outcome.result
        )
        return rebuild(record, outcome=rebuild_outcome(record.outcome, result=out))

    plus, minus = leaf(0.0), leaf(-0.0)
    comparison = compare_replays(plus, minus)
    assert comparison.verdict == "outcome_mismatch" and not comparison.approved
    assert comparison.field == "result.max_slip" and comparison.control_step is None
    assert compare_replays(plus, leaf(0.0)).approved


def test_k3_wall_clock_times_never_affect_identity(base, reference) -> None:
    record = base[1]
    slower = rebuild(record, metadata=(("execution_seconds", 99.0),))
    comparison = compare_replays(record, slower)
    assert comparison.verdict == "identical" and comparison.approved
    assert slower.record_id == record.record_id
    result = reference[1]
    later = dataclasses.replace(
        result,
        wall_time=result.wall_time + 5,
        grasp=dataclasses.replace(result.grasp, wall_time=9.0),
    )
    assert tuple(replay._result_leaves(later)) == tuple(replay._result_leaves(result))


def header_of(payload: bytes) -> tuple[str, bytes]:
    size = struct.unpack_from("<Q", payload, len(replay.MAGIC))[0]
    start = len(replay.MAGIC) + 8
    return payload[start : start + size].decode("ascii"), payload[start + size :]


def with_header(payload: bytes, text) -> bytes:
    _, rest = header_of(payload)
    data = text if isinstance(text, bytes) else text.encode("ascii")
    return replay.MAGIC + struct.pack("<Q", len(data)) + data + rest


def edited(payload: bytes, edit) -> bytes:
    import json

    header = json.loads(header_of(payload)[0])
    edit(header)
    return with_header(payload, json.dumps(header, sort_keys=True, separators=(",", ":")))


def set_path(header, path, value):
    obj = header
    for key in path[:-1]:
        obj = obj[key]
    obj[path[-1]] = value


def drop_path(header, path):
    obj = header
    for key in path[:-1]:
        obj = obj[key]
    del obj[path[-1]]


RECORD = ("body", "fields")
TRACE = (*RECORD, "trace", "fields")
DECODER_CASES = {
    "duplicate top-level key": lambda p: with_header(
        p, header_of(p)[0].replace("{", '{"body":{},', 1)
    ),
    "duplicate nested key": lambda p: with_header(
        p, header_of(p)[0].replace('"version":1', '"version":999,"version":1', 1)
    ),
    "arrays null": lambda p: edited(p, lambda h: set_path(h, ("arrays",), None)),
    "arrays an object": lambda p: edited(p, lambda h: set_path(h, ("arrays",), {})),
    "array entry short": lambda p: edited(p, lambda h: set_path(h, ("arrays", 0), ["<f8", [1]])),
    "array dtype": lambda p: edited(p, lambda h: set_path(h, ("arrays", 0, 0), "<f4")),
    "array shape bool": lambda p: edited(p, lambda h: set_path(h, ("arrays", 0, 1), [True, 7])),
    "array shape negative": lambda p: edited(p, lambda h: set_path(h, ("arrays", 0, 1), [-1, 7])),
    "array offset": lambda p: edited(p, lambda h: set_path(h, ("arrays", 0, 2), 8)),
    "body a list": lambda p: edited(p, lambda h: set_path(h, ("body",), [])),
    "body missing": lambda p: edited(p, lambda h: drop_path(h, ("body",))),
    "unexpected top-level field": lambda p: edited(p, lambda h: set_path(h, ("extra",), 1)),
    "record field missing": lambda p: edited(p, lambda h: drop_path(h, (*RECORD, "status"))),
    "unexpected record field": lambda p: edited(p, lambda h: set_path(h, (*RECORD, "extra"), 1)),
    "unknown record type": lambda p: edited(p, lambda h: set_path(h, ("body", "record"), "Other")),
    "record type not a name": lambda p: edited(p, lambda h: set_path(h, ("body", "record"), 3)),
    "fields a list": lambda p: edited(p, lambda h: set_path(h, (*RECORD, "trace", "fields"), [])),
    "array reference out of range": lambda p: edited(
        p, lambda h: set_path(h, (*TRACE, "commands"), {"array": 10**6})
    ),
    "array reference not an int": lambda p: edited(
        p, lambda h: set_path(h, (*TRACE, "commands"), {"array": "0"})
    ),
    "counters not pairs": lambda p: edited(p, lambda h: set_path(h, (*TRACE, "counters"), [1, 2])),
    "a string for an array": lambda p: edited(p, lambda h: set_path(h, (*TRACE, "commands"), "x")),
    "bad bytes": lambda p: edited(
        p, lambda h: set_path(h, (*RECORD, "outcome", "fields", "result", 0, 1), {"bytes": "zz"})
    ),
    "non-finite number": lambda p: with_header(
        p, header_of(p)[0].replace('"error":""', '"error":NaN', 1)
    ),
    "truncated JSON": lambda p: with_header(p, header_of(p)[0][:-5]),
    "header longer than the payload": lambda p: (
        p[: len(replay.MAGIC)] + struct.pack("<Q", len(p)) + p[len(replay.MAGIC) + 8 :]
    ),
    "truncated arrays": lambda p: p[:-8],
    "trailing bytes": lambda p: p + b"\0",
    "invalid UTF-8": lambda p: with_header(p, header_of(p)[0].encode("ascii")[:-2] + b"\xff}"),
    "no magic": lambda p: b"R3" + p[2:],
}


@pytest.mark.parametrize("case", DECODER_CASES)
def test_k4_malformed_replay_payloads_raise_replay_errors(base, case) -> None:
    payload = encode_replay(base[0])
    assert compare_replays(decode_replay(payload), base[0]).approved  # the valid round trip
    with pytest.raises(ReplayError) as caught:
        decode_replay(DECODER_CASES[case](payload))
    assert type(caught.value) is ReplayError  # not a raw TypeError, KeyError or ValueError


@pytest.mark.parametrize(
    "case",
    [
        "duplicate nested key",
        "arrays null",
        "arrays an object",
        "body a list",
        "truncated JSON",
        "trailing bytes",
        "unexpected record field",
        "invalid UTF-8",
    ],
)
def test_k4_malformed_action_payloads_raise_replay_errors(actions, case) -> None:
    payload = encode_action(actions[0])
    assert decode_action(payload) == actions[0]
    if case == "unexpected record field":
        bad = edited(payload, lambda h: set_path(h, ("body", "fields", "extra"), 1))
    else:
        bad = DECODER_CASES[case](payload)
    with pytest.raises(ReplayError) as caught:
        decode_action(bad)
    assert type(caught.value) is ReplayError


def test_k4_duplicate_action_versions_are_refused(actions) -> None:
    # The reviewed case: {"version": 999, "version": 1} decoded as version 1.
    payload = encode_action(actions[0])
    bad = with_header(
        payload, header_of(payload)[0].replace('"version":1', '"version":999,"version":1')
    )
    with pytest.raises(ReplayError, match="duplicate"):
        decode_action(bad)


def recovers(denv, beside, actions, base) -> None:
    assert_uninstrumented(denv)
    restore_decision(denv, beside)  # R3 accepts the env again
    assert compare_replays(execute_from_snapshot(denv, beside, actions[0]), base[0]).approved


def test_k5_a_trace_that_cannot_be_frozen_is_a_typed_failure(
    monkeypatch, denv, beside, actions, base
) -> None:
    def broken(self, final):
        raise RuntimeError("freeze probe")

    with monkeypatch.context() as patch:
        patch.setattr(replay._Tracer, "freeze", broken)
        with pytest.raises(ExecutionFailed, match="no valid partial record") as caught:
            execute_from_snapshot(denv, beside, actions[0])
    assert caught.value.record is None
    assert isinstance(caught.value.__cause__, RuntimeError)
    assert "freeze probe" in str(caught.value.__cause__)
    # After the primitive itself failed: its error stays the cause, nothing is retried.
    calls = []

    def counted(self, final):
        calls.append(final)
        raise RuntimeError("freeze probe")

    with monkeypatch.context() as patch:
        patch.setattr(replay._Tracer, "freeze", counted)
        fail_on_call(patch, primitives.OSCArm, "move_to", 2)
        with pytest.raises(ExecutionFailed, match="freezing the trace raised") as caught:
            execute_from_snapshot(denv, beside, actions[0])
    assert caught.value.record is None and len(calls) == 1
    assert "injected failure in move_to" in str(caught.value.__cause__)
    recovers(denv, beside, actions, base)


def test_k5_final_state_and_record_failures_keep_partial_evidence(
    monkeypatch, denv, beside, actions, base
) -> None:
    summary = replay._Tracer.summary

    def final_fails(self):
        if not self._saved and self.counters["completed_steps"]:  # after removal
            raise RuntimeError("final probe")
        return summary(self)

    with monkeypatch.context() as patch:
        patch.setattr(replay._Tracer, "summary", final_fails)
        with pytest.raises(ExecutionFailed, match="final state") as caught:
            execute_from_snapshot(denv, beside, actions[0])
    record = caught.value.record
    assert record.status == "incomplete" and record.outcome is None
    assert record.trace.counter("completed_steps") == base[0].outcome.control_steps
    assert compare_replays(record, base[0]).verdict == "incomplete"
    # The complete record cannot be built: the incomplete one still can.
    new_record = replay._new_record
    with monkeypatch.context() as patch:
        fail_on_call(patch, replay, "_new_record", 1)
        with pytest.raises(ExecutionFailed, match="finalising the record") as caught:
            execute_from_snapshot(denv, beside, actions[0])
    assert caught.value.record.status == "incomplete" and caught.value.record.outcome is None
    # Neither can be built.
    with monkeypatch.context() as patch:
        patch.setattr(
            replay, "_new_record", lambda **fields: (_ for _ in ()).throw(RuntimeError("x"))
        )
        with pytest.raises(ExecutionFailed, match="no valid partial record") as caught:
            execute_from_snapshot(denv, beside, actions[0])
    assert caught.value.record is None
    assert replay._new_record is new_record
    recovers(denv, beside, actions, base)


# --- final corrections: K1 (structure bound to the decision) and K4 (array descriptors) -----------


@pytest.fixture(scope="module")
def single():
    """The single-block M1.2 seed 1000 decision and its legacy replay (177 steps)."""
    env = make_decision_env(seed=0)
    try:
        snapshot = prepare_decision(env, scene_seed=1000)
        record = execute_from_snapshot(env, snapshot, make_action_spec(target=TARGET))
    finally:
        env.close()
    assert record.outcome.control_steps == 177
    return snapshot, record


def restructured(trace, qpos, qvel, values, observed):
    """trace with every qpos and qvel (control and substeps) and the observation values
    replaced through the given functions, and observed objects; ids recomputed. Built with
    full trace validation, so the result is internally consistent."""

    def group(fields):
        out = []
        for name, array in fields:
            if name in ("qpos", "qvel"):
                array = frozen((qpos if name == "qpos" else qvel)(array))
            out.append((name, array))
        return tuple(out)

    obs = dict(trace.observations)["values"]
    return rebuild_trace(
        trace,
        control=group(trace.control),
        substeps=group(trace.substeps),
        observations=replaced(trace.observations, "values", values(obs)),
        observed_objects=observed,
    )


def phantom_trace(trace):
    """The reviewed fabrication: a "phantom" free-joint block appended (7 qpos and 6 qvel
    columns at every sampling level, its observation values before the goal's), the goal
    observation kept, the trace rehashed."""
    k = len(trace.observed_objects)
    return restructured(
        trace,
        lambda a: np.concatenate([a, a[:, -7:]], axis=1),
        lambda a: np.concatenate([a, a[:, -6:]], axis=1),
        lambda v: np.concatenate([v[:, : 7 * k], v[:, 7 * (k - 1) : 7 * k], v[:, 7 * k :]], axis=1),
        (*trace.observed_objects, "phantom"),
    )


def test_k1_the_phantom_object_record_is_rejected(single) -> None:
    _, record = single
    fake = phantom_trace(record.trace)  # internally consistent: the trace validates
    assert dict(fake.control)["qpos"].shape == (178, 23)
    assert fake.observed_objects == ("target", "phantom")
    with pytest.raises(ReplayError, match="qpos columns"):
        rebuild(record, trace=fake)
    forged = forge(record, trace=fake)  # the original R3 ids, the record rehashed
    assert (forged.snapshot_id, forged.state_id) == (record.snapshot_id, record.state_id)
    assert_rejected(forged)


def test_k1_traces_must_name_and_order_the_decision_blocks(single, base) -> None:
    _, record = single
    same = (lambda a: a, lambda a: a, lambda v: v)
    renamed = restructured(record.trace, *same, ("other",))
    with pytest.raises(ReplayError, match="observed objects"):
        rebuild(record, trace=renamed)
    assert_rejected(forge(record, trace=renamed))
    # A two-block decision presented with the distractor left out.
    two = base[1]
    omitted = restructured(
        two.trace,
        lambda a: a[:, :16],
        lambda a: a[:, :15],
        lambda v: np.concatenate([v[:, :7], v[:, 14:]], axis=1),
        ("target",),
    )
    with pytest.raises(ReplayError, match="qpos columns"):
        rebuild(two, trace=omitted)
    assert_rejected(forge(two, trace=omitted))
    # The blocks in the other order: by name, and with their columns swapped to match.
    reordered = restructured(two.trace, *same, ("distractor", "target"))
    with pytest.raises(ReplayError, match="observed objects"):
        rebuild(two, trace=reordered)

    def swap(a, width):
        return np.concatenate(
            [a[:, :9], a[:, 9 + width : 9 + 2 * width], a[:, 9 : 9 + width], a[:, 9 + 2 * width :]],
            axis=1,
        )

    swapped = restructured(
        two.trace,
        lambda a: swap(a, 7),
        lambda a: swap(a, 6),
        lambda v: np.concatenate([v[:, 7:14], v[:, :7], v[:, 14:]], axis=1),
        ("target", "distractor"),
    )
    with pytest.raises(ReplayError, match="not the decision's state of target"):
        rebuild(two, trace=swapped)
    assert_rejected(forge(two, trace=swapped))


def test_k1_row_zero_is_the_decision_state(single) -> None:
    _, record = single
    qpos = np.array(dict(record.trace.control)["qpos"])
    qpos[0, 9] = np.nextafter(qpos[0, 9], np.inf)  # the target's x, at the decision only
    trace = rebuild_trace(record.trace, control=replaced(record.trace.control, "qpos", qpos))
    with pytest.raises(ReplayError, match="not the decision's state of target"):
        rebuild(record, trace=trace)
    assert_rejected(forge(record, trace=trace))


def test_k1_the_embedded_snapshot_must_be_the_named_decision(single, base, carry) -> None:
    record = base[1]
    other = encode_snapshot(carry[0])
    with pytest.raises(ReplayError, match="not the decision the record names"):
        rebuild(record, snapshot=other)
    assert_rejected(forge(record, snapshot=other))
    # Replacing the ids with the other decision's as well: the trace still starts elsewhere.
    claimed = dict(
        snapshot=other,
        snapshot_id=carry[0].snapshot_id,
        state_id=carry[0].state_id,
        compatibility_id=carry[0].compatibility_id,
    )
    with pytest.raises(ReplayError, match="not the decision's state"):
        rebuild(record, **claimed)
    # A single-block decision under a two-block trace.
    alone = single[0]
    with pytest.raises(ReplayError):
        rebuild(
            record,
            snapshot=encode_snapshot(alone),
            snapshot_id=alone.snapshot_id,
            state_id=alone.state_id,
        )
    # Corrupted, non-canonical or missing snapshot bytes.
    text = record.snapshot.decode("ascii")
    for bad in (
        text.replace('"target":"target"', '"target":"distractor"').encode("ascii"),
        (" " + text).encode("ascii"),
        b"",
    ):
        with pytest.raises(ReplayError, match="embedded snapshot"):
            rebuild(record, snapshot=bad)


def test_k1_genuine_records_are_bound_and_round_trip(single, beside, base) -> None:
    snapshot, record = single
    assert record.snapshot == encode_snapshot(snapshot) and base[0].snapshot == encode_snapshot(
        beside
    )
    for r in (record, *base):
        assert decode_snapshot(r.snapshot).snapshot_id == r.snapshot_id
        decoded = decode_replay(encode_replay(r))
        assert decoded.snapshot == r.snapshot
        assert compare_replays(decoded, r).approved
        rebuild(r)  # revalidates
    assert record.trace.observed_objects == ("target",)
    assert base[0].trace.observed_objects == ("target", "distractor")
    assert replay.RECORD_VERSION == 3 and replay.OUTCOME_VERSION == 2


def test_k1_records_of_the_previous_versions_are_refused(base) -> None:
    payload = encode_replay(base[0])

    def version_1(header):
        drop_path(header, (*RECORD, "perturbation"))
        drop_path(header, (*RECORD, "snapshot"))
        set_path(header, (*RECORD, "version"), 1)

    def version_2(header):  # a record of the previous layout, as written before Option C
        drop_path(header, (*RECORD, "perturbation"))
        set_path(header, (*RECORD, "version"), 2)
        drop_path(header, (*RECORD, "outcome", "fields", "nominal_grasp_yaw"))
        set_path(header, (*RECORD, "outcome", "fields", "version"), 1)

    def version_2_layout_with_version_3(header):  # the layout alone is also refused
        drop_path(header, (*RECORD, "perturbation"))

    for edit in (version_1, version_2, version_2_layout_with_version_3):
        with pytest.raises(ReplayError) as caught:
            decode_replay(edited(payload, edit))
        assert type(caught.value) is ReplayError
    # The identity names the semantic versions it ran under; earlier ones are refused.
    assert ("perturbation", 1) in base[0].identity.semantic_versions
    with pytest.raises(ReplayError, match="semantic versions"):
        replay._new_identity(
            **{
                **replay._fields(base[0].identity, "status", "implementation_id", "identity_id"),
                "semantic_versions": tuple(
                    (n, v - 1 if n in ("outcome", "record", "primitive", "outcome_rules") else v)
                    for n, v in replay.SEMANTIC_VERSIONS
                    if n != "perturbation"
                ),
            }
        )


ARRAY_DESCRIPTORS = {
    "33 dimensions (the review)": [0] * 33,
    "a 2**80 dimension (the review)": [0, 2**80],
    "rank 3": [0, 0, 0],
    "rank 0": [],
    "a product beyond int64": [2**40, 2**40],
    "a dimension beyond the payload": [0, 10**9],
    "negative": [-1, 7],
    "float": [1.5, 7],
    "bool": [True, 7],
    "a string": "[0, 7]",
}


@pytest.mark.parametrize("case", ARRAY_DESCRIPTORS)
def test_k4_bad_array_shapes_are_replay_errors(base, case) -> None:
    payload = encode_replay(base[0])
    bad = edited(payload, lambda h: set_path(h, ("arrays", 0, 1), ARRAY_DESCRIPTORS[case]))
    with pytest.raises(ReplayError) as caught:
        decode_replay(bad)
    assert type(caught.value) is ReplayError


@pytest.mark.parametrize("dtype", ["<c16", "|O", "<f4", ">f8", "", 8])
def test_k4_bad_array_dtypes_are_replay_errors(base, dtype) -> None:
    bad = edited(encode_replay(base[0]), lambda h: set_path(h, ("arrays", 0, 0), dtype))
    with pytest.raises(ReplayError) as caught:
        decode_replay(bad)
    assert type(caught.value) is ReplayError


def test_k4_valid_empty_and_full_rank_arrays_round_trip(base, zero_step, actions) -> None:
    for record in (zero_step, *base):  # (0, 7) commands, empty contact rows, 1-D and 2-D
        payload = encode_replay(record)
        assert encode_replay(decode_replay(payload)) == payload
    assert zero_step.trace.commands.shape == (0, 7)
    assert decode_action(encode_action(actions[0])) == actions[0]


# --- Option C: the perturbation contract --------------------------------------------------

from robot_uncertainty.sim import perturbation as perturbation_module  # noqa: E402
from robot_uncertainty.sim.actions import execution_heading  # noqa: E402
from robot_uncertainty.sim.perturbation import (  # noqa: E402
    manual_perturbation,
    sample_perturbation,
    zero_perturbation,
)
from robot_uncertainty.sim.primitives import heading, top_down_rotation  # noqa: E402
from robot_uncertainty.sim.scene import Placement  # noqa: E402


def f8(value) -> bytes:
    return struct.pack("<d", value)


def leaf(record, path: str):
    """A float or bool result leaf of a complete record, decoded (R3 _encode)."""
    raw = dict(record.outcome.result)[path]
    if raw[:1] == b"D":
        return struct.unpack("<d", raw[1:9])[0]
    assert raw in (b"T", b"F"), path
    return raw == b"T"


def phase_end_rows(record) -> dict[str, int]:
    """Control row (0 is the restored state) at the end of each phase that ran."""
    rows, total = {}, 0
    for name, _, steps, _, _ in record.outcome.phases:
        total += steps
        rows[name] = total
    return rows


@pytest.fixture(scope="module")
def perturbed(denv, beside, actions):
    """beside0's successful candidate B under a fixed Option C draw."""
    p = sample_perturbation(0.004, 0.03, ("tests", "beside0", "B", "0"))
    return p, execute_from_snapshot(denv, beside, actions[1], perturbation=p)


def test_unperturbed_records_carry_no_perturbation(base, single) -> None:
    for record in (*base, single[1]):
        o = record.outcome
        assert record.perturbation is None
        assert f8(o.grasp_yaw) == f8(o.nominal_grasp_yaw)
        assert leaf(record, "result.grasp.nominal_target_yaw") == o.nominal_grasp_yaw


def test_the_zero_perturbation_is_the_unperturbed_execution(denv, beside, actions, base) -> None:
    signed = manual_perturbation(-0.0, -0.0, -0.0)
    for action, reference in zip(actions, base, strict=True):  # an abort and a success
        for p in (zero_perturbation(), signed):
            record = execute_from_snapshot(denv, beside, action, perturbation=p)
            assert record.perturbation == p and record.status == reference.status
            assert record.trace.trace_id == reference.trace.trace_id
            assert record.outcome.outcome_id == reference.outcome.outcome_id
            assert record.final_state_id == reference.final_state_id
            assert record.record_id != reference.record_id
            comparison = compare_replays(reference, record)
            assert comparison.verdict == "different_perturbation" and not comparison.approved
            assert comparison.prerequisites == ("perturbation",)
            assert comparison.differences == () and comparison.category == ""
        assert f8(signed.dx) == f8(-0.0)  # kept as given, applied as no offset


def test_a_fixed_perturbation_replays_exactly(denv, beside, actions, base, perturbed) -> None:
    p, first = perturbed
    execute_from_snapshot(denv, beside, actions[0])  # other history in between
    again = execute_from_snapshot(denv, beside, actions[1], perturbation=p)
    comparison = compare_replays(first, again)
    assert comparison.verdict == "identical" and comparison.approved
    assert first.record_id == again.record_id and again.perturbation == p
    decoded = decode_replay(encode_replay(first))
    assert decoded.perturbation == p and compare_replays(decoded, first).approved
    assert encode_replay(decoded) == encode_replay(first)
    # Against the unperturbed record: the perturbation is the (only) prerequisite, and
    # the executions really differ.
    versus = compare_replays(base[1], first)
    assert versus.verdict == "different_perturbation" and versus.prerequisites == ("perturbation",)
    assert versus.category == "commands" and versus.differences
    o = first.outcome
    assert f8(o.nominal_grasp_yaw) == f8(base[1].outcome.grasp_yaw)
    assert f8(o.grasp_yaw) == f8(o.nominal_grasp_yaw + p.dyaw)


def test_the_offset_is_applied_once_to_the_grasp_and_compensated_after_it(
    monkeypatch, denv, beside, actions
) -> None:
    calls: list[tuple[str, np.ndarray, np.ndarray]] = []
    move_to = primitives.OSCArm.move_to

    def recording(self, name, target_pos, target_rot=primitives.TOP_DOWN, *args, **kwargs):
        calls.append((name, np.array(target_pos, dtype=float), np.array(target_rot)))
        return move_to(self, name, target_pos, target_rot, *args, **kwargs)

    p = manual_perturbation(0.006, -0.004, 0.05)
    monkeypatch.setattr(primitives.OSCArm, "move_to", recording)
    plain = execute_from_snapshot(denv, beside, actions[1])
    nominal = {name: (pos, rot) for name, pos, rot in calls}
    calls.clear()
    record = execute_from_snapshot(denv, beside, actions[1], perturbation=p)
    monkeypatch.undo()
    moved = {name: (pos, rot) for name, pos, rot in calls}
    assert [c[0] for c in calls] == ["pregrasp", "descend", "lift", "carry", "lower", "retract"]

    # Exactly the same command arithmetic as top_grasp, applied once.
    yaw = record.outcome.nominal_grasp_yaw + p.dyaw
    grasp = nominal["descend"][0] + np.array([p.dx, p.dy, 0.0])
    expected = {
        "pregrasp": grasp + [0.0, 0.0, 0.10],
        "descend": grasp,
        "lift": grasp + [0.0, 0.0, actions[1].place_params().carry_clearance],
    }
    for name, position in expected.items():
        assert moved[name][0].tobytes() == position.tobytes(), name
        assert moved[name][1].tobytes() == top_down_rotation(yaw).tobytes(), name
    # The carry and lower aim the observed block centre at the goal (the post-grasp
    # observation's offset), in the commanded yaw; (dx, dy) is not added again.
    names, values = record.trace.observed_objects, dict(record.trace.observations)["values"]
    after = values[1]
    held = after[OBJECT_OBS * names.index(TARGET) :][:3]
    eef = after[OBJECT_OBS * len(names) + 4 :][:3]
    goal = after[OBJECT_OBS * len(names) :][:2]
    for name in ("carry", "lower"):
        assert moved[name][0][:2].tobytes() == (goal - (held - eef)[:2]).tobytes()
        assert moved[name][1].tobytes() == top_down_rotation(yaw).tobytes()
    # The pre-action observation and the action are unchanged.
    assert values[0].tobytes() == dict(plain.trace.observations)["values"][0].tobytes()
    assert record.action.action_id == plain.action.action_id

    # The achieved motion, within the controller's tolerances: at the end of the descend
    # the grip site is within 5 mm of the offset grasp point, and the pregrasp reached the
    # commanded yaw (0.05 rad); the hand moved by about the offset relative to the plain run.
    rows, plain_rows = phase_end_rows(record), phase_end_rows(plain)
    eef_pos = dict(record.trace.control)["eef_pos"]
    plain_eef = dict(plain.trace.control)["eef_pos"]
    end, plain_end = eef_pos[rows["descend"]], plain_eef[plain_rows["descend"]]
    assert np.linalg.norm(end - grasp) < 0.005
    assert np.linalg.norm((end - plain_end)[:2] - [p.dx, p.dy]) < 0.005
    eef_rot = dict(record.trace.control)["eef_rot"]
    reached = eef_rot[rows["pregrasp"]].reshape(3, 3)
    assert abs(primitives.wrap_angle(heading(reached) - yaw)) < 0.05
    # The grasp was off-centre but the placement compensated: the block's centre lands
    # in the goal like the plain run's (labels as observed in this scene).
    assert (record.outcome.y, plain.outcome.y) == (1, 1)
    assert leaf(record, "result.placement.centre_error") < 0.005


OBJECT_OBS = replay.OBJECT_OBSERVATION


@pytest.fixture(scope="module")
def solo():
    env = make_decision_env(seed=0)
    yield env
    env.close()


def wrist_boundary_decision(env, side: float):
    """A single-block decision whose explicit candidate needs a wrist turn of side * (pi/2
    - 0.02): the edge of execution_heading's range."""
    obs = restore_decision(env, prepare_decision(env, scene_seed=1000))
    x, y = obs.object(TARGET).position[:2]
    yaw = obs.eef_yaw + side * (np.pi / 2 - 0.02)
    poses = layout_object_poses(env.config, {TARGET: Placement(float(x), float(y), yaw)})
    snapshot = prepare_decision(env, object_poses=poses)
    obs = restore_decision(env, snapshot)
    target = obs.object(TARGET)
    turns = {
        k: execution_heading(target.yaw + k * np.pi / 2, target.yaw, obs.eef_yaw) - obs.eef_yaw
        for k in range(-2, 3)
    }
    k = min(turns, key=lambda k: abs(turns[k] - side * (np.pi / 2 - 0.02)))
    assert abs(turns[k] - side * (np.pi / 2 - 0.02)) < 1e-6
    heading_k = float(target.yaw + k * np.pi / 2)
    return snapshot, obs, make_action_spec(target=TARGET, grasp=GraspAction(TARGET, heading_k))


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_a_small_yaw_offset_at_the_wrist_wrap_never_flips_the_hand(solo, side) -> None:
    snapshot, obs, action = wrist_boundary_decision(solo, side)
    p = manual_perturbation(0.0, 0.0, side * 0.04)  # carries the turn past pi/2
    record = execute_from_snapshot(solo, snapshot, action, perturbation=p)
    o = record.outcome
    turn = o.grasp_yaw - obs.eef_yaw
    assert f8(o.grasp_yaw) == f8(o.nominal_grasp_yaw + p.dyaw)
    assert side * turn > np.pi / 2 and abs(turn - side * (np.pi / 2 + 0.02)) < 1e-6
    # The two hazards of applying the offset anywhere else: re-resolving the perturbed
    # heading snaps back to the face normal (the offset is lost), and re-wrapping the
    # perturbed turn into execution_heading's range turns the hand the other way round.
    reresolved = execution_heading(
        action.closing_heading + p.dyaw, obs.object(TARGET).yaw, obs.eef_yaw
    )
    assert abs(reresolved - o.nominal_grasp_yaw) < 1e-9
    rewrapped = obs.eef_yaw + primitives.wrap_angle(turn, np.pi)
    assert abs(abs(rewrapped - o.grasp_yaw) - np.pi) < 1e-9
    # The arm turned the commanded way: the pregrasp ended within its 0.05 rad orientation
    # tolerance of the commanded yaw (a flipped hand would be pi away).
    pregrasp = next(ph for ph in o.phases if ph[0] == "pregrasp")
    assert pregrasp[1] and pregrasp[4] < 0.05
    reached = dict(record.trace.control)["eef_rot"][phase_end_rows(record)["pregrasp"]]
    assert abs(primitives.wrap_angle(heading(reached.reshape(3, 3)) - o.grasp_yaw)) < 0.05
    assert compare_replays(decode_replay(encode_replay(record)), record).approved


def test_a_difficult_draw_is_executed_as_given_never_redrawn(
    monkeypatch, denv, beside, actions
) -> None:
    p = sample_perturbation(0.01, 0.1, ("tests", "beside0", "A", "0"))
    draws = []
    draw = perturbation_module._draw_option_c_v1

    def counting(*args):
        draws.append(args)
        return draw(*args)

    def refuse(*args, **kwargs):
        raise AssertionError("a perturbation was sampled during execution")

    monkeypatch.setattr(perturbation_module, "_draw_option_c_v1", counting)
    monkeypatch.setattr(perturbation_module, "sample_perturbation", refuse)
    monkeypatch.setattr(replay, "sample_perturbation", refuse)
    first = execute_from_snapshot(denv, beside, actions[0], perturbation=p)
    second = execute_from_snapshot(denv, beside, actions[0], perturbation=p)
    # Candidate A's descend is blocked by the distractor (a collision and a timeout): a
    # complete, labelled manipulation failure, not a technical one, with the draw kept.
    assert first.status == "abort" and first.error == "" and first.outcome.y == 0
    assert first.outcome.abort == "timeout in descend" and first.outcome.failure_stage == "grasp"
    assert first.perturbation is p and compare_replays(first, second).approved
    # Every draw made was a re-computation of p's own (validation), never another seed.
    assert draws and set(draws) == {(p.sigma_xy, p.sigma_yaw, p.seed_key)}


def forged_outcome(record, **summary):
    """record's outcome with summary fields and their result leaves changed, rehashed."""
    paths = {"grasp_yaw": "result.grasp.target_yaw",
             "nominal_grasp_yaw": "result.grasp.nominal_target_yaw"}  # fmt: skip
    leaves = dict(record.outcome.result)
    for name, value in summary.items():
        leaves[paths[name]] = replay.decision._encode(value)
    result = tuple((path, leaves[path]) for path, _ in record.outcome.result)
    return rebuild_outcome(record.outcome, result=result, **summary)


def test_contradictory_grasp_yaws_are_rejected_even_when_rehashed(perturbed) -> None:
    p, record = perturbed
    o = record.outcome
    with pytest.raises(ReplayError, match="nominal_grasp_yaw is not"):
        rebuild(
            record, outcome=forged_outcome(record, nominal_grasp_yaw=o.nominal_grasp_yaw + 1e-9)
        )
    with pytest.raises(ReplayError, match="grasp_yaw is not"):
        rebuild(record, outcome=forged_outcome(record, grasp_yaw=o.grasp_yaw + 1e-9))
    with pytest.raises(ReplayError, match="grasp_yaw is not"):  # both, consistently
        rebuild(
            record,
            outcome=forged_outcome(
                record, grasp_yaw=o.grasp_yaw + 0.1, nominal_grasp_yaw=o.nominal_grasp_yaw + 0.1
            ),
        )
    with pytest.raises(ReplayError, match="disagrees with result"):  # the summary alone
        rebuild_outcome(o, nominal_grasp_yaw=o.nominal_grasp_yaw + 1e-9)
    # Another perturbation, or none, cannot be claimed for this execution's yaw ...
    for other in (None, zero_perturbation(), manual_perturbation(p.dx, p.dy, p.dyaw + 1e-6)):
        with pytest.raises(ReplayError, match="grasp_yaw is not"):
            rebuild(record, perturbation=other)
    # ... but the record does not authenticate provenance beyond its own consistency: the
    # same offsets relabelled manual are a valid, different record (see ReplayRecord).
    relabelled = rebuild(record, perturbation=manual_perturbation(p.dx, p.dy, p.dyaw))
    assert relabelled.record_id != record.record_id
    assert compare_replays(relabelled, record).verdict == "different_perturbation"


def test_a_changed_initial_observation_is_rejected_even_when_rehashed(perturbed) -> None:
    _, record = perturbed
    names = record.trace.observed_objects
    observations = dict(record.trace.observations)
    values = observations["values"].copy()
    # The gripper yaw the grasp was planned from. It only selects between the two
    # equivalent wrist orientations (execution_heading), so turn it half a turn: the
    # nominal yaw then moves by pi.
    values[0, OBJECT_OBS * len(names) + 7] += np.pi
    trace = rebuild_trace(
        record.trace,
        observations=(("position", observations["position"]), ("values", frozen(values))),
    )
    with pytest.raises(ReplayError, match="nominal_grasp_yaw is not"):
        rebuild(record, trace=trace)
    values = observations["values"].copy()
    values[0, OBJECT_OBS * names.index(TARGET) + 3] += 1e-9  # the observed block yaw
    trace = rebuild_trace(
        record.trace,
        observations=(("position", observations["position"]), ("values", frozen(values))),
    )
    with pytest.raises(ReplayError, match="nominal_grasp_yaw is not"):
        rebuild(record, trace=trace)


def test_a_tampered_perturbation_payload_is_rejected(perturbed) -> None:
    _, record = perturbed
    payload = encode_replay(record)
    at = (*RECORD, "perturbation", "fields")
    for field, value in (("dx", 0.001), ("dyaw", -0.0), ("perturbation_id", "0" * 64),
                         ("seed_key", ["tests"]), ("law", "manual")):  # fmt: skip
        with pytest.raises(ReplayError):
            decode_replay(edited(payload, lambda h, f=field, v=value: set_path(h, (*at, f), v)))
    with pytest.raises(ReplayError):  # the record's own id binds the perturbation
        decode_replay(edited(payload, lambda h: set_path(h, (*RECORD, "perturbation"), None)))


def test_partial_records_bind_the_perturbation(monkeypatch, denv, beside, actions, perturbed):
    p, complete = perturbed
    with monkeypatch.context() as patch:
        fail_on_call(patch, primitives.OSCArm, "move_to", 3)
        with pytest.raises(ExecutionFailed, match="injected failure") as caught:
            execute_from_snapshot(denv, beside, actions[1], perturbation=p)
    partial = caught.value.record
    assert partial.status == "incomplete" and partial.outcome is None and partial.perturbation == p
    assert isinstance(caught.value.__cause__, RuntimeError)
    assert_uninstrumented(denv)
    decoded = decode_replay(encode_replay(partial))
    assert decoded.perturbation == p and decoded.record_id == partial.record_id
    with pytest.raises(ReplayError, match="record_id"):  # bound on the partial record too
        replay.ReplayRecord(**{**replay._fields(partial), "perturbation": zero_perturbation()})
    # incomplete takes precedence over a perturbation difference, which is still reported
    unperturbed = execute_from_snapshot(denv, beside, actions[1])
    comparison = compare_replays(partial, unperturbed)
    assert comparison.verdict == "incomplete" and comparison.prerequisites == ("perturbation",)
    assert compare_replays(partial, complete).prerequisites == ()
    with pytest.raises(TypeError):
        execute_from_snapshot(denv, beside, actions[1], perturbation=(0.0, 0.0, 0.0))


# One accepted dense layout of the clutter geometry v3 probe (d8-broad-0000063): eight tall
# distractors around the target.
DENSE_LAYOUT = {
    "target": (-0.0031241126454776696, -0.1609468924713407, -2.4711004802297554),
    "distractor_0": (0.08869456871901657, 0.012207284261427087, -2.970321235965515),
    "distractor_1": (0.11417982795875004, -0.16578564179861943, 1.7644192947138038),
    "distractor_2": (0.14613460977388304, 0.05121193484216277, 0.01613204232548604),
    "distractor_3": (-0.06267548665816872, -0.1083085139119436, 0.5067178630190461),
    "distractor_4": (0.1321946365611339, -0.05059535443403951, -1.722106493497687),
    "distractor_5": (0.2116251663033778, 0.07208719343897932, 1.714656068584108),
    "distractor_6": (0.19496648681053225, -0.12770283574595762, -2.081636585402787),
    "distractor_7": (0.2098171164533244, 0.1391347870342586, 2.3526419599811597),
}


def test_a_dense_perturbed_execution_round_trips() -> None:
    config = TabletopConfig(
        blocks=(BlockSpec("target"),)
        + tuple(dataclasses.replace(DISTRACTOR_TALL, name=f"distractor_{i}") for i in range(8))
    )
    poses = layout_object_poses(config, {n: Placement(*v) for n, v in DENSE_LAYOUT.items()})
    env = make_decision_env(config, seed=0, initial_object_poses=poses)
    try:
        snapshot = prepare_decision(env, object_poses=poses)
        obs = restore_decision(env, snapshot)
        grasp = legacy_equivalent(grasp_candidates(obs.object(TARGET)), obs.eef_yaw)
        action = make_action_spec(target=TARGET, grasp=grasp)
        p = sample_perturbation(0.005, 0.05, ("tests", "dense", "0"))
        record = execute_from_snapshot(env, snapshot, action, perturbation=p)
    finally:
        env.close()
    assert dict(record.trace.control)["qpos"].shape[1] == 72  # 9 + 7 * 9
    assert record.status in ("success", "failure", "abort") and record.perturbation == p
    decoded = decode_replay(encode_replay(record))
    assert compare_replays(decoded, record).approved and decoded.record_id == record.record_id


@pytest.mark.parametrize("offset", [0.012, 0.015])
def test_held_criterion_for_tangential_off_centre_grasps(solo, offset) -> None:
    """Bounded diagnostic of an off-centre grasp across the closing axis, unobstructed. It
    checks that the labels follow the held criterion (outcome rules 3: bilateral clamp, no
    external support, grip-frame slip under primitives.HELD_SLIP), reconstructed exactly from
    the trace, and reports the 2 cm proximity (HELD_RADIUS) as a diagnostic; it does not
    assume the grasp succeeds or the block drops."""
    snapshot = prepare_decision(solo, scene_seed=1000)
    obs = restore_decision(solo, snapshot)
    grasp = legacy_equivalent(grasp_candidates(obs.object(TARGET)), obs.eef_yaw)
    action = make_action_spec(target=TARGET, grasp=grasp)
    nominal = execution_heading(grasp.closing_heading, obs.object(TARGET).yaw, obs.eef_yaw)
    across = np.array([-np.sin(nominal), np.cos(nominal)])  # along the finger pads
    p = manual_perturbation(*(offset * across), 0.0)
    record = execute_from_snapshot(solo, snapshot, action, perturbation=p)
    o = record.outcome
    assert f8(o.nominal_grasp_yaw) == f8(nominal) and abs(np.hypot(p.dx, p.dy) - offset) < 1e-15

    control = dict(record.trace.control)
    rows = phase_end_rows(record)
    height = leaf(record, "result.grasp.grasp_height")
    centre = control["qpos"][:, replay.ROBOT_QPOS : replay.ROBOT_QPOS + 3]  # the target's
    distance = np.linalg.norm(centre + [0.0, 0.0, height] - control["eef_pos"], axis=1)
    # pick_and_place's drop check: the control steps of the carry and the lower.
    starts = {name: rows[name] - steps for name, _, steps, _, _ in o.phases}
    carried = np.concatenate(
        [np.arange(starts[n] + 1, rows[n] + 1) for n in ("carry", "lower") if n in rows]
        or [np.zeros(0, int)]
    )
    grasp_end = rows["hold"] if "hold" in rows else rows[o.phases[-2][0]]

    def mm(value):
        return None if value is None else round(1000 * float(value), 2)

    found = {
        "offset_mm": mm(offset),
        "grasp_success": leaf(record, "result.grasp.success"),
        "lift_height_mm": mm(centre[grasp_end, 2] - centre[0, 2]),
        "finger_gap_mm": mm(leaf(record, "result.grasp.finger_gap")),
        "grasp_point_distance_at_close_mm": mm(distance[rows["close"]])
        if "close" in rows
        else None,
        "grasp_point_distance_after_grasp_mm": mm(distance[grasp_end]),
        "max_grasp_point_distance_carried_mm": mm(distance[carried].max())
        if carried.size
        else None,
        "held_radius_mm": mm(pick_place.HELD_RADIUS),
        "dropped": o.dropped,
        "drop_phase": o.drop_phase,
        "target_placed": o.success,
        "y": o.y,
        "failure_stage": o.failure_stage,
        "failure_reason": o.failure_reason,
        "flags": [name for name, _ in o.flags],
    }
    from robot_uncertainty.stochastic import diagnostics
    from robot_uncertainty.stochastic.run import env_limits

    held = diagnostics.held_radius(record, diagnostics.leaves(o), env_limits(solo))
    found["held_criterion"] = {k: held[k] for k in ("grasp", "transport")}
    print("held criterion diagnostic:", found)
    # The labels follow the held criterion, reconstructed exactly from the trace.
    assert held["reconstruction"]["exact"]
    assert found["grasp_success"] == held["grasp"]["success"]
    if not found["grasp_success"]:
        assert o.y == 0 and o.failure_stage == "grasp"
    elif carried.size:
        assert o.dropped == held["transport"]["dropped"]
    assert compare_replays(decode_replay(encode_replay(record)), record).approved
