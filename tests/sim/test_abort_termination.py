from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("robosuite")

from robot_uncertainty.sim import distractor_trials as trials  # noqa: E402
from robot_uncertainty.sim import pick_place, primitives  # noqa: E402
from robot_uncertainty.sim.outcome import object_outcome  # noqa: E402
from robot_uncertainty.sim.pick_place import (  # noqa: E402
    HELD_RADIUS,
    PlaceParams,
    assess_holding,
    object_record,
    pick_and_place,
    readiness_problems,
    scene_problems,
    table_surface,
)
from robot_uncertainty.sim.primitives import (  # noqa: E402
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    WITHDRAW_STEPS,
    GraspResult,
    PhaseResult,
    settle,
    withdraw,
    withdraw_target,
)
from robot_uncertainty.sim.scene import (  # noqa: E402
    DISTRACTOR_TALL,
    BlockSpec,
    Placement,
    TabletopConfig,
)
from robot_uncertainty.sim.tabletop import make_tabletop_env  # noqa: E402

# Abort/termination handling (see data/validation/README.md): the grasp stops at its
# first movement timeout, a pregrasp or descend timeout is followed by one bounded
# withdraw, and the settle phase keeps the last gripper command sent.

TARGET, DISTRACTOR = "target", "distractor"
CONFIG = TabletopConfig(blocks=(BlockSpec(TARGET), DISTRACTOR_TALL))
LAYOUT = {TARGET: Placement(0.0, -0.1, 0.0), DISTRACTOR: Placement(0.15, -0.15, 0.0)}
SUCCESS_PHASES = [
    *("open", "pregrasp", "descend", "close", "lift", "hold"),
    *("carry", "lower", "release", "retract", "settle"),
]


@pytest.fixture(scope="module")
def env():
    env = make_tabletop_env(CONFIG, seed=0)
    yield env
    env.close()


def settled(env) -> None:
    env.reset(scene_seed=0)
    env.set_layout(LAYOUT)
    settle(env)
    assert env.check_initial_state() == []


def names(result) -> list[str]:
    return [p.name for p in result.phases]


def phase(result, name: str) -> PhaseResult:
    return next(p for p in result.phases if p.name == name)


def limit(monkeypatch, name: str, steps: int) -> None:
    """Test double: the named grasp movement gets a step limit of steps (its controller,
    target and tolerances unchanged), so it genuinely times out in the simulator."""
    real = primitives.OSCArm.move_to

    def move_to(self, phase_name, *args, **kwargs):
        if phase_name == name:
            kwargs["max_steps"] = steps
        return real(self, phase_name, *args, **kwargs)

    monkeypatch.setattr(primitives.OSCArm, "move_to", move_to)


@contextmanager
def gripper_commands(env):
    """The gripper element of every action sent to env.step, in order."""
    sent = []
    step = env.step

    def recording_step(action):
        sent.append(float(action[-1]))
        return step(action)

    env.step = recording_step
    try:
        yield sent
    finally:
        del env.step


def settle_commands(result, sent) -> list[float]:
    return sent[-phase(result, "settle").steps :]


# --- withdraw: the target and the movement -----------------------------------------------


def test_withdraw_target_keeps_x_y_and_never_goes_lower() -> None:
    low = np.array([0.1, -0.2, 0.90])
    np.testing.assert_array_equal(withdraw_target(low, 0.95), [0.1, -0.2, 0.95])
    high = np.array([0.1, -0.2, 1.01])
    np.testing.assert_array_equal(withdraw_target(high, 0.95), high)  # already higher
    np.testing.assert_array_equal(withdraw_target(np.array([0.0, 0.0, 0.95]), 0.95), [0, 0, 0.95])


class RecordingArm:
    def __init__(self, pos, rot):
        self.pos, self.rot, self.calls = np.asarray(pos, float), np.asarray(rot, float), []

    def eef_pos(self):
        return self.pos.copy()

    def eef_rot(self):
        return self.rot.copy()

    def move_to(self, name, target_pos, target_rot, **kwargs):
        self.calls.append((name, target_pos, target_rot, kwargs))
        return PhaseResult(name, True, 0, 0.0, 0.0)


def test_withdraw_command_uses_the_entry_pose_open_gripper_and_inherited_limits() -> None:
    rot = primitives.top_down_rotation(0.3)
    arm = RecordingArm([0.05, -0.1, 0.88], rot)
    withdraw(arm, 0.95)
    ((name, target, target_rot, kwargs),) = arm.calls
    assert name == "withdraw"
    np.testing.assert_array_equal(target, [0.05, -0.1, 0.95])
    np.testing.assert_array_equal(target_rot, rot)  # measured at entry, not the plan
    # descend's speed, pregrasp's tolerance and step limit; the default ori_tol.
    assert kwargs == dict(gripper=GRIPPER_OPEN, pos_tol=0.01, max_speed=0.02, max_steps=100)


def test_grasp_result_keeps_its_positional_construction_and_defaults() -> None:
    g = GraspResult(True)
    assert g.close_executed and g.gripper_command is None
    assert (g.face_axis, g.yaw_error, g.final_yaw_error) == (-1, 0.0, 0.0)


# --- control flow after a movement timeout -----------------------------------------------


def test_pregrasp_timeout_skips_every_later_grasp_phase(env, monkeypatch) -> None:
    limit(monkeypatch, "pregrasp", 1)
    targets = []
    real = primitives.withdraw_target
    monkeypatch.setattr(
        primitives, "withdraw_target", lambda e, z: targets.append((e.copy(), z)) or real(e, z)
    )
    settled(env)
    with gripper_commands(env) as sent:
        result = pick_and_place(env, TARGET)
    assert names(result) == ["open", "pregrasp", "withdraw", "settle"]
    assert not phase(result, "pregrasp").reached
    assert result.evidence.abort == "timeout in pregrasp"
    ((entry, pregrasp_z),) = targets
    w = phase(result, "withdraw")
    if entry[2] >= pregrasp_z:  # one step from home leaves the hand above the target
        assert w.reached and w.steps == 0  # the pose criterion holds at entry
        assert sent[-phase(result, "settle").steps - 1] == GRIPPER_OPEN  # pregrasp's
    assert settle_commands(result, sent) == [GRIPPER_OPEN] * phase(result, "settle").steps
    assert result.settle_gripper == GRIPPER_OPEN
    assert result.control_steps == sum(p.steps for p in result.phases) == len(sent)
    g = result.grasp
    assert not g.close_executed and not g.success
    assert g.face_axis is None and g.yaw_error is None and g.final_yaw_error is None
    assert g.commanded_face_axis in (0, 1)  # the decision is still defined
    assert not result.evidence.gripper_empty  # nothing closed, so not "closed on nothing"
    label = result.label
    assert label.y == 0 and label.failure_stage == "grasp"
    assert label.flags["grasp_timeout"] == ("pregrasp",)
    assert "recovery_timeout" not in label.flags


def test_descend_timeout_withdraws_to_the_pregrasp_height(env, monkeypatch) -> None:
    limit(monkeypatch, "descend", 8)  # deep enough to leave the 1 cm withdraw tolerance
    targets = []
    real = primitives.withdraw_target
    monkeypatch.setattr(
        primitives, "withdraw_target", lambda e, z: targets.append((e.copy(), z)) or real(e, z)
    )
    settled(env)
    with gripper_commands(env) as sent:
        result = pick_and_place(env, TARGET)
    assert names(result) == ["open", "pregrasp", "descend", "withdraw", "settle"]
    assert result.evidence.abort == "timeout in descend"
    ((entry, pregrasp_z),) = targets
    assert entry[2] < pregrasp_z - 0.01  # stopped part-way down, beyond the tolerance
    w = phase(result, "withdraw")
    assert w.reached and 0 < w.steps <= WITHDRAW_STEPS
    eef = env.observe().eef_position
    np.testing.assert_allclose(eef, [entry[0], entry[1], pregrasp_z], atol=0.01)
    start = sum(p.steps for p in result.phases[:3])
    assert set(sent[start : start + w.steps]) == {GRIPPER_OPEN}
    assert settle_commands(result, sent) == [GRIPPER_OPEN] * phase(result, "settle").steps
    assert not result.grasp.close_executed and result.grasp.face_axis is None
    assert result.holding == "empty" and result.readiness_problems == ()
    assert result.label.flags["grasp_timeout"] == ("descend",)


def test_lift_timeout_skips_the_hold_and_transport_and_settles_closed(env, monkeypatch) -> None:
    limit(monkeypatch, "lift", 1)
    settled(env)
    with gripper_commands(env) as sent:
        result = pick_and_place(env, TARGET)
    assert names(result) == ["open", "pregrasp", "descend", "close", "lift", "settle"]
    assert result.evidence.abort == "timeout in lift"
    g = result.grasp
    assert g.close_executed and g.face_axis in (0, 1) and g.yaw_error is not None
    assert g.final_yaw_error is not None and g.gripper_command == GRIPPER_CLOSED
    assert settle_commands(result, sent) == [GRIPPER_CLOSED] * phase(result, "settle").steps
    assert result.settle_gripper == GRIPPER_CLOSED
    assert result.label.flags["grasp_timeout"] == ("lift",)
    assert result.holding != "empty" and result.readiness_problems


@pytest.mark.parametrize("name", ["carry", "lower"])
def test_transport_timeout_settles_closed_without_release(env, name) -> None:
    settled(env)
    params = replace(PlaceParams(), **{f"{name}_steps": 1})
    with gripper_commands(env) as sent:
        result = pick_and_place(env, TARGET, params=params)
    assert names(result)[-2:] == [name, "settle"] and "release" not in names(result)
    assert result.evidence.abort == f"timeout in {name}"
    assert settle_commands(result, sent) == [GRIPPER_CLOSED] * phase(result, "settle").steps
    assert result.label.flags["transport_timeout"] == (name,)
    assert result.holding == "held"  # still in the grip, above the table
    assert any(p.startswith("holding held") for p in result.readiness_problems)
    assert f"{TARGET} has no resting face" in result.scene_problems


def test_recovery_timeout_keeps_the_original_failure(env, monkeypatch) -> None:
    limit(monkeypatch, "descend", 8)  # leaves the hand beyond the withdraw tolerance
    monkeypatch.setattr(primitives, "WITHDRAW_STEPS", 1)
    settled(env)
    result = pick_and_place(env, TARGET)
    w = phase(result, "withdraw")
    assert not w.reached and w.steps == 1  # stopped at its limit, no retry
    assert names(result) == ["open", "pregrasp", "descend", "withdraw", "settle"]
    assert result.evidence.abort == "timeout in descend"
    assert result.failure_reason == "grasp failed"  # precedence unchanged
    label = result.label
    assert label.failure_stage == "grasp" and label.y == 0
    assert label.flags["grasp_timeout"] == ("descend",)
    assert label.flags["recovery_timeout"] == ("withdraw",)
    assert "withdraw timed out" in result.readiness_problems
    assert result.settle_gripper == GRIPPER_OPEN


def test_retract_timeout_with_a_stable_scene_is_a_readiness_problem(env) -> None:
    settled(env)
    result = pick_and_place(env, TARGET, params=replace(PlaceParams(), retract_steps=1))
    assert result.evidence.abort == "timeout in retract"
    assert result.label.flags["release_failure"] == ("retract",)  # classification kept
    assert result.settle_gripper == GRIPPER_OPEN
    assert result.scene_problems == ()  # every block rests on a face, at rest
    assert "retract timed out" in result.readiness_problems


def test_failed_release_with_an_open_command_does_not_reclose(env) -> None:
    """One control step of the open command is too short for the fingers to leave the
    block, so the endpoint release check fails while the command really was open."""
    settled(env)
    with gripper_commands(env) as sent:
        result = pick_and_place(env, TARGET, params=replace(PlaceParams(), release_steps=1))
    release_end = sum(p.steps for p in result.phases[: names(result).index("release") + 1])
    assert sent[release_end - 1] == GRIPPER_OPEN  # the release did command open
    assert not result.released  # the endpoint check: the fingers still touch the block
    assert result.failure_reason.startswith("not released")
    assert "release_failure" in result.label.flags
    assert names(result)[-2:] == ["retract", "settle"]  # the retract still runs, open
    # The settle keeps the open command (M1.3a.1 re-closed here, because released was
    # False).
    assert settle_commands(result, sent) == [GRIPPER_OPEN] * phase(result, "settle").steps
    assert result.settle_gripper == GRIPPER_OPEN


def test_an_unverified_grasp_is_not_a_new_branch(env, monkeypatch) -> None:
    """grasp.success is privileged evaluation: false, it changes no phase or command."""
    real = pick_place.grasp_block_from_above

    def unverified(*args, **kwargs):
        return replace(real(*args, **kwargs), success=False)

    settled(env)
    with gripper_commands(env) as reference:
        normal = pick_and_place(env, TARGET)
    monkeypatch.setattr(pick_place, "grasp_block_from_above", unverified)
    settled(env)
    with gripper_commands(env) as sent:
        result = pick_and_place(env, TARGET)
    assert names(result) == names(normal) == SUCCESS_PHASES
    assert sent == reference
    assert result.failure_reason == "grasp failed" and "grasp_miss" in result.label.flags
    np.testing.assert_array_equal(result.placement.position, normal.placement.position)


def test_success_is_unchanged_and_not_a_canonical_state(env) -> None:
    settled(env)
    home = env.observe().joint_positions
    with gripper_commands(env) as sent:
        result = pick_and_place(env, TARGET)
    assert result.success and names(result) == SUCCESS_PHASES
    assert result.grasp.close_executed and result.grasp.gripper_command == GRIPPER_CLOSED
    assert settle_commands(result, sent) == [GRIPPER_OPEN] * phase(result, "settle").steps
    assert result.holding == "empty"
    assert result.scene_problems == () and result.readiness_problems == ()
    # No problems, yet the robot is not at its home configuration: that, the controller
    # reset and termination are for a future episode layer.
    assert np.abs(env.observe().joint_positions - home).max() > 0.1
    assert not any(hasattr(result, n) for n in ("canonical_ready", "ready"))


# --- the physical descent-timeout scenes -------------------------------------------------


@pytest.fixture(scope="module")
def beside_results(env):
    """The ten tall-distractor grasp-axis contrast scenes, candidate A: the palm lands on
    the distractor's top and the descent times out."""
    out = []
    for seed in range(10):
        scene, _ = trials.beside_scene(env, seed, axis_candidate=seed % 2)
        result, _ = trials.attempt(env, scene, trials.candidate(seed % 2))
        out.append(result)
    return out


def test_descent_timeout_scenes_withdraw_instead_of_closing(beside_results) -> None:
    for result in beside_results:
        assert names(result) == ["open", "pregrasp", "descend", "withdraw", "settle"]
        assert result.evidence.abort == "timeout in descend"
        assert not result.grasp.close_executed and result.grasp.face_axis is None
        w = phase(result, "withdraw")
        assert 0 <= w.steps <= WITHDRAW_STEPS
        assert result.settle_gripper == GRIPPER_OPEN
        label = result.label
        assert label.y == 0 and label.failure_stage == "grasp"
        assert label.flags["grasp_timeout"] == ("descend",)


def test_recovery_contacts_are_recorded_in_their_own_phase(beside_results) -> None:
    per_step = 25  # physics substeps per control step (data/validation/README.md)
    seen = False
    for result in beside_results:
        w = phase(result, "withdraw")
        start = sum(p.steps for p in result.phases[: names(result).index("withdraw")])
        for e in result.evidence.contacts:
            if e.phase != "withdraw":
                continue
            seen = True
            assert start < e.first_step <= start + w.steps
            assert (e.first_substep - 1) // per_step + 1 == e.first_step
        # Contacts never decide reached: the pose criterion alone does.
        assert w.reached == (w.pos_error < 0.01 and w.ori_error < 0.05)
    assert seen  # the palm leaves the distractor during the withdraw


# --- evaluation-only diagnostics ---------------------------------------------------------


@pytest.mark.parametrize(
    "contacts, near, expected",
    [
        ({TARGET: ("table",), DISTRACTOR: ("table",)}, True, "empty"),
        ({TARGET: ("fingers",), DISTRACTOR: ("table",)}, True, "held"),
        ({TARGET: ("fingers", "palm"), DISTRACTOR: ("table",)}, True, "held"),
        ({TARGET: ("fingers",), DISTRACTOR: ("table",)}, False, "uncertain"),  # far off
        ({TARGET: ("fingers", "table"), DISTRACTOR: ("table",)}, True, "uncertain"),
        ({TARGET: ("distractor", "fingers"), DISTRACTOR: ("table", "target")}, True, "uncertain"),
        ({TARGET: ("fingers",), DISTRACTOR: ("palm", "table")}, True, "uncertain"),
        ({TARGET: ("table",), DISTRACTOR: ("palm", "table")}, True, "uncertain"),  # not empty
        ({TARGET: ("palm", "table"), DISTRACTOR: ("table",)}, True, "uncertain"),
    ],
)
def test_holding_classification(contacts, near, expected) -> None:
    assert assess_holding(contacts, TARGET, near) == expected


def obj(name, off_table=False, face="-z"):
    return SimpleNamespace(name=name, off_table=off_table, resting_face_final=face)


def test_scene_problems_list_each_criterion() -> None:
    assert scene_problems([], (obj(TARGET), obj(DISTRACTOR))) == ()
    leaning = obj(DISTRACTOR, face=None)
    assert scene_problems([], (obj(TARGET), leaning)) == ("distractor has no resting face",)
    moving = ["distractor moving at 0.0100 m/s"]
    assert scene_problems(moving, (obj(TARGET), obj(DISTRACTOR))) == tuple(moving)
    # Off the table is checked explicitly, even with a face reported.
    assert scene_problems([], (obj(TARGET, off_table=True),)) == ("target is off the table",)


def final_objects(env, start):
    table = table_surface(env)
    return tuple(object_outcome(start[n], object_record(env, n), table=table) for n in env.blocks)


def set_state(env, name, position, velocity=None) -> None:
    joint = env.blocks[name].joints[0]
    env.sim.data.set_joint_qpos(joint, np.concatenate([position, [1.0, 0.0, 0.0, 0.0]]))
    env.sim.data.set_joint_qvel(joint, np.zeros(6) if velocity is None else velocity)
    env.sim.forward()


def test_scene_problems_from_simulated_final_states(env) -> None:
    settled(env)
    start = {n: object_record(env, n) for n in env.blocks}
    assert scene_problems(env.check_initial_state(), final_objects(env, start)) == ()
    resting = env.sim.data.xpos[env.block_body_ids[DISTRACTOR]].copy()

    set_state(env, DISTRACTOR, resting, [0.01, 0, 0, 0, 0, 0])  # moving
    problems = scene_problems(env.check_initial_state(), final_objects(env, start))
    assert problems[0].startswith("distractor moving at")
    assert "distractor has no resting face" in problems

    set_state(env, DISTRACTOR, resting + [0, 0, 0.02])  # still, but unsupported
    assert env.check_initial_state() == []  # the initial-state check alone passes
    problems = scene_problems(env.check_initial_state(), final_objects(env, start))
    assert problems == ("distractor has no resting face",)

    on_floor = [0.5, 0.0, DISTRACTOR_TALL.size[2] / 2]  # beyond the table's edge
    set_state(env, DISTRACTOR, on_floor)
    problems = scene_problems(env.check_initial_state(), final_objects(env, start))
    assert "distractor is off the table" in problems
    assert "distractor has no resting face" in problems


def test_readiness_problems() -> None:
    ok = [PhaseResult("withdraw", True, 3, 0.0, 0.0)]
    free = {TARGET: ("table",)}
    assert readiness_problems(ok, "empty", free, frozenset({("table", TARGET)})) == ()
    timed_out = [PhaseResult("withdraw", False, 100, 0.02, 0.0)]
    assert readiness_problems(timed_out, "empty", free, frozenset()) == ("withdraw timed out",)
    retract = [PhaseResult("retract", False, 60, 0.02, 0.0)]
    assert readiness_problems(retract, "empty", free, frozenset()) == ("retract timed out",)
    held = {TARGET: ("fingers",)}
    assert readiness_problems(ok, "held", held, frozenset()) == (
        "holding held: the robot touches target",
    )
    pairs = frozenset({("fingers", "table"), ("fingers", "fingers")})  # the latter: structural
    assert readiness_problems(ok, "empty", free, pairs) == ("fingers-table contact",)


def test_held_radius_is_a_diagnostic_and_the_slip_limit_is_10_mm() -> None:
    # Outcome rules 3: the 2 cm grasp-point radius is proximity only (and the near_grip term
    # of the final holding assessment); the held criterion's slip limit is 10 mm.
    assert HELD_RADIUS == 0.02
    assert primitives.HELD_SLIP == pick_place.HELD_SLIP == 0.010
