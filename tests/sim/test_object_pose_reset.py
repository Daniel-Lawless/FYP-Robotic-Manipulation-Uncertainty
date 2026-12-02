from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("robosuite")
import mujoco  # noqa: E402
import robosuite  # noqa: E402

from robot_uncertainty.sim.pick_place import pick_and_place  # noqa: E402
from robot_uncertainty.sim.primitives import settle  # noqa: E402
from robot_uncertainty.sim.scene import (  # noqa: E402
    DISTRACTOR_TALL,
    BlockSpec,
    Placement,
    TabletopConfig,
    sample_layout,
)
from robot_uncertainty.sim.tabletop import (  # noqa: E402
    POSE_QUAT_NORM_TOLERANCE,
    TabletopEnv,
    make_tabletop_env,
)

REFERENCE_QPOS = Path(__file__).parent / "data" / "m1_2_reference_qpos.npz"  # M1.2 regression
TARGET, DISTRACTOR = "target", "distractor"
CONFIG = TabletopConfig(blocks=(BlockSpec(TARGET), DISTRACTOR_TALL))
TABLE_Z = CONFIG.table_height
UPRIGHT = (1.0, 0.0, 0.0, 0.0)


@pytest.fixture(scope="module")
def env():
    env = make_tabletop_env(CONFIG, seed=0)
    yield env
    env.close()


@pytest.fixture(scope="module")
def ref():
    """A second env for legacy reference resets."""
    env = make_tabletop_env(CONFIG, seed=0)
    yield env
    env.close()


def generator_poses(env, scene_seed: int) -> dict[str, np.ndarray]:
    """The full poses the generator's layout for scene_seed is written as (set_block_pose)."""
    layout = sample_layout(env.config, scene_seed)
    poses = {}
    for spec in env.config.blocks:
        p = layout[spec.name]
        pos = env.table_offset + [p.x, p.y, spec.half_size[2]]
        poses[spec.name] = np.concatenate([pos, [np.cos(p.yaw / 2), 0.0, 0.0, np.sin(p.yaw / 2)]])
    return poses


def block_qpos(env, name: str) -> np.ndarray:
    start, end = env.sim.model.get_joint_qpos_addr(env.blocks[name].joints[0])
    return env.sim.data.qpos[start:end].copy()


def block_qvel(env, name: str) -> np.ndarray:
    start, end = env.sim.model.get_joint_qvel_addr(env.blocks[name].joints[0])
    return env.sim.data.qvel[start:end].copy()


def checked_state(env) -> dict:
    """Everything a reset sets that later steps read: MuJoCo's integration state and
    derived quantities, the controller goal and gripper accumulator, env counters."""
    model, data = env.sim.model._model, env.sim.data._data
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.zeros(mujoco.mj_stateSize(model, spec))
    mujoco.mj_getState(model, data, state, spec)
    robot = env.robots[0]
    arm = robot.composite_controller.part_controllers["right"]
    return {
        "state": state,
        "xpos": data.xpos.copy(),
        "xquat": data.xquat.copy(),
        "site_xpos": data.site_xpos.copy(),
        "qacc": data.qacc.copy(),
        "contacts": np.array([[c.geom1, c.geom2, c.dist] for c in data.contact[: data.ncon]]),
        "goal": np.concatenate([np.ravel(arm.goal_pos), np.ravel(arm.goal_ori)])
        if arm.goal_pos is not None
        else None,
        "initial_joint": np.array(arm.initial_joint),
        "gripper": np.array(robot.gripper["right"].current_action, dtype=float),
        "counters": (env.timestep, env.cur_time),
    }


def same(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(
        (a[k] is None and b[k] is None)
        or (a[k] is not None and b[k] is not None and np.array_equal(a[k], b[k]))
        for k in a
    )


def metadata(env) -> tuple:
    return (
        env.scene_seed,
        dict(env.layout),
        None if env.object_poses is None else {n: p.copy() for n, p in env.object_poses.items()},
        env._scene_seeds.bit_generator.state,
        env.rng.bit_generator.state,
    )


def same_metadata(a: tuple, b: tuple) -> bool:
    (seed_a, lay_a, poses_a, *rngs_a), (seed_b, lay_b, poses_b, *rngs_b) = a, b
    poses_same = (poses_a is None and poses_b is None) or (
        poses_a is not None
        and poses_b is not None
        and poses_a.keys() == poses_b.keys()
        and all(np.array_equal(poses_a[n], poses_b[n]) for n in poses_a)
    )
    return seed_a == seed_b and lay_a == lay_b and poses_same and rngs_a == rngs_b


def dirty(env) -> None:
    """Leave env mid-episode: blocks displaced, fingers closing, counters advanced."""
    env.reset(scene_seed=3)
    settle(env)
    for _ in range(4):
        env.step(np.array([0.3, -0.2, -0.4, 0.0, 0.0, 0.5, 1.0]))


def tilted(angle: float, axis=(1.0, 0.0, 0.0)) -> np.ndarray:
    axis = np.asarray(axis) / np.linalg.norm(axis)
    return np.concatenate([[np.cos(angle / 2)], np.sin(angle / 2) * axis])


# --- legacy equivalence and the override's anchor -----------------------------------------


@pytest.mark.parametrize("scene_seed", [0, 7])
def test_generator_poses_reset_bitwise_like_the_seeded_reset(env, ref, scene_seed) -> None:
    dirty(env)
    ref.reset(scene_seed=scene_seed)
    env.reset(object_poses=generator_poses(env, scene_seed))
    assert same(checked_state(env), checked_state(ref))
    obs, ref_obs = env._get_observations(force_update=True), ref._get_observations()
    assert obs.keys() == ref_obs.keys()
    assert all(np.array_equal(obs[k], ref_obs[k]) for k in obs)
    settle(env)
    settle(ref)
    assert same(checked_state(env), checked_state(ref))
    assert env.check_initial_state() == ref.check_initial_state() == []


def test_generator_poses_reproduce_the_frozen_m1_2_final_states() -> None:
    ref = np.load(REFERENCE_QPOS)
    versions = (
        str(ref["mujoco_version"]),
        str(ref["robosuite_version"]),
        str(ref["numpy_version"]),
    )
    if versions != (mujoco.__version__, robosuite.__version__, np.__version__):
        pytest.skip(f"references are for MuJoCo/robosuite/NumPy {versions}")
    env = make_tabletop_env(seed=0)
    try:
        for seed, expected in list(zip(ref["seeds"], ref["qpos"], strict=True))[:3]:
            env.reset(object_poses=generator_poses(env, int(seed)))
            settle(env)
            result = pick_and_place(env, "target")
            assert np.array_equal(env.sim.data.qpos, expected), f"seed {seed}"
            assert result.label.y == 1 and result.success
    finally:
        env.close()


def test_an_override_is_not_reused_by_later_ordinary_resets(env, ref) -> None:
    env.reset(object_poses=VALID)
    env.reset(scene_seed=5)
    ref.reset(scene_seed=5)
    assert same(checked_state(env), checked_state(ref))
    assert env.scene_seed == 5 and env.layout == sample_layout(CONFIG, 5)
    assert env.object_poses is None and env._pending_object_poses is None
    env.reset(object_poses=VALID)
    expected = np.random.default_rng()
    expected.bit_generator.state = env._scene_seeds.bit_generator.state
    env.reset()  # unseeded: the next scene seed of the env's own stream, as before
    assert env.scene_seed == int(expected.integers(2**31))
    assert env.layout == sample_layout(CONFIG, env.scene_seed) and env.object_poses is None


# --- full-pose reconstruction ---------------------------------------------------------------


def test_poses_are_written_exactly_with_zero_velocity(env) -> None:
    dirty(env)
    poses = {
        TARGET: np.array([0.03, -0.12, TABLE_Z + 0.07, *tilted(np.radians(25), (1, 2, 0))]),
        DISTRACTOR: np.array([-0.05, 0.02, TABLE_Z + 0.2, *tilted(np.radians(120), (0, 0, 1))]),
    }
    env.reset(object_poses=poses)
    for name, pose in poses.items():
        assert np.array_equal(block_qpos(env, name), pose)  # height and tilt kept, not projected
        assert np.array_equal(block_qvel(env, name), np.zeros(6))
        body = env.block_body_ids[name]
        assert np.allclose(env.sim.data.xpos[body], pose[:3], atol=1e-12)  # derived state updated
        assert np.allclose(env.sim.data.xquat[body], pose[3:], atol=1e-12)
        observed = env.observe().object(name)
        assert np.allclose(observed.position, pose[:3], atol=1e-12)


def test_the_robot_is_reset_as_by_a_seeded_reset(env, ref) -> None:
    dirty(env)
    env.reset(object_poses=generator_poses(env, 11) | {TARGET: (0.0, 0.18, 0.84, *UPRIGHT)})
    ref.reset(scene_seed=11)
    a, b = checked_state(env), checked_state(ref)
    for key in ("goal", "initial_joint", "gripper", "counters"):
        assert np.array_equal(a[key], b[key]), key
    robot = env.robots[0]
    for idx in (robot._ref_joint_pos_indexes, robot._ref_gripper_joint_pos_indexes["right"]):
        assert np.array_equal(env.sim.data.qpos[idx], ref.sim.data.qpos[idx])
        assert np.array_equal(env.sim.data.qvel[idx], ref.sim.data.qvel[idx])


def test_a_target_inside_the_goal_is_accepted_and_stays_there(env) -> None:
    goal_x, goal_y = CONFIG.goal.center
    target = (goal_x, goal_y, TABLE_Z + BlockSpec(TARGET).half_size[2], *tilted(0.4, (0, 0, 1)))
    poses = {TARGET: target, DISTRACTOR: generator_poses(env, 0)[DISTRACTOR]}
    env.reset(object_poses=poses)
    assert np.array_equal(block_qpos(env, TARGET), target)
    settle(env)
    assert np.linalg.norm(block_qpos(env, TARGET)[:2] - (goal_x, goal_y)) < 1e-3
    assert env.check_initial_state() == []


def test_blocks_are_matched_by_name_whatever_the_mapping_order(env, ref) -> None:
    poses = generator_poses(env, 2)
    swapped = {TARGET: poses[DISTRACTOR].copy(), DISTRACTOR: poses[TARGET].copy()}
    swapped[TARGET][2], swapped[DISTRACTOR][2] = (
        TABLE_Z + CONFIG.blocks[0].half_size[2],
        TABLE_Z + CONFIG.blocks[1].half_size[2],
    )
    env.reset(object_poses=swapped)
    ref.reset(object_poses=dict(reversed(list(swapped.items()))))
    for name in (TARGET, DISTRACTOR):
        assert np.array_equal(block_qpos(env, name), swapped[name])
    assert same(checked_state(env), checked_state(ref))


def test_identical_inputs_rebuild_identical_states_from_any_prior_state(env, ref) -> None:
    poses = {
        TARGET: (0.02, -0.08, TABLE_Z + 0.06, *tilted(np.radians(10), (1, 0, 0))),
        DISTRACTOR: (-0.06, 0.0, TABLE_Z + 0.05, *UPRIGHT),
    }
    ref.reset(object_poses=poses)
    settle(ref)
    reference = checked_state(ref)
    for prepare in (lambda: None, lambda: dirty(env), lambda: env.reset(object_poses=poses)):
        prepare()
        env.reset(object_poses=poses)
        settle(env)
        assert same(checked_state(env), reference)


def test_a_settled_endpoint_can_be_given_back_as_input(env) -> None:
    env.reset(scene_seed=4)
    settle(env)
    for _ in range(6):
        env.step(np.array([0.0, 0.0, -0.3, 0.0, 0.0, 0.0, 1.0]))
    endpoint = {name: block_qpos(env, name) for name in (TARGET, DISTRACTOR)}
    env.reset(object_poses=endpoint)
    for name, pose in endpoint.items():
        assert np.array_equal(block_qpos(env, name), pose)


# --- invalid input ----------------------------------------------------------------------------

VALID = {TARGET: (0.0, -0.1, TABLE_Z + 0.04, *UPRIGHT), DISTRACTOR: (0.1, -0.1, 0.9, *UPRIGHT)}
INVALID = {
    "missing-block": {TARGET: VALID[TARGET]},
    "unknown-block": VALID | {"cup": VALID[TARGET]},
    "non-string-name": VALID | {0: VALID[TARGET]},
    "too-short": VALID | {TARGET: VALID[TARGET][:6]},
    "too-long": VALID | {TARGET: (*VALID[TARGET], 0.0)},
    "nested": VALID | {TARGET: [VALID[TARGET]]},
    "ragged": VALID | {TARGET: (VALID[TARGET][:3], VALID[TARGET][3:])},
    "scalar": VALID | {TARGET: 0.5},
    "none": VALID | {TARGET: None},
    "strings": VALID | {TARGET: tuple(str(v) for v in VALID[TARGET])},
    "bools": VALID | {TARGET: (True, False, True, True, False, False, False)},
    # one bool among numbers: NumPy would coerce it to 0.0 or 1.0, a valid-looking pose
    "false-in-position": VALID | {TARGET: (False, -0.1, 0.84, 1.0, 0.0, 0.0, 0.0)},
    "true-in-quaternion": VALID | {TARGET: (0.0, -0.1, 0.84, True, 0.0, 0.0, 0.0)},
    "numpy-false-in-position": VALID | {TARGET: [np.False_, -0.1, 0.84, 1.0, 0.0, 0.0, 0.0]},
    "numpy-true-in-quaternion": VALID | {DISTRACTOR: (0.1, -0.1, 0.9, np.True_, 0, 0, 0)},
    "numpy-0d-false-in-position": VALID | {TARGET: [np.array(False), -0.1, 0.84, 1, 0, 0, 0]},
    "numpy-0d-true-in-quaternion": VALID | {DISTRACTOR: (0.1, -0.1, 0.9, np.array(True), 0, 0, 0)},
    "bool-in-object-array": VALID
    | {TARGET: np.array([0.0, -0.1, 0.84, True, 0.0, 0.0, 0.0], dtype=object)},
    "complex": VALID | {TARGET: np.array(VALID[TARGET], dtype=complex)},
    "nan-x": VALID | {TARGET: (np.nan, *VALID[TARGET][1:])},
    "inf-z": VALID | {TARGET: (0.0, -0.1, np.inf, *UPRIGHT)},
    "nan-quaternion": VALID | {DISTRACTOR: (0.1, -0.1, 0.9, np.nan, 0.0, 0.0, 1.0)},
    "-inf-quaternion": VALID | {DISTRACTOR: (0.1, -0.1, 0.9, 1.0, -np.inf, 0.0, 0.0)},
    "zero-quaternion": VALID | {TARGET: (0.0, -0.1, 0.84, 0.0, 0.0, 0.0, 0.0)},
    "unnormalised-quaternion": VALID | {TARGET: (0.0, -0.1, 0.84, 2.0, 0.0, 0.0, 0.0)},
    "rounded-quaternion": VALID | {TARGET: (0.0, -0.1, 0.84, 0.7071, 0.0, 0.0, 0.7071)},
    "just-off-unit": VALID | {TARGET: (0.0, -0.1, 0.84, 1 + 1e-8, 0.0, 0.0, 0.0)},
}


@pytest.mark.parametrize("poses", INVALID.values(), ids=INVALID.keys())
def test_invalid_poses_are_rejected_before_anything_changes(env, ref, poses) -> None:
    dirty(env)
    before, meta = checked_state(env), metadata(env)
    with pytest.raises(ValueError, match="invalid object_poses"):
        env.reset(object_poses=poses)
    assert same(checked_state(env), before)
    assert same_metadata(metadata(env), meta)
    assert env._pending_object_poses is None
    env.reset(scene_seed=6)  # and the env is still sound
    ref.reset(scene_seed=6)
    assert same(checked_state(env), checked_state(ref))


@pytest.mark.parametrize(
    "call",
    [
        lambda env: env.reset(object_poses=[(TARGET, VALID[TARGET])]),
        lambda env: env.reset(scene_seed=1, object_poses=VALID),
    ],
    ids=["not-a-mapping", "with-scene-seed"],
)
def test_malformed_calls_are_rejected_before_anything_changes(env, call) -> None:
    dirty(env)
    before, meta = checked_state(env), metadata(env)
    with pytest.raises((TypeError, ValueError)):
        call(env)
    assert same(checked_state(env), before)
    assert same_metadata(metadata(env), meta)


def test_every_problem_is_reported_at_once(env) -> None:
    poses = {TARGET: (np.nan,) * 7, "cup": VALID[TARGET]}
    with pytest.raises(ValueError) as info:
        env.reset(object_poses=poses)
    message = str(info.value)
    assert "missing blocks ['distractor']" in message
    assert "'cup'" in message and "target: non-finite" in message


def test_valid_quaternions_are_written_unchanged_within_the_tolerance(env) -> None:
    near = np.array([1.0 + 0.5 * POSE_QUAT_NORM_TOLERANCE, 0.0, 0.0, 0.0])
    negated = -tilted(0.3, (0, 0, 1))  # the same rotation, sign kept as given
    poses = {
        TARGET: np.array([0.0, -0.1, TABLE_Z + 0.04, *near]),
        DISTRACTOR: np.array([0.1, -0.1, 0.9, *negated]),
    }
    env.reset(object_poses=poses)
    assert np.array_equal(block_qpos(env, TARGET)[3:], near)
    assert np.array_equal(block_qpos(env, DISTRACTOR)[3:], negated)
    # float32 and integer inputs are real numbers too, written as their float64 values
    env.reset(
        object_poses={n: np.asarray(p, dtype=np.float32) for n, p in VALID.items()}
        | {DISTRACTOR: (0, 0, 1, 1, 0, 0, 0)}
    )
    assert np.array_equal(block_qpos(env, DISTRACTOR), [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0])


NUMERIC_FORMS = {
    "float-tuple": lambda p: tuple(float(v) for v in p),
    "int-list": lambda p: [int(v) for v in p],
    "numpy-scalars": lambda p: [np.float64(v) for v in p],
    "numpy-ints": lambda p: [np.int64(v) for v in p],
    "float64-array": lambda p: np.array(p, dtype=np.float64),
    "int-array": lambda p: np.array(p, dtype=np.int32),
    "0d-float-arrays": lambda p: [np.array(float(v)) for v in p],
    "0d-int-arrays": lambda p: [np.array(int(v)) for v in p],
}


@pytest.mark.parametrize("form", NUMERIC_FORMS.values(), ids=NUMERIC_FORMS.keys())
def test_numeric_sequences_and_arrays_are_accepted_unchanged(env, form) -> None:
    pose = (0, 0, 1, 1, 0, 0, 0)  # exact in every form: integers, unit quaternion
    env.reset(object_poses={TARGET: form(pose), DISTRACTOR: VALID[DISTRACTOR]})
    assert np.array_equal(block_qpos(env, TARGET), np.array(pose, dtype=np.float64))
    assert env.object_poses[TARGET].dtype == np.float64


# --- failure cleanup --------------------------------------------------------------------------


@pytest.mark.parametrize("first", ["seeded", "explicit"])
@pytest.mark.parametrize("where", ["robot-reset", "after-writes"])
def test_a_failing_reset_clears_the_override_and_the_env_recovers(
    env, ref, monkeypatch, where, first
) -> None:
    dirty(env)

    def fail(*args, **kwargs):
        raise RuntimeError("injected")

    if where == "robot-reset":  # inside robosuite's _reset_internal, before the poses
        monkeypatch.setattr(env.robots[0], "reset", fail)
    else:  # robosuite's last step of reset, after the poses are written
        monkeypatch.setattr(env, "update_state", fail)
    with pytest.raises(RuntimeError, match="injected"):
        env.reset(object_poses=VALID)
    monkeypatch.undo()
    assert env._pending_object_poses is None
    recoveries = [{"scene_seed": 8}, {"object_poses": VALID}]  # either may come first
    for kwargs in recoveries if first == "seeded" else recoveries[::-1]:
        env.reset(**kwargs)
        ref.reset(**kwargs)
        assert same(checked_state(env), checked_state(ref))
        assert same_metadata(metadata(env)[:3] + (0, 0), metadata(ref)[:3] + (0, 0))


# --- metadata ---------------------------------------------------------------------------------


def test_explicit_resets_record_their_poses_and_no_generated_layout(env) -> None:
    rng_before = env.rng.bit_generator.state
    env.reset(scene_seed=9)
    assert env.scene_seed == 9 and env.layout == sample_layout(CONFIG, 9)
    assert env.object_poses is None
    rng_after_seeded = env.rng.bit_generator.state
    env.rng.bit_generator.state = rng_before
    given = {TARGET: list(VALID[TARGET]), DISTRACTOR: np.array(VALID[DISTRACTOR])}
    seeds = env._scene_seeds.bit_generator.state
    env.reset(object_poses=given)
    assert env.scene_seed is None and env.layout == {}
    truth = env.true_state()
    assert truth.scene_seed is None and truth.layout == {}
    assert env.object_poses.keys() == {TARGET, DISTRACTOR}
    for name in given:
        assert np.array_equal(env.object_poses[name], VALID[name])
        assert env.object_poses[name].dtype == np.float64
        assert not env.object_poses[name].flags.writeable
    given[TARGET][0] = 99.0  # a copy: the caller's mapping can't change the record
    given[DISTRACTOR][0] = 99.0
    assert env.object_poses[TARGET][0] == 0.0 and env.object_poses[DISTRACTOR][0] == 0.1
    # no scene seed was drawn; env.rng (not rewound by resets) moved as a seeded reset moves it
    assert env._scene_seeds.bit_generator.state == seeds
    assert env.rng.bit_generator.state == rng_after_seeded


def test_set_layout_needs_every_block_after_an_explicit_reset(env) -> None:
    env.reset(object_poses=VALID)
    with pytest.raises(ValueError, match=r"no layout for \['distractor'\]"):
        env.set_layout({TARGET: Placement(0.0, -0.1, 0.0)})
    assert env.layout == {}
    full = {TARGET: Placement(0.0, -0.1, 0.0), DISTRACTOR: Placement(0.1, -0.1, 0.0)}
    env.set_layout(full)
    assert env.layout == full


# --- construction-time poses (initial_object_poses) ---------------------------------------


@pytest.fixture
def load_model_calls(monkeypatch) -> list:
    """Calls of TabletopEnv._load_model, each refused, so no model is ever built."""
    calls = []

    def refuse(self):
        calls.append(self)
        raise RuntimeError("model built")

    monkeypatch.setattr(TabletopEnv, "_load_model", refuse)
    return calls


@pytest.mark.parametrize("poses", INVALID.values(), ids=INVALID.keys())
def test_invalid_initial_poses_are_rejected_before_the_model_is_built(
    load_model_calls, poses
) -> None:
    with pytest.raises(ValueError, match="invalid object_poses"):
        make_tabletop_env(CONFIG, seed=0, initial_object_poses=poses)
    assert load_model_calls == []


def test_non_mapping_initial_poses_are_rejected_before_the_model_is_built(
    load_model_calls,
) -> None:
    with pytest.raises(TypeError, match="must be a mapping"):
        make_tabletop_env(CONFIG, seed=0, initial_object_poses=[(TARGET, VALID[TARGET])])
    assert load_model_calls == []
    # The spy does intercept construction: valid poses get as far as building the model.
    with pytest.raises(RuntimeError, match="model built"):
        make_tabletop_env(CONFIG, seed=0, initial_object_poses=VALID)
    assert len(load_model_calls) == 1


def test_initial_poses_are_written_exactly_and_used_for_construction_only(ref) -> None:
    given = {
        TARGET: [0.03, -0.12, TABLE_Z + 0.07, *tilted(np.radians(25), (1, 2, 0))],
        DISTRACTOR: np.array([-0.05, 0.02, TABLE_Z + 0.2, *tilted(np.radians(120), (0, 0, 1))]),
    }
    expected = {n: np.array(p, dtype=np.float64) for n, p in given.items()}
    env = make_tabletop_env(CONFIG, seed=3, initial_object_poses=given)
    try:
        # Nothing drawn: no scene seed, no layout, the scene-seed stream untouched.
        assert env.scene_seed is None and env.layout == {}
        truth = env.true_state()
        assert truth.scene_seed is None and truth.layout == {}
        assert env._pending_object_poses is None
        fresh = np.random.default_rng(3)
        assert env._scene_seeds.bit_generator.state == fresh.bit_generator.state
        for name, pose in expected.items():
            assert np.array_equal(block_qpos(env, name), pose)
            assert np.array_equal(block_qvel(env, name), np.zeros(6))
            recorded = env.object_poses[name]
            assert np.array_equal(recorded, pose) and recorded.dtype == np.float64
            assert not recorded.flags.writeable
        given[TARGET][0] = 99.0  # a copy: the caller's mapping can't change the record
        given[DISTRACTOR][0] = 99.0
        assert env.object_poses[TARGET][0] == 0.03 and env.object_poses[DISTRACTOR][0] == -0.05
        # The robot starts as after any reset.
        ref.reset(object_poses=expected)
        robot, ref_robot = env.robots[0], ref.robots[0]
        assert np.array_equal(
            env.sim.data.qpos[robot._ref_joint_pos_indexes],
            ref.sim.data.qpos[ref_robot._ref_joint_pos_indexes],
        )

        # Later resets work as usual and never fall back on the initial poses.
        env.reset(object_poses=VALID)
        for name in (TARGET, DISTRACTOR):
            assert np.array_equal(block_qpos(env, name), VALID[name])
            assert np.array_equal(env.object_poses[name], VALID[name])
        assert env.scene_seed is None and env.layout == {}
        env.reset(scene_seed=5)
        ref.reset(scene_seed=5)
        assert same(checked_state(env), checked_state(ref))
        assert env.scene_seed == 5 and env.layout == sample_layout(CONFIG, 5)
        assert env.object_poses is None and env._pending_object_poses is None
        env.reset()  # unseeded: the first seed of the stream, which construction left unused
        assert env.scene_seed == int(fresh.integers(2**31))
        assert env.layout == sample_layout(CONFIG, env.scene_seed) and env.object_poses is None
        generated = generator_poses(env, env.scene_seed)
        for name in (TARGET, DISTRACTOR):
            assert np.array_equal(block_qpos(env, name), generated[name])
    finally:
        env.close()


def test_a_failing_construction_clears_the_initial_poses(monkeypatch) -> None:
    original = TabletopEnv._reset_internal
    built = []

    def failing(self):
        built.append(self)
        assert self._pending_object_poses is not None  # the construction reset reads them
        original(self)
        raise RuntimeError("injected")

    monkeypatch.setattr(TabletopEnv, "_reset_internal", failing)
    with pytest.raises(RuntimeError, match="injected"):
        make_tabletop_env(CONFIG, seed=0, initial_object_poses=VALID)
    monkeypatch.undo()
    assert len(built) == 1
    try:
        assert built[0]._pending_object_poses is None
    finally:
        built[0].close()  # the half-built env's simulation
