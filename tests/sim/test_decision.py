import dataclasses
import json
import math
import os
import struct
import subprocess
import sys
from contextlib import contextmanager

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("robosuite")

from robot_uncertainty.sim import decision  # noqa: E402
from robot_uncertainty.sim.contact_params import geom_friction  # noqa: E402
from robot_uncertainty.sim.decision import (  # noqa: E402
    ARM_STATE,
    GRIPPER_CONTROLLER_STATE,
    SETTLE_STEPS,
    WITNESS_FIELDS,
    DecisionLineage,
    DecisionMismatch,
    DecisionSnapshot,
    InadmissibleDecision,
    IncompatibleEnvironment,
    ModelMutated,
    SnapshotError,
    decode_snapshot,
    encode_snapshot,
    generated_object_poses,
    is_visual_model_field,
    layout_object_poses,
    make_decision_env,
    model_physics_fields,
    prepare_decision,
    read_witness,
    restore_decision,
)
from robot_uncertainty.sim.distractor_trials import carry_path_scenes, start  # noqa: E402
from robot_uncertainty.sim.pick_place import pick_and_place  # noqa: E402
from robot_uncertainty.sim.primitives import settle  # noqa: E402
from robot_uncertainty.sim.replay import (  # noqa: E402
    compare_replays,
    execute_from_snapshot,
    make_action_spec,
)
from robot_uncertainty.sim.scene import (  # noqa: E402
    DISTRACTOR_TALL,
    BlockSpec,
    Placement,
    TabletopConfig,
    sample_layout,
)
from robot_uncertainty.sim.tabletop import TabletopEnv, make_tabletop_env  # noqa: E402

DEFAULT = TabletopConfig()
WITH_DISTRACTOR = TabletopConfig(blocks=(BlockSpec("target"), DISTRACTOR_TALL))
# MjData arrays left out of the witness that differ between equivalent states: row
# addresses and counts of sparse solver matrices this model's dense Newton solver never
# fills (efc_AR and efc_Y are empty), views of unused arena memory whose contents change
# even when other MjData arrays are merely read through the bindings.
SOLVER_SCRATCH = {"efc_AR_rowadr", "efc_AR_rownnz", "efc_Y_rowadr", "efc_Y_rownnz"}


@pytest.fixture(scope="module")
def env():
    env = make_decision_env(seed=0)
    yield env
    env.close()


@pytest.fixture(scope="module")
def other():
    """A second decision env, with differently seeded random streams."""
    env = make_decision_env(seed=7)
    yield env
    env.close()


@pytest.fixture(scope="module")
def denv():
    env = make_decision_env(WITH_DISTRACTOR, seed=0)
    yield env
    env.close()


@pytest.fixture(scope="module")
def legacy():
    """Plain make_tabletop_env envs (no baseline), for the legacy construction paths."""
    envs = {"default": make_tabletop_env(seed=0), "distractor": make_tabletop_env(WITH_DISTRACTOR)}
    yield envs
    for e in envs.values():
        e.close()


@pytest.fixture(scope="module")
def snapshot(env):
    return prepare_decision(env, scene_seed=11, lineage=DecisionLineage(label="module"))


def values(env) -> dict:
    return dict(read_witness(env))


def same(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return decision._same_value(a, b)


def differing(a: dict, b: dict) -> list[str]:
    assert a.keys() == b.keys()
    return [k for k in a if not same(a[k], b[k])]


def data_arrays(env, skip=()) -> dict:
    data = env.sim.data._data
    out = {}
    for name in dir(data):
        if name in skip:
            continue
        value = getattr(data, name, None) if not name.startswith("_") else None
        if isinstance(value, np.ndarray):
            out[name] = value.copy()
    return out


def everything(env) -> tuple:
    """All MjData arrays (but the unused scratch), the witness values, the scene metadata
    and the RNG states."""
    meta = (
        env.scene_seed,
        dict(env.layout),
        None if env.object_poses is None else {n: p.tobytes() for n, p in env.object_poses.items()},
        repr(env._scene_seeds.bit_generator.state),
        repr(env.rng.bit_generator.state),
    )
    return data_arrays(env, skip=SOLVER_SCRATCH), values(env), meta


def unchanged(before: tuple, after: tuple) -> bool:
    return (
        not differing(before[0], after[0])
        and not differing(before[1], after[1])
        and (before[2] == after[2])
    )


def dirty(env) -> None:
    """Leave env mid-episode: blocks displaced, fingers closing, counters advanced."""
    env.reset(scene_seed=3)
    settle(env)
    for _ in range(4):
        env.step(np.array([0.3, -0.2, -0.4, 0.0, 0.0, 0.5, 1.0]))


def block_qpos(env, name: str) -> np.ndarray:
    start_, end = env.sim.model.get_joint_qpos_addr(env.blocks[name].joints[0])
    return env.sim.data.qpos[start_:end].copy()


def tilted(angle: float) -> list[float]:
    return [math.cos(angle / 2), math.sin(angle / 2), 0.0, 0.0]


def assert_state_identity(env, snapshot: DecisionSnapshot) -> None:
    """The state env is in has exactly the snapshot's recorded state identity."""
    assert decision._state_id(decision._witness(read_witness(env))) == snapshot.state_id


def rebuilt(snapshot: DecisionSnapshot, **changes) -> DecisionSnapshot:
    """A copy with some fields changed and every id recomputed: internally consistent."""
    fields = {f.name: getattr(snapshot, f.name) for f in dataclasses.fields(snapshot)}
    for name in ("compatibility_id", "state_id", "snapshot_id"):
        del fields[name]
    return decision._new_snapshot(**{**fields, **changes})


# --- construction and restoration -------------------------------------------------------


def test_restore_rebuilds_the_state_bitwise_in_fresh_reused_and_dirty_envs(env, snapshot) -> None:
    restore_decision(env, snapshot)
    expected = values(env)
    fresh = make_decision_env(seed=99)
    try:
        observation = restore_decision(fresh, snapshot)
        assert differing(values(fresh), expected) == []
        assert_state_identity(fresh, snapshot)
        body = fresh.block_body_ids["target"]  # observe() reads the derived body pose
        assert np.array_equal(observation.object("target").position, fresh.sim.data.xpos[body])
    finally:
        fresh.close()
    dirty(env)
    restore_decision(env, snapshot)
    assert differing(values(env), expected) == []
    restore_decision(env, snapshot)  # reused, straight after a restore
    assert differing(values(env), expected) == []
    pick_and_place(env, "target")  # a full manipulation, gripper closed and reopened
    restore_decision(env, snapshot)
    assert differing(values(env), expected) == []
    assert_state_identity(env, snapshot)


def test_restores_in_any_order_leave_no_hidden_state(env, other) -> None:
    snapshots, expected = [], []
    for seed in (0, 7, 123, 2024):
        snapshots.append(prepare_decision(env, scene_seed=seed))
        expected.append(values(env))
    order = [3, 1, 0, 2, 2, 3, 0, 1]
    for i in order:
        restore_decision(other, snapshots[i])
        assert differing(values(other), expected[i]) == [], f"snapshot {i}"
        assert_state_identity(other, snapshots[i])
    assert len({s.state_id for s in snapshots}) == len(snapshots)


def test_explicit_distractor_scenes_round_trip(denv) -> None:
    scenes = carry_path_scenes(count=2)
    snapshots = [
        prepare_decision(
            denv,
            object_poses=layout_object_poses(WITH_DISTRACTOR, s.layout),
            lineage=DecisionLineage(label=s.config),
        )
        for s in scenes
    ]
    for s in snapshots:
        restore_decision(denv, s)
        expected = values(denv)
        pick_and_place(denv, "target")
        restore_decision(denv, s)
        assert differing(values(denv), expected) == []
    assert snapshots[0].lineage.scene_seed is None


# --- constructor inputs -----------------------------------------------------------------


def test_snapshot_keeps_the_given_poses_exactly(env) -> None:
    X = {"target": np.array([0.0312, -0.1087, 0.84, 0.0, -0.0, 0.0, 1.0])}
    s = prepare_decision(env, object_poses=X)
    pose = s.constructor_poses[0][1]
    assert s.constructor_poses[0][0] == "target"
    assert struct.pack("<7d", *pose) == X["target"].tobytes()  # bit for bit, -0.0 kept
    assert math.copysign(1.0, pose[4]) == -1.0
    X["target"][0] = 9.0  # the caller's array is not shared
    assert s.constructor_poses[0][1][0] == 0.0312
    # The audit poses are those of the built state, and are not the inputs.
    assert np.array_equal(s.boundary_object_poses[0][1], block_qpos(env, "target"))
    assert s.boundary_object_poses[0][1] != pose
    before = encode_snapshot(s)
    dirty(env)  # stepping the env later cannot reach into the snapshot
    assert encode_snapshot(s) == before


def test_restore_constructs_from_the_constructor_poses_not_the_audit_poses(
    env, snapshot, monkeypatch
) -> None:
    calls = []
    original = TabletopEnv.reset

    def spy(self, *args, **kwargs):
        calls.append(kwargs.get("object_poses"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(TabletopEnv, "reset", spy)
    restore_decision(env, snapshot)
    assert len(calls) == 1
    given = calls[0]["target"]
    assert given.tobytes() == struct.pack("<7d", *snapshot.constructor_poses[0][1])
    assert given.tobytes() != struct.pack("<7d", *snapshot.boundary_object_poses[0][1])


def test_building_from_the_settled_poses_is_a_different_state(env, snapshot) -> None:
    # Settling is not idempotent: the settled poses, used as inputs, build another state.
    settled = {n: np.array(p) for n, p in snapshot.boundary_object_poses}
    again = prepare_decision(env, object_poses=settled)
    assert again.state_id != snapshot.state_id
    # So a record that swapped them in as its inputs fails: before anything changes if its
    # lineage names the generator seed (they are not that seed's poses), else on
    # verification against the witness.
    swapped = rebuilt(snapshot, constructor_poses=snapshot.boundary_object_poses)
    with pytest.raises(SnapshotError, match="lineage scene_seed"):
        restore_decision(env, swapped)
    swapped = rebuilt(swapped, lineage=DecisionLineage())
    with pytest.raises(DecisionMismatch) as error:
        restore_decision(env, swapped)
    assert "mujoco.integration_state" in error.value.fields


@pytest.mark.parametrize("config_name", ["default", "distractor"])
def test_generated_object_poses_match_the_seeded_reset_bitwise(legacy, config_name) -> None:
    ref = legacy[config_name]
    for seed in range(25):
        poses = generated_object_poses(ref.config, seed)
        ref.reset(scene_seed=seed)
        assert list(poses) == [b.name for b in ref.config.blocks]
        for name, pose in poses.items():
            assert pose.dtype == np.float64
            assert block_qpos(ref, name).tobytes() == pose.tobytes(), (seed, name)


@pytest.mark.parametrize("seed", [0, 5, 1000])
def test_generated_decision_matches_the_legacy_construction(env, legacy, seed) -> None:
    ref = legacy["default"]
    ref.reset(scene_seed=seed)
    settle(ref)
    s = prepare_decision(env, scene_seed=seed)
    assert differing(values(env), values(ref)) == []
    assert s.lineage == DecisionLineage(scene_seed=seed)
    # The env reports an explicit reset: its inputs were these poses, nothing was drawn.
    assert env.scene_seed is None and env.layout == {}
    assert env.object_poses["target"].tobytes() == s.inputs()["target"].tobytes()


def test_layout_poses_match_reset_then_set_layout(denv, legacy) -> None:
    ref = legacy["distractor"]
    for scene in carry_path_scenes(count=2):
        assert start(ref, scene) == []  # the distractor trials' path
        prepare_decision(denv, object_poses=layout_object_poses(WITH_DISTRACTOR, scene.layout))
        assert differing(values(denv), values(ref)) == [], scene.config


# --- the witness --------------------------------------------------------------------------


def numeric_attributes(obj) -> dict:
    out = {}
    for name, value in vars(obj).items():
        if value is None or isinstance(value, (np.ndarray, bool, int, float, np.number)):
            out[name] = None if value is None else np.array(value)
    return out


def controller_state(env) -> dict:
    robot = env.robots[0]
    parts = {
        "arm": robot.part_controllers["right"],
        "gripper_controller": robot.part_controllers["right_gripper"],
        "gripper": robot.gripper["right"],
        "robot": robot,
        "env": env,
    }
    return {f"{p}.{k}": v for p, obj in parts.items() for k, v in numeric_attributes(obj).items()}


def test_witness_covers_every_changing_simulator_and_controller_value(env, snapshot) -> None:
    fresh = make_decision_env(seed=5)
    try:
        restore_decision(fresh, snapshot)
        pick_and_place(env, "target")
        restore_decision(env, snapshot)
        # Every MjData array is equal but the solver's sparse-index scratch...
        assert set(differing(data_arrays(fresh), data_arrays(env))) <= SOLVER_SCRATCH
        # ...and every numeric attribute of the controllers, gripper, robot and env but
        # the env's seed (the random streams are outside the state).
        assert differing(controller_state(fresh), controller_state(env)) == ["env.seed"]
        # The scratch is not carried: identical actions keep the two states identical.
        for action in ([0.2, 0.1, -0.3, 0.0, 0.1, 0.2, 1.0], [0.0, -0.4, 0.2, 0.1, 0.0, 0.0, -1.0]):
            for e in (fresh, env):
                for _ in range(3):
                    e.step(np.array(action))
            assert differing(values(fresh), values(env)) == []
            assert set(differing(data_arrays(fresh), data_arrays(env))) <= SOLVER_SCRATCH
    finally:
        fresh.close()
    arm, gripper = (env.robots[0].part_controllers[k] for k in ("right", "right_gripper"))
    assert set(ARM_STATE) <= set(vars(arm)) and set(GRIPPER_CONTROLLER_STATE) <= set(vars(gripper))
    assert len(set(WITNESS_FIELDS)) == len(WITNESS_FIELDS)
    assert tuple(f.name for f in snapshot.witness.fields) == WITNESS_FIELDS


def test_reading_the_witness_changes_nothing(env, snapshot) -> None:
    restore_decision(env, snapshot)
    before, controllers = everything(env), controller_state(env)
    read_witness(env)
    read_witness(env)
    assert unchanged(before, everything(env))
    assert differing(controllers, controller_state(env)) == []


# --- compatibility ------------------------------------------------------------------------


def test_only_envs_made_by_make_decision_env_are_accepted(legacy, snapshot) -> None:
    ref = legacy["default"]
    ref.reset(scene_seed=1)
    settle(ref)
    before = everything(ref)
    with pytest.raises(IncompatibleEnvironment) as error:
        prepare_decision(ref, scene_seed=1)
    assert error.value.parts == ["provenance"]
    with pytest.raises(IncompatibleEnvironment):
        restore_decision(ref, snapshot)
    assert unchanged(before, everything(ref))


def test_a_snapshot_from_another_configuration_is_rejected_before_anything_changes(
    denv, snapshot
) -> None:
    before = everything(denv)
    with pytest.raises(IncompatibleEnvironment) as error:
        restore_decision(denv, snapshot)
    assert {"model", "config", "objects"} <= set(error.value.parts)
    assert unchanged(before, everything(denv))
    renamed = make_decision_env(TabletopConfig(blocks=(BlockSpec("cube"),)))
    try:  # the same block under another name: another object identity
        with pytest.raises(IncompatibleEnvironment) as error:
            restore_decision(renamed, snapshot)
        assert {"config", "objects"} <= set(error.value.parts)
    finally:
        renamed.close()


@contextmanager
def changed(array: np.ndarray, index, value):
    saved = array[index].copy()
    array[index] = value
    try:
        yield
    finally:
        array[index] = saved


@contextmanager
def changed_item(mapping: dict, key: str, value):
    saved = mapping[key]
    mapping[key] = value
    try:
        yield
    finally:
        mapping[key] = saved


@contextmanager
def changed_attribute(obj, name: str, value):
    saved = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, saved)


def mutations(env) -> dict:
    model = env.sim.model._model
    body = env.block_body_ids["target"]
    geoms = [model.geom(g).id for g in env.blocks["target"].contact_geoms]
    return {
        "geom_friction": lambda: geom_friction(model, geoms, (0.5, 0.005, 0.0001)),
        "body_mass": lambda: changed(model.body_mass, body, model.body_mass[body] * 2),
        "body_inertia": lambda: changed(model.body_inertia, body, model.body_inertia[body] * 2),
        "opt.timestep": lambda: changed_attribute(model.opt, "timestep", 0.001),
        "opt.iterations": lambda: changed_attribute(model.opt, "iterations", 50),
        "stat.meaninertia": lambda: changed_attribute(model.stat, "meaninertia", 2.0),
    }


MODEL_FIELDS = [
    "geom_friction",
    "body_mass",
    "body_inertia",
    "opt.timestep",
    "opt.iterations",
    "stat.meaninertia",
]


@pytest.mark.parametrize("field", MODEL_FIELDS)
def test_model_mutations_are_named_and_rejected_before_reset(env, snapshot, field) -> None:
    restore_decision(env, snapshot)
    with mutations(env)[field]():
        before = everything(env)
        with pytest.raises(ModelMutated) as error:
            prepare_decision(env, scene_seed=2)
        assert error.value.fields == [field]
        with pytest.raises(ModelMutated):
            restore_decision(env, snapshot)
        assert unchanged(before, everything(env))
    # The baseline was not replaced: once the change is undone the env is accepted again,
    # with the identity it had.
    assert restore_decision(env, snapshot) is not None
    assert prepare_decision(env, scene_seed=2).compatibility_id == snapshot.compatibility_id


def wrapped(method):
    """An instrumenting wrapper, as the contact recorders install."""

    def wrapper(*args, **kwargs):
        return method(*args, **kwargs)

    return wrapper


def configuration_changes(env) -> dict:
    robot = env.robots[0]
    arm = robot.part_controllers["right"]
    config = robot.composite_controller_config["body_parts"]["right"]
    return {
        "stepping": lambda: changed_attribute(env, "control_timestep", 0.04),
        "controllers": lambda: changed_attribute(arm, "kp", arm.kp * 2),
        "robot": lambda: changed_attribute(robot, "init_qpos", robot.init_qpos + 0.01),
        "robot-config": lambda: changed_item(config, "kp", 100),
        "profile-noise": lambda: changed_item(robot.initialization_noise, "magnitude", 0.02),
        "profile-step": lambda: changed_attribute(env, "step", wrapped(env.step)),
        "profile-step2": lambda: changed_attribute(env.sim, "step2", wrapped(env.sim.step2)),
        "profile-lite": lambda: changed_attribute(env, "lite_physics", False),
    }


@pytest.mark.parametrize(
    "change, part",
    [
        ("stepping", "stepping"),
        ("controllers", "controllers"),
        ("robot", "robot"),
        ("robot-config", "robot"),
        ("profile-noise", "profile"),
        ("profile-step", "profile"),
        ("profile-step2", "profile"),
        ("profile-lite", "profile"),
    ],
)
def test_configuration_changes_are_rejected_before_reset(env, snapshot, change, part) -> None:
    restore_decision(env, snapshot)
    with configuration_changes(env)[change]():
        before = everything(env)
        with pytest.raises(IncompatibleEnvironment) as error:
            prepare_decision(env, scene_seed=2)
        assert part in error.value.parts
        with pytest.raises(IncompatibleEnvironment):
            restore_decision(env, snapshot)
        assert unchanged(before, everything(env))
    restore_decision(env, snapshot)


ROBOT_RESET_INPUTS = {"control_freq": 10, "lite_physics": False}


@pytest.mark.parametrize("name", list(ROBOT_RESET_INPUTS))
def test_robot_controller_reset_inputs_are_rejected_before_reset(name) -> None:
    # robosuite copies these into the controllers it rebuilds on every reset, so the live
    # controllers still match the baseline when one is changed: the preflight must look
    # at the robot itself.
    env = make_decision_env(seed=1)
    try:
        robot = env.robots[0]
        assert (robot.control_freq, robot.lite_physics) == (env.control_freq, env.lite_physics)
        s = prepare_decision(env, scene_seed=7)  # the supported default is accepted
        expected = values(env)
        saved = getattr(robot, name)
        with changed_attribute(robot, name, ROBOT_RESET_INPUTS[name]):
            before, controllers = everything(env), controller_state(env)
            with pytest.raises(IncompatibleEnvironment) as error:
                prepare_decision(env, scene_seed=7)
            assert error.value.parts == ["robot"]
            with pytest.raises(IncompatibleEnvironment) as error:
                restore_decision(env, s)
            assert error.value.parts == ["robot"]
            assert unchanged(before, everything(env))
            assert differing(controllers, controller_state(env)) == []
        assert getattr(robot, name) == saved
        restore_decision(env, s)
        assert differing(values(env), expected) == []
        assert prepare_decision(env, scene_seed=7).compatibility_id == s.compatibility_id
    finally:
        env.close()


def test_rebuilt_controllers_are_checked_after_construction(env, snapshot, monkeypatch) -> None:
    # A change the preflight cannot see (the live controllers predate it) that the reset's
    # rebuilt controllers carry: caught by the read-only check after construction.
    from robosuite.controllers.parts.arm.osc import OperationalSpaceController

    original = OperationalSpaceController.__init__

    def stiffer(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self.kp = self.kp * 2

    restore_decision(env, snapshot)
    monkeypatch.setattr(OperationalSpaceController, "__init__", stiffer)
    with pytest.raises(IncompatibleEnvironment) as error:
        prepare_decision(env, scene_seed=2)
    assert error.value.parts == ["controllers"]
    monkeypatch.undo()
    with pytest.raises(IncompatibleEnvironment):  # the stiffer controllers are still live
        restore_decision(env, snapshot)
    env.reset(scene_seed=1)  # an ordinary reset rebuilds them from the baseline's settings
    restore_decision(env, snapshot)
    assert_state_identity(env, snapshot)


def test_visual_model_fields_are_excluded_without_affecting_the_state(env, snapshot) -> None:
    model = env.sim.model._model
    excluded = sorted(n for n in dir(model) if not n.startswith("_") and is_visual_model_field(n))
    guarded = model_physics_fields(model)
    assert not set(excluded) & set(guarded)
    assert {"site_rgba", "geom_rgba", "vis"} <= set(excluded)
    assert {"geom_friction", "body_mass", "opt.timestep", "stat.meaninertia", "names"} <= set(
        guarded
    )
    restore_decision(env, snapshot)
    expected = values(env)
    saved, untested = {}, []
    try:
        for name in excluded:
            value = getattr(model, name)
            if isinstance(value, np.ndarray) and value.size and value.dtype.kind == "f":
                saved[name] = value.copy()
                value += 0.25
            elif name != "vis":
                untested.append(name)
        assert len(saved) > 30
        # Changing every float camera, light, material, texture, skin and colour field
        # is not reported as a model change and does not change the state built.
        restore_decision(env, snapshot)
        assert differing(values(env), expected) == []
    finally:
        for name, value in saved.items():
            getattr(model, name)[...] = value
    # The rest are empty or integer indices, counts and modes of the same visual elements.
    untested = [np.asarray(getattr(model, n)) for n in untested]
    assert all(a.size == 0 or a.dtype.kind in "iub" for a in untested)


def test_ids_and_bytes_agree_in_a_fresh_process(env) -> None:
    script = (
        "from robot_uncertainty.sim.decision import *\n"
        "env = make_decision_env(seed=3)\n"
        "s = prepare_decision(env, scene_seed=21, lineage=DecisionLineage(label='fresh'))\n"
        "print('SNAPSHOT', encode_snapshot(s).hex())\n"
    )
    child_env = {**os.environ, "PYTHONHASHSEED": "12345", "PYTHONDONTWRITEBYTECODE": "1"}
    out = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=child_env, check=True
    ).stdout
    payload = bytes.fromhex(
        next(line for line in out.splitlines() if line.startswith("SNAPSHOT"))[9:]
    )
    here = prepare_decision(env, scene_seed=21, lineage=DecisionLineage(label="fresh"))
    assert payload == encode_snapshot(here)


# --- snapshot integrity -------------------------------------------------------------------


def leaves(value):
    if dataclasses.is_dataclass(value):
        for f in dataclasses.fields(value):
            yield from leaves(getattr(value, f.name))
    elif isinstance(value, tuple):
        for v in value:
            yield from leaves(v)
    else:
        yield value


def test_snapshots_are_deeply_immutable(snapshot) -> None:
    assert all(type(v) in (str, int, float, type(None)) for v in leaves(snapshot))
    for obj, name in [
        (snapshot, "target"),
        (snapshot, "constructor_poses"),
        (snapshot.witness, "fields"),
        (snapshot.witness.fields[0], "digest"),
        (snapshot.environment, "parts"),
        (snapshot.lineage, "label"),
    ]:
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(obj, name, getattr(obj, name))
    inputs = snapshot.inputs()
    inputs["target"][:] = 0.0  # fresh copies each time
    assert snapshot.inputs()["target"][2] != 0.0


def test_lineage_and_target_change_only_the_snapshot_id(env, denv) -> None:
    a = prepare_decision(env, scene_seed=4, lineage=DecisionLineage(label="a"))
    b = prepare_decision(env, scene_seed=4, lineage=DecisionLineage(label="b"))
    c = prepare_decision(env, object_poses=a.inputs())  # same inputs, no lineage
    assert a.state_id == b.state_id == c.state_id
    assert a.compatibility_id == b.compatibility_id == c.compatibility_id
    assert len({a.snapshot_id, b.snapshot_id, c.snapshot_id}) == 3
    poses = layout_object_poses(WITH_DISTRACTOR, carry_path_scenes(count=1)[0].layout)
    t = prepare_decision(denv, object_poses=poses, target="target")
    d = prepare_decision(denv, object_poses=poses, target="distractor")
    assert t.state_id == d.state_id and t.snapshot_id != d.snapshot_id
    restore_decision(denv, d)


def test_encoding_round_trips_exactly(env) -> None:
    X = {"target": np.array([0.0312, -0.1087, 0.84, 0.0, -0.0, 0.0, 1.0])}
    s = prepare_decision(env, object_poses=X, lineage=DecisionLineage(label="round-trip"))
    payload = encode_snapshot(s)
    back = decode_snapshot(payload)
    assert back == s and encode_snapshot(back) == payload
    assert struct.pack("<7d", *back.constructor_poses[0][1]) == X["target"].tobytes()
    assert b"-0.0" in payload and b" " not in payload
    restore_decision(env, back)


def _edit(payload: bytes, change) -> bytes:
    record = json.loads(payload)
    change(record)
    return json.dumps(record, allow_nan=True).encode()


def _set(path, value):
    def change(record):
        *head, last = path
        for key in head:
            record = record[key]
        record[last] = value

    return change


CORRUPTIONS = {
    "schema version": _set(["schema_version"], 2),
    "constructor version": _set(["constructor_version"], 2),
    "witness version": _set(["witness", "version"], 2),
    "unknown key": _set(["extra"], 1),
    "missing key": lambda r: r.pop("lineage"),
    "unknown lineage key": _set(["lineage", "parent"], None),
    "pose value": _set(["constructor_poses", 0, 1, 0], 0.031),
    "pose integer": _set(["constructor_poses", 0, 1, 6], 1),
    "pose length": lambda r: r["constructor_poses"][0][1].pop(),
    "pose NaN": _set(["constructor_poses", 0, 1, 0], float("nan")),
    "pose infinity": _set(["boundary_object_poses", 0, 1, 0], float("inf")),
    "non-unit quaternion": _set(["constructor_poses", 0, 1, 3], 0.5),
    "audit names": _set(["boundary_object_poses", 0, 0], "cube"),
    "witness digest": _set(["witness", "fields", 0, 3], "0" * 64),
    "witness field name": _set(["witness", "fields", 0, 0], "mujoco.qpos"),
    "environment part": _set(["environment", "parts", 0, 1], "0" * 64),
    "version string": _set(["environment", "versions", 1, 1], "9.9.9"),
    "compatibility id": _set(["compatibility_id"], "0" * 64),
    "state id": _set(["state_id"], "0" * 64),
    "snapshot id": _set(["snapshot_id"], "0" * 64),
    "seed as bool": _set(["lineage", "scene_seed"], True),
    "negative seed": _set(["lineage", "scene_seed"], -1),
    "unknown target": _set(["target"], "cube"),
    "label type": _set(["lineage", "label"], 3),
}


@pytest.mark.parametrize("corruption", list(CORRUPTIONS))
def test_malformed_or_corrupted_records_are_rejected(snapshot, corruption) -> None:
    with pytest.raises(SnapshotError):
        decode_snapshot(_edit(encode_snapshot(snapshot), CORRUPTIONS[corruption]))


@pytest.mark.parametrize(
    "payload",
    [b"not json", b"\xff", b"[]", b'{"schema_version": 1, "schema_version": 1}', b"NaN"],
)
def test_undecodable_payloads_are_rejected(payload) -> None:
    with pytest.raises(SnapshotError):
        decode_snapshot(payload)


def test_a_tampered_snapshot_is_rejected_before_anything_changes(env, snapshot) -> None:
    tampered = decode_snapshot(encode_snapshot(snapshot))
    object.__setattr__(tampered, "constructor_poses", tampered.boundary_object_poses)  # bypass
    restore_decision(env, snapshot)
    before = everything(env)
    with pytest.raises(SnapshotError, match="snapshot_id"):
        restore_decision(env, tampered)
    with pytest.raises(SnapshotError):
        encode_snapshot(tampered)
    assert unchanged(before, everything(env))


def test_a_rehashed_wrong_witness_is_named_after_reconstruction(env, snapshot) -> None:
    fields = list(snapshot.witness.fields)
    i = WITNESS_FIELDS.index("arm.goal_pos")
    fields[i] = dataclasses.replace(fields[i], digest="0" * 64)
    wrong = rebuilt(snapshot, witness=dataclasses.replace(snapshot.witness, fields=tuple(fields)))
    with pytest.raises(DecisionMismatch) as error:
        restore_decision(env, wrong)
    assert error.value.fields == ["arm.goal_pos"]
    restore_decision(env, snapshot)  # and the env recovers


NONE_FIELD = "arm.ori_ref"  # None at every decision state of this profile
VALUE_FIELD = "arm.goal_pos"


def with_field(snapshot: DecisionSnapshot, name: str, **changes) -> DecisionSnapshot:
    """A consistent copy (ids recomputed) with one witness descriptor changed."""
    fields = list(snapshot.witness.fields)
    i = WITNESS_FIELDS.index(name)
    fields[i] = dataclasses.replace(fields[i], **changes)
    return rebuilt(snapshot, witness=dataclasses.replace(snapshot.witness, fields=tuple(fields)))


def field(snapshot: DecisionSnapshot, name: str):
    return snapshot.witness.fields[WITNESS_FIELDS.index(name)]


MALFORMED_DESCRIPTORS = {
    "not a dtype": (VALUE_FIELD, dict(dtype="not-a-dtype")),
    "non-canonical dtype": (VALUE_FIELD, dict(dtype="float64")),
    "big-endian dtype": (VALUE_FIELD, dict(dtype=">f8")),
    "string dtype": (VALUE_FIELD, dict(dtype="<U3")),
    "object dtype": (VALUE_FIELD, dict(dtype="|O")),
    "None with a shape": (NONE_FIELD, dict(shape=(3,))),
    "None with a value digest": (NONE_FIELD, dict(digest="0" * 64)),
}


@pytest.mark.parametrize("case", list(MALFORMED_DESCRIPTORS))
def test_malformed_witness_descriptors_are_rejected_before_anything_changes(
    env, snapshot, case
) -> None:
    name, changes = MALFORMED_DESCRIPTORS[case]
    with pytest.raises(SnapshotError, match=name):
        with_field(snapshot, name, **changes)
    record = json.loads(encode_snapshot(snapshot))  # and as a decoded record
    entry = record["witness"]["fields"][WITNESS_FIELDS.index(name)]
    for key, value in changes.items():
        entry[["name", "dtype", "shape", "digest"].index(key)] = value
    with pytest.raises(SnapshotError, match=name):
        decode_snapshot(json.dumps(record).encode())
    tampered = decode_snapshot(encode_snapshot(snapshot))  # and planted past validation
    planted = field(tampered, name)
    for key, value in changes.items():
        object.__setattr__(planted, key, value)
    restore_decision(env, snapshot)
    before = everything(env)
    with pytest.raises(SnapshotError):
        restore_decision(env, tampered)
    assert unchanged(before, everything(env))


WRONG_DESCRIPTORS = {
    "wrong dtype": (VALUE_FIELD, dict(dtype="<f4"), "dtype"),
    "wrong shape": (VALUE_FIELD, dict(shape=(999,)), "shape"),
    "a value recorded as None": (
        VALUE_FIELD,
        dict(dtype="none", shape=(), digest=decision._NONE_DIGEST),
        "dtype",
    ),
    "None recorded as a value": (NONE_FIELD, dict(dtype="<f8", shape=(3,)), "dtype"),
}


@pytest.mark.parametrize("case", list(WRONG_DESCRIPTORS))
def test_wrong_but_wellformed_descriptors_fail_reconstruction(env, snapshot, case) -> None:
    name, changes, named = WRONG_DESCRIPTORS[case]
    wrong = with_field(snapshot, name, **changes)
    assert wrong.state_id != snapshot.state_id
    with pytest.raises(DecisionMismatch) as error:
        restore_decision(env, wrong)
    assert error.value.fields == [name]
    assert named in error.value.details[name]
    restore_decision(env, snapshot)  # and the env recovers
    assert_state_identity(env, snapshot)


def test_a_real_construction_difference_is_reported_by_field(env, snapshot, monkeypatch) -> None:
    # Declaring a different settle count is an incompatibility (the formats part); a
    # constructor that silently runs one step fewer is caught by the witness instead.
    monkeypatch.setattr(decision, "SETTLE_STEPS", SETTLE_STEPS - 1)
    with pytest.raises(IncompatibleEnvironment) as error:
        restore_decision(env, snapshot)
    assert error.value.parts == ["formats"]
    monkeypatch.undo()
    monkeypatch.setattr(decision, "settle", lambda env, steps: settle(env, steps - 1))
    with pytest.raises(DecisionMismatch) as error:
        restore_decision(env, snapshot)
    expected = {
        "mujoco.integration_state",
        "gripper.current_action",
        "env.timestep",
        "env.cur_time",
        "boundary_object_poses",
    }
    assert expected <= set(error.value.fields)
    monkeypatch.undo()
    restore_decision(env, snapshot)


# --- rejection and recovery ---------------------------------------------------------------


BAD_INPUTS = {
    "no source": (dict(), ValueError),
    "two sources": (
        dict(scene_seed=1, object_poses={"target": [0, 0, 0.84, 1, 0, 0, 0]}),
        ValueError,
    ),
    "negative seed": (dict(scene_seed=-1), ValueError),
    "bool seed": (dict(scene_seed=True), ValueError),
    "float seed": (dict(scene_seed=1.0), ValueError),
    "unknown target": (dict(scene_seed=1, target="cube"), ValueError),
    "lineage seed": (dict(scene_seed=1, lineage=DecisionLineage(scene_seed=1)), ValueError),
    "lineage type": (dict(scene_seed=1, lineage={"label": "x"}), TypeError),
    "missing block": (dict(object_poses={}), ValueError),
    "unit quaternion": (dict(object_poses={"target": [0, 0, 0.84, 1, 0, 0, 0.1]}), ValueError),
    "bool pose": (dict(object_poses={"target": [0, 0, 0.84, True, 0, 0, 0]}), ValueError),
    "not a mapping": (dict(object_poses=[0, 0, 0.84, 1, 0, 0, 0]), TypeError),
}


@pytest.mark.parametrize("case", list(BAD_INPUTS))
def test_bad_inputs_are_rejected_before_anything_changes(env, snapshot, case) -> None:
    kwargs, error = BAD_INPUTS[case]
    restore_decision(env, snapshot)
    before = everything(env)
    with pytest.raises(error):
        prepare_decision(env, **kwargs)
    assert unchanged(before, everything(env))


ZERO_D_BOOLS = {
    "0-d True in the quaternion": [0.0, -0.1, 0.84, np.array(True), 0.0, 0.0, 0.0],
    "0-d False in the position": [np.array(False), -0.1, 0.84, 1.0, 0.0, 0.0, 0.0],
    "Python bool": [0.0, -0.1, 0.84, True, 0.0, 0.0, 0.0],
    "NumPy bool": [0.0, -0.1, 0.84, np.True_, 0.0, 0.0, 0.0],
}


@pytest.mark.parametrize("case", list(ZERO_D_BOOLS))
def test_bool_pose_elements_are_rejected_before_anything_changes(env, case) -> None:
    dirty(env)
    before = everything(env)
    with pytest.raises(ValueError, match="not bools"):
        prepare_decision(env, object_poses={"target": ZERO_D_BOOLS[case]})
    assert unchanged(before, everything(env))


def test_zero_dimensional_numeric_elements_are_accepted_unchanged(env) -> None:
    pose = [0.0312, -0.1087, 0.84, 1.0, 0.0, 0.0, 0.0]
    for form in (np.array, np.float64, float):
        s = prepare_decision(env, object_poses={"target": [form(v) for v in pose]})
        assert s.constructor_poses == (("target", tuple(pose)),)
    s = prepare_decision(env, object_poses={"target": [np.array(0)] + pose[1:]})
    assert s.constructor_poses[0][1][0] == 0.0 and type(s.constructor_poses[0][1][0]) is float


def test_a_failed_construction_is_reported_and_recovered_from(env, snapshot, monkeypatch) -> None:
    restore_decision(env, snapshot)
    expected = values(env)

    def failing_settle(env, steps):
        env.step(np.zeros(7))
        raise RuntimeError("injected settle failure")

    monkeypatch.setattr(decision, "settle", failing_settle)
    with pytest.raises(RuntimeError, match="injected settle failure"):
        restore_decision(env, snapshot)
    monkeypatch.undo()
    original = TabletopEnv._reset_internal

    def failing_reset(self):
        original(self)
        raise RuntimeError("injected reset failure")

    monkeypatch.setattr(TabletopEnv, "_reset_internal", failing_reset)
    with pytest.raises(RuntimeError, match="injected reset failure"):
        prepare_decision(env, scene_seed=6)
    monkeypatch.undo()
    assert env._pending_object_poses is None  # R2's finally
    restore_decision(env, snapshot)
    assert differing(values(env), expected) == []


def test_an_inadmissible_scene_is_rejected(env, denv) -> None:
    with pytest.raises(InadmissibleDecision) as error:
        prepare_decision(env, object_poses={"target": [0.0, -0.1, 0.86, *tilted(0.6)]})
    assert any("target" in p for p in error.value.problems)
    overlapping = {
        "target": [0.0, -0.1, 0.84, 1, 0, 0, 0],
        "distractor": [0.02, -0.1, 0.855, 1, 0, 0, 0],
    }
    with pytest.raises(InadmissibleDecision):
        prepare_decision(denv, object_poses=overlapping)


def test_rng_advancement_does_not_change_the_state(env, snapshot) -> None:
    restore_decision(env, snapshot)
    expected = values(env)
    rng_at_decision = repr(env.rng.bit_generator.state)
    env.rng.standard_normal(1000)
    env._scene_seeds.integers(2**31, size=100)
    np.random.seed(123)
    restore_decision(env, snapshot)
    assert differing(values(env), expected) == []
    assert repr(env.rng.bit_generator.state) != rng_at_decision  # advanced, not rewound


# --- construction-time poses (initial_object_poses) ---------------------------------------

DENSE = TabletopConfig(
    blocks=(BlockSpec("target"),)
    + tuple(dataclasses.replace(DISTRACTOR_TALL, name=f"distractor_{i}") for i in range(8))
)
# The target in the middle of a 3 x 3 grid of 11 cm pitch, eight tall distractors around
# it: every footprint on the table, clear of the goal and at least 6 cm from the next.
_GRID = [(x, y) for x in (-0.11, 0.0, 0.11) for y in (-0.18, -0.07, 0.04)]
_GRID.remove((0.0, -0.07))
DENSE_LAYOUT = {"target": Placement(0.0, -0.07, 0.0)} | {
    f"distractor_{i}": Placement(x, y, 0.0) for i, (x, y) in enumerate(_GRID)
}


def test_invalid_initial_poses_are_rejected_before_the_model_is_built(monkeypatch) -> None:
    calls = []

    def refuse(self):
        calls.append(self)
        raise RuntimeError("model built")

    monkeypatch.setattr(TabletopEnv, "_load_model", refuse)
    missing = {"target": [0.0, -0.1, 0.84, 1.0, 0.0, 0.0, 0.0]}
    with pytest.raises(ValueError, match="missing blocks"):
        make_decision_env(WITH_DISTRACTOR, initial_object_poses=missing)
    with pytest.raises(TypeError, match="must be a mapping"):
        make_decision_env(WITH_DISTRACTOR, initial_object_poses=list(missing.items()))
    assert calls == []


def test_the_default_construction_still_draws_a_generator_layout(monkeypatch) -> None:
    drawn = []

    def recording(config, scene_seed):
        drawn.append(scene_seed)
        return sample_layout(config, scene_seed)

    monkeypatch.setattr("robot_uncertainty.sim.tabletop.sample_layout", recording)
    env = make_decision_env(WITH_DISTRACTOR, seed=0)
    try:
        assert drawn == [int(np.random.default_rng(0).integers(2**31))]
        assert env.scene_seed == drawn[0] and env.object_poses is None
        assert env.layout == sample_layout(WITH_DISTRACTOR, drawn[0]) != {}
    finally:
        env.close()


def test_initial_poses_leave_the_baseline_snapshots_and_replays_unchanged(denv) -> None:
    initial = generated_object_poses(WITH_DISTRACTOR, 123)
    explicit = make_decision_env(WITH_DISTRACTOR, seed=0, initial_object_poses=initial)
    try:
        assert explicit.scene_seed is None and explicit.layout == {}
        assert decision._BASELINES[explicit].fingerprint == decision._BASELINES[denv].fingerprint
        scene = carry_path_scenes(count=1)[0]
        sources = [
            dict(scene_seed=11),
            dict(object_poses=layout_object_poses(WITH_DISTRACTOR, scene.layout)),
        ]
        for kwargs in sources:
            a, b = prepare_decision(denv, **kwargs), prepare_decision(explicit, **kwargs)
            assert (a.snapshot_id, a.state_id, a.compatibility_id) == (
                b.snapshot_id,
                b.state_id,
                b.compatibility_id,
            )
            assert encode_snapshot(a) == encode_snapshot(b)
        action = make_action_spec(target="target")
        reference = execute_from_snapshot(denv, a, action)
        replayed = execute_from_snapshot(explicit, a, action)
        comparison = compare_replays(reference, replayed)
        assert comparison.verdict == "identical" and comparison.differences == ()
        assert replayed.record_id == reference.record_id
    finally:
        explicit.close()


def test_a_dense_scene_is_built_prepared_restored_and_executed() -> None:
    poses = layout_object_poses(DENSE, DENSE_LAYOUT)
    env = make_decision_env(DENSE, seed=0, initial_object_poses=poses)
    try:
        assert env.sim.model.nq == 7 + 2 + 7 * 9  # arm, fingers, nine free blocks
        assert env.scene_seed is None and env.layout == {}
        snapshot = prepare_decision(env, object_poses=poses, lineage=DecisionLineage(label="d8"))
        assert len(env.observe().objects) == 9
        observation = restore_decision(env, snapshot)
        assert [o.name for o in observation.objects] == [b.name for b in DENSE.blocks]
        assert_state_identity(env, snapshot)
        record = execute_from_snapshot(env, snapshot, make_action_spec(target="target"))
        assert record.status in ("success", "failure", "abort"), record.error
        assert record.error == "" and record.outcome is not None
    finally:
        env.close()
