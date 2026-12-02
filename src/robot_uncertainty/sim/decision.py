from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import platform
import re
import struct
import sys
import weakref
from collections.abc import Mapping
from dataclasses import dataclass

import mujoco
import numpy as np
import robosuite
from robosuite import macros

from robot_uncertainty.sim.primitives import GRIPPER_OPEN, settle
from robot_uncertainty.sim.scene import Placement, TabletopConfig, sample_layout
from robot_uncertainty.sim.tabletop import (
    POSE_QUAT_NORM_TOLERANCE,
    Observation,
    TabletopEnv,
    make_tabletop_env,
)

SCHEMA_VERSION = 1
CONSTRUCTOR_VERSION = 1
WITNESS_VERSION = 1
SETTLE_STEPS = 5

Pose = tuple[float, float, float, float, float, float, float]  # x y z qw qx qy qz, world
ObjectPoses = tuple[tuple[str, Pose], ...]  # config order
ObjectVelocities = tuple[tuple[str, tuple[float, ...]], ...]  # free-joint qvel, config order

# --- the supported environment profile --------------------------------------------------

# Methods that must not be replaced on the env or its MjSim instance while a decision is
# prepared or restored (an instrumented step changes what the constructor runs).
_ENV_METHODS = (
    "reset",
    "_reset_internal",
    "step",
    "_pre_action",
    "_post_action",
    "_update_observables",
    "observe",
    "true_state",
    "check_initial_state",
)
_SIM_METHODS = ("reset", "forward", "step", "step1", "step2")
_ARM, _GRIPPER = "right", "right_gripper"  # part controller names


def _replaced(obj, name: str) -> bool:
    """Whether obj's method name is overridden on the instance by anything other than the
    class's own method bound to obj (which is what restoring a wrapper often leaves)."""
    if name not in vars(obj):
        return False
    value = vars(obj)[name]
    original = getattr(type(obj), name, None)
    return not (
        getattr(value, "__func__", None) is original and getattr(value, "__self__", None) is obj
    )


def _profile_problems(env) -> list[str]:
    """Departures from the one profile version 1 supports: the headless TabletopEnv of
    make_tabletop_env, a fixed-base Panda with no initialisation noise under robosuite's
    BASIC composite controller (OSC_POSE arm with fixed impedance, delta inputs in the
    base frame, no interpolation; GRIP gripper), lite physics, no hard reset, no cameras
    or renderers, termination ignored, and no replaced step or reset methods."""
    if type(env) is not TabletopEnv:
        return [f"env is a {type(env).__name__}, not a TabletopEnv"]
    problems = []
    expected = dict(
        hard_reset=False,
        lite_physics=True,
        use_camera_obs=False,
        has_renderer=False,
        has_offscreen_renderer=False,
        ignore_done=True,
    )
    for name, value in expected.items():
        if getattr(env, name, None) is not value:
            problems.append(f"env.{name} is {getattr(env, name, None)!r}, not {value!r}")
    replaced = [n for n in _ENV_METHODS if _replaced(env, n)]
    replaced += [f"sim.{n}" for n in _SIM_METHODS if _replaced(env.sim, n)]
    if replaced:
        problems.append(f"instance methods replaced: {replaced}")
    if len(env.robots) != 1:
        return problems + [f"{len(env.robots)} robots, not one"]
    robot = env.robots[0]
    if type(robot).__name__ != "FixedBaseRobot" or robot.name != "Panda":
        problems.append(f"robot is a {type(robot).__name__} {robot.name}, not a fixed-base Panda")
    if robot.initialization_noise.get("magnitude") != 0.0:
        problems.append(f"robot initialization noise {robot.initialization_noise}")
    if robot.composite_controller_config.get("type") != "BASIC":
        problems.append(f"composite controller {robot.composite_controller_config.get('type')}")
    controllers = robot.part_controllers
    if list(controllers) != [_ARM, _GRIPPER]:
        return problems + [f"part controllers {list(controllers)}, not {[_ARM, _GRIPPER]}"]
    arm, gripper = controllers[_ARM], controllers[_GRIPPER]
    arm_expected = dict(input_type="delta", input_ref_frame="base", impedance_mode="fixed")
    if type(arm).__name__ != "OperationalSpaceController":
        problems.append(f"arm controller is a {type(arm).__name__}")
    else:
        problems += [
            f"arm controller {k} is {getattr(arm, k)!r}"
            for k, v in arm_expected.items()
            if getattr(arm, k) != v
        ]
        if arm.interpolator_pos is not None or arm.interpolator_ori is not None:
            problems.append("arm controller interpolates")
    if type(gripper).__name__ != "SimpleGripController":
        problems.append(f"gripper controller is a {type(gripper).__name__}")
    elif gripper.interpolator is not None:
        problems.append("gripper controller interpolates")
    return problems


# --- canonical encoding and digests -----------------------------------------------------


def _encode(value) -> bytes:
    """An injective, platform-independent byte encoding of nested values, for hashing:
    type-tagged and length-prefixed; floats by their exact IEEE-754 bits (so -0.0 and 0.0
    differ), arrays by dtype, shape and little-endian C-order bytes, dicts by sorted key.
    Lists and tuples encode alike. Anything else is a TypeError."""
    if value is None:
        return b"N"
    if isinstance(value, (bool, np.bool_)):
        return b"T" if value else b"F"
    if isinstance(value, (int, np.integer)):
        text = str(int(value)).encode()
        return b"I" + struct.pack("<Q", len(text)) + text
    if isinstance(value, (float, np.floating)):
        return b"D" + struct.pack("<d", float(value))
    if isinstance(value, str):
        value = value.encode("utf-8")
        return b"S" + struct.pack("<Q", len(value)) + value
    if isinstance(value, bytes):
        return b"Y" + struct.pack("<Q", len(value)) + value
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "biuf":
            raise TypeError(f"cannot encode an array of {value.dtype}")
        array = value.astype(value.dtype.newbyteorder("<"), copy=False)  # keeps 0-d shapes
        header = _encode((array.dtype.str, list(array.shape)))
        return b"A" + header + struct.pack("<Q", array.nbytes) + array.tobytes(order="C")
    if isinstance(value, (list, tuple)):
        return b"L" + struct.pack("<Q", len(value)) + b"".join(_encode(v) for v in value)
    if isinstance(value, Mapping):
        keys = sorted(value)
        if not all(isinstance(k, str) for k in keys):
            raise TypeError("cannot encode a mapping with non-string keys")
        return (
            b"M"
            + struct.pack("<Q", len(keys))
            + b"".join(_encode(k) + _encode(value[k]) for k in keys)
        )
    raise TypeError(f"cannot encode a {type(value).__name__}")


def _digest(value) -> str:
    return hashlib.sha256(_encode(value)).hexdigest()


# --- the model baseline and compatibility fingerprint -----------------------------------

# Model fields left out of the physics projection: cameras, lights, materials, textures,
# skins, colours and the rendering struct vis. In the supported headless profile nothing in
# stepping, contacts, its two force-torque sensors, the controllers or observe() reads
# them (a camera sensor in another model would), and robosuite's reset rewrites site_rgba.
# Everything else of the compiled MjModel is guarded: every other array, every size, the
# names, paths and text buffers, and every field of opt (solver and integrator) and stat
# (the solver scales by stat.meaninertia). tests/sim/test_decision.py perturbs each
# excluded float field and checks the constructed state does not change.
VISUAL_MODEL_PREFIXES = ("cam_", "light_", "mat_", "tex_", "skin_")
VISUAL_MODEL_SUFFIXES = ("_rgba",)
VISUAL_MODEL_STRUCTS = ("vis",)
_MODEL_STRUCTS = ("opt", "stat")


def is_visual_model_field(name: str) -> bool:
    return (
        name.startswith(VISUAL_MODEL_PREFIXES)
        or name.endswith(VISUAL_MODEL_SUFFIXES)
        or name in VISUAL_MODEL_STRUCTS
    )


def model_physics_fields(model: mujoco.MjModel) -> dict[str, object]:
    """The guarded projection of a compiled model, as live views (arrays) and values:
    every public field except the visual ones, opt and stat flattened to "opt.<field>"
    and "stat.<field>". An attribute of a kind not known here raises TypeError, so a
    MuJoCo upgrade that adds one fails closed instead of going unguarded."""
    fields: dict[str, object] = {}
    for name in dir(model):
        if name.startswith("_") or is_visual_model_field(name):
            continue
        value = getattr(model, name)
        if callable(value):
            continue
        if name in _MODEL_STRUCTS:
            for sub in dir(value):
                if not sub.startswith("_") and not callable(getattr(value, sub)):
                    fields[f"{name}.{sub}"] = np.array(getattr(value, sub))
        elif isinstance(value, np.ndarray):
            fields[name] = value
        elif isinstance(value, (int, bytes)) and not isinstance(value, bool):
            fields[name] = value
        else:
            raise TypeError(f"unknown MjModel field {name}: {type(value).__name__}")
    return fields


def _same_value(a, b) -> bool:
    """Exact equality, bit for bit for arrays (NaNs and signed zeros included)."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        if not (isinstance(a, np.ndarray) and isinstance(b, np.ndarray)):
            return False
        if a.dtype != b.dtype or a.shape != b.shape:
            return False
        a, b = np.ascontiguousarray(a).reshape(-1), np.ascontiguousarray(b).reshape(-1)
        return np.array_equal(a.view(np.uint8), b.view(np.uint8))
    return type(a) is type(b) and a == b


def _controller_settings(controller, state_attrs: tuple[str, ...]) -> dict[str, object]:
    """Every instance attribute of a part controller that is not decision state: its
    static configuration (gains, limits, scaling, modes, indices, timing)."""
    return {k: v for k, v in vars(controller).items() if k not in state_attrs and k != "sim"}


def _environment_parts(env: TabletopEnv) -> dict[str, object]:
    """The live configuration identity, other than the model, in ENVIRONMENT_PARTS order."""
    robot = env.robots[0]
    config = dataclasses.asdict(env.config)
    objects = [
        (
            spec.name,
            spec.role,
            env.blocks[spec.name].root_body,
            list(env.blocks[spec.name].joints),
            list(env.blocks[spec.name].contact_geoms),
            env.block_body_ids[spec.name],
        )
        for spec in env.config.blocks
    ]
    robot_part = dict(
        type=type(robot).__name__,
        name=robot.name,
        model=type(robot.robot_model).__name__,
        init_qpos=np.asarray(robot.init_qpos, dtype=float),
        initialization_noise=dict(robot.initialization_noise),
        grippers={arm: type(g).__name__ for arm, g in robot.gripper.items()},
        composite_controller_config=robot.composite_controller_config,
        # Copied into each controller robosuite rebuilds on reset (robot.py:935-936), so a
        # change here reaches the next decision state although the live controllers,
        # built at the last reset, still match the baseline.
        control_freq=robot.control_freq,
        lite_physics=robot.lite_physics,
    )
    controllers = robot.part_controllers
    controller_part = dict(
        arm=(type(controllers[_ARM]).__name__, _controller_settings(controllers[_ARM], ARM_STATE)),
        gripper=(
            type(controllers[_GRIPPER]).__name__,
            _controller_settings(controllers[_GRIPPER], GRIPPER_CONTROLLER_STATE),
        ),
    )
    stepping = dict(
        control_freq=env.control_freq,
        control_timestep=env.control_timestep,
        model_timestep=env.model_timestep,
        simulation_timestep=macros.SIMULATION_TIMESTEP,
        lite_physics=env.lite_physics,
        hard_reset=env.hard_reset,
        ignore_done=env.ignore_done,
        horizon=env.horizon,
        deterministic_reset=env.deterministic_reset,
        use_camera_obs=env.use_camera_obs,
        has_renderer=env.has_renderer,
        has_offscreen_renderer=env.has_offscreen_renderer,
    )
    formats = dict(
        schema=SCHEMA_VERSION,
        constructor=CONSTRUCTOR_VERSION,
        witness=WITNESS_VERSION,
        settle_steps=SETTLE_STEPS,
        settle_gripper=GRIPPER_OPEN,
    )
    return dict(
        config=config,
        objects=objects,
        robot=robot_part,
        controllers=controller_part,
        stepping=stepping,
        formats=formats,
    )


ENVIRONMENT_PARTS = ("model", "config", "objects", "robot", "controllers", "stepping", "formats")
VERSION_NAMES = ("python", "mujoco", "robosuite", "numpy")


def _versions() -> tuple[tuple[str, str], ...]:
    found = (platform.python_version(), mujoco.__version__, robosuite.__version__, np.__version__)
    return tuple(zip(VERSION_NAMES, found, strict=True))


def _runtime() -> tuple[tuple[str, str], ...]:
    """Platform facts recorded for information; bitwise equality is claimed only for the
    same build and CPU type, and these are not checked (the witness decides)."""
    return (
        ("system", platform.system()),
        ("machine", platform.machine()),
        ("implementation", platform.python_implementation()),
        ("byteorder", sys.byteorder),
    )


@dataclass(frozen=True)
class _Baseline:
    model: mujoco.MjModel  # the compiled model the env was created with
    model_fields: dict[str, object]  # private copies of model_physics_fields
    parts: dict[str, str]  # part name -> digest, ENVIRONMENT_PARTS order
    fingerprint: EnvironmentFingerprint


# Baselines of the envs make_decision_env created, recorded once and never replaced.
_BASELINES: weakref.WeakKeyDictionary[TabletopEnv, _Baseline] = weakref.WeakKeyDictionary()


def _copy(value):
    return value.copy() if isinstance(value, np.ndarray) else value


def make_decision_env(
    config: TabletopConfig | None = None,
    *,
    seed: int = 0,
    initial_object_poses: Mapping[str, object] | None = None,
) -> TabletopEnv:
    """A headless TabletopEnv (make_tabletop_env, default robosuite settings) whose model
    and configuration, as created, become its trusted baseline for prepare_decision and
    restore_decision. Only envs made here are accepted: an env made otherwise may already
    have been changed, and the baseline is never taken from, or replaced by, a later state.
    seed seeds the env's random streams, none of which a decision state depends on.

    initial_object_poses, if given, are the block poses for the one reset robosuite runs
    while building the env, in place of a generator layout (which sample_layout cannot
    draw for dense configurations). They are validated as reset(object_poses=...)
    validates them, before the simulation is built (ValueError or TypeError), and used
    for that construction-time reset only: neither the baseline (model and configuration)
    nor any decision state depends on them, since every construction resets from its own
    inputs."""
    env = make_tabletop_env(config, seed=seed, initial_object_poses=initial_object_poses)
    problems = _profile_problems(env)
    if problems:  # make_tabletop_env changed under us
        env.close()
        raise IncompatibleEnvironment(
            ["profile"], "unsupported environment: " + "; ".join(problems)
        )
    model = env.sim.model._model
    fields = {k: _copy(v) for k, v in model_physics_fields(model).items()}
    parts = {
        "model": _digest(fields),
        **{k: _digest(v) for k, v in _environment_parts(env).items()},
    }
    fingerprint = EnvironmentFingerprint(
        versions=_versions(),
        parts=tuple((name, parts[name]) for name in ENVIRONMENT_PARTS),
        runtime=_runtime(),
    )
    _BASELINES[env] = _Baseline(model, fields, parts, fingerprint)
    return env


def _checked_baseline(env) -> _Baseline:
    """env's baseline, after checking env still matches it; raises
    IncompatibleEnvironment (ModelMutated for a changed model) and changes nothing."""
    try:
        baseline = _BASELINES.get(env)
    except TypeError:  # unhashable
        baseline = None
    if baseline is None:
        raise IncompatibleEnvironment(
            ["provenance"], "env has no trusted baseline: create it with make_decision_env"
        )
    problems = _profile_problems(env)
    if problems:
        raise IncompatibleEnvironment(
            ["profile"], "unsupported environment: " + "; ".join(problems)
        )
    model = env.sim.model._model
    if model is not baseline.model:
        raise IncompatibleEnvironment(["model"], "the simulation was rebuilt since the baseline")
    live = model_physics_fields(model)
    changed = sorted(
        set(live) ^ set(baseline.model_fields)
        | {
            k
            for k in live.keys() & baseline.model_fields.keys()
            if not _same_value(live[k], baseline.model_fields[k])
        }
    )
    if changed:
        raise ModelMutated(changed)
    if _versions() != baseline.fingerprint.versions:
        raise IncompatibleEnvironment(["versions"], "library versions changed since the baseline")
    try:
        live_parts = {k: _digest(v) for k, v in _environment_parts(env).items()}
    except TypeError as error:
        raise IncompatibleEnvironment(
            ["controllers"], f"unsupported configuration: {error}"
        ) from error
    differing = [k for k, v in live_parts.items() if baseline.parts[k] != v]
    if differing:
        raise IncompatibleEnvironment(
            differing, f"configuration changed since the baseline: {differing}"
        )
    return baseline


# --- the state witness ------------------------------------------------------------------

# Derived MjData arrays that host code reads between control steps (observe, true_state,
# the contact probes and primitives). Under lite physics they lag the integration state by
# one substep and are not a function of it, so they are witnessed in their own right.
DERIVED_DATA = (
    "xpos",
    "xquat",
    "xmat",
    "xipos",
    "ximat",
    "geom_xpos",
    "geom_xmat",
    "site_xpos",
    "site_xmat",
    "subtree_com",
    "cvel",
)
DYNAMICS_DATA = (
    "qacc",
    "qfrc_bias",
    "qfrc_passive",
    "qfrc_actuator",
    "qfrc_constraint",
    "actuator_force",
    "sensordata",
)
CONTACT_ID_FIELDS = ("geom1", "geom2", "dim", "exclude", "efc_address")
CONTACT_VALUE_FIELDS = (
    "dist",
    "pos",
    "frame",
    "includemargin",
    "friction",
    "solref",
    "solreffriction",
    "solimp",
    "mu",
)
CONTACT_VALUE_WIDTH = 1 + 3 + 9 + 1 + 5 + 2 + 2 + 5 + 1 + 6  # the fields, then mj_contactForce
# Controller state carried between steps: goals, references, origins, the nullspace target
# (initial_joint), the cached kinematics and dynamics behind new_update, the last torques,
# and the action-scaling caches (None until the first scaled action, controller.py:244).
# Every other instance attribute is static configuration, guarded by the fingerprint.
ARM_STATE = (
    "goal_pos",
    "goal_ori",
    "relative_ori",
    "ori_ref",
    "origin_pos",
    "origin_ori",
    "initial_joint",
    "initial_ref_pos",
    "initial_ref_ori_mat",
    "ref_pos",
    "ref_ori_mat",
    "ref_pos_vel",
    "ref_ori_vel",
    "joint_pos",
    "joint_vel",
    "J_pos",
    "J_ori",
    "J_full",
    "mass_matrix",
    "torques",
    "new_update",
    "action_scale",
    "action_input_transform",
    "action_output_transform",
)
GRIPPER_CONTROLLER_STATE = (
    "goal_qvel",
    "previous_qpos",
    "vels",
    "torques",
    "joint_pos",
    "joint_vel",
    "initial_joint",
    "new_update",
    "action_scale",
    "action_input_transform",
    "action_output_transform",
)

WITNESS_FIELDS = (
    "mujoco.integration_state",
    *(f"mujoco.{n}" for n in DERIVED_DATA),
    *(f"mujoco.{n}" for n in DYNAMICS_DATA),
    "mujoco.efc_force",
    "mujoco.contact_ids",
    "mujoco.contact_values",
    *(f"arm.{n}" for n in ARM_STATE),
    *(f"gripper_controller.{n}" for n in GRIPPER_CONTROLLER_STATE),
    "gripper.current_action",
    "robot.torques",
    "env.timestep",
    "env.cur_time",
    "env.done",
    "observation.objects",
    "observation.goal",
    "observation.eef",
    "observation.joint_positions",
)


def _state_value(value) -> np.ndarray | None:
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, (bool, int, float, np.bool_, np.integer, np.floating)):
        return np.array(value)
    raise TypeError(f"unsupported witness value {type(value).__name__}")


def read_witness(env: TabletopEnv) -> tuple[tuple[str, np.ndarray | None], ...]:
    """The decision-boundary state of env as (name, copy) pairs in WITNESS_FIELDS order.
    Read only: nothing is stepped or forwarded. Snapshots keep only digests of these;
    this is for diagnosing a mismatch and for tests. Needs a stepped env (a decision
    state): some controller attributes exist only after the first control step."""
    model, data = env.sim.model._model, env.sim.data._data
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(model, spec))
    mujoco.mj_getState(model, data, state, spec)
    values = [("mujoco.integration_state", state)]
    values += [(f"mujoco.{n}", getattr(data, n).copy()) for n in DERIVED_DATA + DYNAMICS_DATA]
    values.append(("mujoco.efc_force", data.efc_force[: data.nefc].copy()))
    ids, rows, force = [], [], np.zeros(6)
    for i in range(data.ncon):
        contact = data.contact[i]
        mujoco.mj_contactForce(model, data, i, force)
        ids.append([int(getattr(contact, f)) for f in CONTACT_ID_FIELDS])
        parts = [np.ravel(getattr(contact, f)) for f in CONTACT_VALUE_FIELDS] + [force]
        rows.append(np.concatenate(parts).astype(np.float64))
    ids = np.array(ids, dtype=np.int64).reshape(data.ncon, len(CONTACT_ID_FIELDS))
    rows = np.array(rows, dtype=np.float64).reshape(data.ncon, CONTACT_VALUE_WIDTH)
    values += [("mujoco.contact_ids", ids), ("mujoco.contact_values", rows)]
    robot = env.robots[0]
    arm, gripper = robot.part_controllers[_ARM], robot.part_controllers[_GRIPPER]
    values += [(f"arm.{n}", _state_value(getattr(arm, n))) for n in ARM_STATE]
    values += [
        (f"gripper_controller.{n}", _state_value(getattr(gripper, n)))
        for n in GRIPPER_CONTROLLER_STATE
    ]
    values.append(("gripper.current_action", _state_value(robot.gripper[_ARM].current_action)))
    values.append(("robot.torques", _state_value(robot.torques)))
    values += [
        (f"env.{n}", _state_value(getattr(env, n))) for n in ("timestep", "cur_time", "done")
    ]
    obs = env.observe()
    objects = [[*o.position, o.yaw, *o.size] for o in obs.objects]
    values += [
        ("observation.objects", np.array(objects, dtype=np.float64).reshape(len(objects), 7)),
        ("observation.goal", np.array([*obs.goal_position, obs.goal_radius])),
        ("observation.eef", np.array([*obs.eef_position, obs.eef_yaw, obs.gripper_width])),
        ("observation.joint_positions", obs.joint_positions.copy()),
    ]
    if tuple(n for n, _ in values) != WITNESS_FIELDS:
        raise RuntimeError("witness fields out of step with WITNESS_FIELDS")
    return tuple(values)


def _witness(values) -> StateWitness:
    fields = []
    for name, value in values:
        if value is None:
            fields.append(WitnessField(name, _NONE_DTYPE, (), _NONE_DIGEST))
        else:
            dtype = value.dtype.newbyteorder("<").str
            fields.append(
                WitnessField(name, dtype, tuple(int(n) for n in value.shape), _digest(value))
            )
    return StateWitness(WITNESS_VERSION, tuple(fields))


# --- the snapshot records ---------------------------------------------------------------


class SnapshotError(ValueError):
    """A snapshot record is malformed, of an unsupported version, or fails its checks."""


class IncompatibleEnvironment(RuntimeError):
    """The env cannot construct this decision: no trusted baseline, an unsupported profile,
    a changed configuration, or a snapshot recorded in a different environment. parts
    names what differs."""

    def __init__(self, parts: list[str], message: str | None = None) -> None:
        self.parts = list(parts)
        super().__init__(message or f"incompatible environment: {self.parts}")


class ModelMutated(IncompatibleEnvironment):
    """The live model differs from the env's baseline; fields names the model fields."""

    def __init__(self, fields: list[str]) -> None:
        self.fields = list(fields)
        super().__init__(["model"], f"model changed since the baseline: {self.fields}")


class InadmissibleDecision(RuntimeError):
    """The constructed state fails check_initial_state; problems lists why. The env is
    left in that state, which is not an approved decision boundary."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = list(problems)
        super().__init__("constructed state is not a valid decision state: " + "; ".join(problems))


class DecisionMismatch(RuntimeError):
    """The reconstructed state differs from the snapshot; fields names the witness (or
    audit) fields that differ, details says how (which of dtype, shape and digest). The
    env is left in that state, which is not an approved decision boundary."""

    def __init__(
        self,
        fields: list[str],
        problems: list[str] | None = None,
        details: dict[str, str] | None = None,
    ) -> None:
        self.fields = list(fields)
        self.problems = list(problems or [])
        self.details = dict(details or {})
        how = "; ".join(f"{k}: {v}" for k, v in self.details.items())
        extra = f" ({how})" if how else ""
        extra += f" (and check_initial_state: {self.problems})" if self.problems else ""
        super().__init__(f"reconstruction differs from the snapshot in {self.fields}{extra}")


def _descriptor_differences(expected: WitnessField, found: WitnessField) -> str:
    parts = [
        f"{name} {getattr(found, name)!r}, recorded {getattr(expected, name)!r}"
        for name in ("dtype", "shape")
        if getattr(found, name) != getattr(expected, name)
    ]
    if found.digest != expected.digest:
        parts.append("values differ (digest)")
    return ", ".join(parts)


_HEX64 = re.compile(r"[0-9a-f]{64}")
_NONE_DTYPE = "none"  # the descriptor of an absent (None) value: shape (), this digest
_NONE_DIGEST = _digest(None)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SnapshotError(message)


def _is_int(value) -> bool:
    return type(value) is int


def _check_str_pairs(value, what: str) -> None:
    _require(type(value) is tuple, f"{what} must be a tuple")
    for item in value:
        _require(
            type(item) is tuple and len(item) == 2 and all(type(v) is str for v in item),
            f"{what} must hold (str, str) pairs",
        )


def _check_float_rows(rows, names: tuple[str, ...] | None, size: int, what: str) -> None:
    _require(type(rows) is tuple and len(rows) > 0, f"{what} must be a non-empty tuple")
    for row in rows:
        _require(type(row) is tuple and len(row) == 2 and type(row[0]) is str, f"{what}: bad row")
        values = row[1]
        _require(
            type(values) is tuple and len(values) == size and all(type(v) is float for v in values),
            f"{what}: {row[0]} must be a tuple of {size} floats",
        )
        _require(all(math.isfinite(v) for v in values), f"{what}: {row[0]} is not finite")
    found = tuple(r[0] for r in rows)
    _require(len(set(found)) == len(found), f"{what}: duplicate names {found}")
    if names is not None:
        _require(found == names, f"{what}: names {found} differ from {names}")


@dataclass(frozen=True, slots=True)
class WitnessField:
    name: str
    dtype: str  # canonical little-endian NumPy dtype string (bool, int, float), or "none"
    shape: tuple[int, ...]
    digest: str  # sha256 of the canonical encoding of the value

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _require(type(self.name) is str and type(self.dtype) is str, "witness field: bad name")
        _require(
            type(self.shape) is tuple and all(_is_int(n) and n >= 0 for n in self.shape),
            f"witness field {self.name}: bad shape",
        )
        _require(
            type(self.digest) is str and _HEX64.fullmatch(self.digest) is not None,
            f"witness field {self.name}: bad digest",
        )
        if self.dtype == _NONE_DTYPE:
            _require(
                self.shape == () and self.digest == _NONE_DIGEST,
                f"witness field {self.name}: an absent value has shape () and the None digest",
            )
            return
        try:
            dtype = np.dtype(self.dtype)
        except (TypeError, ValueError):
            dtype = None
        _require(
            dtype is not None
            and dtype.kind in "biuf"
            and dtype.newbyteorder("<").str == self.dtype,
            f"witness field {self.name}: {self.dtype!r} is not a canonical bool/int/float dtype",
        )


@dataclass(frozen=True, slots=True)
class StateWitness:
    version: int
    fields: tuple[WitnessField, ...]  # WITNESS_FIELDS order

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _require(
            _is_int(self.version) and self.version == WITNESS_VERSION,
            f"unsupported witness version {self.version!r}",
        )
        _require(type(self.fields) is tuple, "witness fields must be a tuple")
        for f in self.fields:
            _require(type(f) is WitnessField, "witness fields must be WitnessFields")
            f.validate()
        _require(
            tuple(f.name for f in self.fields) == WITNESS_FIELDS,
            "witness field names differ from WITNESS_FIELDS",
        )


@dataclass(frozen=True, slots=True)
class EnvironmentFingerprint:
    versions: tuple[tuple[str, str], ...]  # VERSION_NAMES order
    parts: tuple[tuple[str, str], ...]  # (part, digest), ENVIRONMENT_PARTS order
    runtime: tuple[tuple[str, str], ...]  # informational: not compared, not in compatibility_id

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _check_str_pairs(self.versions, "environment versions")
        _check_str_pairs(self.parts, "environment parts")
        _check_str_pairs(self.runtime, "environment runtime")
        _require(
            tuple(k for k, _ in self.versions) == VERSION_NAMES, "environment versions: wrong names"
        )
        _require(
            tuple(k for k, _ in self.parts) == ENVIRONMENT_PARTS, "environment parts: wrong names"
        )
        _require(all(_HEX64.fullmatch(d) for _, d in self.parts), "environment parts: bad digest")


@dataclass(frozen=True, slots=True)
class DecisionLineage:
    """Where a decision's inputs came from; restoration never uses it as an input.
    scene_seed is the generator seed the poses were drawn from (set by prepare_decision,
    and checked against the poses on restore), label free-form provenance such as the
    name of a diagnostic layout."""

    scene_seed: int | None = None
    label: str | None = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _require(
            self.scene_seed is None or (_is_int(self.scene_seed) and self.scene_seed >= 0),
            f"lineage scene_seed must be None or a non-negative int, not {self.scene_seed!r}",
        )
        _require(
            self.label is None or type(self.label) is str, "lineage label must be None or a str"
        )


@dataclass(frozen=True, slots=True)
class DecisionSnapshot:
    """An immutable decision record: the constructor inputs X (constructor_poses), the
    environment it was built in, the witness of the state built, and audit poses and
    velocities of the blocks read at that state (never inputs).

    compatibility_id identifies the environment, configuration and constructor (equal ids:
    restorable in that env); state_id identifies the decision state (the witness); and
    snapshot_id the whole record, lineage and target included. All three are checked on
    construction, so a record cannot be built, decoded or replaced with stale ids. They
    detect corruption; they do not authenticate a record someone rewrites and rehashes.
    """

    schema_version: int
    constructor_version: int
    constructor_poses: ObjectPoses
    boundary_object_poses: ObjectPoses
    boundary_object_velocities: ObjectVelocities
    environment: EnvironmentFingerprint
    witness: StateWitness
    lineage: DecisionLineage
    target: str
    compatibility_id: str
    state_id: str
    snapshot_id: str

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Check every field and recompute every id; raises SnapshotError. Run on
        construction and again by restore_decision."""
        _require(
            _is_int(self.schema_version) and self.schema_version == SCHEMA_VERSION,
            f"unsupported schema version {self.schema_version!r}",
        )
        _require(
            _is_int(self.constructor_version) and self.constructor_version == CONSTRUCTOR_VERSION,
            f"unsupported constructor version {self.constructor_version!r}",
        )
        _check_float_rows(self.constructor_poses, None, 7, "constructor_poses")
        names = tuple(n for n, _ in self.constructor_poses)
        for _, pose in self.constructor_poses:
            norm_error = abs(math.sqrt(sum(q * q for q in pose[3:])) - 1.0)
            _require(
                norm_error <= POSE_QUAT_NORM_TOLERANCE, "constructor_poses: quaternion is not unit"
            )
        _check_float_rows(self.boundary_object_poses, names, 7, "boundary_object_poses")
        _check_float_rows(self.boundary_object_velocities, names, 6, "boundary_object_velocities")
        for record, kind in (
            (self.environment, EnvironmentFingerprint),
            (self.witness, StateWitness),
            (self.lineage, DecisionLineage),
        ):
            _require(type(record) is kind, f"expected a {kind.__name__}")
            record.validate()
        _require(
            type(self.target) is str and self.target in names,
            f"target {self.target!r} is not a block of the snapshot",
        )
        for name in ("compatibility_id", "state_id", "snapshot_id"):
            value = getattr(self, name)
            _require(type(value) is str and _HEX64.fullmatch(value) is not None, f"bad {name}")
        _require(
            self.compatibility_id == _compatibility_id(self),
            "compatibility_id does not match the record",
        )
        _require(self.state_id == _state_id(self.witness), "state_id does not match the witness")
        _require(
            self.snapshot_id == _digest(_record(self, with_id=False)),
            "snapshot_id does not match the record",
        )

    def inputs(self) -> dict[str, np.ndarray]:
        """The constructor inputs X as fresh float64 arrays, for reset(object_poses=...)."""
        return {name: np.array(pose, dtype=np.float64) for name, pose in self.constructor_poses}


def _compatibility_id(snapshot) -> str:
    env = snapshot.environment
    return _digest(
        (
            "compatibility",
            snapshot.constructor_version,
            snapshot.witness.version,
            env.versions,
            env.parts,
        )
    )


def _state_id(witness: StateWitness) -> str:
    return _digest(
        ("state", witness.version, [(f.name, f.dtype, f.shape, f.digest) for f in witness.fields])
    )


def _named_rows(rows) -> list:
    return [[name, list(values)] for name, values in rows]


def _pairs(pairs) -> list:
    return [list(p) for p in pairs]


def _record(snapshot, *, with_id: bool = True) -> dict:
    """The snapshot as plain JSON values (lists, dicts, str, int, float, None)."""
    env, witness = snapshot.environment, snapshot.witness
    record = dict(
        schema_version=snapshot.schema_version,
        constructor_version=snapshot.constructor_version,
        constructor_poses=_named_rows(snapshot.constructor_poses),
        boundary_object_poses=_named_rows(snapshot.boundary_object_poses),
        boundary_object_velocities=_named_rows(snapshot.boundary_object_velocities),
        environment=dict(
            versions=_pairs(env.versions), parts=_pairs(env.parts), runtime=_pairs(env.runtime)
        ),
        witness=dict(
            version=witness.version,
            fields=[[f.name, f.dtype, list(f.shape), f.digest] for f in witness.fields],
        ),
        lineage=dict(scene_seed=snapshot.lineage.scene_seed, label=snapshot.lineage.label),
        target=snapshot.target,
        compatibility_id=snapshot.compatibility_id,
        state_id=snapshot.state_id,
    )
    if with_id:
        record["snapshot_id"] = snapshot.snapshot_id
    return record


class _Unchecked:
    """Attribute holder used only to compute a new record's ids before it exists."""

    def __init__(self, **fields) -> None:
        self.__dict__.update(fields)


def _new_snapshot(**fields) -> DecisionSnapshot:
    """A DecisionSnapshot from every field but the ids, which are computed here."""
    draft = _Unchecked(**fields, compatibility_id="", state_id="")
    draft.compatibility_id = _compatibility_id(draft)
    draft.state_id = _state_id(draft.witness)
    snapshot_id = _digest(_record(draft, with_id=False))
    return DecisionSnapshot(
        **fields,
        compatibility_id=draft.compatibility_id,
        state_id=draft.state_id,
        snapshot_id=snapshot_id,
    )


# --- deterministic serialisation ------------------------------------------------------

_KEYS = {
    "": {
        "schema_version",
        "constructor_version",
        "constructor_poses",
        "boundary_object_poses",
        "boundary_object_velocities",
        "environment",
        "witness",
        "lineage",
        "target",
        "compatibility_id",
        "state_id",
        "snapshot_id",
    },
    "environment": {"versions", "parts", "runtime"},
    "witness": {"version", "fields"},
    "lineage": {"scene_seed", "label"},
}


def encode_snapshot(snapshot: DecisionSnapshot) -> bytes:
    """Canonical JSON (sorted keys, no whitespace, ASCII): floats as Python's shortest
    round-trip repr, which is exact (signed zeros kept), and NaN or infinity refused.
    Equal snapshots encode to equal bytes; persistence is the caller's."""
    if type(snapshot) is not DecisionSnapshot:
        raise TypeError(f"expected a DecisionSnapshot, not {type(snapshot).__name__}")
    snapshot.validate()
    text = json.dumps(_record(snapshot), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return text.encode("ascii")


def _no_duplicates(pairs):
    keys = [k for k, _ in pairs]
    _require(len(set(keys)) == len(keys), f"duplicate keys {keys}")
    return dict(pairs)


def _reject_constant(name):
    raise SnapshotError(f"non-finite number {name} in snapshot")


def _keys(record, where: str) -> dict:
    _require(type(record) is dict, f"{where or 'snapshot'} must be an object")
    _require(
        set(record) == _KEYS[where],
        f"{where or 'snapshot'} keys {sorted(record)} differ from {sorted(_KEYS[where])}",
    )
    return record


def _tuples(value):
    return tuple(_tuples(v) for v in value) if type(value) is list else value


def decode_snapshot(payload: bytes) -> DecisionSnapshot:
    """The snapshot encode_snapshot wrote; raises SnapshotError for anything malformed,
    of an unsupported version, or whose ids do not match its content."""
    if type(payload) is not bytes:
        raise TypeError(f"expected bytes, not {type(payload).__name__}")
    try:
        record = json.loads(
            payload.decode("ascii"),
            object_pairs_hook=_no_duplicates,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise SnapshotError(f"snapshot is not JSON: {error}") from error
    record = _keys(record, "")
    env, witness, lineage = (_keys(record[k], k) for k in ("environment", "witness", "lineage"))
    fields = _tuples(witness["fields"])
    _require(
        type(fields) is tuple and all(type(f) is tuple and len(f) == 4 for f in fields),
        "witness fields must be [name, dtype, shape, digest] lists",
    )
    try:
        return DecisionSnapshot(
            schema_version=record["schema_version"],
            constructor_version=record["constructor_version"],
            constructor_poses=_tuples(record["constructor_poses"]),
            boundary_object_poses=_tuples(record["boundary_object_poses"]),
            boundary_object_velocities=_tuples(record["boundary_object_velocities"]),
            environment=EnvironmentFingerprint(**{k: _tuples(v) for k, v in env.items()}),
            witness=StateWitness(witness["version"], tuple(WitnessField(*f) for f in fields)),
            lineage=DecisionLineage(**lineage),
            target=record["target"],
            compatibility_id=record["compatibility_id"],
            state_id=record["state_id"],
            snapshot_id=record["snapshot_id"],
        )
    except TypeError as error:  # e.g. an unhashable value where a name belongs
        raise SnapshotError(f"malformed snapshot: {error}") from error


# --- constructor inputs -----------------------------------------------------------------


def layout_object_poses(
    config: TabletopConfig, layout: Mapping[str, Placement]
) -> dict[str, np.ndarray]:
    """The full poses a planar layout naming every block is written as by
    TabletopEnv.set_block_pose (same arithmetic, so bitwise the same): upright on the
    table at (x, y), turned by yaw about vertical. Only converts: set_layout's table, goal
    and overlap rules are not applied (check_initial_state is, after construction)."""
    missing = [b.name for b in config.blocks if b.name not in layout]
    unknown = [n for n in layout if n not in {b.name for b in config.blocks}]
    if missing or unknown:
        raise ValueError(
            f"layout must name every block exactly: missing {missing}, unknown {unknown}"
        )
    table_offset = np.array([0.0, 0.0, config.table_height])
    poses = {}
    for spec in config.blocks:
        placement = layout[spec.name]
        pos = table_offset + [placement.x, placement.y, spec.half_size[2]]
        quat = [np.cos(placement.yaw / 2), 0.0, 0.0, np.sin(placement.yaw / 2)]  # wxyz
        poses[spec.name] = np.concatenate([pos, quat])
    return poses


def generated_object_poses(config: TabletopConfig, scene_seed: int) -> dict[str, np.ndarray]:
    """The full poses reset(scene_seed) writes, before any settling, computed without an
    env: the generator's layout (sample_layout) converted by layout_object_poses."""
    return layout_object_poses(config, sample_layout(config, scene_seed))


def _scene_seed(value) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"scene_seed must be a non-negative int, not {value!r}")
    return int(value)


def _check_target(env: TabletopEnv, target) -> None:
    if type(target) is not str or target not in env.blocks:
        raise ValueError(f"target must name a block of the scene, not {target!r}")


def _block_rows(env: TabletopEnv, qpos: bool) -> tuple:
    """Each block's free-joint qpos (or qvel) as floats, config order."""
    out = []
    for spec in env.config.blocks:
        joint = env.blocks[spec.name].joints[0]
        if qpos:
            start, end = env.sim.model.get_joint_qpos_addr(joint)
            values = env.sim.data.qpos[start:end]
        else:
            start, end = env.sim.model.get_joint_qvel_addr(joint)
            values = env.sim.data.qvel[start:end]
        out.append((spec.name, tuple(float(v) for v in values)))
    return tuple(out)


def _construct(env: TabletopEnv, poses: dict[str, np.ndarray]) -> list[str]:
    """Constructor version 1, then the admission check; returns its problems. The
    baseline is checked again first, read only (IncompatibleEnvironment), in case the
    controllers the reset rebuilt differ from it in some way the preflight missed."""
    env.reset(object_poses=poses)
    settle(env, steps=SETTLE_STEPS)
    if env._pending_object_poses is not None:
        raise RuntimeError("an object_poses override is still pending after construction")
    _checked_baseline(env)
    return env.check_initial_state()


# --- preparation and restoration --------------------------------------------------------


def prepare_decision(
    env: TabletopEnv,
    *,
    object_poses: Mapping[str, object] | None = None,
    scene_seed: int | None = None,
    lineage: DecisionLineage | None = None,
    target: str = "target",
) -> DecisionSnapshot:
    """Construct a decision state from exactly one source, explicit full poses or a
    generator scene seed (whose poses generated_object_poses computes; nothing is drawn),
    and return its snapshot. env is left at that state.

    Before anything changes, raises IncompatibleEnvironment (ModelMutated) if env is not a
    make_decision_env env matching its baseline, or ValueError for bad inputs (R2's pose
    validation, target, lineage; lineage.scene_seed is filled in from scene_seed, not
    given). Then constructs (CONSTRUCTOR_VERSION) and raises InadmissibleDecision if the
    state fails check_initial_state; an error from here on may leave env changed, and
    not at an approved decision state, until a later construction succeeds.
    """
    baseline = _checked_baseline(env)
    if (object_poses is None) == (scene_seed is None):
        raise ValueError("give exactly one of object_poses or scene_seed")
    lineage = DecisionLineage() if lineage is None else lineage
    if type(lineage) is not DecisionLineage:
        raise TypeError(f"lineage must be a DecisionLineage, not {type(lineage).__name__}")
    lineage.validate()
    if lineage.scene_seed is not None:
        raise ValueError("lineage.scene_seed comes from the scene_seed argument; leave it None")
    if scene_seed is not None:
        seed = _scene_seed(scene_seed)
        object_poses = generated_object_poses(env.config, seed)
        lineage = dataclasses.replace(lineage, scene_seed=seed)
    _check_target(env, target)
    poses = env._validated_object_poses(object_poses)  # read-only copies, config order
    constructor_poses = tuple((n, tuple(float(v) for v in p)) for n, p in poses.items())

    problems = _construct(env, poses)
    if problems:
        raise InadmissibleDecision(problems)
    return _new_snapshot(
        schema_version=SCHEMA_VERSION,
        constructor_version=CONSTRUCTOR_VERSION,
        constructor_poses=constructor_poses,
        boundary_object_poses=_block_rows(env, qpos=True),
        boundary_object_velocities=_block_rows(env, qpos=False),
        environment=baseline.fingerprint,
        witness=_witness(read_witness(env)),
        lineage=lineage,
        target=target,
    )


def restore_decision(env: TabletopEnv, snapshot: DecisionSnapshot) -> Observation:
    """Rebuild snapshot's decision state in env from its constructor inputs and verify it;
    returns env.observe() there.

    Before anything changes, raises SnapshotError for a record that fails its checks (ids
    recomputed), IncompatibleEnvironment (ModelMutated) if env is not a make_decision_env
    env matching its baseline or was not the environment the snapshot was recorded in,
    naming the parts that differ. Then reconstructs and raises DecisionMismatch naming
    every witness or audit field that differs, exactly (no tolerance), or
    InadmissibleDecision; after any error from reconstruction on, env is not at an
    approved decision state until a later construction succeeds. RNG states are neither
    restored nor needed: the state depends on the inputs and environment only.
    """
    if type(snapshot) is not DecisionSnapshot:
        raise TypeError(f"expected a DecisionSnapshot, not {type(snapshot).__name__}")
    snapshot.validate()
    baseline = _checked_baseline(env)
    if snapshot.compatibility_id != _compatibility_id(
        _Unchecked(
            constructor_version=snapshot.constructor_version,
            witness=snapshot.witness,
            environment=baseline.fingerprint,
        )
    ):
        recorded, live = snapshot.environment, baseline.fingerprint
        differing = [
            k for (k, a), (_, b) in zip(recorded.versions, live.versions, strict=True) if a != b
        ]
        differing += [
            k for (k, a), (_, b) in zip(recorded.parts, live.parts, strict=True) if a != b
        ]
        raise IncompatibleEnvironment(
            differing, f"snapshot was recorded in a different environment: {differing}"
        )
    _check_target(env, snapshot.target)
    try:
        poses = env._validated_object_poses(snapshot.inputs())
    except ValueError as error:
        raise SnapshotError(str(error)) from error
    if snapshot.lineage.scene_seed is not None:
        generated = generated_object_poses(env.config, snapshot.lineage.scene_seed)
        if not all(_same_value(generated[n], poses[n]) for n in poses):
            raise SnapshotError("constructor_poses are not the poses of the lineage scene_seed")

    problems = _construct(env, poses)
    found = _witness(read_witness(env))
    # Whole descriptors (name, dtype, shape, digest), in WITNESS_FIELDS order on both sides.
    details = {
        f.name: _descriptor_differences(e, f)
        for e, f in zip(snapshot.witness.fields, found.fields, strict=True)
        if e != f
    }
    differing = list(details)
    if _encode(_block_rows(env, qpos=True)) != _encode(snapshot.boundary_object_poses):
        differing.append("boundary_object_poses")
    if _encode(_block_rows(env, qpos=False)) != _encode(snapshot.boundary_object_velocities):
        differing.append("boundary_object_velocities")
    if differing:
        raise DecisionMismatch(differing, problems, details)
    if _state_id(found) != snapshot.state_id:  # implied by the comparison above; kept explicit
        raise DecisionMismatch(["state_id"], problems)
    if problems:
        raise InadmissibleDecision(problems)
    return env.observe()
