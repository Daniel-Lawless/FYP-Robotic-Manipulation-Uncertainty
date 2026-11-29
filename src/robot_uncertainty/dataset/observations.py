from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from robot_uncertainty.dataset.config import (
    FLAT42_VERSION,
    OBJECT_NAME_MAX,
    OBJECT_ROLE_MAX,
    OBJECT_ROLES,
)
from robot_uncertainty.sim.actions import execution_heading

OBSERVATION_MODELS = ("exact",)
APPROACHES = ("top",)


ROTATION_TOLERANCE = 1e-9  # MuJoCo's xmat is orthonormal to about 1e-15


def _frozen(array: np.ndarray) -> np.ndarray:
    """An immutable float64 copy backed by bytes (as R4's records are): it cannot be made
    writable again, and every bit, signed zeros included, is kept."""
    data = np.ascontiguousarray(array, dtype="<f8")
    return np.frombuffer(data.tobytes(), dtype="<f8").reshape(data.shape)


def _vector(value, n: int, what: str) -> np.ndarray:
    array = np.array(value, dtype=np.float64)
    if array.shape != (n,):
        raise ValueError(f"{what} must have {n} values, not shape {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{what} must be finite")
    return _frozen(array)


def _rotation(value) -> np.ndarray:
    """A proper rotation matrix: finite, orthonormal and with determinant +1, to within
    ROTATION_TOLERANCE (zero, scaled, sheared and reflected matrices are refused)."""
    rotation = np.array(value, dtype=np.float64)
    if rotation.shape != (3, 3) or not np.all(np.isfinite(rotation)):
        raise ValueError("robot_base_rotation must be a finite 3 x 3 rotation matrix")
    orthonormal = np.max(np.abs(rotation.T @ rotation - np.eye(3))) <= ROTATION_TOLERANCE
    if not orthonormal or abs(np.linalg.det(rotation) - 1.0) > ROTATION_TOLERANCE:
        raise ValueError("robot_base_rotation is not a proper rotation matrix")
    return _frozen(rotation)


def _scalar(value, what: str) -> float:
    if type(value) not in (float, np.float64) or not math.isfinite(value):
        raise ValueError(f"{what} must be a finite float, not {value!r}")
    return float(value)


def _count(value, what: str) -> int:
    if type(value) not in (int, np.int64) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{what} must be a non-negative int, not {value!r}")
    return int(value)


@dataclass(frozen=True)
class ObjectRow:
    """One named, role-tagged object of the structured pre-action observation (world frame,
    metres, radians). name identifies the object; it is not a model feature."""

    name: str
    role: str
    position: np.ndarray
    yaw: float
    size: np.ndarray
    placed: bool

    def __post_init__(self) -> None:
        if type(self.name) is not str or not self.name or len(self.name) > OBJECT_NAME_MAX:
            raise ValueError(f"object name {self.name!r} must be 1-{OBJECT_NAME_MAX} characters")
        if self.role not in OBJECT_ROLES or len(self.role) > OBJECT_ROLE_MAX:
            raise ValueError(f"object role {self.role!r} must be one of {OBJECT_ROLES}")
        object.__setattr__(self, "position", _vector(self.position, 3, f"{self.name} position"))
        object.__setattr__(self, "yaw", _scalar(self.yaw, f"{self.name} yaw"))
        object.__setattr__(self, "size", _vector(self.size, 3, f"{self.name} size"))
        if np.any(self.size <= 0):
            raise ValueError(f"{self.name} size must be positive")
        if type(self.placed) not in (bool, np.bool_):
            raise ValueError(f"{self.name} placed must be a bool")
        object.__setattr__(self, "placed", bool(self.placed))


@dataclass(frozen=True)
class PreActionObservation:
    """The authoritative structured pre-action observation of one root (spec 5.1, schema
    5.3): every object, the goal, the robot and the root context. Storage order of objects
    carries no meaning; selection is by name or role."""

    objects: tuple[ObjectRow, ...]
    goal_position: np.ndarray
    goal_radius: float
    eef_position: np.ndarray
    eef_yaw: float
    gripper_width: float
    joint_positions: np.ndarray
    robot_base_position: np.ndarray
    robot_base_rotation: np.ndarray
    decision_index: int
    targets_remaining: int
    decisions_remaining: int
    observation_model: str

    def __post_init__(self) -> None:
        if type(self.objects) is not tuple or not all(type(o) is ObjectRow for o in self.objects):
            raise ValueError("objects must be a tuple of ObjectRow")
        names = [o.name for o in self.objects]
        if len(set(names)) != len(names):
            raise ValueError(f"object names must be unique: {names}")
        set_ = object.__setattr__
        set_(self, "goal_position", _vector(self.goal_position, 3, "goal_position"))
        set_(self, "goal_radius", _scalar(self.goal_radius, "goal_radius"))
        set_(self, "eef_position", _vector(self.eef_position, 3, "eef_position"))
        set_(self, "eef_yaw", _scalar(self.eef_yaw, "eef_yaw"))
        set_(self, "gripper_width", _scalar(self.gripper_width, "gripper_width"))
        set_(self, "joint_positions", _vector(self.joint_positions, 7, "joint_positions"))
        set_(self, "robot_base_position", _vector(self.robot_base_position, 3, "base position"))
        set_(self, "robot_base_rotation", _rotation(self.robot_base_rotation))
        for name in ("decision_index", "targets_remaining", "decisions_remaining"):
            set_(self, name, _count(getattr(self, name), name))
        if self.observation_model not in OBSERVATION_MODELS:
            raise ValueError(f"observation_model must be one of {OBSERVATION_MODELS}")

    def object(self, name: str) -> ObjectRow:
        found = [o for o in self.objects if o.name == name]
        if len(found) != 1:
            raise KeyError(name)
        return found[0]

    def with_role(self, role: str) -> tuple[ObjectRow, ...]:
        return tuple(o for o in self.objects if o.role == role)


@dataclass(frozen=True)
class PreActionAction:
    """The physical action as a projection may see it: no slot, no outcome."""

    target: str
    approach: str
    closing_heading: float

    def __post_init__(self) -> None:
        if type(self.target) is not str or not self.target:
            raise ValueError("target must be a name")
        if self.approach not in APPROACHES:
            raise ValueError(f"approach must be one of {APPROACHES}")
        object.__setattr__(self, "closing_heading", _scalar(self.closing_heading, "heading"))


# --- construction from the simulator's observation ------------------------------------------


def from_observation(obs, base_position, base_rotation, task: dict) -> PreActionObservation:
    """Copy a tabletop Observation (plus the robot base pose and task context) into the
    structured record, unchanged, as float64."""
    return PreActionObservation(
        objects=tuple(
            ObjectRow(o.name, o.role, o.position, o.yaw, o.size, False) for o in obs.objects
        ),
        goal_position=obs.goal_position,
        goal_radius=obs.goal_radius,
        eef_position=obs.eef_position,
        eef_yaw=obs.eef_yaw,
        gripper_width=obs.gripper_width,
        joint_positions=obs.joint_positions,
        robot_base_position=base_position,
        robot_base_rotation=base_rotation,
        decision_index=task["decision_index"],
        targets_remaining=task["targets_remaining"],
        decisions_remaining=task["decisions_remaining"],
        observation_model="exact",
    )


# --- storage -------------------------------------------------------------------------------

PER_ROOT_ARRAYS = {
    "goal_position": (3,),
    "goal_radius": (),
    "eef_position": (3,),
    "eef_yaw": (),
    "gripper_width": (),
    "joint_positions": (7,),
    "robot_base_position": (3,),
    "robot_base_rotation": (3, 3),
}
TASK_FIELDS = ("decision_index", "targets_remaining", "decisions_remaining")
OBJECT_ARRAYS = (
    "object_name",
    "object_role",
    "object_position",
    "object_yaw",
    "object_size",
    "object_placed",
)
NPZ_KEYS = (*OBJECT_ARRAYS, *PER_ROOT_ARRAYS, *TASK_FIELDS, "observation_model")
NAME_DTYPE, ROLE_DTYPE, MODEL_DTYPE = f"<U{OBJECT_NAME_MAX}", f"<U{OBJECT_ROLE_MAX}", "<U16"


def to_arrays(pre: PreActionObservation) -> dict[str, np.ndarray]:
    o = pre.objects
    arrays = {
        "object_name": np.array([r.name for r in o], dtype=NAME_DTYPE).reshape(len(o)),
        "object_role": np.array([r.role for r in o], dtype=ROLE_DTYPE).reshape(len(o)),
        "object_position": np.array([r.position for r in o], dtype="<f8").reshape(len(o), 3),
        "object_yaw": np.array([r.yaw for r in o], dtype="<f8").reshape(len(o)),
        "object_size": np.array([r.size for r in o], dtype="<f8").reshape(len(o), 3),
        "object_placed": np.array([r.placed for r in o], dtype=bool).reshape(len(o)),
    }
    for name in PER_ROOT_ARRAYS:
        arrays[name] = np.array(getattr(pre, name), dtype="<f8")
    for name in TASK_FIELDS:
        arrays[name] = np.array(getattr(pre, name), dtype="<i8")
    arrays["observation_model"] = np.array(pre.observation_model, dtype=MODEL_DTYPE)
    return arrays


def from_arrays(arrays: dict[str, np.ndarray]) -> PreActionObservation:
    """Strict inverse of to_arrays: exact keys, dtypes and shapes."""
    if set(arrays) != set(NPZ_KEYS):
        raise ValueError(f"observation arrays {sorted(arrays)} differ from {sorted(NPZ_KEYS)}")
    n = arrays["object_name"].shape
    if len(n) != 1:
        raise ValueError("object_name must be 1-D")
    expected = {
        "object_name": (NAME_DTYPE, n),
        "object_role": (ROLE_DTYPE, n),
        "object_position": ("<f8", (n[0], 3)),
        "object_yaw": ("<f8", n),
        "object_size": ("<f8", (n[0], 3)),
        "object_placed": ("|b1", n),
        **{k: ("<f8", s) for k, s in PER_ROOT_ARRAYS.items()},
        **{k: ("<i8", ()) for k in TASK_FIELDS},
        "observation_model": (MODEL_DTYPE, ()),
    }
    for name, (dtype, shape) in expected.items():
        array = arrays[name]
        if array.dtype.str != np.dtype(dtype).str or array.shape != shape:
            raise ValueError(f"{name}: {array.dtype.str} {array.shape}, expected {dtype} {shape}")
    objects = tuple(
        ObjectRow(
            str(arrays["object_name"][i]),
            str(arrays["object_role"][i]),
            arrays["object_position"][i],
            float(arrays["object_yaw"][i]),
            arrays["object_size"][i],
            bool(arrays["object_placed"][i]),
        )
        for i in range(n[0])
    )
    return PreActionObservation(
        objects=objects,
        goal_position=arrays["goal_position"],
        goal_radius=float(arrays["goal_radius"]),
        eef_position=arrays["eef_position"],
        eef_yaw=float(arrays["eef_yaw"]),
        gripper_width=float(arrays["gripper_width"]),
        joint_positions=arrays["joint_positions"],
        robot_base_position=arrays["robot_base_position"],
        robot_base_rotation=arrays["robot_base_rotation"],
        decision_index=int(arrays["decision_index"]),
        targets_remaining=int(arrays["targets_remaining"]),
        decisions_remaining=int(arrays["decisions_remaining"]),
        observation_model=str(arrays["observation_model"]),
    )


def differences(a: PreActionObservation, b: PreActionObservation) -> list[str]:
    """Every field that is not byte-equal (object rows matched in storage order)."""
    out = []
    left, right = to_arrays(a), to_arrays(b)
    for name in NPZ_KEYS:
        if left[name].shape != right[name].shape or left[name].tobytes() != right[name].tobytes():
            out.append(name)
    return out


# --- the flat projection (spec 5.2) --------------------------------------------------------

FLAT42_NAMES = (
    "target_pos_x",
    "target_pos_y",
    "target_pos_z",
    "distractor_pos_x",
    "distractor_pos_y",
    "distractor_pos_z",
    "target_size_x",
    "target_size_y",
    "target_size_z",
    "distractor_size_x",
    "distractor_size_y",
    "distractor_size_z",
    "target_yaw4_sin",
    "target_yaw4_cos",
    "distractor_yaw4_sin",
    "distractor_yaw4_cos",
    "goal_pos_x",
    "goal_pos_y",
    "goal_pos_z",
    "goal_radius",
    "eef_pos_x",
    "eef_pos_y",
    "eef_pos_z",
    "eef_yaw_sin",
    "eef_yaw_cos",
    "gripper_width",
    "joint_0",
    "joint_1",
    "joint_2",
    "joint_3",
    "joint_4",
    "joint_5",
    "joint_6",
    "distractor_minus_target_x",
    "distractor_minus_target_y",
    "distractor_minus_target_z",
    "goal_minus_target_x",
    "goal_minus_target_y",
    "goal_minus_target_z",
    "heading2_sin",
    "heading2_cos",
    "wrist_turn",
)
assert len(FLAT42_NAMES) == 42


def resolved_heading(pre: PreActionObservation, action: PreActionAction) -> float:
    """actions.execution_heading on the stored decision observation: the gripper yaw the
    primitive executes (spec 1.2 (1))."""
    return execution_heading(action.closing_heading, pre.object(action.target).yaw, pre.eef_yaw)


def flat42(pre: PreActionObservation, action: PreActionAction) -> np.ndarray:
    """The flat42 v1 projection (spec 5.2). Accepts only the pre-action types; raises for a
    scene without exactly one target and one distractor, or an action not on the target."""
    if type(pre) is not PreActionObservation or type(action) is not PreActionAction:
        raise TypeError("flat42 takes a PreActionObservation and a PreActionAction only")
    targets, distractors = pre.with_role("target"), pre.with_role("distractor")
    if len(targets) != 1 or len(distractors) != 1 or len(pre.objects) != 2:
        raise ValueError("flat42 needs exactly one target and one distractor and nothing else")
    t, d = targets[0], distractors[0]
    if action.target != t.name:
        raise ValueError(f"the action is on {action.target!r}, not the target {t.name!r}")
    h = action.closing_heading
    wrist = resolved_heading(pre, action) - pre.eef_yaw
    values = np.concatenate(
        [
            t.position,
            d.position,
            t.size,
            d.size,
            [math.sin(4 * t.yaw), math.cos(4 * t.yaw), math.sin(4 * d.yaw), math.cos(4 * d.yaw)],
            pre.goal_position,
            [pre.goal_radius],
            pre.eef_position,
            [math.sin(pre.eef_yaw), math.cos(pre.eef_yaw)],
            [pre.gripper_width],
            pre.joint_positions,
            d.position - t.position,
            pre.goal_position - t.position,
            [math.sin(2 * h), math.cos(2 * h)],
            [wrist],
        ]
    ).astype("<f8")
    values.setflags(write=False)
    return values


def flat42_arrays(rows: list[np.ndarray]) -> dict[str, np.ndarray]:
    return {
        "names": np.array(FLAT42_NAMES, dtype="<U32"),
        "version": np.array(FLAT42_VERSION, dtype="<i8"),
        "x": np.array(rows, dtype="<f8").reshape(len(rows), 42),
    }
