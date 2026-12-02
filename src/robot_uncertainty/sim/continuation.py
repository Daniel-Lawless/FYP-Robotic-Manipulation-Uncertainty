from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import mujoco
import numpy as np

from robot_uncertainty.sim import decision
from robot_uncertainty.sim.actions import execution_heading
from robot_uncertainty.sim.decision import DecisionSnapshot, StateWitness
from robot_uncertainty.sim.outcome import ROBOT, PlacementCheck, target_placed
from robot_uncertainty.sim.perturbation import ExecutionPerturbation
from robot_uncertainty.sim.pick_place import CLEARANCE_PHASES, ENVIRONMENT
from robot_uncertainty.sim.primitives import aligned_grasp_yaw, box_yaw, heading
from robot_uncertainty.sim.replay import (
    ARM_JOINTS,
    BLOCK_QPOS,
    BLOCK_QVEL,
    OBJECT_OBSERVATION,
    ROBOT_QPOS,
    ROBOT_QVEL,
    STATUSES,
    ExecutionIdentity,
    ExecutionTrace,
    ReplayAction,
    ReplayError,
    ReplayEvaluation,
    ReplayOutcome,
    _check_structure,
    _resolved_destination,
)
from robot_uncertainty.sim.scene import cross_section_symmetry
from robot_uncertainty.sim.tabletop import (
    INITIAL_MAX_ANGULAR_SPEED,
    INITIAL_MAX_LINEAR_SPEED,
    INITIAL_MAX_TILT,
    POSE_QUAT_NORM_TOLERANCE,
    ObjectObservation,
    Observation,
)

# Post-action continuation contracts (R5.1): the records and pure classification a live
# episode of consecutive decisions will use. Nothing here executes, inspects or changes a
# simulator; R5.3 will run the actions and R5.4 will measure the boundaries.
#
# Live continuation: the next decision starts from the simulator state the previous action
# actually left (robot configuration and motion, object velocities, gripper and controller
# state, integration history). Nothing resets, canonicalises, teleports or rebuilds the
# environment between decisions. So:
#
# 1. A live boundary is not an R3 DecisionSnapshot. Only an episode's root is one; nothing
#    here is accepted where a DecisionSnapshot is required (restore_decision refuses it).
# 2. A boundary state_id (the R3 witness digest of the state) identifies the state observed;
#    it does not restore it. A sequence is reconstructed, if ever, by restoring the root
#    snapshot and replaying the action prefix (TransitionLineage.prefix), a different
#    operation from continuing.
#
# Three things are kept apart, and none is derived from another:
# - the action outcome: R4's STATUSES and ReplayOutcome, unchanged (y, failure stage, flags);
# - physical continuation eligibility (ContinuationAssessment): whether the live boundary
#   suits another supported primitive under the conservative continuation policy. y = 0
#   may leave an eligible state and y = 1 an ineligible one;
# - the episode disposition (EpisodeDisposition): active, terminated, truncated or invalid.
#
# 3-6. Manipulation success does not imply task completion, nor failure termination;
#    eligibility does not imply completion, nor completion eligibility. Task completion is
#    judged from the boundary's measured placements (BoundaryEvidence), never from a label:
#    classify_episode is given no y at all.
# 7. A technically incomplete execution is invalid, not a manipulation failure: it has no
#    outcome and no y, and it is never turned into y = 0.
# 8. Only an active episode accepts another action (EpisodeDisposition.accepts_action,
#    continuity_reasons).
# 9. TransitionLineage links consecutive transitions by their boundary ids, so a changed
#    boundary between decisions is detected (boundary_changed).
# 10. The policy observation (LiveTransition.next_observation) is exactly a tabletop
#    Observation of exact ObjectObservations, copied; contacts, witnesses, placements,
#    assessments and diagnostics stay in the supervisor's records beside it.
#
# Two levels of checking, and what each proves:
# - Local: every record's validate() checks the record on its own: types, shapes, finite
#   values, immutable storage, and every relation between its fields that the record itself
#   can establish (LiveTransition.validate lists its own). A record that passes is internally
#   consistent; it is not thereby the record of what happened.
# - Contextual: check_transition (and check_episode, for a whole sequence) checks a
#   transition against an EpisodeContext the caller trusts (the root snapshot the experiment
#   recorded, the task, limits, evaluation and root time) and its trusted predecessor, and
#   recomputes the disposition. It cannot authenticate an execution: a fabricated but
#   internally consistent trace, witness and observation from the same root pass both levels.
#   That needs the live session (R5.3: it builds each transition from the simulator it
#   steps) or reconstruction by root restore and prefix replay (R5.5).
# Records are frozen and their arrays are read-only views of immutable bytes; nothing guards
# against deliberate object.__setattr__ on a frozen record.
#
# Continuation is deterministic only. An R4 execution may carry an Option C perturbation
# (ReplayRecord.perturbation); continuing from a perturbed execution is unsupported.
# LiveTransition takes the execution's parts detached from their ReplayRecord, so the record's
# own binding of the perturbation (record_id) does not come with them: the caller declares
# it (LiveTransition.perturbation, record.perturbation as R4 gave it), with no default, and
# anything but None is refused. The declaration is trusted like the rest of the detached
# evidence. A false None for a yaw perturbation contradicts the grasp yaw check; for a
# planar-only perturbation (dx, dy without dyaw) nothing in the detached fields shows it, so
# only the live session or prefix replay (R5.3, R5.5), which hold the record, can establish it.

# Reason codes, in precedence order (REASONS order is the order every record lists them in).
INVALIDITY = (
    "execution_incomplete",  # R4 status "incomplete": no outcome, no y
    "simulator_error",  # MuJoCo raised a warning during the action (e.g. instability)
    "nonfinite_state",  # a non-finite value in the boundary state
    "environment_changed",  # the model or environment no longer matches its baseline
    "boundary_changed",  # a decision did not start from the previous transition's end
)
INELIGIBILITY = (
    "holding_object",  # the robot holds a block (pick_place.assess_holding "held")
    "holding_uncertain",  # any other robot-block contact ("uncertain")
    "clearance_timeout",  # a withdraw or retract timed out: the hand is short of clearance
    "robot_contact",  # the robot touches the table, floor or mount
    "scene_unsettled",  # a block moves faster than the initial-state speed limits
    "scene_inadmissible",  # a block tilted, interpenetrating, off the table or not resting flat
)
COMPLETION = ("task_complete",)
TRUNCATION = ("decision_limit", "simulation_time_limit")
REASONS = INVALIDITY + INELIGIBILITY + COMPLETION + TRUNCATION
EPISODE_STATUSES = ("active", "terminated", "truncated", "invalid")
HOLDING_STATES = ("empty", "held", "uncertain")  # pick_place.assess_holding's values
COMPLETION_RULES = ("targets_placed",)
# PlaceParams phases of pick_and_place: (name, step-limit field, whether it always runs it).
PLACE_PHASES = (
    ("carry", "carry_steps", False),
    ("lower", "lower_steps", False),
    ("release", "release_steps", True),
    ("retract", "retract_steps", False),
    ("settle", "settle_steps", True),
)
_HEX64 = frozenset("0123456789abcdef")

Reasons = tuple[tuple[str, tuple[str, ...]], ...]  # (code, subjects), REASONS order


class ContinuationError(ValueError):
    """A continuation record or classification input is malformed or inconsistent, or
    required evidence is missing. Missing evidence never implies eligibility."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContinuationError(message)


def _is_digest(value) -> bool:
    return type(value) is str and len(value) == 64 and set(value) <= _HEX64


def _is_int(value) -> bool:
    return type(value) is int


def _real(value, what: str) -> float:
    _require(
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, (bool, np.bool_)),
        f"{what} must be a real number, not {value!r}",
    )
    number = float(value)
    _require(math.isfinite(number), f"{what} must be finite, not {number!r}")
    return number


def _flag(value, what: str) -> bool:
    _require(isinstance(value, (bool, np.bool_)), f"{what} must be a bool, not {value!r}")
    return bool(value)


def _frozen(value, shape: tuple[int, ...], what: str) -> np.ndarray:
    """A finite float64 array of the given shape, copied into a read-only view of immutable
    bytes (its writeable flag cannot be set again)."""
    _require(
        type(value) is np.ndarray and value.dtype == np.float64 and value.shape == shape,
        f"{what} must be a float64 array of shape {shape}",
    )
    _require(bool(np.all(np.isfinite(value))), f"{what} must be finite")
    data = np.ascontiguousarray(value, dtype="<f8").tobytes()
    return np.frombuffer(data, dtype="<f8").reshape(shape)


def _is_frozen(array) -> bool:
    base = array
    while isinstance(base, np.ndarray):
        base = base.base
    return type(array) is np.ndarray and not array.flags.writeable and type(base) is bytes


def _names(value, what: str, *, empty: bool = True) -> None:
    _require(
        type(value) is tuple and all(type(v) is str and v != "" for v in value),
        f"{what} must be a tuple of non-empty str",
    )
    _require(len(set(value)) == len(value), f"{what} must not repeat a name")
    _require(empty or bool(value), f"{what} must not be empty")


def _check_reasons(reasons, allowed: tuple[str, ...], what: str) -> None:
    _require(
        type(reasons) is tuple and all(type(r) is tuple and len(r) == 2 for r in reasons),
        f"{what} must be (code, subjects) pairs",
    )
    codes = [code for code, _ in reasons]
    _require(all(code in allowed for code in codes), f"{what}: codes must be in {allowed}")
    _require(
        codes == [c for c in REASONS if c in codes], f"{what} must be unique, in REASONS order"
    )
    for code, subjects in reasons:
        _names(subjects, f"{what} {code} subjects")


def _ordered(found: dict[str, tuple[str, ...]]) -> Reasons:
    return tuple((code, found[code]) for code in REASONS if code in found)


def _codes(reasons: Reasons) -> frozenset[str]:
    return frozenset(code for code, _ in reasons)


# --- task and limits ------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TaskSpec:
    """What completes an episode. targets are the required block names; completion is the
    rule, "targets_placed": every target passes outcome.target_placed (the placement checks
    behind y) at the boundary, from the placements measured there. The task is judged from
    the state, not from any action's label."""

    targets: tuple[str, ...]
    completion: str = "targets_placed"

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _names(self.targets, "targets", empty=False)
        _require(self.completion in COMPLETION_RULES, f"completion must be in {COMPLETION_RULES}")


def default_task(snapshot: DecisionSnapshot) -> TaskSpec:
    """The episode task of a root decision: place its target in the goal."""
    if type(snapshot) is not DecisionSnapshot:
        raise TypeError(f"expected a DecisionSnapshot, not {type(snapshot).__name__}")
    return TaskSpec(targets=(snapshot.target,))


@dataclass(frozen=True, slots=True)
class EpisodeLimits:
    """Budgets, checked only at decision boundaries; an executing primitive is never
    interrupted, so the action that exhausts a budget completes and may overrun it.

    max_decisions >= 1 (zero is rejected: an episode that accepts no decision has nothing to
    classify); the episode is truncated once that many decisions have completed.
    max_sim_time, if given, > 0 simulated seconds since the root boundary (simulator time
    now minus at the root, never a count of control steps); the episode is truncated once
    the elapsed time reaches it. Numbers are stored as int and float."""

    max_decisions: int
    max_sim_time: float | None = None

    def __post_init__(self) -> None:
        if self.max_sim_time is not None:
            object.__setattr__(self, "max_sim_time", _real(self.max_sim_time, "max_sim_time"))
        self.validate()

    def validate(self) -> None:
        _require(
            _is_int(self.max_decisions) and self.max_decisions >= 1,
            f"max_decisions must be an int >= 1, not {self.max_decisions!r}",
        )
        _require(
            self.max_sim_time is None
            or (
                type(self.max_sim_time) is float
                and math.isfinite(self.max_sim_time)
                and self.max_sim_time > 0.0
            ),
            f"max_sim_time must be None or a finite float > 0, not {self.max_sim_time!r}",
        )


# --- boundary evidence and continuation eligibility -----------------------------------------

_PLACEMENT_REALS = (
    "centre_error",
    "goal_margin",
    "tilt",
    "support_gap",
    "linear_speed",
    "angular_speed",
)
_PLACEMENT_FLAGS = ("in_goal", "upright", "on_table", "at_rest")


def _rotation(quaternion) -> np.ndarray:
    """The row-major rotation matrix of a (w, x, y, z) quaternion, by mujoco.mju_quat2Mat:
    the computation assess_placement, check_initial_state and MuJoCo's kinematics use."""
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, np.array(quaternion, dtype=np.float64))
    return rot


def _placement_tilt(quaternion) -> float:
    """pick_place.assess_placement's tilt: the body z axis from vertical, either way up."""
    return float(np.arccos(np.clip(abs(_rotation(quaternion)[8]), -1.0, 1.0)))


def _initial_tilt(quaternion) -> float:
    """tabletop.check_initial_state's tilt: the body z axis from world up, so an inverted
    block is at pi; above INITIAL_MAX_TILT, the next primitive refuses to start."""
    return float(np.arccos(np.clip(_rotation(quaternion)[8], -1.0, 1.0)))


def _frozen_placement(name: str, check) -> PlacementCheck:
    """A copy of check with immutable arrays, Python floats and bools; the values are
    checked by _check_placement."""
    _require(type(check) is PlacementCheck, f"{name}: placement must be a PlacementCheck")
    return dataclasses.replace(
        check,
        position=_frozen(check.position, (3,), f"{name}: position"),
        quaternion=_frozen(check.quaternion, (4,), f"{name}: quaternion"),
        **{f: _real(getattr(check, f), f"{name}: {f}") for f in _PLACEMENT_REALS},
        **{f: _flag(getattr(check, f), f"{name}: {f}") for f in _PLACEMENT_FLAGS},
    )


def _check_placement(name: str, check, tolerances) -> None:
    """A stored placement: immutable and well formed, its tilt the quaternion's and its
    flags exactly as pick_place.assess_placement derives them from its measurements under
    tolerances."""
    _require(type(check) is PlacementCheck, f"{name}: placement must be a PlacementCheck")
    for field, width in (("position", 3), ("quaternion", 4)):
        array = getattr(check, field)
        _require(
            _is_frozen(array) and array.dtype == np.float64 and array.shape == (width,),
            f"{name}: {field} must be an immutable float64 array of shape ({width},)",
        )
        _require(bool(np.all(np.isfinite(array))), f"{name}: {field} must be finite")
    norm = math.sqrt(sum(float(q) * float(q) for q in check.quaternion))
    _require(
        abs(norm - 1.0) <= POSE_QUAT_NORM_TOLERANCE, f"{name}: quaternion is not unit ({norm})"
    )
    for field in _PLACEMENT_REALS:
        value = getattr(check, field)
        _require(type(value) is float and math.isfinite(value), f"{name}: {field} must be finite")
    for field in ("centre_error", "linear_speed", "angular_speed"):
        _require(getattr(check, field) >= 0.0, f"{name}: {field} must be >= 0")
    tilt = _placement_tilt(check.quaternion)
    _require(check.tilt == tilt, f"{name}: tilt {check.tilt} is not the quaternion's {tilt}")
    for field in _PLACEMENT_FLAGS:
        _require(type(getattr(check, field)) is bool, f"{name}: {field} must be a bool")
    contacts = check.contacts
    _names(contacts, f"{name}: contacts")
    _require(list(contacts) == sorted(contacts), f"{name}: contacts must be sorted")
    derived = {
        "in_goal": check.goal_margin >= 0.0,
        "upright": check.tilt <= tolerances.max_tilt,
        "on_table": "table" in contacts and abs(check.support_gap) <= tolerances.max_support_gap,
        "at_rest": check.linear_speed <= tolerances.max_linear_speed
        and check.angular_speed <= tolerances.max_angular_speed,
    }
    for field, value in derived.items():
        _require(
            getattr(check, field) == value,
            f"{name}: {field} is {getattr(check, field)} but the measurements give {value}",
        )


def _is_robot_environment_pair(pair: str) -> bool:
    roles = pair.split("-")
    return (
        len(roles) == 2
        and roles == sorted(roles)
        and bool(ROBOT & set(roles))
        and bool(ENVIRONMENT & set(roles))
    )


@dataclass(frozen=True, slots=True, eq=False)
class BoundaryEvidence:
    """What the supervisor measures from the true state at one live boundary: the narrow
    contract R5.4's inspector fills. Every field is required; an inspector that cannot
    measure one must fail (a technical invalidity), never leave it to default.

    state_id is the boundary's R3 witness digest (identity only). evaluation holds the
    tolerances the placements were judged with. placements has the outcome.PlacementCheck
    of every block (pick_place.assess_placement), in config order; with table_height it
    decides task completion. holding is pick_place.assess_holding's value.
    clearance_timeouts are the CLEARANCE_PHASES the action left timed out;
    robot_environment_contacts the sorted role pairs of the robot touching the table, floor
    or mount ("arm-table"), from the boundary's contact list; inadmissible the blocks
    check_initial_state or pick_place.scene_problems reject other than for speed (tilted,
    interpenetrating, off the table, without a resting face).

    Nothing derivable is taken on trust: robot_blocks (the blocks whose placement contacts
    include the robot) and unsettled (the blocks above check_initial_state's speed limits)
    are computed from the placements, and every placement flag must be what its
    measurements give. What the placements cannot decide is checked as far as they allow:
    holding must agree with robot_blocks (empty exactly without them; held: one block
    touching only the robot, with the fingers among them), and every block that
    check_initial_state would refuse for its orientation (its signed tilt, from the
    quaternion, beyond INITIAL_MAX_TILT: an inverted block too, whose placement tilt is 0),
    not at rest, off the table surface, on the floor or not touching the table must be
    inadmissible. Interpenetration, the table's edges, assess_holding's grip-distance test
    and the robot-environment contacts need the live state: R5.4's inspector is their
    authority. Placements are copied immutably."""

    state_id: str
    evaluation: ReplayEvaluation
    table_height: float
    placements: tuple[tuple[str, PlacementCheck], ...]
    holding: str
    clearance_timeouts: tuple[str, ...]
    robot_environment_contacts: tuple[str, ...]
    inadmissible: tuple[str, ...]

    def __post_init__(self) -> None:
        _require(
            type(self.placements) is tuple
            and all(type(p) is tuple and len(p) == 2 for p in self.placements),
            "placements must be (name, PlacementCheck) pairs",
        )
        frozen = tuple((n, _frozen_placement(str(n), c)) for n, c in self.placements)
        object.__setattr__(self, "placements", frozen)
        object.__setattr__(self, "table_height", _real(self.table_height, "table_height"))
        self.validate()

    def block(self, name: str) -> PlacementCheck:
        return dict(self.placements)[name]

    @property
    def robot_blocks(self) -> tuple[str, ...]:
        return tuple(n for n, c in self.placements if ROBOT & set(c.contacts))

    @property
    def unsettled(self) -> tuple[str, ...]:
        return tuple(
            n
            for n, c in self.placements
            if c.linear_speed > INITIAL_MAX_LINEAR_SPEED
            or c.angular_speed > INITIAL_MAX_ANGULAR_SPEED
        )

    def validate(self) -> None:
        _require(_is_digest(self.state_id), "state_id must be a digest")
        _require(type(self.evaluation) is ReplayEvaluation, "evaluation must be a ReplayEvaluation")
        self.evaluation.validate()
        tolerances = self.evaluation.placement_tolerances()
        _require(
            type(self.table_height) is float and math.isfinite(self.table_height),
            "table_height must be a finite float",
        )
        _require(
            type(self.placements) is tuple
            and all(type(p) is tuple and len(p) == 2 for p in self.placements),
            "placements must be (name, PlacementCheck) pairs",
        )
        blocks = tuple(name for name, _ in self.placements)
        _names(blocks, "placement names", empty=False)
        for name, check in self.placements:
            _check_placement(name, check, tolerances)

        _require(self.holding in HOLDING_STATES, f"holding must be one of {HOLDING_STATES}")
        robots = self.robot_blocks
        _require(
            (self.holding == "empty") == (robots == ()),
            f"holding is {self.holding!r} but the robot touches {robots}",
        )
        if self.holding == "held":
            roles = set(self.block(robots[0]).contacts) if len(robots) == 1 else set()
            _require(
                len(robots) == 1 and "fingers" in roles and roles <= ROBOT,
                f"held needs one block touching only the robot's fingers or hand: {robots}",
            )
        _names(self.clearance_timeouts, "clearance_timeouts")
        _require(
            list(self.clearance_timeouts)
            == [p for p in CLEARANCE_PHASES if p in self.clearance_timeouts],
            f"clearance_timeouts must be CLEARANCE_PHASES {CLEARANCE_PHASES}, in order",
        )
        _names(self.robot_environment_contacts, "robot_environment_contacts")
        _require(
            all(_is_robot_environment_pair(p) for p in self.robot_environment_contacts)
            and list(self.robot_environment_contacts) == sorted(self.robot_environment_contacts),
            "robot_environment_contacts must be sorted robot-environment role pairs",
        )
        _names(self.inadmissible, "inadmissible")
        _require(set(self.inadmissible) <= set(blocks), "inadmissible must name placement blocks")
        _require(
            list(self.inadmissible) == [b for b in blocks if b in self.inadmissible],
            "inadmissible must be in placement order",
        )
        for name, check in self.placements:
            # Each is a sufficient cause in check_initial_state (its signed tilt: an inverted
            # block is refused) or in pick_place.scene_problems (outcome.is_off_table,
            # resting_face).
            causes = [
                cause
                for cause, applies in (
                    ("tilted or inverted", _initial_tilt(check.quaternion) > INITIAL_MAX_TILT),
                    ("not at rest", not check.at_rest),
                    ("not touching the table", "table" not in check.contacts),
                    ("on the floor", "floor" in check.contacts),
                    ("below the table top", float(check.position[2]) < self.table_height),
                )
                if applies
            ]
            _require(
                not causes or name in self.inadmissible,
                f"{name} is {', '.join(causes)} but not inadmissible",
            )


def _ineligibility(evidence: BoundaryEvidence) -> Reasons:
    found: dict[str, tuple[str, ...]] = {}
    if evidence.holding == "held":
        found["holding_object"] = evidence.robot_blocks
    elif evidence.holding == "uncertain":
        found["holding_uncertain"] = evidence.robot_blocks
    for code, subjects in (
        ("clearance_timeout", evidence.clearance_timeouts),
        ("robot_contact", evidence.robot_environment_contacts),
        ("scene_unsettled", evidence.unsettled),
        ("scene_inadmissible", evidence.inadmissible),
    ):
        if subjects:
            found[code] = subjects
    return _ordered(found)


@dataclass(frozen=True, slots=True, eq=False)
class ContinuationAssessment:
    """Whether a live boundary is physically eligible for another supported primitive under
    the conservative continuation policy: eligible only with no INELIGIBILITY reason. The
    evidence assessed is kept, so every reason can be explained (its subjects name the
    blocks, phases or contact pairs that raised it), and the reasons are recomputed from it
    on validation. It never reads or changes the action outcome."""

    evidence: BoundaryEvidence
    eligible: bool
    reasons: Reasons  # INELIGIBILITY codes only

    def __post_init__(self) -> None:
        self.validate()

    @property
    def state_id(self) -> str:
        return self.evidence.state_id

    def validate(self) -> None:
        _require(type(self.evidence) is BoundaryEvidence, "evidence must be a BoundaryEvidence")
        self.evidence.validate()
        _require(type(self.eligible) is bool, "eligible must be a bool")
        _check_reasons(self.reasons, INELIGIBILITY, "assessment reasons")
        _require(self.reasons == _ineligibility(self.evidence), "reasons disagree with evidence")
        _require(self.eligible == (self.reasons == ()), "eligible exactly when there is no reason")


def assess_continuation(evidence: BoundaryEvidence) -> ContinuationAssessment:
    """The continuation assessment of a boundary, every applicable reason kept."""
    if type(evidence) is not BoundaryEvidence:
        raise TypeError(f"expected a BoundaryEvidence, not {type(evidence).__name__}")
    evidence.validate()
    reasons = _ineligibility(evidence)
    return ContinuationAssessment(evidence=evidence, eligible=reasons == (), reasons=reasons)


def unplaced_targets(task: TaskSpec, evidence: BoundaryEvidence) -> tuple[str, ...]:
    """The task's targets not validly placed at the boundary (empty: the task is complete),
    from the measured placements only. Raises ContinuationError if the evidence has no
    placement for a target: missing evidence is never completion."""
    if type(task) is not TaskSpec:
        raise TypeError(f"expected a TaskSpec, not {type(task).__name__}")
    if type(evidence) is not BoundaryEvidence:
        raise TypeError(f"expected a BoundaryEvidence, not {type(evidence).__name__}")
    task.validate()
    evidence.validate()
    placements = dict(evidence.placements)
    missing = [t for t in task.targets if t not in placements]
    _require(not missing, f"the boundary evidence has no placement for {missing}")
    return tuple(t for t in task.targets if not target_placed(placements[t], evidence.table_height))


# --- episode disposition --------------------------------------------------------------------


def _status_of(codes: frozenset[str]) -> str:
    """Precedence: invalid > terminated (task complete or physically ineligible) >
    truncated (a budget exhausted) > active."""
    if codes & set(INVALIDITY):
        return "invalid"
    if codes & set(COMPLETION + INELIGIBILITY):
        return "terminated"
    if codes & set(TRUNCATION):
        return "truncated"
    return "active"


@dataclass(frozen=True, slots=True)
class EpisodeDisposition:
    """The episode after a decision. status follows from the reasons (see _status_of):

    - invalid: a technical invalidity (INVALIDITY reasons only); the boundary is not
      assessed further, so task_complete is None (unknown) and no physical, task or budget
      reason is given;
    - terminated: the task is complete ("task_complete", its subjects the targets) or the
      boundary is physically ineligible (the assessment's reasons, repeated); a budget
      exhausted at the same boundary is listed too;
    - truncated: the task is incomplete, the boundary eligible and a budget exhausted;
    - active: none of these; only an active episode accepts another action.

    decisions counts the completed decisions including this one; sim_time is the simulated
    seconds since the root boundary."""

    status: str
    task_complete: bool | None
    reasons: Reasons
    decisions: int
    sim_time: float

    def __post_init__(self) -> None:
        self.validate()

    @property
    def accepts_action(self) -> bool:
        return self.status == "active"

    def validate(self) -> None:
        _require(self.status in EPISODE_STATUSES, f"status must be one of {EPISODE_STATUSES}")
        _check_reasons(self.reasons, REASONS, "disposition reasons")
        codes = _codes(self.reasons)
        _require(self.status == _status_of(codes), "status disagrees with the reasons")
        if self.status == "invalid":
            _require(codes <= set(INVALIDITY), "an invalid disposition has technical reasons only")
            _require(self.task_complete is None, "an invalid boundary has no task assessment")
        else:
            _require(type(self.task_complete) is bool, "task_complete must be a bool")
            _require(
                self.task_complete == ("task_complete" in codes),
                "task_complete disagrees with the reasons",
            )
        _require(_is_int(self.decisions) and self.decisions >= 1, "decisions must be an int >= 1")
        _require(
            type(self.sim_time) is float and math.isfinite(self.sim_time) and self.sim_time >= 0,
            "sim_time must be a finite float >= 0",
        )


def classify_episode(
    task: TaskSpec,
    limits: EpisodeLimits,
    *,
    execution_status: str,
    assessment: ContinuationAssessment | None,
    decisions: int,
    sim_time: float,
    technical: Reasons = (),
) -> EpisodeDisposition:
    """The disposition after a decision, from explicit inputs only.

    execution_status is the action's R4 status (replay.STATUSES); "incomplete" adds
    execution_incomplete. technical lists any other INVALIDITY reasons the executor found
    (simulator_error, nonfinite_state, environment_changed, boundary_changed). assessment
    is the end boundary's ContinuationAssessment; its evidence decides task completion and
    eligibility. decisions (completed, including this one) and sim_time (since the root
    boundary) are checked against limits.

    The action's y is not an input: task completion comes from the measured state alone.
    Raises ContinuationError for inconsistent input, including a valid execution without an
    assessment (missing evidence is never eligibility or completion), decisions beyond
    max_decisions (only an active episode accepts an action) or a target with no placement.
    """
    if type(task) is not TaskSpec:
        raise TypeError(f"expected a TaskSpec, not {type(task).__name__}")
    if type(limits) is not EpisodeLimits:
        raise TypeError(f"expected an EpisodeLimits, not {type(limits).__name__}")
    task.validate()
    limits.validate()
    _require(execution_status in STATUSES, f"execution_status must be one of {STATUSES}")
    _require(
        assessment is None or type(assessment) is ContinuationAssessment,
        "assessment must be a ContinuationAssessment or None",
    )
    _require(_is_int(decisions) and decisions >= 1, f"decisions must be an int >= 1: {decisions!r}")
    _require(
        decisions <= limits.max_decisions,
        f"{decisions} decisions exceed max_decisions {limits.max_decisions}",
    )
    elapsed = _real(sim_time, "sim_time")
    _require(elapsed >= 0.0, f"sim_time must be >= 0, not {elapsed!r}")
    _check_reasons(technical, INVALIDITY, "technical reasons")
    _require(
        "execution_incomplete" not in _codes(technical),
        "execution_incomplete comes from execution_status, not technical",
    )

    found = dict(technical)
    if execution_status == "incomplete":
        found["execution_incomplete"] = ()
    if found:
        return EpisodeDisposition("invalid", None, _ordered(found), decisions, elapsed)

    _require(
        assessment is not None,
        "a valid execution needs its boundary assessment: missing evidence is not eligibility",
    )
    assessment.validate()
    complete = unplaced_targets(task, assessment.evidence) == ()
    if complete:
        found["task_complete"] = task.targets
    found.update(assessment.reasons)
    if decisions >= limits.max_decisions:
        found["decision_limit"] = ()
    if limits.max_sim_time is not None and elapsed >= limits.max_sim_time:
        found["simulation_time_limit"] = ()
    reasons = _ordered(found)
    return EpisodeDisposition(_status_of(_codes(reasons)), complete, reasons, decisions, elapsed)


# --- policy observations --------------------------------------------------------------------


def _frozen_observation(obs) -> Observation:
    """A copy of a policy observation with immutable arrays and plain scalars, rebuilt field
    by field, so nothing but the Observation schema is carried. Raises ContinuationError
    for any other type (an Observation or ObjectObservation subclass, a dict) or value."""
    _require(type(obs) is Observation, f"next_observation must be an Observation, not {obs!r}")
    _require(
        type(obs.objects) is tuple and all(type(o) is ObjectObservation for o in obs.objects),
        "next_observation.objects must be a tuple of ObjectObservation",
    )
    objects = []
    for o in obs.objects:
        _require(type(o.name) is str and o.name != "", "an observed object needs a name")
        _require(type(o.role) is str and o.role != "", f"{o.name}: role must be a non-empty str")
        size = _frozen(o.size, (3,), f"{o.name}: size")
        _require(bool(np.all(size > 0)), f"{o.name}: size must be positive")
        objects.append(
            ObjectObservation(
                name=o.name,
                position=_frozen(o.position, (3,), f"{o.name}: position"),
                yaw=_real(o.yaw, f"{o.name}: yaw"),
                size=size,
                role=o.role,
            )
        )
    _names(tuple(o.name for o in objects), "observed object names")
    radius = _real(obs.goal_radius, "goal_radius")
    _require(radius > 0.0, "goal_radius must be positive")
    return Observation(
        objects=tuple(objects),
        goal_position=_frozen(obs.goal_position, (3,), "goal_position"),
        goal_radius=radius,
        eef_position=_frozen(obs.eef_position, (3,), "eef_position"),
        eef_yaw=_real(obs.eef_yaw, "eef_yaw"),
        gripper_width=_real(obs.gripper_width, "gripper_width"),
        joint_positions=_frozen(obs.joint_positions, (ARM_JOINTS,), "joint_positions"),
    )


def _check_observation(obs: Observation) -> None:
    """A stored observation: exactly the schema, immutable, finite."""
    _require(type(obs) is Observation, "next_observation must be an Observation")
    _require(
        type(obs.objects) is tuple and all(type(o) is ObjectObservation for o in obs.objects),
        "next_observation.objects must be a tuple of ObjectObservation",
    )
    arrays = [(obs.goal_position, 3), (obs.eef_position, 3), (obs.joint_positions, ARM_JOINTS)]
    arrays += [(a, 3) for o in obs.objects for a in (o.position, o.size)]
    for array, width in arrays:
        _require(
            _is_frozen(array) and array.dtype == np.float64 and array.shape == (width,),
            "observation arrays must be immutable float64 copies",
        )
        _require(bool(np.all(np.isfinite(array))), "observation arrays must be finite")
    scalars = [obs.goal_radius, obs.eef_yaw, obs.gripper_width] + [o.yaw for o in obs.objects]
    _require(
        all(type(v) is float and math.isfinite(v) for v in scalars), "observation scalars: float"
    )
    _names(tuple(o.name for o in obs.objects), "observed object names")


def _field_mismatches(witness: StateWitness, values: dict[str, np.ndarray]) -> list[str]:
    """The named R3 witness fields that values do not reproduce exactly: each value must
    have the field's dtype, shape and digest, encoded as decision._witness encodes a value
    (so like is compared with like, never one hash convention with another)."""
    recorded = {f.name: f for f in witness.fields}
    mismatched = []
    for name, value in values.items():
        value = np.asarray(value)
        field = recorded[name]
        if value.size == math.prod(field.shape):
            value = value.reshape(field.shape)  # the trace keeps matrices flattened
        found = (value.dtype.newbyteorder("<").str, tuple(value.shape), decision._digest(value))
        if found != (field.dtype, field.shape, field.digest):
            mismatched.append(name)
    return mismatched


def _observation_fields(obs: Observation) -> dict[str, np.ndarray]:
    """An observation's witness fields, built as decision.read_witness builds them from
    env.observe() (mirrored here; real-data tests keep the two in step)."""
    objects = [[*o.position, o.yaw, *o.size] for o in obs.objects]
    return {
        "observation.objects": np.array(objects, dtype=np.float64).reshape(len(objects), 7),
        "observation.goal": np.array([*obs.goal_position, obs.goal_radius]),
        "observation.eef": np.array([*obs.eef_position, obs.eef_yaw, obs.gripper_width]),
        "observation.joint_positions": np.array(obs.joint_positions),
    }


# What a complete R4 trace fixes of its endpoint. Its last control row holds the endpoint's
# integrated state (time, qpos, qvel, ctrl), the controller's goal and gripper accumulator, and
# the grip site's pose; the site pose, like every derived array at a control-step endpoint on
# lite physics, was computed by the last substep's step1, before its integration, so it
# describes the state of the substep before (substeps[-2]: see replay's sampling note). The
# blocks' xpos, xquat and velocities, read by tabletop.observe and true_state, come from that
# same state: for a free joint, MuJoCo's kinematics copies the position and normalises the
# quaternion (mju_normalize4); the speeds are re-derived through cvel (mj_objectVelocity),
# equal to the free joint's velocity norms up to rounding (well inside SPEED_AGREEMENT).
SPEED_AGREEMENT = 1e-12  # m/s or rad/s; observed differences are below 1e-17


def _block_state(qpos, qvel, index: int) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Block index's position, xquat (normalised), linear and angular speed from one
    trace state; block i sits at qpos ROBOT_QPOS + 7 i and qvel ROBOT_QVEL + 6 i."""
    at, vt = ROBOT_QPOS + BLOCK_QPOS * index, ROBOT_QVEL + BLOCK_QVEL * index
    quaternion = np.array(qpos[at + 3 : at + 7], dtype=np.float64)
    mujoco.mju_normalize4(quaternion)
    linear = float(np.linalg.norm(qvel[vt : vt + 3]))
    angular = float(np.linalg.norm(qvel[vt + 3 : vt + 6]))
    return np.array(qpos[at : at + 3]), quaternion, linear, angular


def _derived_source(trace: ExecutionTrace) -> tuple[np.ndarray, np.ndarray]:
    """(qpos, qvel) of the state the endpoint's derived arrays were computed from."""
    substeps = dict(trace.substeps)
    _require(len(substeps["qpos"]) >= 2, "the trace has no substep before its endpoint")
    return substeps["qpos"][-2], substeps["qvel"][-2]


def _trace_endpoint_fields(trace: ExecutionTrace) -> dict[str, np.ndarray]:
    """The end witness fields a complete trace determines exactly, built as
    decision.read_witness builds them: env.timestep, the gripper's accumulator, the arm's
    goal, and the whole observation (joints and finger gap from the endpoint qpos, the grip
    site and block poses from the derived state, goal and sizes from the last recorded
    observation, which is constant). Real-data tests check every one against read_witness."""
    end = {name: array[-1] for name, array in trace.control}
    qpos = end["qpos"]
    before, velocity = _derived_source(trace)
    names = trace.observed_objects
    last = dict(trace.observations)["values"][-1]
    objects = []
    for i in range(len(names)):
        position, quaternion, _, _ = _block_state(before, velocity, i)
        yaw = box_yaw(_rotation(quaternion).reshape(3, 3))
        size = last[OBJECT_OBSERVATION * i + 4 : OBJECT_OBSERVATION * (i + 1)]
        objects.append([*position, yaw, *size])
    goal = last[OBJECT_OBSERVATION * len(names) :][:4]  # goal position, radius
    eef_yaw = heading(np.array(end["eef_rot"]).reshape(3, 3))
    gap = float(qpos[ARM_JOINTS] - qpos[ARM_JOINTS + 1])  # the fingers follow the arm joints
    return {
        "env.timestep": np.array(int(end["timestep"])),
        "gripper.current_action": np.array(end["gripper_action"]),
        "arm.goal_pos": np.array(end["goal_pos"]),
        "arm.goal_ori": np.array(end["goal_ori"]),
        "observation.objects": np.array(objects, dtype=np.float64).reshape(len(names), 7),
        "observation.goal": np.array(goal),
        "observation.eef": np.array([*end["eef_pos"], eef_yaw, gap]),
        "observation.joint_positions": np.array(qpos[:ARM_JOINTS]),
    }


def _placement_mismatches(evidence: BoundaryEvidence, trace: ExecutionTrace) -> list[str]:
    """The blocks whose placement pose or speeds are not the complete trace's endpoint
    (positions and quaternions exactly; speeds within SPEED_AGREEMENT)."""
    before, velocity = _derived_source(trace)
    mismatched = []
    for i, (name, check) in enumerate(evidence.placements):
        position, quaternion, linear, angular = _block_state(before, velocity, i)
        if (
            check.position.tobytes() != position.tobytes()
            or check.quaternion.tobytes() != quaternion.tobytes()
            or abs(check.linear_speed - linear) > SPEED_AGREEMENT
            or abs(check.angular_speed - angular) > SPEED_AGREEMENT
        ):
            mismatched.append(name)
    return mismatched


# --- lineage and transitions ----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TransitionLineage:
    """Where a transition sits in its episode. root_snapshot_id and root_state_id name the
    episode's root R3 decision (the only restorable state of the episode); index counts
    decisions from 0; prefix holds the action_ids of the earlier transitions, in order, for a
    later reconstruction by root restore and prefix replay. start_state_id and end_state_id
    are the R3 witness digests of the live boundaries before and after the action (end None
    if it could not be read); they identify the states and restore nothing. The first
    transition starts at the root state."""

    root_snapshot_id: str
    root_state_id: str
    index: int
    prefix: tuple[str, ...]
    start_state_id: str
    end_state_id: str | None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        for name in ("root_snapshot_id", "root_state_id", "start_state_id"):
            _require(_is_digest(getattr(self, name)), f"{name} must be a digest")
        _require(
            self.end_state_id is None or _is_digest(self.end_state_id),
            "end_state_id must be a digest or None",
        )
        _require(_is_int(self.index) and self.index >= 0, "index must be an int >= 0")
        _require(
            type(self.prefix) is tuple and all(_is_digest(a) for a in self.prefix),
            "prefix must be a tuple of action ids",
        )
        _require(len(self.prefix) == self.index, "prefix must hold one action id per decision")
        _require(
            self.index > 0 or self.start_state_id == self.root_state_id,
            "the first transition starts at the root state",
        )


def continuity_reasons(
    previous: TransitionLineage,
    previous_action_id: str,
    previous_disposition: EpisodeDisposition,
    current: TransitionLineage,
) -> Reasons:
    """Check that current directly follows previous in the same episode. Raises
    ContinuationError if the previous episode was not active (only an active episode accepts
    another action) or the lineages do not chain (another root, index or prefix). Returns
    boundary_changed if current did not start at the state previous ended at: the state
    changed between the decisions, a technical invalidity of current."""
    for value, kind in (
        (previous, TransitionLineage),
        (previous_disposition, EpisodeDisposition),
        (current, TransitionLineage),
    ):
        if type(value) is not kind:
            raise TypeError(f"expected a {kind.__name__}, not {type(value).__name__}")
    _require(_is_digest(previous_action_id), "previous_action_id must be an action id")
    _require(
        previous_disposition.accepts_action,
        f"a {previous_disposition.status} episode accepts no further action",
    )
    _require(
        (current.root_snapshot_id, current.root_state_id)
        == (previous.root_snapshot_id, previous.root_state_id),
        "the transitions belong to different episodes",
    )
    _require(current.index == previous.index + 1, "current must be the next decision")
    _require(
        current.prefix == previous.prefix + (previous_action_id,),
        "current's prefix must extend previous's by its action",
    )
    _require(previous.end_state_id is not None, "an active transition has an end boundary")
    if current.start_state_id != previous.end_state_id:
        return (("boundary_changed", ("start_state_id",)),)
    return ()


def _times(trace: ExecutionTrace) -> np.ndarray:
    return dict(trace.control)["time"]


@dataclass(frozen=True, slots=True, eq=False)
class LiveTransition:
    """One decision of a live episode: what was executed (action, evaluation, identity),
    the R4 execution evidence and outcome as R5.2's collector will give them (trace None
    only when not even a partial trace could be frozen), the boundaries (lineage and the end
    boundary's R3 witness), the end boundary's assessment, the episode disposition and, for
    the policy, the next observation (a copy; see _frozen_observation). The outcome is R4's,
    unchanged; status "incomplete" has none and no y.

    validate() is the local check. Beyond each part's own validation it requires:
    - the execution's completeness (status, outcome, error, a complete trace whose steps are
      the outcome's) and, for a complete one, the action bound to it as far as the trace
      shows: the target among the observed objects; outcome.sim_time the trace's time span;
      the carry's destination (replay._resolved_destination, as R4 records check it); the
      grasp yaw executed being the one the action's grasp mode gives on the first
      observation (actions.execution_heading, or primitives.aligned_grasp_yaw); the
      PlaceParams phases within their step limits (settle and release exactly, a timed-out
      movement at its limit);
    - the end witness for a complete execution, whose R3 state id is end_state_id and which
      is the trace's endpoint wherever the two overlap (_trace_endpoint_fields: env.timestep,
      the gripper accumulator, the arm's goal and the whole observation, by recomputing the
      witness's own digests from trace values); and the end boundary's placements must be
      the trace's endpoint block poses and speeds (_placement_mismatches). The rest of the
      witness (integration state, derived and dynamics arrays, contacts, controller caches,
      env.cur_time) has no counterpart in the trace and is not checked;
    - the disposition counting this decision, execution_incomplete exactly for an incomplete
      execution, an assessment of the end boundary (with this evaluation, the observed
      objects' placements and the outcome's clearance timeouts) for every valid one, and,
      when valid, a sim_time that covers this action (exactly its time span for the first
      decision, which starts at the root);
    - next_observation: required when active, absent when invalid, optional when the episode
      ended; when given, the observation the end witness records, field for field, of the
      observed objects in their order.
    - perturbation None: the execution unperturbed, whatever its status (complete or not);
      continuing from a perturbed one is unsupported. It is the caller's declaration,
      record.perturbation, and has no default (see the module comment).
    For an incomplete execution there is no endpoint binding: the state may have moved past
    the last recorded row (an attempted step), so its end witness and any assessment are
    diagnostics only, and its disposition is invalid. PlaceParams beyond the step limits
    (speeds, tolerances, clearances) and the placements' contact roles (the trace keeps geom
    ids, not roles) are not checked; the root, the previous transition, the task and the
    limits are contextual (check_transition)."""

    lineage: TransitionLineage
    action: ReplayAction
    evaluation: ReplayEvaluation
    identity: ExecutionIdentity
    # The R4 record's perturbation (ReplayRecord.perturbation), declared by the caller and
    # required to be None: continuation is deterministic only (see the module comment).
    perturbation: ExecutionPerturbation | None
    trace: ExecutionTrace | None
    status: str
    outcome: ReplayOutcome | None
    error: str
    end_witness: StateWitness | None
    assessment: ContinuationAssessment | None
    disposition: EpisodeDisposition
    next_observation: Observation | None

    def __post_init__(self) -> None:
        if self.next_observation is not None:
            object.__setattr__(self, "next_observation", _frozen_observation(self.next_observation))
        self.validate()

    def validate(self) -> None:
        _require(
            self.perturbation is None,
            "a perturbed execution cannot be continued: stochastic continuation is "
            f"unsupported (perturbation {getattr(self.perturbation, 'perturbation_id', None)})",
        )
        for name, kind in (
            ("lineage", TransitionLineage),
            ("action", ReplayAction),
            ("evaluation", ReplayEvaluation),
            ("identity", ExecutionIdentity),
            ("disposition", EpisodeDisposition),
        ):
            _require(type(getattr(self, name)) is kind, f"{name} must be a {kind.__name__}")
        for name, kind in (
            ("trace", ExecutionTrace),
            ("outcome", ReplayOutcome),
            ("end_witness", StateWitness),
            ("assessment", ContinuationAssessment),
        ):
            value = getattr(self, name)
            _require(value is None or type(value) is kind, f"{name} must be a {kind.__name__}")
        for record in (self.lineage, self.action, self.evaluation, self.identity):
            record.validate()
        self.disposition.validate()
        for record in (self.trace, self.outcome, self.end_witness, self.assessment):
            if record is not None:
                record.validate()
        if self.next_observation is not None:
            _check_observation(self.next_observation)
        _require(self.status in STATUSES, f"status must be one of {STATUSES}")
        _require(type(self.error) is str, "error must be a str")

        trace, outcome = self.trace, self.outcome
        if trace is not None:
            times = _times(trace)
            _require(
                bool(np.all(np.isfinite(times))) and bool(np.all(np.diff(times) >= 0)),
                "the trace's times must be finite and nondecreasing",
            )
            names = trace.observed_objects
            _require(
                not names or self.action.target in names,
                f"the action's target {self.action.target!r} is not an observed object {names}",
            )
        if self.status == "incomplete":
            _require(outcome is None, "an incomplete execution has no outcome")
            _require(self.error != "", "an incomplete execution says why")
        else:
            _require(outcome is not None, "a complete execution has its outcome")
            _require(outcome.status == self.status, "status disagrees with the outcome")
            _require(self.error == "", "a complete execution has no error")
            _require(trace is not None, "a complete execution has its trace")
            problems = trace.problems()
            _require(not problems, f"a complete execution has a complete trace: {problems}")
            _require(
                trace.counter("completed_steps") == outcome.control_steps,
                "the trace and the outcome disagree on the control steps",
            )
            self._check_action_binding()
            _require(self.end_witness is not None, "a complete execution has its end witness")
            mismatched = _field_mismatches(self.end_witness, _trace_endpoint_fields(trace))
            _require(not mismatched, f"the end witness is not the trace's endpoint: {mismatched}")
        if self.end_witness is not None:
            _require(
                self.lineage.end_state_id == decision._state_id(self.end_witness),
                "end_state_id is not the end witness's state id",
            )

        disposition = self.disposition
        codes = _codes(disposition.reasons)
        _require(
            ("execution_incomplete" in codes) == (self.status == "incomplete"),
            "execution_incomplete must match the execution status",
        )
        _require(
            disposition.decisions == self.lineage.index + 1,
            "the disposition counts this transition's decision",
        )
        assessment = self.assessment
        if assessment is not None:
            evidence = assessment.evidence
            _require(
                assessment.state_id == self.lineage.end_state_id,
                "the assessment is not of the end boundary",
            )
            _require(
                evidence.evaluation.evaluation_id == self.evaluation.evaluation_id,
                "the boundary was judged with another evaluation",
            )
            if trace is not None and trace.observed_objects:
                _require(
                    tuple(n for n, _ in evidence.placements) == trace.observed_objects,
                    "the boundary's placements are not of the observed objects",
                )
            if outcome is not None:  # complete: the trace's endpoint is the boundary
                mismatched = _placement_mismatches(evidence, trace)
                _require(not mismatched, f"placements are not the trace's endpoint: {mismatched}")
                timed_out = {p[0] for p in outcome.phases if not p[1]}
                expected = tuple(p for p in CLEARANCE_PHASES if p in timed_out)
                _require(
                    evidence.clearance_timeouts == expected,
                    f"clearance_timeouts {evidence.clearance_timeouts} are not the outcome's "
                    f"{expected}",
                )
        if disposition.status != "invalid":
            _require(assessment is not None, "a valid transition needs its assessment")
            _require(
                tuple(r for r in disposition.reasons if r[0] in INELIGIBILITY)
                == assessment.reasons,
                "the disposition disagrees with the assessment",
            )
            times = _times(trace)
            span = float(times[-1] - times[0])
            if self.lineage.index == 0:
                _require(
                    disposition.sim_time == span,
                    f"the first decision's sim_time {disposition.sim_time} is not its "
                    f"execution's {span}",
                )
            else:
                _require(
                    disposition.sim_time >= span,
                    f"sim_time {disposition.sim_time} is less than this action took ({span})",
                )
        if disposition.status == "active":
            _require(self.next_observation is not None, "an active episode needs an observation")
        if disposition.status == "invalid":
            _require(self.next_observation is None, "an invalid boundary gives no observation")
        if self.next_observation is not None:
            _require(self.end_witness is not None, "an observation needs the end witness")
            mismatched = _field_mismatches(
                self.end_witness, _observation_fields(self.next_observation)
            )
            _require(not mismatched, f"next_observation is not the end boundary's: {mismatched}")
            if trace is not None and trace.observed_objects:
                _require(
                    tuple(o.name for o in self.next_observation.objects) == trace.observed_objects,
                    "next_observation's objects are not the observed objects, in order",
                )

    def _check_action_binding(self) -> None:
        trace, outcome, action = self.trace, self.outcome, self.action
        _require(
            outcome.sim_time == float(_times(trace)[-1] - _times(trace)[0]),
            "outcome.sim_time is not the trace's time span",
        )
        try:
            destination = _resolved_destination(outcome.phases, trace, action)
        except RuntimeError as error:
            raise ContinuationError(str(error)) from error
        _require(
            decision._encode(destination) == decision._encode(outcome.resolved_place_at),
            "the action's destination is not the one the execution resolved",
        )
        # The grasp yaw as primitives.top_grasp chose it from the observation it was planned
        # from (tabletop.grasp_block_from_above: the first one recorded).
        observations = dict(trace.observations)["values"]
        _require(len(observations) >= 1, "the grasp's observation was not recorded")
        names = trace.observed_objects
        first = observations[0]
        at = OBJECT_OBSERVATION * names.index(action.target)
        yaw, size = first[at + 3], first[at + 4 : at + 7]
        eef_yaw = first[OBJECT_OBSERVATION * len(names) + 7]  # after goal 3, radius, eef 3
        if action.grasp_mode == "explicit_heading":
            grasp_yaw = execution_heading(action.closing_heading, yaw, eef_yaw)
        else:
            grasp_yaw = aligned_grasp_yaw(yaw, eef_yaw, cross_section_symmetry(size))
        _require(
            outcome.grasp_yaw == grasp_yaw,
            f"the executed grasp yaw is not the action's {action.grasp_mode} grasp",
        )
        params = action.place_params()
        phases = {p[0]: p for p in outcome.phases}
        for name, field, exact in PLACE_PHASES:
            if name not in phases:
                continue
            _, reached, steps, _, _ = phases[name]
            limit = getattr(params, field)
            _require(
                steps == limit if exact or not reached else steps <= limit,
                f"the {name} phase's {steps} steps disagree with the action's {field} {limit}",
            )


# --- the episode context --------------------------------------------------------------------


@dataclass(frozen=True, slots=True, eq=False)
class EpisodeContext:
    """What a live episode fixes once, for every transition to be checked against
    (check_transition): the root decision (an R3 snapshot the caller trusts, with its
    environment's compatibility_id), the task, the limits, the evaluation every action is
    judged with, and root_time, the simulator time at the root boundary (data.time after
    restore_decision; the session reads it). Elapsed episode time is a boundary's simulator
    time minus root_time."""

    root: DecisionSnapshot
    task: TaskSpec
    limits: EpisodeLimits
    evaluation: ReplayEvaluation
    root_time: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "root_time", _real(self.root_time, "root_time"))
        self.validate()

    @property
    def blocks(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.root.constructor_poses)

    def validate(self) -> None:
        for name, kind in (
            ("root", DecisionSnapshot),
            ("task", TaskSpec),
            ("limits", EpisodeLimits),
            ("evaluation", ReplayEvaluation),
        ):
            _require(type(getattr(self, name)) is kind, f"{name} must be a {kind.__name__}")
            getattr(self, name).validate()
        _require(
            set(self.task.targets) <= set(self.blocks),
            f"the task's targets {self.task.targets} are not blocks of the root {self.blocks}",
        )
        _require(
            type(self.root_time) is float and math.isfinite(self.root_time) and self.root_time >= 0,
            "root_time must be a finite float >= 0",
        )


def check_transition(
    context: EpisodeContext, transition: LiveTransition, previous: LiveTransition | None = None
) -> None:
    """Check transition against its trusted episode context and, after the first decision,
    its predecessor (itself already checked: see check_episode). Raises ContinuationError
    unless every one of these holds, after transition.validate():

    - it belongs to the context's root (both ids), ran in the root's environment
      (compatibility_id) under the context's evaluation, and acted on a block of the root;
    - its trace has the root's blocks (R4's structure binding); the first decision's trace
      starts exactly at the root (replay._check_structure: the boundary poses and velocities)
      at root_time;
    - a later decision follows previous (continuity_reasons: previous was active, same root,
      next index, prefix extended by previous's action); boundary_changed is in its
      disposition exactly when its start is not previous's end, and an unchanged start means
      its trace's first control row is previous's last, every field bit for bit;
    - its boundary evidence covers the root's blocks, its observation their names in order;
    - its disposition is exactly classify_episode's under the context's task and limits,
      from its status, assessment, decision count, technical reasons and elapsed time (the
      end boundary's simulator time minus root_time; an invalid transition's time, which
      decides nothing, is taken as recorded).
    What it cannot establish (see the module comment): that the execution itself happened,
    or that a technical invalidity was not left out; the live session (R5.3) and prefix
    replay (R5.5) are the authorities for those."""
    for value, kind in ((context, EpisodeContext), (transition, LiveTransition)):
        if type(value) is not kind:
            raise TypeError(f"expected a {kind.__name__}, not {type(value).__name__}")
    context.validate()
    transition.validate()
    root, lineage, trace = context.root, transition.lineage, transition.trace
    _require(
        (lineage.root_snapshot_id, lineage.root_state_id) == (root.snapshot_id, root.state_id),
        "the transition is not of this episode's root",
    )
    _require(
        transition.identity.compatibility_id == root.compatibility_id,
        "the transition ran in another environment",
    )
    _require(
        transition.evaluation.evaluation_id == context.evaluation.evaluation_id,
        "the transition was judged with another evaluation",
    )
    _require(
        transition.action.target in context.blocks,
        f"the action's target {transition.action.target!r} is not a block of the root",
    )
    if trace is not None:
        try:
            if lineage.index == 0:
                _check_structure(trace, root)
            else:  # the structure part only: a later decision does not start at the root
                width = dict(trace.control)["qpos"].shape[1]
                expected = ROBOT_QPOS + BLOCK_QPOS * len(context.blocks)
                _require(width == expected, f"the trace has {width} qpos columns, not {expected}")
                _require(
                    trace.observed_objects in ((), context.blocks),
                    f"observed objects {trace.observed_objects} are not the root's blocks",
                )
        except ReplayError as error:
            raise ContinuationError(str(error)) from error
    codes = _codes(transition.disposition.reasons)
    if lineage.index == 0:
        _require(previous is None, "the first decision has no predecessor")
        _require("boundary_changed" not in codes, "the first decision starts at the root")
        if trace is not None:
            _require(float(_times(trace)[0]) == context.root_time, "the trace is not at root_time")
    else:
        _require(type(previous) is LiveTransition, "a later decision needs its predecessor")
        previous.validate()
        changed = continuity_reasons(
            previous.lineage, previous.action.action_id, previous.disposition, lineage
        )
        _require(
            ("boundary_changed" in codes) == bool(changed),
            "boundary_changed must be reported exactly when the start is not previous's end",
        )
        if not changed and trace is not None:
            last = {name: array[-1] for name, array in previous.trace.control}
            first = {name: array[0] for name, array in trace.control}
            differing = [n for n in last if last[n].tobytes() != first[n].tobytes()]
            _require(not differing, f"the trace does not start where previous ended: {differing}")
    if transition.assessment is not None:
        placed = tuple(n for n, _ in transition.assessment.evidence.placements)
        _require(placed == context.blocks, "the boundary evidence is not of the root's blocks")
    if transition.next_observation is not None:
        _require(
            tuple(o.name for o in transition.next_observation.objects) == context.blocks,
            "next_observation's objects are not the root's blocks",
        )

    disposition = transition.disposition
    technical = tuple(
        r for r in disposition.reasons if r[0] in INVALIDITY and r[0] != "execution_incomplete"
    )
    if disposition.status == "invalid":
        elapsed = disposition.sim_time
    else:
        elapsed = float(_times(trace)[-1]) - context.root_time
        if previous is not None:
            _require(elapsed >= previous.disposition.sim_time, "the episode clock went backwards")
    expected = classify_episode(
        context.task,
        context.limits,
        execution_status=transition.status,
        assessment=transition.assessment,
        decisions=lineage.index + 1,
        sim_time=elapsed,
        technical=technical,
    )
    _require(
        expected == disposition,
        f"the disposition {disposition} is not the episode's {expected}",
    )


def check_episode(context: EpisodeContext, transitions) -> None:
    """check_transition for every transition of an episode, in order, each against its
    predecessor."""
    _require(type(transitions) is tuple, "transitions must be a tuple")
    previous = None
    for transition in transitions:
        check_transition(context, transition, previous)
        previous = transition
