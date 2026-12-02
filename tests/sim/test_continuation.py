import dataclasses
import hashlib
import inspect
import itertools
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("robosuite")
import mujoco  # noqa: E402

from robot_uncertainty.sim import decision, replay  # noqa: E402
from robot_uncertainty.sim.actions import grasp_candidates, legacy_equivalent  # noqa: E402
from robot_uncertainty.sim.continuation import (  # noqa: E402
    COMPLETION,
    EPISODE_STATUSES,
    HOLDING_STATES,
    INELIGIBILITY,
    INVALIDITY,
    REASONS,
    TRUNCATION,
    BoundaryEvidence,
    ContinuationAssessment,
    ContinuationError,
    EpisodeContext,
    EpisodeDisposition,
    EpisodeLimits,
    LiveTransition,
    TaskSpec,
    TransitionLineage,
    assess_continuation,
    check_episode,
    check_transition,
    classify_episode,
    continuity_reasons,
    default_task,
    unplaced_targets,
)
from robot_uncertainty.sim.decision import (  # noqa: E402
    DecisionLineage,
    layout_object_poses,
    make_decision_env,
    prepare_decision,
    read_witness,
    restore_decision,
)
from robot_uncertainty.sim.distractor_trials import beside_scene, carry_path_scenes  # noqa: E402
from robot_uncertainty.sim.outcome import PlacementCheck, PlacementTolerances  # noqa: E402
from robot_uncertainty.sim.perturbation import (  # noqa: E402
    manual_perturbation,
    sample_perturbation,
    zero_perturbation,
)
from robot_uncertainty.sim.pick_place import (  # noqa: E402
    CLEARANCE_PHASES,
    PlaceParams,
    assess_holding,
    assess_placement,
)
from robot_uncertainty.sim.replay import (  # noqa: E402
    ExecutionFailed,
    execute_from_snapshot,
    make_action_spec,
    make_evaluation,
)
from robot_uncertainty.sim.scene import DISTRACTOR_TALL, BlockSpec, TabletopConfig  # noqa: E402
from robot_uncertainty.sim.tabletop import (  # noqa: E402
    INITIAL_MAX_TILT,
    ObjectObservation,
    Observation,
)

# Pure tests use small synthetic inputs: placements, evidence and digests standing for what
# R5.4's inspector will measure. They check the contract's logic only; no simulated
# transition is made up. The MuJoCo section at the end builds LiveTransitions only from
# real R4 executions (transition 0 of an episode is an execution from its root snapshot),
# with the end boundary's witness, observation and placements read from the simulator there.
TABLE = 0.8
BLOCKS = ("target", "distractor")
EVALUATION = make_evaluation()


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def placement(placed: bool = True, **changes) -> PlacementCheck:
    """A PlacementCheck whose flags are what its measurements give: resting upright on the
    table, at rest, in the goal (placed) or outside it."""
    fields = dict(
        position=np.array([0.1, 0.0, TABLE + 0.04]),
        quaternion=np.array([1.0, 0.0, 0.0, 0.0]),
        centre_error=0.0 if placed else 0.2,
        goal_margin=0.01 if placed else -0.15,
        tilt=0.0,
        support_gap=0.0,
        linear_speed=0.0,
        angular_speed=0.0,
        contacts=("table",),
        in_goal=placed,
        upright=True,
        on_table=True,
        at_rest=True,
    )
    fields.update(changes)
    return PlacementCheck(**fields)


# Consistent placements of the physical situations the reasons describe.
HELD = dict(position=np.array([0.1, 0.0, TABLE + 0.15]), support_gap=0.11, contacts=("fingers",))
HELD.update(on_table=False)
PINCHED = dict(contacts=("fingers", "table"))  # resting on the table between the fingers
MOVING = dict(linear_speed=0.01, at_rest=False)


def tilts(quaternion) -> tuple[float, float]:
    """(assess_placement's tilt, check_initial_state's signed tilt) of a quaternion, each
    computed as that function computes it."""
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, np.asarray(quaternion, dtype=np.float64))
    return (
        float(np.arccos(np.clip(abs(rot[8]), -1.0, 1.0))),
        float(np.arccos(np.clip(rot[8], -1.0, 1.0))),
    )


def about(axis, angle: float) -> np.ndarray:
    """The (w, x, y, z) quaternion of a rotation by angle about a world axis."""
    axis = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
    return np.array([np.cos(angle / 2), *(np.sin(angle / 2) * axis)])


def oriented(quaternion) -> dict:
    """Placement changes for a block at this orientation, its tilt and upright flag as
    assess_placement gives them."""
    tilt, _ = tilts(quaternion)
    upright = tilt <= PlacementTolerances().max_tilt
    return dict(quaternion=np.asarray(quaternion, dtype=np.float64), tilt=tilt, upright=upright)


TILTED = oriented(about((1, 0, 0), 0.1))  # 5.7 degrees


def evidence(placed=(), target=None, distractor=None, **changes) -> BoundaryEvidence:
    """A clean boundary (nothing held, nothing moving, no robot contact) with the named
    blocks validly placed in the goal and the others outside it; target and distractor
    replace a block's placement changes."""
    own = {"target": target or {}, "distractor": distractor or {}}
    fields = dict(
        state_id=digest("end"),
        evaluation=EVALUATION,
        table_height=TABLE,
        placements=tuple((n, placement(n in placed, **own[n])) for n in BLOCKS),
        holding="empty",
        clearance_timeouts=(),
        robot_environment_contacts=(),
        inadmissible=(),
    )
    fields.update(changes)
    return BoundaryEvidence(**fields)


TASK = TaskSpec(("target",))
LIMITS = EpisodeLimits(max_decisions=3, max_sim_time=60.0)


def classify(status="failure", boundary=None, *, task=TASK, limits=LIMITS, **kw):
    kw.setdefault("decisions", 1)
    kw.setdefault("sim_time", 8.0)
    if "assessment" not in kw:
        kw["assessment"] = assess_continuation(evidence() if boundary is None else boundary)
    return classify_episode(task, limits, execution_status=status, **kw)


# --- task specification ---------------------------------------------------------------------


def test_task_spec_accepts_named_targets_and_the_placement_rule() -> None:
    task = TaskSpec(("target", "second"))
    assert task.targets == ("target", "second") and task.completion == "targets_placed"


@pytest.mark.parametrize(
    "targets",
    [(), ("",), ("target", "target"), "target", ["target"], (1,), (None,)],
    ids=["empty", "blank", "duplicate", "str", "list", "int", "none"],
)
def test_task_spec_rejects_bad_targets(targets) -> None:
    with pytest.raises(ContinuationError, match="targets"):
        TaskSpec(targets)


def test_task_spec_rejects_an_unknown_completion_rule() -> None:
    with pytest.raises(ContinuationError, match="completion"):
        TaskSpec(("target",), completion="last_action_succeeded")


def test_default_task_needs_a_decision_snapshot() -> None:
    with pytest.raises(TypeError, match="DecisionSnapshot"):
        default_task(TASK)


# --- episode limits -------------------------------------------------------------------------


def test_limits_store_int_decisions_and_float_time() -> None:
    limits = EpisodeLimits(max_decisions=1, max_sim_time=10)
    assert limits.max_decisions == 1 and type(limits.max_sim_time) is float
    assert EpisodeLimits(2).max_sim_time is None


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "3", None, np.int64(3)])
def test_limits_reject_bad_decision_counts(value) -> None:
    with pytest.raises(ContinuationError, match="max_decisions"):
        EpisodeLimits(max_decisions=value)


@pytest.mark.parametrize("value", [0, 0.0, -1.0, float("nan"), float("inf"), True, "10"])
def test_limits_reject_bad_time_budgets(value) -> None:
    with pytest.raises(ContinuationError, match="max_sim_time"):
        EpisodeLimits(max_decisions=3, max_sim_time=value)


# --- boundary evidence (R51-1) --------------------------------------------------------------


def test_consistent_evidence_is_accepted_and_derives_what_it_can() -> None:
    clean = evidence(placed=("target",))
    assert clean.robot_blocks == () and clean.unsettled == ()
    busy = evidence(target=PINCHED, holding="uncertain", distractor=MOVING, inadmissible=BLOCKS[1:])
    assert busy.robot_blocks == ("target",) and busy.unsettled == ("distractor",)


def test_evidence_normalises_numpy_scalars_to_plain_values() -> None:
    check = placement(
        True, tilt=np.float64(0.0), upright=np.bool_(True), linear_speed=np.float32(0)
    )
    kept = evidence(target=None, placements=(("target", check),)).block("target")
    assert type(kept.tilt) is float and type(kept.upright) is bool
    assert type(kept.linear_speed) is float


@pytest.mark.parametrize(
    "kw, message",
    [
        # The five accepted-invalid inputs of the independent review:
        (dict(target=dict(linear_speed=1.0, at_rest=False)), "not at rest but not inadmissible"),
        (dict(target=PINCHED), "holding is 'empty' but the robot touches"),
        (dict(target=dict(linear_speed=float("nan"))), "finite"),
        (dict(target=dict(in_goal="false")), "in_goal must be a bool"),
        (dict(target=dict(quaternion=np.zeros(4))), "quaternion is not unit"),
        # Flags must be what the measurements give.
        (dict(target=dict(linear_speed=1.0)), "at_rest is True but the measurements give False"),
        (dict(target=dict(tilt=0.1)), "is not the quaternion's"),
        (dict(target={**TILTED, "upright": True}, inadmissible=("target",)), "upright is True"),
        (dict(target=dict(support_gap=0.01)), "on_table is True"),
        (dict(target=dict(goal_margin=-0.1, in_goal=True)), "in_goal is True"),
        (dict(placed=("target",), target=dict(goal_margin=-0.1)), "in_goal is True"),
        # Malformed values.
        (dict(target=dict(quaternion=np.array([1.0, 0.0, 0.0, 0.001]))), "not unit"),
        (dict(target=dict(quaternion=np.array([1.0, 0.0, 0.0]))), r"shape \(4,\)"),
        (dict(target=dict(position=np.array([0, 0, 1]))), "float64"),
        (dict(target=dict(position=[0.1, 0.0, 0.84])), "float64"),
        (dict(target=dict(position=np.array([0.0, 0.0, np.inf]))), "finite"),
        (dict(target=dict(linear_speed=-1.0)), "linear_speed must be >= 0"),
        (dict(target=dict(tilt=2.0, upright=False)), "is not the quaternion's"),
        (dict(target=dict(centre_error="0")), "centre_error must be a real number"),
        (dict(target=dict(at_rest=1)), "at_rest must be a bool"),
        (dict(target=dict(contacts="table")), "contacts must be a tuple"),
        (dict(target=dict(contacts=["table"])), "contacts must be a tuple"),
        (dict(target=dict(contacts=("table", "fingers"))), "contacts must be sorted"),
        (dict(target=dict(contacts=("table", "table"))), "repeat"),
        # Holding must agree with the contacts.
        (dict(holding="uncertain"), "holding is 'uncertain' but the robot touches ()"),
        (dict(target=PINCHED, holding="held"), "held needs one block"),
        (
            dict(target=HELD, distractor=PINCHED, holding="held", inadmissible=BLOCKS[:1]),
            "held needs one block",
        ),
        (dict(holding="gripping"), "holding must be one of"),
        # Every block the placements show to be inadmissible must be listed.
        (dict(target=HELD, holding="held"), "not touching the table but not inadmissible"),
        (dict(target=TILTED), "tilted or inverted but not inadmissible"),
        (dict(target=dict(contacts=("floor", "table"))), "on the floor but not inadmissible"),
        (dict(target=dict(position=np.array([0.1, 0.0, TABLE - 0.01]))), "below the table top"),
        (dict(inadmissible=("ghost",)), "inadmissible must name placement blocks"),
        (dict(inadmissible=("distractor", "target")), "placement order"),
        # Structure.
        (dict(state_id="end"), "state_id"),
        (dict(evaluation=None), "evaluation must be a ReplayEvaluation"),
        (dict(table_height=float("nan")), "table_height"),
        (dict(placements=()), "placement names"),
        (dict(placements=(("target", "placed"),)), "PlacementCheck"),
        (dict(placements=(("target", placement()), ("target", placement()))), "repeat"),
        (dict(clearance_timeouts=("carry",)), "CLEARANCE_PHASES"),
        (dict(clearance_timeouts=("retract", "withdraw")), "CLEARANCE_PHASES"),
        (dict(robot_environment_contacts=("table-arm",)), "robot-environment"),
        (dict(robot_environment_contacts=("fingers-target",)), "robot-environment"),
        (dict(robot_environment_contacts=("arm-table", "arm-floor")), "robot-environment"),
        (dict(robot_environment_contacts="arm-table"), "robot_environment_contacts"),
    ],
)
def test_evidence_rejects_malformed_or_contradictory_input(kw, message) -> None:
    with pytest.raises(ContinuationError, match=message):
        evidence(**kw)


X_FLIP = np.array([0.0, 1.0, 0.0, 0.0])  # 180 degrees about x
Y_FLIP = np.array([0.0, 0.0, 1.0, 0.0])  # 180 degrees about y
ORIENTATIONS = [
    (np.array([1.0, 0.0, 0.0, 0.0]), True),
    (X_FLIP, False),
    (Y_FLIP, False),
    (about((1, 0, 0), INITIAL_MAX_TILT * (1 - 1e-6)), True),
    (about((1, 0, 0), INITIAL_MAX_TILT * (1 + 1e-6)), False),
    (about((0, 1, 0), INITIAL_MAX_TILT * (1 - 1e-6)), True),
    (about((0, 1, 0), INITIAL_MAX_TILT * (1 + 1e-6)), False),
    # Nearly inverted: its placement tilt is inside the limit, its signed tilt far outside.
    (about((1, 0, 0), np.pi - INITIAL_MAX_TILT * (1 - 1e-6)), False),
]
ORIENTATION_IDS = [
    "identity",
    "x-flip",
    "y-flip",
    "x-inside",
    "x-outside",
    "y-inside",
    "y-outside",
    "nearly-inverted",
]


def test_the_reviews_upside_down_block_is_not_eligible() -> None:
    """Blocker B: the exact input of the review, an x-axis inversion whose placement tilt is
    0 (assess_placement's convention, either way up) and no inadmissible block."""
    inverted = dict(quaternion=X_FLIP, tilt=0.0)
    with pytest.raises(ContinuationError, match="tilted or inverted but not inadmissible"):
        evidence(target=inverted)
    flagged = assess_continuation(evidence(target=inverted, inadmissible=("target",)))
    assert not flagged.eligible
    assert flagged.reasons == (("scene_inadmissible", ("target",)),)
    kept = flagged.evidence.block("target")
    assert kept.tilt == 0.0 and kept.upright is True  # assess_placement's semantics unchanged


@pytest.mark.parametrize("quaternion, admitted", ORIENTATIONS, ids=ORIENTATION_IDS)
def test_orientation_admission_is_check_initial_states(quaternion, admitted) -> None:
    placement_tilt, signed_tilt = tilts(quaternion)
    assert (signed_tilt <= INITIAL_MAX_TILT) == admitted  # the case is what it claims
    assert placement_tilt <= signed_tilt
    if admitted:
        assert assess_continuation(evidence(target=oriented(quaternion))).eligible
    else:
        with pytest.raises(ContinuationError, match="tilted or inverted but not inadmissible"):
            evidence(target=oriented(quaternion))
    marked = assess_continuation(evidence(target=oriented(quaternion), inadmissible=("target",)))
    assert marked.reasons == (("scene_inadmissible", ("target",)),)


def test_evidence_has_no_defaults() -> None:
    """An inspector cannot omit a measurement and get a clean default."""
    fields = dataclasses.fields(BoundaryEvidence)
    assert all(f.default is dataclasses.MISSING for f in fields)
    with pytest.raises(TypeError):
        BoundaryEvidence(state_id=digest("end"), evaluation=EVALUATION, table_height=TABLE)


def test_holding_states_are_assess_holdings() -> None:
    target_only = {"target": ("fingers",), "distractor": ("table",)}
    found = {
        assess_holding({"target": ("table",), "distractor": ("table",)}, "target", False),
        assess_holding(target_only, "target", True),
        assess_holding({"target": ("fingers", "table"), "distractor": ()}, "target", True),
    }
    assert found == set(HOLDING_STATES)


# --- immutability (R51-2) -------------------------------------------------------------------


def test_records_are_frozen() -> None:
    boundary = evidence()
    assessment = assess_continuation(boundary)
    disposition = classify()
    lineage = TransitionLineage(digest("root"), digest("s0"), 0, (), digest("s0"), digest("end"))
    for record, name in (
        (TASK, "targets"),
        (LIMITS, "max_decisions"),
        (boundary, "holding"),
        (assessment, "eligible"),
        (disposition, "status"),
        (lineage, "index"),
    ):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(record, name, getattr(record, name))


def test_placement_arrays_cannot_be_made_writable_or_changed() -> None:
    """The review's exploit: re-enable writes on a stored position and move the block."""
    boundary = evidence(placed=("target",))
    before = (assess_continuation(boundary).reasons, unplaced_targets(TASK, boundary))
    for array in (boundary.block("target").position, boundary.block("target").quaternion):
        with pytest.raises(ValueError):
            array.setflags(write=True)
        with pytest.raises(ValueError):
            array[0] = 0.7
    boundary.validate()
    boundary.validate()
    assert boundary.block("target").position[2] == TABLE + 0.04
    assert (assess_continuation(boundary).reasons, unplaced_targets(TASK, boundary)) == before
    assert classify("success", boundary) == classify("success", boundary)


def test_validate_rejects_storage_swapped_in_by_a_bypass() -> None:
    """validate() checks storage too: a writable array set past the frozen dataclass (the
    deliberate bypass nothing can prevent) is refused when the record is next checked."""
    boundary = evidence(placed=("target",))
    object.__setattr__(boundary.block("target"), "position", np.array([0.1, 0.0, 0.7]))
    with pytest.raises(ContinuationError, match="immutable"):
        boundary.validate()
    with pytest.raises(ContinuationError, match="immutable"):
        unplaced_targets(TASK, boundary)


def test_evidence_keeps_no_alias_of_the_callers_arrays() -> None:
    source = placement(True)
    boundary = evidence(placements=(("target", source), ("distractor", placement(False))))
    source.position[2] = TABLE - 1.0
    source.quaternion[:] = 0.0
    kept = boundary.block("target")
    assert kept.position[2] == TABLE + 0.04 and kept.quaternion[0] == 1.0
    assert kept.position.base is not source.position
    assert unplaced_targets(TASK, boundary) == ()


# --- continuation eligibility ---------------------------------------------------------------


def test_a_clean_boundary_is_eligible() -> None:
    assessment = assess_continuation(evidence())
    assert assessment.eligible and assessment.reasons == ()
    assert assessment.state_id == digest("end")


@pytest.mark.parametrize(
    "kw, reasons",
    [
        (
            dict(target=HELD, holding="held", inadmissible=("target",)),
            (("holding_object", ("target",)), ("scene_inadmissible", ("target",))),
        ),
        (dict(target=PINCHED, holding="uncertain"), (("holding_uncertain", ("target",)),)),
        (dict(clearance_timeouts=("withdraw",)), (("clearance_timeout", ("withdraw",)),)),
        (dict(robot_environment_contacts=("arm-table",)), (("robot_contact", ("arm-table",)),)),
        (
            dict(distractor=MOVING, inadmissible=("distractor",)),
            (("scene_unsettled", ("distractor",)), ("scene_inadmissible", ("distractor",))),
        ),
        (dict(inadmissible=("distractor",)), (("scene_inadmissible", ("distractor",)),)),
    ],
    ids=["held", "uncertain", "clearance", "robot-contact", "unsettled", "inadmissible"],
)
def test_each_ineligibility_has_its_code_and_subjects(kw, reasons) -> None:
    assessment = assess_continuation(evidence(**kw))
    assert not assessment.eligible and assessment.reasons == reasons


def test_every_applicable_reason_is_kept_in_reasons_order() -> None:
    boundary = evidence(
        target=PINCHED,
        holding="uncertain",
        distractor=MOVING,
        inadmissible=("distractor",),
        robot_environment_contacts=("fingers-table", "palm-table"),
        clearance_timeouts=("withdraw", "retract"),
    )
    assert assess_continuation(boundary).reasons == (
        ("holding_uncertain", ("target",)),
        ("clearance_timeout", ("withdraw", "retract")),
        ("robot_contact", ("fingers-table", "palm-table")),
        ("scene_unsettled", ("distractor",)),
        ("scene_inadmissible", ("distractor",)),
    )


@pytest.mark.parametrize(
    "eligible, reasons",
    [
        (True, ()),
        (False, ()),
        (True, (("holding_uncertain", ("target",)),)),
        (False, (("holding_uncertain", ("distractor",)),)),
        (False, (("holding_object", ("target",)),)),
    ],
)
def test_an_assessment_must_agree_with_its_evidence(eligible, reasons) -> None:
    pinched = evidence(target=PINCHED, holding="uncertain")
    with pytest.raises(ContinuationError):
        ContinuationAssessment(evidence=pinched, eligible=eligible, reasons=reasons)


def test_missing_evidence_is_never_eligible() -> None:
    with pytest.raises(ContinuationError, match="evidence"):
        ContinuationAssessment(evidence=None, eligible=True, reasons=())
    with pytest.raises(TypeError):
        assess_continuation(None)


# --- task completion ------------------------------------------------------------------------


def test_task_completion_comes_from_the_measured_placements() -> None:
    assert unplaced_targets(TASK, evidence(placed=("target",))) == ()
    assert unplaced_targets(TASK, evidence()) == ("target",)
    two = TaskSpec(("target", "distractor"))
    assert unplaced_targets(two, evidence(placed=("target",))) == ("distractor",)


@pytest.mark.parametrize(
    "kw",
    [
        dict(target=MOVING, inadmissible=("target",)),
        dict(target=TILTED, inadmissible=("target",)),
        dict(target=dict(support_gap=0.01, on_table=False)),
        dict(target=PINCHED, holding="uncertain"),
        dict(target=dict(position=np.array([0.1, 0.0, TABLE - 0.01])), inadmissible=("target",)),
    ],
    ids=["moving", "tilted", "raised", "touching-robot", "below-table"],
)
def test_task_completion_uses_target_placed(kw) -> None:
    kw["target"] = {**kw["target"], "in_goal": True, "goal_margin": 0.01}
    assert unplaced_targets(TASK, evidence(**kw)) == ("target",)


def test_a_target_without_a_placement_is_missing_evidence_not_incomplete() -> None:
    boundary = evidence(placements=(("distractor", placement(True)),))
    with pytest.raises(ContinuationError, match="no placement"):
        unplaced_targets(TASK, boundary)
    with pytest.raises(ContinuationError, match="no placement"):
        classify("success", boundary)


# --- episode classification -----------------------------------------------------------------


@pytest.mark.parametrize("status", ["failure", "abort"])
def test_a_failed_action_on_an_eligible_boundary_stays_active(status) -> None:
    disposition = classify(status)
    assert disposition.status == "active" and disposition.accepts_action
    assert disposition.task_complete is False and disposition.reasons == ()


def test_a_failed_action_on_an_ineligible_boundary_terminates() -> None:
    disposition = classify("abort", evidence(clearance_timeouts=("withdraw",)))
    assert disposition.status == "terminated" and not disposition.accepts_action
    assert disposition.task_complete is False
    assert disposition.reasons == (("clearance_timeout", ("withdraw",)),)


def test_a_success_that_leaves_task_work_stays_active() -> None:
    two = TaskSpec(("target", "distractor"))
    disposition = classify("success", evidence(placed=("target",)), task=two)
    assert disposition.status == "active" and disposition.task_complete is False


def test_a_success_that_completes_the_task_terminates() -> None:
    disposition = classify("success", evidence(placed=("target",)))
    assert disposition.status == "terminated" and disposition.task_complete is True
    assert disposition.reasons == (("task_complete", ("target",)),)


def test_task_completion_is_independent_of_the_latest_status() -> None:
    """Same boundary, any action status: the same disposition. y is not an input at all."""
    for placed in ((), ("target",)):
        boundary = evidence(placed=placed)
        found = {classify(s, boundary) for s in ("success", "failure", "abort")}
        assert len(found) == 1
        assert found.pop().task_complete is bool(placed)
    names = set(inspect.signature(classify_episode).parameters)
    assert not {"y", "label", "outcome", "success"} & names


def test_a_complete_task_does_not_need_an_eligible_boundary() -> None:
    boundary = evidence(placed=("target",), robot_environment_contacts=("arm-table",))
    disposition = classify("success", boundary)
    assert disposition.status == "terminated" and disposition.task_complete is True
    assert disposition.reasons == (
        ("robot_contact", ("arm-table",)),
        ("task_complete", ("target",)),
    )


def test_an_incomplete_execution_is_invalid_without_a_label() -> None:
    disposition = classify("incomplete", assessment=None)
    assert disposition.status == "invalid" and disposition.task_complete is None
    assert disposition.reasons == (("execution_incomplete", ()),)
    assert "y" not in {f.name for f in dataclasses.fields(EpisodeDisposition)}
    # Even a placed target is not assessed on an invalid boundary.
    placed = classify("incomplete", evidence(placed=("target",)))
    assert placed == disposition


def test_technical_reasons_are_all_kept_and_override_everything_else() -> None:
    technical = (("simulator_error", ("mjWARN_BADQACC",)), ("boundary_changed", ("start",)))
    boundary = evidence(placed=("target",), robot_environment_contacts=("arm-table",))
    disposition = classify("incomplete", boundary, technical=technical, decisions=3)
    assert disposition.status == "invalid" and disposition.task_complete is None
    assert disposition.reasons == (("execution_incomplete", ()), *technical)
    complete = classify("success", boundary, technical=technical[:1], decisions=3)
    assert complete.reasons == technical[:1] and complete.status == "invalid"


def test_the_decision_limit_truncates_an_otherwise_active_episode() -> None:
    assert classify(decisions=2).status == "active"
    disposition = classify(decisions=3)
    assert disposition.status == "truncated" and disposition.task_complete is False
    assert disposition.reasons == (("decision_limit", ()),)


def test_the_time_budget_truncates_at_a_boundary_and_may_be_overrun() -> None:
    assert classify(sim_time=59.999).status == "active"
    assert classify(sim_time=60.0).reasons == (("simulation_time_limit", ()),)
    overrun = classify(sim_time=75.0)
    assert overrun.status == "truncated" and overrun.sim_time == 75.0
    both = classify(sim_time=61.0, decisions=3)
    assert both.reasons == (("decision_limit", ()), ("simulation_time_limit", ()))
    assert classify(sim_time=1e6, limits=EpisodeLimits(3)).status == "active"


def test_budget_reasons_are_kept_when_the_episode_terminates() -> None:
    done = classify("success", evidence(placed=("target",)), decisions=3, sim_time=60.0)
    assert done.status == "terminated"
    assert done.reasons == (
        ("task_complete", ("target",)),
        ("decision_limit", ()),
        ("simulation_time_limit", ()),
    )
    stuck = classify("failure", evidence(clearance_timeouts=("retract",)), decisions=3)
    assert stuck.status == "terminated"
    assert stuck.reasons == (("clearance_timeout", ("retract",)), ("decision_limit", ()))


def _case(invalid: bool, complete: bool, ineligible: bool, exhausted: bool) -> str:
    boundary = evidence(
        placed=("target",) if complete else (),
        inadmissible=("distractor",) if ineligible else (),
    )
    technical = (("nonfinite_state", ("qvel",)),) if invalid else ()
    return classify(
        "success", boundary, technical=technical, decisions=3 if exhausted else 1
    ).status


@pytest.mark.parametrize("flags", list(itertools.product((False, True), repeat=4)))
def test_status_precedence_over_every_combination(flags) -> None:
    invalid, complete, ineligible, exhausted = flags
    expected = (
        "invalid"
        if invalid
        else "terminated"
        if complete or ineligible
        else "truncated"
        if exhausted
        else "active"
    )
    assert _case(*flags) == expected


@pytest.mark.parametrize(
    "status, task_complete, reasons",
    [
        ("terminated", True, (("simulator_error", ()), ("task_complete", ("target",)))),
        ("terminated", False, (("nonfinite_state", ()), ("robot_contact", ("arm-table",)))),
        ("truncated", False, (("boundary_changed", ()), ("decision_limit", ()))),
    ],
    ids=["complete", "ineligible", "budget"],
)
def test_no_disposition_can_hide_a_technical_invalidity(status, task_complete, reasons) -> None:
    """R51-5: the public constructor itself enforces invalid over every other status."""
    with pytest.raises(ContinuationError, match="status disagrees with the reasons"):
        EpisodeDisposition(status, task_complete, reasons, 1, 0.0)
    boundary = evidence(placed=("target",), robot_environment_contacts=("arm-table",))
    classified = classify("success", boundary, technical=reasons[:1], decisions=3, sim_time=61.0)
    assert classified.status == "invalid" and classified.reasons == reasons[:1]


def test_classification_is_deterministic() -> None:
    boundary = evidence(
        target=PINCHED, holding="uncertain", distractor=MOVING, inadmissible=BLOCKS[1:]
    )
    results = [classify("failure", boundary, decisions=2, sim_time=12.5) for _ in range(5)]
    assert all(r == results[0] for r in results)
    assert hash(results[0]) == hash(results[-1])


@pytest.mark.parametrize(
    "kw, message",
    [
        (dict(assessment=None), "missing evidence"),
        (dict(decisions=0), "decisions"),
        (dict(decisions=4), "exceed max_decisions"),
        (dict(decisions=True), "decisions"),
        (dict(sim_time=-0.1), "sim_time"),
        (dict(sim_time=float("nan")), "sim_time"),
        (dict(sim_time="8"), "sim_time"),
        (dict(technical=(("execution_incomplete", ()),)), "execution_status"),
        (dict(technical=(("holding_object", ("target",)),)), "codes"),
        (dict(technical=(("boundary_changed", ()), ("simulator_error", ()))), "order"),
        (dict(technical=(("simulator_error", "warning"),)), "subjects"),
        (dict(assessment=evidence()), "ContinuationAssessment"),
    ],
)
def test_classification_rejects_missing_or_inconsistent_inputs(kw, message) -> None:
    with pytest.raises(ContinuationError, match=message):
        classify("failure", **kw)


def test_classification_rejects_an_unknown_status() -> None:
    with pytest.raises(ContinuationError, match="execution_status"):
        classify("timeout")
    with pytest.raises(TypeError):
        classify_episode(
            ("target",),
            LIMITS,
            execution_status="success",
            assessment=None,
            decisions=1,
            sim_time=0.0,
        )


@pytest.mark.parametrize(
    "fields",
    [
        dict(status="active", task_complete=False, reasons=(("decision_limit", ()),)),
        dict(status="terminated", task_complete=False, reasons=()),
        dict(status="terminated", task_complete=False, reasons=(("task_complete", ("t",)),)),
        dict(status="terminated", task_complete=True, reasons=(("robot_contact", ("arm-table",)),)),
        dict(status="invalid", task_complete=False, reasons=(("simulator_error", ()),)),
        dict(status="invalid", task_complete=None, reasons=()),
        dict(status="active", task_complete=None, reasons=()),
        dict(status="done", task_complete=True, reasons=(("task_complete", ("t",)),)),
        dict(
            status="invalid",
            task_complete=None,
            reasons=(("simulator_error", ()), ("task_complete", ("t",))),
        ),
    ],
)
def test_a_disposition_must_be_consistent(fields) -> None:
    with pytest.raises(ContinuationError):
        EpisodeDisposition(**fields, decisions=1, sim_time=0.0)


def test_only_an_active_disposition_accepts_an_action() -> None:
    made = {
        "active": classify(),
        "terminated": classify("success", evidence(placed=("target",))),
        "truncated": classify(decisions=3),
        "invalid": classify("incomplete", assessment=None),
    }
    assert set(made) == set(EPISODE_STATUSES)
    assert {s: d.accepts_action for s, d in made.items()} == {
        "active": True,
        "terminated": False,
        "truncated": False,
        "invalid": False,
    }


def test_reason_codes_are_unique_and_partitioned() -> None:
    groups = (INVALIDITY, INELIGIBILITY, COMPLETION, TRUNCATION)
    assert REASONS == sum(groups, ())
    assert len(set(REASONS)) == len(REASONS)


# --- lineage and continuity -----------------------------------------------------------------

ROOT, S0, S1 = digest("root"), digest("s0"), digest("s1")
A0, A1 = digest("action0"), digest("action1")


def lineage(index=0, prefix=(), start=S0, end=S1, root=ROOT) -> TransitionLineage:
    return TransitionLineage(root, S0, index, prefix, start, end)


def test_the_first_transition_starts_at_the_root_state() -> None:
    assert lineage().index == 0
    with pytest.raises(ContinuationError, match="root state"):
        lineage(start=digest("elsewhere"))


@pytest.mark.parametrize(
    "kw, message",
    [
        (dict(index=1), "prefix"),
        (dict(index=1, prefix=(A0, A1)), "prefix"),
        (dict(index=-1), "index"),
        (dict(index=1, prefix=("action0",)), "action ids"),
        (dict(end="s1"), "end_state_id"),
        (dict(root="root"), "root_snapshot_id"),
    ],
)
def test_lineage_rejects_bad_fields(kw, message) -> None:
    with pytest.raises(ContinuationError, match=message):
        lineage(**kw)


def test_consecutive_boundaries_chain() -> None:
    first = lineage()
    second = lineage(1, (A0,), start=first.end_state_id, end=digest("s2"))
    assert continuity_reasons(first, A0, classify(), second) == ()


def test_a_changed_boundary_makes_the_next_transition_invalid() -> None:
    first = lineage()
    second = lineage(1, (A0,), start=digest("moved"), end=digest("s2"))
    reasons = continuity_reasons(first, A0, classify(), second)
    assert reasons == (("boundary_changed", ("start_state_id",)),)
    disposition = classify("success", evidence(placed=("target",)), technical=reasons, decisions=2)
    assert disposition.status == "invalid"


@pytest.mark.parametrize(
    "previous",
    [
        lambda: classify("success", evidence(placed=("target",))),
        lambda: classify(decisions=3),
        lambda: classify("incomplete", assessment=None),
    ],
    ids=["terminated", "truncated", "invalid"],
)
def test_only_an_active_episode_accepts_another_action(previous) -> None:
    second = lineage(1, (A0,), start=digest("s1"))
    with pytest.raises(ContinuationError, match="accepts no further action"):
        continuity_reasons(lineage(), A0, previous(), second)


@pytest.mark.parametrize(
    "second, message",
    [
        (lambda: lineage(1, (A0,), start=digest("s1"), root=digest("other")), "episodes"),
        (lambda: lineage(2, (A0, A1), start=digest("s1")), "next decision"),
        (lambda: lineage(1, (A1,), start=digest("s1")), "prefix"),
    ],
)
def test_lineages_that_do_not_chain_are_rejected(second, message) -> None:
    with pytest.raises(ContinuationError, match=message):
        continuity_reasons(lineage(), A0, classify(), second())


def test_a_live_boundary_is_not_a_restorable_snapshot() -> None:
    """restore_decision refuses every continuation record before touching any env."""
    for record in (lineage(), evidence(), assess_continuation(evidence()), classify()):
        with pytest.raises(TypeError, match="DecisionSnapshot"):
            restore_decision(None, record)


def test_the_policy_observation_schema_is_unchanged() -> None:
    assert [f.name for f in dataclasses.fields(Observation)] == [
        "objects",
        "goal_position",
        "goal_radius",
        "eef_position",
        "eef_yaw",
        "gripper_width",
        "joint_positions",
    ]
    assert [f.name for f in dataclasses.fields(ObjectObservation)] == [
        "name",
        "position",
        "yaw",
        "size",
        "role",
    ]


# --- with real R4 executions ----------------------------------------------------------------

WITH_DISTRACTOR = TabletopConfig(blocks=(BlockSpec("target"), DISTRACTOR_TALL))
SPEED_PROBLEMS = (" moving at ", " turning at ")


def measured_evidence(env, record, witness) -> BoundaryEvidence:
    """The end boundary's evidence, read from the simulator there with pick_place's own
    measurements (standing in for R5.4's inspector): assess_placement for every block, and
    the attempt's holding, clearance timeouts, robot-environment contacts and inadmissible
    blocks as pick_and_place judged them at this same endpoint."""
    names = tuple(b.name for b in env.config.blocks)
    tolerances = record.evaluation.placement_tolerances()
    outcome = record.outcome
    timed_out = {p[0] for p in outcome.phases if not p[1]}
    pairs = sorted(
        p.removesuffix(" contact")
        for p in outcome.readiness_problems
        if p.endswith(" contact") and not p.startswith("holding")
    )
    problems = [p for p in outcome.scene_problems if not any(s in p for s in SPEED_PROBLEMS)]
    return BoundaryEvidence(
        state_id=decision._state_id(witness),
        evaluation=record.evaluation,
        table_height=float(env.config.table_height),
        placements=tuple((n, assess_placement(env, n, tolerances)) for n in names),
        holding=outcome.holding,
        clearance_timeouts=tuple(p for p in CLEARANCE_PHASES if p in timed_out),
        robot_environment_contacts=tuple(pairs),
        inadmissible=tuple(
            n for n in names if any(p.startswith(f"{n} ") or f" and {n} " in p for p in problems)
        ),
    )


def run(env, snapshot, action, evaluation=None, perturbation=None) -> SimpleNamespace:
    """A real execution and its end boundary: witness, policy observation and evidence."""
    record = execute_from_snapshot(env, snapshot, action, evaluation, perturbation=perturbation)
    witness = decision._witness(read_witness(env))
    return SimpleNamespace(
        record=record,
        witness=witness,
        observation=env.observe(),
        evidence=measured_evidence(env, record, witness),
    )


@pytest.fixture(scope="module")
def denv():
    env = make_decision_env(WITH_DISTRACTOR, seed=0)
    yield env
    env.close()


def root_context(env, snapshot) -> EpisodeContext:
    restore_decision(env, snapshot)
    return EpisodeContext(snapshot, default_task(snapshot), LIMITS, EVALUATION, env.sim.data.time)


@pytest.fixture(scope="module")
def root(denv):
    """The beside0 decision of tests/sim/test_replay.py."""
    scene, _ = beside_scene(denv, 0, axis_candidate=0)
    poses = layout_object_poses(WITH_DISTRACTOR, scene.layout)
    return prepare_decision(denv, object_poses=poses, lineage=DecisionLineage(label="beside0"))


@pytest.fixture(scope="module")
def context(denv, root):
    return root_context(denv, root)


@pytest.fixture(scope="module")
def root_observation(denv, root):
    return restore_decision(denv, root)


@pytest.fixture(scope="module")
def actions(root_observation):
    """Candidates A (descend timeout, withdraw) and B (success) of beside0."""
    a, b = grasp_candidates(root_observation.object("target"))
    return make_action_spec(target="target", grasp=a), make_action_spec(target="target", grasp=b)


@pytest.fixture(scope="module")
def run_a(denv, root, actions):
    return run(denv, root, actions[0])


@pytest.fixture(scope="module")
def run_b(denv, root, actions):
    return run(denv, root, actions[1])


@pytest.fixture(scope="module")
def run_legacy(denv, root):
    """beside0 under the M1.2 legacy_alignment grasp (no decided heading)."""
    return run(denv, root, make_action_spec(target="target"))


@pytest.fixture(scope="module")
def carry8(denv):
    """carry8 and its experiment action: an abort that leaves the target pinched and both
    blocks inadmissible (data/validation/abort_termination)."""
    scene = next(s for s in carry_path_scenes() if s.config == "carry8")
    poses = layout_object_poses(WITH_DISTRACTOR, scene.layout)
    snapshot = prepare_decision(denv, object_poses=poses, lineage=DecisionLineage(label="carry8"))
    obs = restore_decision(denv, snapshot)
    grasp = legacy_equivalent(grasp_candidates(obs.object("target")), obs.eef_yaw)
    context = root_context(denv, snapshot)
    return context, run(denv, snapshot, make_action_spec(target="target", grasp=grasp))


@pytest.fixture(scope="module")
def incomplete_run(denv, root, actions):
    """A real incomplete execution, the start refused before any control step, and the
    witness of the state it left."""
    strict = make_evaluation(tolerances=PlacementTolerances(max_support_gap=1e-15))
    with pytest.raises(ExecutionFailed) as caught:
        execute_from_snapshot(denv, root, actions[1], strict)
    return SimpleNamespace(
        record=caught.value.record, witness=decision._witness(read_witness(denv))
    )


@pytest.fixture(scope="module")
def incomplete(incomplete_run):
    return incomplete_run.record


def span(record) -> float:
    times = dict(record.trace.control)["time"]
    return float(times[-1] - times[0])


def live(context, result, **changes) -> LiveTransition:
    """Transition 0 of the context's episode from a real execution, classified under the
    context; changes replace fields (lineage given as keyword arguments to it)."""
    record = result.record
    assessment = assess_continuation(result.evidence)
    fields = dict(
        lineage=TransitionLineage(
            record.snapshot_id, record.state_id, 0, (), record.state_id, record.final_state_id
        ),
        action=record.action,
        evaluation=record.evaluation,
        identity=record.identity,
        perturbation=record.perturbation,
        trace=record.trace,
        status=record.status,
        outcome=record.outcome,
        error=record.error,
        end_witness=result.witness,
        assessment=assessment,
        disposition=classify_episode(
            context.task,
            context.limits,
            execution_status=record.status,
            assessment=assessment,
            decisions=1,
            sim_time=float(dict(record.trace.control)["time"][-1]) - context.root_time,
        ),
        next_observation=result.observation,
    )
    fields.update(changes)
    return LiveTransition(**fields)


def invalid_live(record, **changes) -> LiveTransition:
    fields = dict(
        lineage=TransitionLineage(
            record.snapshot_id, record.state_id, 0, (), record.state_id, record.final_state_id
        ),
        action=record.action,
        evaluation=record.evaluation,
        identity=record.identity,
        perturbation=record.perturbation,
        trace=record.trace,
        status=record.status,
        outcome=record.outcome,
        error=record.error,
        end_witness=None,
        assessment=None,
        disposition=classify_episode(
            TASK, LIMITS, execution_status="incomplete", assessment=None, decisions=1, sim_time=0.0
        ),
        next_observation=None,
    )
    fields.update(changes)
    return LiveTransition(**fields)


def test_default_task_is_the_root_target(root) -> None:
    assert default_task(root) == TaskSpec(("target",))


def test_real_boundaries_classify_as_the_three_cases(context, run_a, run_b, carry8) -> None:
    """A real eligible failure stays active, a real success completes the task, and a real
    abort that leaves the target pinched terminates ineligible; every record is accepted
    locally and against its episode."""
    a, b = live(context, run_a), live(context, run_b)
    assert (run_a.record.status, a.disposition.status, a.assessment.eligible) == (
        "abort",
        "active",
        True,
    )
    assert (run_b.record.status, b.disposition.status) == ("success", "terminated")
    assert b.disposition.reasons == (("task_complete", ("target",)),)
    context8, result8 = carry8
    c = live(context8, result8)
    assert c.disposition.status == "terminated" and c.disposition.task_complete is False
    assert dict(c.assessment.reasons)["holding_uncertain"] == ("target",)
    assert dict(c.assessment.reasons)["scene_inadmissible"] == ("target", "distractor")
    for ctx, transition in ((context, a), (context, b), (context8, c)):
        check_transition(ctx, transition)
        check_episode(ctx, (transition,))
    assert a.disposition.sim_time == span(run_a.record) == run_a.record.outcome.sim_time


def test_a_legacy_alignment_execution_is_accepted(context, run_legacy, actions) -> None:
    """The legacy grasp yaw is reproduced from the first observation, and a decided heading
    is not mistaken for it."""
    made = live(context, run_legacy)
    check_transition(context, made)
    assert run_legacy.record.action.grasp_mode == "legacy_alignment"
    for action in actions:
        with pytest.raises(ContinuationError, match="grasp yaw"):
            live(context, run_legacy, action=action)


def test_an_incomplete_execution_is_an_invalid_transition(incomplete) -> None:
    assert incomplete.status == "incomplete" and incomplete.outcome is None
    made = invalid_live(incomplete)
    assert made.disposition.status == "invalid" and made.disposition.task_complete is None
    assert made.outcome is None and not made.disposition.accepts_action
    with pytest.raises(dataclasses.FrozenInstanceError):
        made.status = "failure"


def test_an_invalid_transition_hands_the_policy_nothing(incomplete, root_observation) -> None:
    with pytest.raises(ContinuationError, match="no observation"):
        invalid_live(incomplete, next_observation=root_observation)


def test_an_incomplete_execution_cannot_claim_a_valid_or_labelled_transition(
    incomplete, run_b
) -> None:
    other = classify_episode(
        TASK,
        LIMITS,
        execution_status="failure",
        assessment=None,
        technical=(("simulator_error", ("warning",)),),
        decisions=1,
        sim_time=0.0,
    )
    with pytest.raises(ContinuationError, match="execution_incomplete"):
        invalid_live(incomplete, disposition=other)
    with pytest.raises(ContinuationError, match="no outcome"):
        invalid_live(incomplete, outcome=run_b.record.outcome)
    counted = dataclasses.replace(invalid_live(incomplete).disposition, decisions=2)
    with pytest.raises(ContinuationError, match="counts this transition's decision"):
        invalid_live(incomplete, disposition=counted)


def test_a_complete_execution_needs_its_evidence(context, run_b, incomplete) -> None:
    good = live(context, run_b)
    with pytest.raises(ContinuationError, match="execution_incomplete"):
        live(context, run_b, disposition=invalid_live(incomplete).disposition)
    with pytest.raises(ContinuationError, match="needs its assessment"):
        live(context, run_b, assessment=None)
    with pytest.raises(ContinuationError, match="no outcome"):
        live(context, run_b, status="incomplete")
    with pytest.raises(ContinuationError, match="end witness"):
        live(context, run_b, end_witness=None, next_observation=None)
    with pytest.raises(ContinuationError, match="complete trace|control steps"):
        live(context, run_b, trace=incomplete.trace)
    assert good.disposition.status == "terminated"


# --- R51-3: transitions bound to their executions -------------------------------------------


@pytest.mark.parametrize(
    "action, message",
    [
        (lambda b: make_action_spec(target="phantom"), "not an observed object"),
        (
            lambda b: make_action_spec(
                target="target", grasp=b.grasp_action(), place_at=(999.0, 999.0)
            ),
            "destination",
        ),
        (lambda b: make_action_spec(target="target"), "legacy_alignment grasp"),
        (
            lambda b: make_action_spec(
                target="target", grasp=b.grasp_action(), params=PlaceParams(settle_steps=6)
            ),
            "settle phase",
        ),
        (
            lambda b: make_action_spec(
                target="target", grasp=b.grasp_action(), params=PlaceParams(release_steps=9)
            ),
            "release phase",
        ),
    ],
    ids=["phantom-target", "place-at", "legacy-grasp", "settle-steps", "release-steps"],
)
def test_a_substituted_action_is_rejected_locally(context, run_b, action, message) -> None:
    with pytest.raises(ContinuationError, match=message):
        live(context, run_b, action=action(run_b.record.action))


def test_another_candidates_action_on_this_execution_is_rejected(context, run_b, actions) -> None:
    """The self-consistent action of candidate A, with B's execution: the yaw gives it away."""
    with pytest.raises(ContinuationError, match="grasp yaw"):
        live(context, run_b, action=actions[0])


def test_a_substituted_end_identity_is_rejected_locally(context, run_b) -> None:
    other = digest("another end")
    lineage = dataclasses.replace(live(context, run_b).lineage, end_state_id=other)
    boundary = dataclasses.replace(run_b.evidence, state_id=other)
    with pytest.raises(ContinuationError, match="end witness"):
        live(context, run_b, lineage=lineage, assessment=assess_continuation(boundary))


def test_mixed_execution_evidence_is_rejected_locally(context, run_a, run_b) -> None:
    with pytest.raises(ContinuationError):
        live(context, run_b, outcome=run_a.record.outcome)
    with pytest.raises(ContinuationError):
        live(context, run_b, trace=run_a.record.trace)
    with pytest.raises(ContinuationError, match="end witness|end boundary"):
        live(context, run_b, end_witness=run_a.witness)


def test_elapsed_time_must_be_the_executions(context, run_b) -> None:
    good = live(context, run_b).disposition
    for sim_time in (0.0, good.sim_time - 0.05, good.sim_time + 0.05):
        changed = dataclasses.replace(good, sim_time=sim_time)
        with pytest.raises(ContinuationError, match="sim_time"):
            live(context, run_b, disposition=changed)


def test_the_disposition_is_recomputed_against_the_episode(context, run_b) -> None:
    """Locally consistent, contextually wrong: an active disposition after the single
    target was placed. Only the episode's task can refute it."""
    good = live(context, run_b)
    active = EpisodeDisposition("active", False, (), 1, good.disposition.sim_time)
    claimed = live(context, run_b, disposition=active)
    with pytest.raises(ContinuationError, match="is not the episode's"):
        check_transition(context, claimed)
    other_task = dataclasses.replace(context, task=TaskSpec(("distractor",)))
    with pytest.raises(ContinuationError, match="is not the episode's"):
        check_transition(other_task, good)
    tighter = dataclasses.replace(context, limits=EpisodeLimits(1))
    with pytest.raises(ContinuationError, match="is not the episode's"):
        check_transition(tighter, good)


def test_a_transition_must_belong_to_its_episode(denv, context, run_b, carry8) -> None:
    good = live(context, run_b)
    forged = TransitionLineage(
        digest("x"), digest("y"), 0, (), digest("y"), good.lineage.end_state_id
    )
    with pytest.raises(ContinuationError, match="not of this episode's root"):
        check_transition(context, live(context, run_b, lineage=forged))
    context8, _ = carry8
    with pytest.raises(ContinuationError, match="not of this episode's root"):
        check_transition(context8, good)
    with pytest.raises(ContinuationError, match="root_time|not at root_time"):
        check_transition(dataclasses.replace(context, root_time=context.root_time + 0.05), good)
    strict = make_evaluation(tolerances=PlacementTolerances(max_linear_speed=0.004))
    with pytest.raises(ContinuationError, match="another evaluation"):
        check_transition(dataclasses.replace(context, evaluation=strict), good)
    with pytest.raises(ContinuationError, match="first decision has no predecessor"):
        check_transition(context, good, good)


def test_a_later_decision_must_follow_its_predecessor(context, run_a, run_b, actions) -> None:
    """B's real execution presented as the decision after A: its trace starts at the root,
    not where A ended, so it cannot be A's continuation."""
    first = live(context, run_a)
    second_lineage = TransitionLineage(
        first.lineage.root_snapshot_id,
        first.lineage.root_state_id,
        1,
        (actions[0].action_id,),
        first.lineage.end_state_id,
        run_b.record.final_state_id,
    )
    claimed = classify_episode(
        context.task,
        context.limits,
        execution_status="success",
        assessment=assess_continuation(run_b.evidence),
        decisions=2,
        sim_time=first.disposition.sim_time + span(run_b.record),
    )
    second = live(context, run_b, lineage=second_lineage, disposition=claimed)
    with pytest.raises(ContinuationError, match="does not start where previous ended"):
        check_transition(context, second, first)
    with pytest.raises(ContinuationError, match="does not start where previous ended"):
        check_episode(context, (first, second))
    with pytest.raises(ContinuationError, match="needs its predecessor"):
        check_transition(context, second)
    wrong_prefix = dataclasses.replace(second_lineage, prefix=(actions[1].action_id,))
    with pytest.raises(ContinuationError, match="prefix"):
        check_transition(
            context, live(context, run_b, lineage=wrong_prefix, disposition=claimed), first
        )
    terminated = live(context, run_b)
    with pytest.raises(ContinuationError, match="accepts no further action"):
        check_transition(context, second, terminated)


def test_a_changed_start_must_be_reported_as_invalid(context, run_a, run_b, actions) -> None:
    first = live(context, run_a)
    moved = TransitionLineage(
        first.lineage.root_snapshot_id,
        first.lineage.root_state_id,
        1,
        (actions[0].action_id,),
        digest("moved"),
        run_b.record.final_state_id,
    )
    unreported = classify_episode(
        context.task,
        context.limits,
        execution_status="success",
        assessment=assess_continuation(run_b.evidence),
        decisions=2,
        sim_time=first.disposition.sim_time + span(run_b.record),
    )
    with pytest.raises(ContinuationError, match="boundary_changed must be reported"):
        check_transition(
            context, live(context, run_b, lineage=moved, disposition=unreported), first
        )
    reported = classify_episode(
        context.task,
        context.limits,
        execution_status="success",
        assessment=None,
        technical=(("boundary_changed", ("start_state_id",)),),
        decisions=2,
        sim_time=unreported.sim_time,
    )
    invalid = live(context, run_b, lineage=moved, disposition=reported, next_observation=None)
    check_transition(context, invalid, first)


# --- Blocker B on the simulator: check_initial_state's own verdict ----------------------------


@pytest.mark.parametrize("quaternion, admitted", ORIENTATIONS, ids=ORIENTATION_IDS)
def test_orientation_admission_agrees_with_check_initial_state(denv, root, quaternion, admitted):
    """The evidence refuses to call a block admissible exactly when check_initial_state,
    on the simulator, reports it tilted."""
    poses = root.inputs()
    poses["target"] = np.concatenate([poses["target"][:3], quaternion])
    denv.reset(object_poses=poses)
    tilted = any(p.startswith("target tilted") for p in denv.check_initial_state())
    assert tilted == (not admitted)


# --- Blocker A: the end witness and placements are the trace's endpoint ---------------------


def unchecked(**fields) -> LiveTransition:
    """A LiveTransition built past its own validation (the deliberate bypass), to show the
    contextual entry points refuse it too."""
    made = object.__new__(LiveTransition)
    for name, value in fields.items():
        object.__setattr__(made, name, value)
    return made


def substituted(transition: LiveTransition, **changes) -> dict:
    fields = {f.name: getattr(transition, f.name) for f in dataclasses.fields(LiveTransition)}
    fields.update(changes)
    return fields


def test_the_reviews_mixed_endpoint_forgery_is_rejected(context, run_a, run_b) -> None:
    """B's action, trace and outcome with A's end witness, end id, assessment and
    observation, the disposition recomputed from A's assessment with B's elapsed time:
    every identifier is genuine and consistent, only the endpoint is another execution's."""
    a, b = live(context, run_a), live(context, run_b)
    for transition in (a, b):
        check_episode(context, (transition,))
    assert (a.disposition.status, b.disposition.status) == ("active", "terminated")
    claimed = classify_episode(
        context.task,
        context.limits,
        execution_status=b.status,
        assessment=a.assessment,
        decisions=1,
        sim_time=b.disposition.sim_time,
    )
    assert claimed.status == "active"  # what the forgery would make of a finished episode
    fields = substituted(
        b,
        lineage=dataclasses.replace(b.lineage, end_state_id=a.lineage.end_state_id),
        end_witness=run_a.witness,
        assessment=a.assessment,
        disposition=claimed,
        next_observation=run_a.observation,
    )
    with pytest.raises(ContinuationError, match="end witness is not the trace's endpoint") as e:
        LiveTransition(**fields)
    for field in ("env.timestep", "observation.joint_positions", "observation.objects"):
        assert field in str(e.value)
    forged = unchecked(**{**fields, "next_observation": a.next_observation})
    with pytest.raises(ContinuationError, match="end witness is not the trace's endpoint"):
        check_episode(context, (forged,))
    with pytest.raises(ContinuationError, match="end witness is not the trace's endpoint"):
        check_transition(context, forged)


def test_another_end_witness_alone_is_rejected(context, run_a, run_b) -> None:
    b = live(context, run_b)
    other = live(context, run_a).lineage.end_state_id
    with pytest.raises(ContinuationError, match="end witness is not the trace's endpoint"):
        LiveTransition(
            **substituted(
                b,
                lineage=dataclasses.replace(b.lineage, end_state_id=other),
                end_witness=run_a.witness,
                assessment=assess_continuation(dataclasses.replace(run_b.evidence, state_id=other)),
                next_observation=run_a.observation,
            )
        )


def test_another_executions_placements_are_rejected(context, run_a, run_b) -> None:
    """A's (self-consistent) evidence relabelled as B's boundary, B's witness kept."""
    b = live(context, run_b)
    relabelled = dataclasses.replace(run_a.evidence, state_id=b.lineage.end_state_id)
    with pytest.raises(ContinuationError, match="placements are not the trace's endpoint"):
        LiveTransition(**substituted(b, assessment=assess_continuation(relabelled)))


def _with_target(evidence_: BoundaryEvidence, **changes) -> BoundaryEvidence:
    placements = tuple(
        (n, dataclasses.replace(c, **changes) if n == "target" else c)
        for n, c in evidence_.placements
    )
    return dataclasses.replace(evidence_, placements=placements)


def _yawed(check, angle: float) -> dict:
    quaternion = np.zeros(4)
    mujoco.mju_mulQuat(quaternion, about((0, 0, 1), angle), np.array(check.quaternion))
    return oriented(quaternion)


@pytest.mark.parametrize(
    "changes",
    [
        lambda c: dict(position=c.position + np.array([0.0, 0.0, 1e-9])),
        lambda c: dict(position=c.position + np.array([1e-9, 0.0, 0.0])),
        lambda c: dict(linear_speed=c.linear_speed + 1e-6),
        lambda c: dict(angular_speed=c.angular_speed + 1e-6),
        lambda c: _yawed(c, 1e-6),
    ],
    ids=["height", "x", "linear-speed", "angular-speed", "orientation"],
)
def test_a_single_altered_endpoint_measurement_is_rejected(context, run_b, changes) -> None:
    altered = _with_target(run_b.evidence, **changes(run_b.evidence.block("target")))
    assert assess_continuation(altered).reasons == assess_continuation(run_b.evidence).reasons
    with pytest.raises(
        ContinuationError, match=r"placements are not the trace's endpoint: \['target'\]"
    ):
        live(context, run_b, assessment=assess_continuation(altered))


def test_a_substituted_endpoint_time_is_rejected(context, run_b) -> None:
    """The witness keeps time only inside its integration-state digest, so the trace's
    endpoint time is bound by the outcome's sim_time (and, in context, by root_time)."""
    trace = run_b.record.trace
    control = tuple(
        (n, np.frombuffer((a + np.eye(len(a))[-1] * 0.05).tobytes()) if n == "time" else a)
        for n, a in trace.control
    )
    fields = {f.name: getattr(trace, f.name) for f in dataclasses.fields(trace)}
    fields.pop("trace_id")
    moved = replay._new_trace(**{**fields, "control": control})
    with pytest.raises(ContinuationError, match="outcome.sim_time is not the trace's time span"):
        live(context, run_b, trace=moved)


def test_an_incomplete_execution_has_no_endpoint_binding(context, incomplete_run) -> None:
    """An incomplete trace may stop short of the state it left (an attempted step), so its
    end witness is a diagnostic: kept with its own id, never bound to the trace, never the
    source of an observation or of another decision."""
    record, witness = incomplete_run.record, incomplete_run.witness
    lineage = TransitionLineage(
        record.snapshot_id, record.state_id, 0, (), record.state_id, decision._state_id(witness)
    )
    made = invalid_live(record, lineage=lineage, end_witness=witness)
    assert made.disposition.status == "invalid" and not made.disposition.accepts_action
    assert made.end_witness is witness and made.lineage.end_state_id == decision._state_id(witness)


# --- R51-4: policy observations -------------------------------------------------------------


def _observation(obs, **changes) -> Observation:
    fields = {f.name: getattr(obs, f.name) for f in dataclasses.fields(Observation)}
    fields.update(changes)
    return Observation(**fields)


def _replace_object(obs, index, **changes) -> Observation:
    objects = list(obs.objects)
    objects[index] = dataclasses.replace(objects[index], **changes)
    return _observation(obs, objects=tuple(objects))


@pytest.mark.parametrize(
    "make, message",
    [
        (
            lambda o: _observation(o, objects=({"privileged_contacts": ("palm-target",)},)),
            "ObjectObservation",
        ),
        (lambda o: _observation(o, objects=list(o.objects)), "ObjectObservation"),
        (
            lambda o: _replace_object(o, 0, position=np.zeros(2)),
            r"position must be a float64 array of shape \(3,\)",
        ),
        (lambda o: _replace_object(o, 0, position=np.array([0.0, np.nan, 0.0])), "finite"),
        (lambda o: _replace_object(o, 0, yaw=float("inf")), "yaw"),
        (lambda o: _replace_object(o, 0, size=-o.objects[0].size), "size must be positive"),
        (lambda o: _replace_object(o, 1, name="target"), "repeat"),
        (lambda o: _observation(o, joint_positions=np.zeros(9)), "joint_positions"),
        (lambda o: _observation(o, goal_radius=0.0), "goal_radius"),
        (lambda o: _observation(o, eef_yaw="0"), "eef_yaw"),
        (lambda o: {"objects": o.objects}, "must be an Observation"),
    ],
    ids=[
        "dict",
        "list",
        "shape",
        "nan",
        "inf-yaw",
        "size",
        "duplicate",
        "joints",
        "radius",
        "str",
        "not-observation",
    ],
)
def test_a_malformed_observation_is_rejected(context, run_a, make, message) -> None:
    with pytest.raises(ContinuationError, match=message):
        live(context, run_a, next_observation=make(run_a.observation))


def test_an_observation_subclass_cannot_carry_privileged_fields(context, run_a) -> None:
    @dataclasses.dataclass(frozen=True)
    class LeakyObservation(Observation):
        contacts: tuple = ()

    @dataclasses.dataclass(frozen=True)
    class LeakyObject(ObjectObservation):
        contacts: tuple = ()

    obs = run_a.observation
    fields = {f.name: getattr(obs, f.name) for f in dataclasses.fields(Observation)}
    with pytest.raises(ContinuationError, match="must be an Observation"):
        live(context, run_a, next_observation=LeakyObservation(**fields, contacts=("palm",)))
    first = obs.objects[0]
    leaky = LeakyObject(**{f.name: getattr(first, f.name) for f in dataclasses.fields(first)})
    with pytest.raises(ContinuationError, match="ObjectObservation"):
        live(context, run_a, next_observation=_observation(obs, objects=(leaky, *obs.objects[1:])))


def test_a_stale_or_inconsistent_observation_is_rejected(
    context, run_a, run_b, root_observation
) -> None:
    obs = run_a.observation
    with pytest.raises(ContinuationError, match="not the end boundary's"):
        live(context, run_a, next_observation=root_observation)  # the decision's, not the end's
    with pytest.raises(ContinuationError, match="not the end boundary's"):
        live(context, run_a, next_observation=run_b.observation)
    swapped = _observation(obs, objects=obs.objects[::-1])
    with pytest.raises(ContinuationError, match="not the end boundary's|objects"):
        live(context, run_a, next_observation=swapped)
    renamed = _replace_object(_replace_object(obs, 0, name="x"), 1, name="y")
    with pytest.raises(ContinuationError, match="observed objects"):
        live(context, run_a, next_observation=renamed)
    nudged = _observation(obs, joint_positions=obs.joint_positions + 1e-12)
    with pytest.raises(ContinuationError, match="observation.joint_positions"):
        live(context, run_a, next_observation=nudged)


def test_the_stored_observation_is_an_immutable_copy(context, run_a) -> None:
    source = _observation(
        run_a.observation,
        objects=tuple(
            dataclasses.replace(o, position=o.position.copy()) for o in run_a.observation.objects
        ),
        joint_positions=run_a.observation.joint_positions.copy(),
    )
    made = live(context, run_a, next_observation=source)
    kept = made.next_observation
    assert kept is not source and kept.objects[0] is not source.objects[0]
    source.joint_positions[:] = 0.0
    source.objects[0].position[:] = 0.0
    assert np.array_equal(kept.joint_positions, run_a.observation.joint_positions)
    assert np.array_equal(kept.objects[0].position, run_a.observation.objects[0].position)
    for array in (kept.joint_positions, kept.objects[0].position, kept.goal_position):
        with pytest.raises(ValueError):
            array.setflags(write=True)
        with pytest.raises(ValueError):
            array[0] = 1.0
    made.validate()
    check_transition(context, made)


def test_an_active_episode_needs_the_observation(context, run_a) -> None:
    with pytest.raises(ContinuationError, match="needs an observation"):
        live(context, run_a, next_observation=None)
    with pytest.raises(ContinuationError, match="end witness"):
        live(context, run_a, end_witness=None)


# Future tests, for the stages that provide their inputs (not implemented in R5.1):
# - R5.3: a complete live episode (root restore, then consecutive live actions with no
#   reset between them), each LiveTransition built by the session and accepted by
#   check_episode; its trace starts at the previous trace's last row.
# - R5.3: a boundary changed between decisions (e.g. an extra settle) gives boundary_changed.
# - R5.2/R5.3: the collector records the end witness with the trace, binding the two.
# - R5.4: BoundaryEvidence built by the inspector agrees with pick_place's holding,
#   scene_problems and readiness_problems at the same endpoint (measured_evidence above
#   reads them; the inspector must not need them).
# - R5.4: simulator_error and nonfinite_state detected from MuJoCo warnings and the state.
# - R5.5: reconstruction by root restore and prefix replay reproduces each boundary id.


# --- Continuation is deterministic only: a perturbed R4 execution is refused ---------------
#
# LiveTransition.perturbation is the caller's declaration of the record's perturbation
# (record.perturbation, as live() and invalid_live() pass it). It has no default, and
# anything but None is refused before any other check. A false None is the caller-trust
# boundary: for a planar-only perturbation the detached evidence cannot show it.

REFUSED = "a perturbed execution cannot be continued"
PLANAR = (0.004, -0.003, 0.0)  # dx, dy (m), dyaw (rad)
YAW = (0.0, 0.0, 0.05)


@pytest.fixture(scope="module")
def perturbed_runs(denv, root, actions):
    """beside0 candidate B executed with a genuine planar-only and yaw-only perturbation."""
    return {
        name: run(denv, root, actions[1], perturbation=manual_perturbation(*offsets))
        for name, offsets in (("planar", PLANAR), ("yaw", YAW))
    }


def test_the_perturbation_declaration_has_no_default(context, run_b) -> None:
    (field,) = [f for f in dataclasses.fields(LiveTransition) if f.name == "perturbation"]
    assert field.default is dataclasses.MISSING
    assert field.default_factory is dataclasses.MISSING
    fields = substituted(live(context, run_b))
    del fields["perturbation"]
    with pytest.raises(TypeError, match="perturbation"):
        LiveTransition(**fields)
    assert live(context, run_b).perturbation is None  # declared, from the record


def test_a_genuine_planar_only_perturbed_execution_cannot_be_continued(
    context, perturbed_runs
) -> None:
    result = perturbed_runs["planar"]
    record = result.record
    assert record.perturbation.dyaw == 0.0 and (record.perturbation.dx, record.perturbation.dy)
    assert record.status in ("success", "failure", "abort")
    assert record.outcome.grasp_yaw == record.outcome.nominal_grasp_yaw  # no yaw to catch
    with pytest.raises(ContinuationError, match=REFUSED):
        live(context, result)
    # Only the restriction refuses it: declared falsely as unperturbed, the same detached
    # evidence passes every other local and contextual check (the caller-trust boundary).
    falsely = live(context, result, perturbation=None)
    check_transition(context, falsely)
    check_episode(context, (falsely,))


def test_a_genuine_yaw_perturbed_execution_is_refused_declared_or_not(
    context, perturbed_runs
) -> None:
    result = perturbed_runs["yaw"]
    assert result.record.outcome.grasp_yaw != result.record.outcome.nominal_grasp_yaw
    with pytest.raises(ContinuationError, match=REFUSED):
        live(context, result)
    with pytest.raises(ContinuationError, match="grasp yaw"):
        live(context, result, perturbation=None)  # a false None contradicts the grasp yaw


@pytest.mark.parametrize(
    "perturbation",
    [
        zero_perturbation(),
        manual_perturbation(-0.0, -0.0, -0.0),
        manual_perturbation(*PLANAR),
        manual_perturbation(*YAW),
        sample_perturbation(0.004, 0.0, ("tests", "continuation", "0")),
        sample_perturbation(0.0, 0.0, ("tests", "continuation", "1")),
        "deterministic",
    ],
    ids=["zero", "signed_zero", "planar", "yaw", "sampled_planar", "sampled_zero", "not_one"],
)
def test_any_declared_perturbation_is_refused_whatever_its_offsets(
    context, run_b, perturbation
) -> None:
    """Lightweight: B's genuine unperturbed evidence with a declared perturbation, refused
    at construction and, past it (the deliberate bypass), by check_transition."""
    good = live(context, run_b)
    check_transition(context, good)
    with pytest.raises(ContinuationError, match=REFUSED):
        LiveTransition(**substituted(good, perturbation=perturbation))
    with pytest.raises(ContinuationError, match=REFUSED):
        check_transition(context, unchecked(**substituted(good, perturbation=perturbation)))


def test_a_perturbed_incomplete_execution_is_refused(denv, root, actions) -> None:
    strict = make_evaluation(tolerances=PlacementTolerances(max_support_gap=1e-15))
    with pytest.raises(ExecutionFailed) as caught:
        execute_from_snapshot(
            denv, root, actions[1], strict, perturbation=manual_perturbation(*PLANAR)
        )
    record = caught.value.record
    assert record.status == "incomplete" and record.perturbation is not None
    with pytest.raises(ContinuationError, match=REFUSED):
        invalid_live(record)
    assert invalid_live(record, perturbation=None).disposition.status == "invalid"
