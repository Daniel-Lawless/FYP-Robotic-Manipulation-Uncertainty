import copy

import pytest

from robot_uncertainty.dataset.evidence import summary_problems

H = "ab" * 32


def labelled(**changes):
    o = {
        "slot": 0,
        "example_id": "r/a0",
        "status": "success",
        "y": 1,
        "technical_cause": "",
        "error": "",
        "failure_stage": "",
        "flags": [],
        "abort": "",
        "grasp_yaw": 0.25,
        "control_steps": 180,
        "sim_time": 9.0,
        "record_id": H,
        "outcome_id": H,
        "final_state_id": H,
        "implementation_id": H,
        "identity_id": H,
        "identity_status": "modified",
        "identity_source": "record",
        "audit": None,
    }
    o.update(changes)
    return o


def technical(with_record: bool, **changes):
    o = labelled(
        status="technical",
        y=None,
        technical_cause="execution_failed",
        error="execution raised RuntimeError: injected",
        outcome_id=None,
        grasp_yaw=None,
        control_steps=None,
        sim_time=None,
    )
    if with_record:
        o.update(final_state_id=None, audit="audit/a0.replay")
    else:
        o.update(record_id=None, final_state_id=None, identity_source="session")
    o.update(changes)
    return o


VALID = {
    "success": labelled(),
    "success with a non-deciding flag": labelled(
        flags=["collision_object", "unresolved_pose", "unsettled", "com_outside_base"]
    ),
    "placement failure": labelled(
        status="failure", y=0, failure_stage="placement", flags=["placement_failure"]
    ),
    "earliest stage wins": labelled(
        status="failure", y=0, failure_stage="transport", flags=["dropped", "toppled"]
    ),
    "descend abort": labelled(
        status="abort",
        y=0,
        failure_stage="grasp",
        flags=["grasp_miss", "grasp_timeout"],
        abort="timeout in descend",
    ),
    "empty-grip abort": labelled(
        status="abort",
        y=0,
        failure_stage="grasp",
        flags=["grasp_miss"],
        abort="grasp failed: the gripper closed on nothing",
    ),
    "technical with a partial record": technical(True),
    "technical with a final state": technical(True, final_state_id=H),
    "technical without a record": technical(False),
}


@pytest.mark.parametrize("name", sorted(VALID))
def test_legitimate_summaries_pass(name):
    assert summary_problems(copy.deepcopy(VALID[name]), 0) == []


INVALID = {
    "y contradicts status": labelled(y=0),
    "bool label": labelled(y=True),
    "failure labelled success": labelled(status="failure"),
    "unknown flag": labelled(flags=["invented_failure"]),
    "repeated flag": labelled(flags=["tilted", "tilted"]),
    "flags out of order": labelled(flags=["tilted", "collision_object"]),
    "deciding flag on a success": labelled(flags=["placement_failure"]),
    "stage not the flags'": labelled(
        status="failure", y=0, failure_stage="scene", flags=["placement_failure"]
    ),
    "abort without abort status": labelled(abort="timeout in descend"),
    "abort status without cause": labelled(
        status="abort", y=0, failure_stage="grasp", flags=["grasp_miss"]
    ),
    "invented abort cause": labelled(
        status="abort",
        y=0,
        failure_stage="grasp",
        flags=["grasp_miss"],
        abort="the robot was tired",
    ),
    "negative steps": labelled(control_steps=-7),
    "float steps": labelled(control_steps=180.0),
    "negative time": labelled(sim_time=-1.0),
    "non-finite yaw": labelled(grasp_yaw=float("inf")),
    "non-digest outcome id": labelled(outcome_id="0"),
    "missing final state": labelled(final_state_id=None),
    "session identity on a label": labelled(identity_source="session"),
    "unknown identity status": labelled(identity_status="pristine"),
    "error on a label": labelled(error="boom"),
    "technical with a label": technical(True, y=0),
    "technical with an outcome id": technical(True, outcome_id=H),
    "technical with steps": technical(True, control_steps=3),
    "technical with flags": technical(True, flags=["grasp_miss"]),
    "technical without cause": technical(True, technical_cause=""),
    "technical unknown cause": technical(True, technical_cause="cosmic_ray"),
    "technical without error": technical(True, error=""),
    "partial record not retained": technical(True, audit=None),
    "partial record with session identity": technical(True, identity_source="session"),
    "no record but a final state": technical(False, final_state_id=H),
    "no record but record identity": technical(False, identity_source="record"),
    "no record but retained": technical(False, audit="audit/a0.replay"),
    "unknown status": labelled(status="skipped"),
    # Outcome rules 2: a tilted or leaning block fails the scene.
    "success with a tilted block": labelled(flags=["collision_object", "tilted"]),
    "success with a leaning block": labelled(flags=["leaning"]),
}


@pytest.mark.parametrize("name", sorted(INVALID))
def test_each_contradictory_summary_is_rejected(name):
    assert summary_problems(copy.deepcopy(INVALID[name]), 0) != []


# --- Datasets hold deterministic executions only ---------------------------------------------
#
# record_summary is the one extraction every dataset record passes through (producer and
# checks); it refuses any perturbed record, whatever its law or offsets. Real records are
# exercised end to end in tests/sim/test_dataset_execution.py; here the refusal is shown
# for each kind of perturbation on a stand-in that has no other field to fail on.

from types import SimpleNamespace  # noqa: E402

from robot_uncertainty.dataset.evidence import record_summary  # noqa: E402
from robot_uncertainty.dataset.files import IntegrityError  # noqa: E402
from robot_uncertainty.sim.perturbation import (  # noqa: E402
    manual_perturbation,
    sample_perturbation,
    zero_perturbation,
)

PERTURBATIONS = {
    "planar": manual_perturbation(0.004, -0.003, 0.0),
    "yaw": manual_perturbation(0.0, 0.0, 0.05),
    "zero": zero_perturbation(),
    "signed_zero": manual_perturbation(-0.0, -0.0, -0.0),
    "sampled_planar": sample_perturbation(0.002, 0.0, ("tests", "dataset", "0")),
    "sampled_zero_scales": sample_perturbation(0.0, 0.0, ("tests", "dataset", "1")),
}


def test_a_sampled_planar_perturbation_keeps_the_nominal_heading():
    p = PERTURBATIONS["sampled_planar"]
    assert p.law != "manual" and p.dyaw == 0.0 and (p.dx, p.dy) != (0.0, 0.0)


@pytest.mark.parametrize("name", sorted(PERTURBATIONS))
def test_every_perturbed_record_is_refused_whatever_its_offsets(name):
    stand_in = SimpleNamespace(record_id="r" * 64, perturbation=PERTURBATIONS[name])
    with pytest.raises(IntegrityError, match="perturbed execution .* stochastic executions"):
        record_summary(stand_in)
