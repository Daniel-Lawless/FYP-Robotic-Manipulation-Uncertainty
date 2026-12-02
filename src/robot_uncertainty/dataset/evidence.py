from __future__ import annotations

import math

import numpy as np

from robot_uncertainty.dataset.files import IntegrityError, is_hex64
from robot_uncertainty.dataset.observations import PreActionObservation
from robot_uncertainty.sim import decision, replay
from robot_uncertainty.sim.outcome import FLAGS, STAGES

# The links between a root's stored pre-action record and the R3/R4 evidence it came from.
# Used by the producer (execution.Session) before anything is persisted, and by the semantic
# checks (checks.check_root) on persisted bytes at assembly and validation. None of it is
# visible to a feature projection.

WITNESSED_OBSERVATION = (
    "observation.objects",
    "observation.goal",
    "observation.eef",
    "observation.joint_positions",
)


def witnessed_values(pre: PreActionObservation, names: list[str]) -> dict[str, np.ndarray]:
    """The four observation projections R3's read_witness records, built exactly as it
    builds them, with objects matched by name and put back in configuration order (storage
    order is not semantic)."""
    stored = {o.name: o for o in pre.objects}
    if sorted(stored) != sorted(names):
        raise IntegrityError(f"the observed objects {sorted(stored)} are not {sorted(names)}")
    rows = [[*o.position, o.yaw, *o.size] for o in (stored[n] for n in names)]
    return {
        "observation.objects": np.array(rows, dtype=np.float64).reshape(len(rows), 7),
        "observation.goal": np.array([*pre.goal_position, pre.goal_radius], dtype=np.float64),
        "observation.eef": np.array(
            [*pre.eef_position, pre.eef_yaw, pre.gripper_width], dtype=np.float64
        ),
        "observation.joint_positions": np.array(pre.joint_positions, dtype=np.float64),
    }


def witness_mismatches(pre: PreActionObservation, witness, names: list[str]) -> list[str]:
    """The witnessed observation fields whose (dtype, shape, digest) differ from the R3
    snapshot's, in R3's own encoding (exact float64 bits, signed zeros included)."""
    fields = {f.name: f for f in witness.fields}
    out = []
    for name, value in witnessed_values(pre, names).items():
        found = (
            value.dtype.newbyteorder("<").str,
            tuple(int(n) for n in value.shape),
            decision._digest(value),
        )
        expected = fields[name]
        if found != (expected.dtype, expected.shape, expected.digest):
            out.append(name)
    return out


# --- outcome summaries ------------------------------------------------------------------------

SUMMARY_FIELDS = (
    "record_id",
    "outcome_id",
    "final_state_id",
    "failure_stage",
    "flags",
    "abort",
    "grasp_yaw",
    "control_steps",
    "sim_time",
    "implementation_id",
    "identity_id",
    "identity_status",
    "identity_source",
)
LABELLED = {"success": 1, "failure": 0, "abort": 0}
TECHNICAL_CAUSES = ("execution_failed", "incomplete_trace")
FLAG_ORDER = tuple(FLAGS)
EMPTY_GRIP = "grasp failed: the gripper closed on nothing"


def require_unperturbed(record: replay.ReplayRecord) -> None:
    """Datasets hold deterministic executions only: a record with any perturbation
    (record.perturbation not None, whatever its law or offsets, explicit zero included) is
    refused. The producer executes with none; this refuses one that enters otherwise.
    Stochastic executions are not dataset evidence (Stage A uses R4 directly)."""
    if record.perturbation is not None:
        raise IntegrityError(
            f"record {record.record_id}: a perturbed execution (perturbation "
            f"{getattr(record.perturbation, 'perturbation_id', None)}) is not deterministic "
            "dataset evidence; stochastic executions are unsupported"
        )


def record_summary(record: replay.ReplayRecord) -> dict:
    """The one extraction of a complete or incomplete R4 record into outcome fields
    (schema 5.4); the producer stores it and the checks compare retained records with it.
    Every record entering a dataset passes here (the producer's outcome fields and codec
    check, the validator's record_problems), so it is where require_unperturbed refuses a
    perturbed execution."""
    require_unperturbed(record)
    o = record.outcome
    return {
        "record_id": record.record_id,
        "outcome_id": None if o is None else o.outcome_id,
        "final_state_id": record.final_state_id,
        "failure_stage": "" if o is None else o.failure_stage,
        "flags": [] if o is None else [name for name, _ in o.flags],
        "abort": "" if o is None else o.abort,
        "grasp_yaw": None if o is None else o.grasp_yaw,
        "control_steps": None if o is None else o.control_steps,
        "sim_time": None if o is None else o.sim_time,
        "implementation_id": record.identity.implementation_id,
        "identity_id": record.identity.identity_id,
        "identity_status": record.identity.status,
        "identity_source": "record",
    }


def _finite(value) -> bool:
    return type(value) is float and math.isfinite(value)


def summary_problems(o: dict, slot: int) -> list[str]:
    """What is wrong with one outcome summary on its own: types, ranges, permitted
    diagnostics and the label/status/null-field relationships. Needs no retained record."""
    p = []
    for key in ("implementation_id", "identity_id"):
        if not is_hex64(o.get(key)):
            p.append(f"{key} is not a digest")
    if o.get("identity_status") not in replay.IDENTITY_STATUSES:
        p.append("identity_status is not an R4 status")
    if type(o.get("error")) is not str or type(o.get("technical_cause")) is not str:
        p.append("error and technical_cause must be strings")
    status = o.get("status")
    if status in LABELLED:
        if type(o["y"]) is not int or o["y"] != LABELLED[status]:
            p.append(f"y {o['y']!r} is not the label of status {status}")
        if o["technical_cause"] or o["error"]:
            p.append("a labelled outcome has a technical cause or error")
        for key in ("record_id", "outcome_id", "final_state_id"):
            if not is_hex64(o[key]):
                p.append(f"a labelled outcome needs a digest {key}")
        if o["identity_source"] != "record":
            p.append("a labelled outcome's identity must come from its record")
        flags = o["flags"]
        if type(flags) is not list or not all(type(f) is str for f in flags):
            p.append("flags must be a list of names")
        elif any(f not in FLAG_ORDER for f in flags) or flags != sorted(
            set(flags), key=FLAG_ORDER.index
        ):
            p.append(f"flags {flags} are not known, unique R4 flags in FLAGS order")
        else:
            failed = {FLAGS[f] for f in flags} - {""}
            stage = next((s for s in STAGES if s in failed), "")
            if o["failure_stage"] != stage:
                p.append(f"failure_stage {o['failure_stage']!r} is not the flags' {stage!r}")
        if (o["failure_stage"] == "") != (o["y"] == 1):
            p.append("failure_stage disagrees with y")
        abort = o["abort"]
        if type(abort) is not str or (status == "abort") != (abort != ""):
            p.append("abort disagrees with the status")
        elif abort and not (abort.startswith("timeout in ") or abort == EMPTY_GRIP):
            p.append(f"abort {abort!r} is not an R4 abort cause")
        if not _finite(o["grasp_yaw"]):
            p.append("grasp_yaw must be a finite float")
        if type(o["control_steps"]) is not int or o["control_steps"] < 0:
            p.append("control_steps must be a non-negative int")
        if not _finite(o["sim_time"]) or o["sim_time"] < 0.0:
            p.append("sim_time must be a finite non-negative float")
    elif status == "technical":
        if o["y"] is not None:
            p.append("a technical outcome has no label")
        if o["technical_cause"] not in TECHNICAL_CAUSES or not o["error"]:
            p.append("a technical outcome needs a known cause and an error")
        for key in ("outcome_id", "grasp_yaw", "control_steps", "sim_time"):
            if o[key] is not None:
                p.append(f"a technical outcome has {key}")
        if o["failure_stage"] != "" or o["flags"] != [] or o["abort"] != "":
            p.append("a technical outcome has labelled-outcome diagnostics")
        if o["record_id"] is None:
            if o["final_state_id"] is not None or o["identity_source"] != "session":
                p.append("without a record: no final state, and the session's identity")
            if o["audit"] is not None:
                p.append("without a record nothing can be retained")
        else:
            if not is_hex64(o["record_id"]) or o["identity_source"] != "record":
                p.append("a partial record needs a digest id and its own identity")
            if o["final_state_id"] is not None and not is_hex64(o["final_state_id"]):
                p.append("final_state_id must be a digest or null")
            if o["audit"] != f"audit/a{slot}.replay":
                p.append("a partial record is always retained")
    else:
        p.append(f"unknown status {status!r}")
    return p


def record_problems(o: dict, record: replay.ReplayRecord) -> list[str]:
    """Contradictions between a summary and its retained record: every extracted field, the
    status and the label."""
    p = []
    summary = record_summary(record)
    for key in SUMMARY_FIELDS:
        if decision._encode(summary[key]) != decision._encode(o[key]):
            p.append(f"{key}: stored {o[key]!r}, retained record {summary[key]!r}")
    if record.status == "incomplete":
        if o["status"] != "technical":
            p.append(f"status {o['status']} for an incomplete record")
    elif o["status"] != record.status or o["y"] != record.outcome.y:
        p.append(
            f"status/y {o['status']}/{o['y']} for a {record.status} record "
            f"with y {record.outcome.y}"
        )
    return p
