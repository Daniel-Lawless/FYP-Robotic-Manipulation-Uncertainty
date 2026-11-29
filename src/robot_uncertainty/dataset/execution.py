from __future__ import annotations

import dataclasses
import math
import time
from dataclasses import dataclass, field

import numpy as np

from robot_uncertainty.dataset.config import (
    evaluation_from_config,
    scene_config,
)
from robot_uncertainty.dataset.evidence import (
    record_summary,
    summary_problems,
    witness_mismatches,
)
from robot_uncertainty.dataset.files import DatasetError, IntegrityError, dumps
from robot_uncertainty.dataset.observations import (
    PreActionAction,
    PreActionObservation,
    differences,
    flat42,
    from_observation,
    resolved_heading,
)
from robot_uncertainty.dataset.planning import audit_selected, example_id_for, layout_placements
from robot_uncertainty.sim import decision, replay
from robot_uncertainty.sim.actions import GraspAction, grasp_candidates, legacy_equivalent
from robot_uncertainty.sim.actions import wrap_angle as _wrap
from robot_uncertainty.sim.tabletop import hand_footprint_half_extent

TARGET = "target"
TECHNICAL = (replay.ExecutionFailed, replay.IncompleteTrace)
# R3/R4 errors that mean the decision contract itself broke (spec 6.1): fatal, not technical.
FATAL_RUNNER_ERRORS = (
    decision.DecisionMismatch,
    decision.InadmissibleDecision,
    decision.SnapshotError,
    decision.IncompatibleEnvironment,
    replay.ReplayError,
    TypeError,
)


def f8_bytes(value) -> bytes:
    return np.asarray(value, dtype="<f8").tobytes()


# --- execution identities (stored once per identity_id; see storage) ------------------------


def identity_json(identity: replay.ExecutionIdentity) -> dict:
    def plain(value):
        if type(value) is tuple:
            return [plain(v) for v in value]
        return value

    return {f.name: plain(getattr(identity, f.name)) for f in dataclasses.fields(identity)}


def identity_from_json(value: dict) -> replay.ExecutionIdentity:
    """Rebuild an ExecutionIdentity; its own validate() recomputes implementation_id and
    identity_id, so an altered record cannot keep its ids."""

    def tuples(v):
        return tuple(tuples(x) for x in v) if type(v) is list else v

    names = {f.name for f in dataclasses.fields(replay.ExecutionIdentity)}
    if type(value) is not dict or set(value) != names:
        raise IntegrityError("an identity record has the wrong fields")
    try:
        return replay.ExecutionIdentity(**{k: tuples(v) for k, v in value.items()})
    except (ValueError, TypeError) as error:
        raise IntegrityError(f"an identity record is invalid: {error}") from error


# --- the action rows ------------------------------------------------------------------------


def action_rows(pre: PreActionObservation, root_id: str, target: str = TARGET) -> list[dict]:
    """Both candidates of the target, computed only from the stored pre-action record
    (grasp_candidates and legacy_equivalent read name/yaw and the gripper yaw)."""
    candidates = grasp_candidates(pre.object(target))
    baseline = legacy_equivalent(candidates, pre.eef_yaw)
    rows = []
    for slot, c in enumerate(candidates):
        action = PreActionAction(target, "top", c.closing_heading)
        executed = resolved_heading(pre, action)
        spec = replay.make_action_spec(target=target, grasp=c)
        rows.append(
            {
                "slot": slot,
                "example_id": example_id_for(root_id, slot),
                "action": action_spec_json(spec),
                "action_id": spec.action_id,
                "approach": "top",
                "closing_heading": c.closing_heading,
                "executed_heading": executed,
                "wrist_turn": executed - pre.eef_yaw,
                "legacy_turn": _wrap(c.closing_heading - pre.eef_yaw, math.pi),
                "is_baseline": c is baseline,
            }
        )
    return rows


def action_spec_json(spec: replay.ReplayAction) -> dict:
    return {
        "version": spec.version,
        "target": spec.target,
        "grasp_mode": spec.grasp_mode,
        "closing_heading": spec.closing_heading,
        "placement_mode": spec.placement_mode,
        "place_at": None if spec.place_at is None else list(spec.place_at),
        "params": [[n, v] for n, v in spec.params],
        "action_id": spec.action_id,
    }


def spec_for(row: dict) -> replay.ReplayAction:
    return replay.make_action_spec(
        target=row["action"]["target"],
        grasp=GraspAction(row["action"]["target"], row["closing_heading"]),
    )


def legacy_tie(rows: list[dict]) -> bool:
    return abs(rows[0]["legacy_turn"]) == abs(rows[1]["legacy_turn"])


def pre_action(row: dict) -> PreActionAction:
    return PreActionAction(row["action"]["target"], row["approach"], row["closing_heading"])


# --- outcome extraction ---------------------------------------------------------------------


def _codec_checked(record: replay.ReplayRecord) -> bytes:
    """encode, decode, re-encode byte-identically, and the same extracted fields."""
    payload = replay.encode_replay(record)
    decoded = replay.decode_replay(payload)
    if replay.encode_replay(decoded) != payload:
        raise IntegrityError(f"{record.record_id}: the record does not round-trip its encoding")
    if dumps(record_summary(decoded)) != dumps(record_summary(record)):
        raise IntegrityError(f"{record.record_id}: extracted fields change through the codec")
    return payload


@dataclass
class RootResult:
    """One processed root, entirely in memory until storage commits it (schema 5.1)."""

    root: dict
    snapshot: bytes | None = None
    pre: PreActionObservation | None = None
    flat: list[np.ndarray] = field(default_factory=list)
    audit: dict[int, bytes] = field(default_factory=dict)
    timing: dict = field(default_factory=dict)
    identities: dict[str, replay.ExecutionIdentity] = field(default_factory=dict)


def base_root_json(config: dict, planned: dict, quota_slot: str) -> dict:
    return {
        "config_id": config["config_id"],
        "root_id": planned["root_id"],
        "family_id": planned["family_id"],
        "component": planned["component"],
        "band": planned["band"],
        "split": planned["split"],
        "slot_role": planned["slot_role"],
        "quota_slot": quota_slot,
        "layout": planned["layout"],
        "constructor_poses": planned["constructor_poses"],
        "constructor_digest": planned["constructor_digest"],
        "separation": planned["separation"],
        "admitted": None,
        "inadmissible": [],
        "snapshot_id": None,
        "state_id": None,
        "compatibility_id": None,
        "actions": [],
        "legacy_tie": None,
        "outcomes": [],
        "pair_status": None,
    }


def pair_status(outcomes: list[dict]) -> str:
    technical = [f"a{o['slot']}={o['technical_cause']}" for o in outcomes if o["y"] is None]
    return "complete" if not technical else "incomplete:" + ",".join(technical)


class Session:
    """One generator process's environment and identity (schema 7.1). Every root is built
    by R3's prepare_decision and every action run by R4's execute_from_snapshot."""

    def __init__(self, config: dict, *, diagnostic: bool = False) -> None:
        self.config = config
        self.diagnostic = diagnostic
        self.scene = scene_config(config["scene"])
        self.evaluation = evaluation_from_config(config)
        self.env = decision.make_decision_env(self.scene, seed=0)
        self.identity: replay.ExecutionIdentity | None = None
        self._hand_checked = False

    def close(self) -> None:
        self.env.close()

    @property
    def implementation_id(self) -> str:
        if self.identity is None:
            raise DatasetError("the session identity has not been established")
        return self.identity.implementation_id

    def _poses(self, planned: dict) -> dict[str, np.ndarray]:
        poses = decision.layout_object_poses(self.scene, layout_placements(planned["layout"]))
        for name, values in planned["constructor_poses"].items():
            if f8_bytes(values) != f8_bytes(poses[name]):
                raise IntegrityError(f"{planned['root_id']}: constructor poses differ from plan")
        return poses

    def bootstrap(self, planned_roots: list[dict]) -> replay.ExecutionIdentity:
        """schema 7.1: construct planned roots in plan order (no execution) until one is
        admitted, then take the R4 identity for its compatibility id."""
        for planned in planned_roots:
            try:
                snapshot = decision.prepare_decision(
                    self.env,
                    object_poses=self._poses(planned),
                    lineage=decision.DecisionLineage(label=planned["root_id"]),
                )
            except decision.InadmissibleDecision:
                continue
            self.identity = replay.execution_identity(snapshot.compatibility_id)
            if self.identity.status != "clean" and not self.diagnostic:
                raise DatasetError(
                    f"the implementation identity is {self.identity.status!r} "
                    f"({'; '.join(self.identity.problems)}); use --diagnostic"
                )
            return self.identity
        raise DatasetError("no planned root is admitted; the session has no identity")

    def _base_pose(self) -> tuple[np.ndarray, np.ndarray]:
        body = self.env.robots[0].robot_model.root_body
        return (
            np.array(self.env.sim.data.get_body_xpos(body), dtype=np.float64),
            np.array(self.env.sim.data.get_body_xmat(body), dtype=np.float64).reshape(3, 3),
        )

    def process(self, planned: dict, quota_slot: str) -> RootResult:
        """spec 6: construct, observe, verify, compute every pre-action quantity, then run
        each action through R4 with its own restoration. Fatal errors raise; nothing is
        persisted here."""
        if self.identity is None:
            raise DatasetError("bootstrap the session before processing roots")
        config, root_id = self.config, planned["root_id"]
        root = base_root_json(config, planned, quota_slot)
        result = RootResult(root=root)
        result.identities[self.identity.identity_id] = self.identity
        started = time.perf_counter()
        try:
            snapshot = decision.prepare_decision(
                self.env,
                object_poses=self._poses(planned),
                lineage=decision.DecisionLineage(label=root_id),
            )
        except decision.InadmissibleDecision as error:
            root["admitted"], root["inadmissible"] = False, list(error.problems)
            result.timing = {"construction_seconds": time.perf_counter() - started, "slots": []}
            return result
        obs = self.env.observe()
        base = self._base_pose()
        pre = from_observation(obs, *base, config["task"])
        try:
            restored = decision.restore_decision(self.env, snapshot)
        except (decision.DecisionMismatch, decision.InadmissibleDecision) as error:
            message = f"{root_id}: restoring the new decision failed: {error}"
            raise IntegrityError(message) from error
        again = from_observation(restored, *self._base_pose(), config["task"])
        changed = differences(pre, again)
        if changed:
            raise IntegrityError(f"{root_id}: the restored observation differs in {changed}")
        names = [b.name for b in self.scene.blocks]
        unwitnessed = witness_mismatches(pre, snapshot.witness, names)
        if unwitnessed:
            raise IntegrityError(
                f"{root_id}: the observation disagrees with the R3 witness in {unwitnessed}"
            )
        if self.identity.compatibility_id != snapshot.compatibility_id:
            raise IntegrityError(f"{root_id}: the session identity is for another environment")
        if not self._hand_checked:
            measured = hand_footprint_half_extent(self.env)
            if f8_bytes(measured) != f8_bytes(config["hand_half_extent"]):
                raise IntegrityError(
                    f"hand half-extent {measured} differs from {config['hand_half_extent']}"
                )
            self._hand_checked = True
        construction = time.perf_counter() - started
        rows = action_rows(pre, root_id)
        template = config["action_template"]
        for row in rows:
            if (
                row["action"]["params"] != template["params"]
                or row["action"]["placement_mode"] != (template["placement_mode"])
            ):
                raise IntegrityError("make_action_spec no longer gives the configured action")
        result.flat = [flat42(pre, pre_action(row)) for row in rows]  # before any execution
        root.update(
            admitted=True,
            snapshot_id=snapshot.snapshot_id,
            state_id=snapshot.state_id,
            compatibility_id=snapshot.compatibility_id,
            actions=rows,
            legacy_tie=legacy_tie(rows),
        )
        result.snapshot = decision.encode_snapshot(snapshot)
        result.pre = pre
        slots = []
        for row in rows:
            outcome, payload, seconds, identity = self._execute(snapshot, row)
            root["outcomes"].append(outcome)
            if payload is not None:
                result.audit[row["slot"]] = payload
            if identity is not None:
                result.identities[identity.identity_id] = identity
            slots.append(seconds)
        root["pair_status"] = pair_status(root["outcomes"])
        for outcome in root["outcomes"]:  # the same contract the checks apply to stored data
            problems = summary_problems(outcome, outcome["slot"])
            if problems:
                raise IntegrityError(f"{outcome['example_id']}: {problems}")
        result.timing = {"construction_seconds": construction, "slots": slots}
        return result

    def _execute(self, snapshot, row: dict):
        """(outcome, retained record bytes or None, timing, the record's identity or None)."""
        config = self.config
        spec = spec_for(row)
        if spec.action_id != row["action_id"]:
            raise IntegrityError(f"{row['example_id']}: the action spec changed")
        example_id = row["example_id"]
        outcome = {
            "slot": row["slot"],
            "example_id": example_id,
            "technical_cause": "",
            "error": "",
        }
        began = time.perf_counter()
        record, technical = None, None
        try:
            record = replay.execute_from_snapshot(self.env, snapshot, spec, self.evaluation)
        except TECHNICAL as error:
            technical = error
            record = error.record
        except FATAL_RUNNER_ERRORS as error:
            raise IntegrityError(f"{example_id}: {type(error).__name__}: {error}") from error
        measured = time.perf_counter() - began
        if record is not None:
            self._check_record(snapshot, spec, record, example_id, complete=technical is None)
        codec_started = time.perf_counter()
        payload = None if record is None else _codec_checked(record)
        codec = time.perf_counter() - codec_started
        if technical is None:
            outcome.update(status=record.status, y=record.outcome.y, **record_summary(record))
            executed = row["executed_heading"]
            if f8_bytes(record.outcome.grasp_yaw) != f8_bytes(executed):
                raise IntegrityError(
                    f"{example_id}: executed grasp yaw {record.outcome.grasp_yaw!r} is not the "
                    f"pre-action resolved heading {executed!r}"
                )
        else:
            cause = (
                "execution_failed"
                if isinstance(technical, replay.ExecutionFailed)
                else "incomplete_trace"
            )
            fields = (
                record_summary(record)
                if record is not None
                else {
                    "record_id": None,
                    "outcome_id": None,
                    "final_state_id": None,
                    "failure_stage": "",
                    "flags": [],
                    "abort": "",
                    "grasp_yaw": None,
                    "control_steps": None,
                    "sim_time": None,
                    "implementation_id": self.identity.implementation_id,
                    "identity_id": self.identity.identity_id,
                    "identity_status": self.identity.status,
                    "identity_source": "session",
                }
            )
            outcome.update(
                status="technical", y=None, technical_cause=cause, error=str(technical), **fields
            )
        keep = record is not None and (technical is not None or audit_selected(config, example_id))
        outcome["audit"] = f"audit/a{row['slot']}.replay" if keep else None
        seconds = {"execution_seconds": measured, "codec_seconds": codec}
        if record is not None:
            seconds["record_execution_seconds"] = dict(record.metadata).get("execution_seconds")
        identity = None if record is None else record.identity
        return outcome, (payload if keep else None), seconds, identity

    def _check_record(self, snapshot, spec, record, example_id: str, complete: bool) -> None:
        problems = []
        if (record.snapshot_id, record.state_id, record.compatibility_id) != (
            snapshot.snapshot_id,
            snapshot.state_id,
            snapshot.compatibility_id,
        ):
            problems.append("decision ids")
        if record.action.action_id != spec.action_id:
            problems.append("action_id")
        if record.evaluation.evaluation_id != self.evaluation.evaluation_id:
            problems.append("evaluation_id")
        if record.identity.compatibility_id != snapshot.compatibility_id:
            problems.append("identity compatibility_id")
        if record.identity.implementation_id != self.identity.implementation_id:
            problems.append("implementation_id (the sources changed during the session)")
        if record.identity.status != "clean" and not self.diagnostic:
            problems.append(f"identity status {record.identity.status}")
        if complete and (
            record.status not in ("success", "failure", "abort") or record.outcome is None
        ):
            problems.append(f"status {record.status}")
        if not complete and record.status != "incomplete":
            problems.append(f"a technical execution carried a {record.status} record")
        if problems:
            raise IntegrityError(
                f"{example_id}: the record disagrees with its execution: " + ", ".join(problems)
            )
