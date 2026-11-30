from __future__ import annotations

from pathlib import Path

from robot_uncertainty.dataset.evidence import (
    LABELLED,
    record_problems,
    summary_problems,
    witness_mismatches,
)
from robot_uncertainty.dataset.execution import (
    action_rows,
    f8_bytes,
    identity_from_json,
    legacy_tie,
    pair_status,
    pre_action,
)
from robot_uncertainty.dataset.files import (
    IntegrityError,
    dumps,
    is_hex64,
    load_npz,
    loads,
    read_bytes,
)
from robot_uncertainty.dataset.observations import (
    FLAT42_NAMES,
    flat42,
    flat42_arrays,
    from_arrays,
)
from robot_uncertainty.dataset.planning import audit_selected, example_id_for
from robot_uncertainty.sim import decision, replay

ROOT_KEYS = (
    "config_id",
    "root_id",
    "family_id",
    "component",
    "band",
    "split",
    "slot_role",
    "quota_slot",
    "layout",
    "constructor_poses",
    "constructor_digest",
    "separation",
    "admitted",
    "inadmissible",
    "snapshot_id",
    "state_id",
    "compatibility_id",
    "actions",
    "legacy_tie",
    "outcomes",
    "pair_status",
)
PLANNED_FIELDS = (
    "root_id",
    "family_id",
    "component",
    "band",
    "split",
    "slot_role",
    "layout",
    "constructor_poses",
    "constructor_digest",
    "separation",
)
OUTCOME_KEYS = (
    "slot",
    "example_id",
    "status",
    "y",
    "technical_cause",
    "error",
    "failure_stage",
    "flags",
    "abort",
    "grasp_yaw",
    "control_steps",
    "sim_time",
    "record_id",
    "outcome_id",
    "final_state_id",
    "implementation_id",
    "identity_id",
    "identity_status",
    "identity_source",
    "audit",
)


def fail(root_id: str, message: str):
    raise IntegrityError(f"{root_id}: {message}")


def load_identity(out: Path, identity_id: str) -> replay.ExecutionIdentity:
    if not is_hex64(identity_id):
        raise IntegrityError(f"bad identity id {identity_id!r}")
    path = Path(out) / "identities" / f"{identity_id}.json"
    try:
        identity = identity_from_json(loads(read_bytes(path)))
    except (OSError, ValueError) as error:
        raise IntegrityError(f"identity {identity_id}: {error}") from error
    if identity.identity_id != identity_id:
        raise IntegrityError(f"identities/{identity_id}.json holds identity {identity.identity_id}")
    return identity


def check_root_consistency(
    root: dict, planned: dict, config: dict, admitted: bool, quota_slot: str | None
) -> None:
    """Marker check 7 (schema 7.2): root.json against the plan and the marker."""
    rid = planned["root_id"]
    if type(root) is not dict or set(root) != set(ROOT_KEYS):
        fail(rid, "root.json does not have the schema 5.4 fields")
    if root["config_id"] != config["config_id"]:
        fail(rid, "root.json belongs to another configuration")
    for name in PLANNED_FIELDS:
        if dumps(root[name]) != dumps(planned[name]):
            fail(rid, f"root.json {name} differs from the plan")
    if root["admitted"] is not admitted:
        fail(rid, "root.json admitted differs from the marker")
    if quota_slot is not None and root["quota_slot"] != quota_slot:
        fail(rid, f"root.json quota_slot {root['quota_slot']!r} is not the expected {quota_slot!r}")


def check_root(out: Path, config: dict, root_dir: Path, root: dict, implementation_id: str) -> dict:
    """The semantic checks of one valid completed root (assembly and validate): snapshot,
    observation, actions, projection, labels, identities and retained records. Returns the
    decoded artifacts the assembly needs."""
    rid = root["root_id"]
    if not root["admitted"]:
        if (
            type(root["inadmissible"]) is not list
            or not root["inadmissible"]
            or not all(type(p) is str for p in root["inadmissible"])
        ):
            fail(rid, "an inadmissible root must list its problems")
        if any(
            root[k] not in (None, [])
            for k in (
                "snapshot_id",
                "state_id",
                "compatibility_id",
                "legacy_tie",
                "pair_status",
                "actions",
                "outcomes",
            )
        ):
            fail(rid, "an inadmissible root has execution fields")
        return {"pre": None, "flat": None}
    if root["inadmissible"] != []:
        fail(rid, "an admitted root lists inadmissibility problems")
    snapshot_bytes = read_bytes(root_dir / "snapshot.r3")
    try:
        snapshot = decision.decode_snapshot(snapshot_bytes)
    except decision.SnapshotError as error:
        fail(rid, f"snapshot.r3 does not decode: {error}")
    if decision.encode_snapshot(snapshot) != snapshot_bytes:
        fail(rid, "snapshot.r3 is not canonical")
    if (snapshot.snapshot_id, snapshot.state_id, snapshot.compatibility_id) != (
        root["snapshot_id"],
        root["state_id"],
        root["compatibility_id"],
    ):
        fail(rid, "the snapshot ids differ from root.json")
    if (
        snapshot.target != "target"
        or snapshot.lineage.label != rid
        or (snapshot.lineage.scene_seed is not None)
    ):
        fail(rid, "the snapshot's target or lineage is not this root's")
    inputs = snapshot.inputs()
    for name, pose in root["constructor_poses"].items():
        if name not in inputs or f8_bytes(inputs[name]) != f8_bytes(pose):
            fail(rid, f"the snapshot's constructor input for {name} is not the planned pose")
    if set(inputs) != set(root["constructor_poses"]):
        fail(rid, "the snapshot names other objects than the plan")
    try:
        pre = from_arrays(load_npz(read_bytes(root_dir / "observation.npz")))
    except (ValueError, TypeError) as error:
        fail(rid, f"observation.npz is invalid: {error}")
    blocks = [(b["name"], b["role"], b["size"]) for b in config["scene"]["blocks"]]
    if sorted((o.name, o.role, f8_bytes(o.size)) for o in pre.objects) != sorted(
        (n, r, f8_bytes(s)) for n, r, s in blocks
    ):
        fail(rid, "the observed objects are not the configured blocks")
    if (
        any(o.placed for o in pre.objects)
        or {k: getattr(pre, k) for k in config["task"]} != config["task"]
        or pre.observation_model != config["observation_model"]
    ):
        fail(rid, "the observation's task context or observation model is not the configured")
    unwitnessed = witness_mismatches(pre, snapshot.witness, [n for n, _, _ in blocks])
    if unwitnessed:
        fail(rid, f"the stored observation disagrees with the R3 witness in {unwitnessed}")
    rows = action_rows(pre, rid)
    if dumps(rows) != dumps(root["actions"]):
        fail(rid, "the action rows do not recompute from the stored observation")
    if root["legacy_tie"] is not legacy_tie(rows):
        fail(rid, "legacy_tie does not recompute")
    stored = load_npz(read_bytes(root_dir / "flat42.npz"))
    expected = flat42_arrays([flat42(pre, pre_action(r)) for r in rows])
    if set(stored) != set(expected) or any(
        stored[k].dtype.str != expected[k].dtype.str
        or stored[k].shape != expected[k].shape
        or stored[k].tobytes() != expected[k].tobytes()
        for k in expected
    ):
        fail(rid, "flat42.npz does not recompute byte-equal from the stored observation")
    if tuple(str(n) for n in stored["names"]) != FLAT42_NAMES:
        fail(rid, "flat42 names differ")
    outcomes = root["outcomes"]
    if type(outcomes) is not list or len(outcomes) != len(rows):
        fail(rid, "there must be one outcome per action")
    audit_files = set()
    for row, outcome in zip(rows, outcomes, strict=True):
        audit_files |= _check_outcome(out, config, root_dir, root, row, outcome, implementation_id)
    if root["pair_status"] != pair_status(outcomes):
        fail(rid, "pair_status does not match the outcomes")
    return {"pre": pre, "flat": stored["x"], "audit": audit_files}


def _check_outcome(out, config, root_dir, root, row, o, implementation_id) -> set:
    rid = root["root_id"]
    ex = row["example_id"]
    if type(o) is not dict or set(o) != set(OUTCOME_KEYS):
        fail(rid, f"{ex}: the outcome does not have the schema fields")
    if o["slot"] != row["slot"] or o["example_id"] != ex or ex != example_id_for(rid, row["slot"]):
        fail(rid, f"{ex}: outcome slot or example id mismatch")
    problems = summary_problems(o, row["slot"])  # holds with or without a retained record
    if problems:
        fail(rid, f"{ex}: {problems}")
    if o["status"] in LABELLED and f8_bytes(o["grasp_yaw"]) != f8_bytes(row["executed_heading"]):
        fail(rid, f"{ex}: the executed grasp yaw is not the pre-action resolved heading")
    identity = load_identity(out, o["identity_id"])
    if (identity.implementation_id, identity.status) != (
        o["implementation_id"],
        o["identity_status"],
    ):
        fail(rid, f"{ex}: the outcome's identity fields differ from its identity record")
    if identity.implementation_id != implementation_id:
        fail(rid, f"{ex}: the execution identity is not the session's implementation")
    if identity.compatibility_id != root["compatibility_id"]:  # record and session alike
        fail(rid, f"{ex}: the execution identity is for another environment (compatibility_id)")
    keep_expected = o["record_id"] is not None and (
        o["status"] == "technical" or audit_selected(config, ex)
    )
    path = f"audit/a{row['slot']}.replay"
    if o["audit"] != (path if keep_expected else None):
        fail(rid, f"{ex}: audit retention does not follow the pre-declared rule")
    if not keep_expected:
        return set()
    try:
        record = replay.decode_replay(read_bytes(root_dir / path))
    except (OSError, replay.ReplayError) as error:
        fail(rid, f"{ex}: the retained record does not decode: {error}")
    if (record.snapshot_id, record.state_id, record.compatibility_id) != (
        root["snapshot_id"],
        root["state_id"],
        root["compatibility_id"],
    ) or (
        record.action.action_id != row["action_id"]
        or record.evaluation.evaluation_id != config["evaluation"]["evaluation_id"]
    ):
        fail(rid, f"{ex}: the retained record is for another decision, action or evaluation")
    problems = record_problems(o, record)
    if problems:
        fail(rid, f"{ex}: the summary contradicts its retained record: {problems}")
    return {path}
