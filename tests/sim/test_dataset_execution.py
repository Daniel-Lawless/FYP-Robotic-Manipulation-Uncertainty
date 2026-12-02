import os
import shutil
import sys

import pytest

pytest.importorskip("robosuite")

from robot_uncertainty.dataset import execution, storage  # noqa: E402
from robot_uncertainty.dataset import validate as validate_module  # noqa: E402
from robot_uncertainty.dataset.checks import check_root  # noqa: E402
from robot_uncertainty.dataset.config import make_config, scene_config  # noqa: E402
from robot_uncertainty.dataset.execution import Session, spec_for  # noqa: E402
from robot_uncertainty.dataset.files import (  # noqa: E402
    DatasetError,
    IntegrityError,
    loads,
    loads_lines,
    read_bytes,
)
from robot_uncertainty.dataset.observations import (  # noqa: E402
    differences,
    flat42,
    from_observation,
)
from robot_uncertainty.dataset.planning import (  # noqa: E402
    assign_split,
    constructor_digest,
    constructor_poses,
)
from robot_uncertainty.dataset.validate import open_for_analysis, validate_dataset  # noqa: E402
from robot_uncertainty.sim import decision, primitives, replay  # noqa: E402
from robot_uncertainty.sim.distractor_trials import beside_scene  # noqa: E402
from robot_uncertainty.sim.scene import footprint_corners, footprint_distance  # noqa: E402

# Distinct simulated roots in this module: beside0 plus the two planned roots of "smoke"
# (pool 101: smoke-broad-000000, whose a0 is hash-selected for audit, and smoke-grasp-000000).
# The identity bootstrap constructs the first of those again; it executes nothing.
QUOTAS = {"broad": {"id": 1}, "grasp": {"id": 1}}


class Crash(Exception):
    pass


@pytest.fixture(scope="module")
def config():
    return make_config("smoke", quotas=QUOTAS, pool_code=101, role="development")


@pytest.fixture(scope="module")
def plan_dir(config, tmp_path_factory):
    out = tmp_path_factory.mktemp("smoke") / "smoke"
    storage.write_plan(out, config)
    return out


@pytest.fixture(scope="module")
def session(config, plan_dir):
    # diagnostic=True accepts a clean or modified identity, so the shared session works in
    # either repository state; tests that need specific provenance pin it (pin_git).
    s = Session(config, diagnostic=True)
    s.bootstrap(loads_lines(read_bytes(plan_dir / "plan" / "roots_planned.jsonl")))
    yield s
    s.close()


@pytest.fixture(scope="module")
def beside(config, session):
    """The beside0 tall-distractor layout of the frozen diagnostics (candidate A obstructed)
    as a planned root: A times out in the descent (abort), B succeeds."""
    layout_scene, _ = beside_scene(session.env, 0, axis_candidate=0)
    layout = {n: [p.x, p.y, p.yaw] for n, p in layout_scene.layout.items()}
    scene = scene_config(config["scene"])
    poses = constructor_poses(scene, layout)
    blocks = {b.name: b for b in scene.blocks}
    separation = float(
        footprint_distance(
            footprint_corners(blocks["target"], layout_scene.layout["target"]),
            footprint_corners(blocks["distractor"], layout_scene.layout["distractor"]),
        )
    )
    rid = "smoke-grasp-900000"
    return {
        "root_id": rid,
        "family_id": rid,
        "component": "grasp",
        "band": "id",
        "index": 900000,
        "slot_role": "quota",
        "split": assign_split(config, "id", rid),
        "layout": layout,
        "constructor_poses": poses,
        "constructor_digest": constructor_digest(scene, poses),
        "separation": separation,
    }


@pytest.fixture(scope="module")
def processed(session, beside):
    return session.process(beside, beside["root_id"])


def test_a_real_root_executes_both_candidates_from_independent_restorations(
    session, beside, processed
):
    root = processed.root
    assert root["admitted"] and root["pair_status"] == "complete"
    statuses = {o["slot"]: (o["status"], o["y"], o["failure_stage"]) for o in root["outcomes"]}
    assert sorted(statuses.values()) == [("abort", 0, "grasp"), ("success", 1, "")]
    for row, outcome in zip(root["actions"], root["outcomes"], strict=True):
        assert execution.f8_bytes(outcome["grasp_yaw"]) == execution.f8_bytes(
            row["executed_heading"]
        )  # the executed yaw is the pre-action resolved heading
        assert outcome["identity_source"] == "record" and outcome["record_id"]
    for row, x in zip(root["actions"], processed.flat, strict=True):
        assert flat42(processed.pre, execution.pre_action(row)).tobytes() == x.tobytes()
    snapshot = decision.decode_snapshot(processed.snapshot)
    restored = decision.restore_decision(session.env, snapshot)
    again = from_observation(restored, *session._base_pose(), session.config["task"])
    assert differences(processed.pre, again) == []  # every field, byte for byte


@pytest.fixture(scope="module")
def reversed_records(session, processed):
    snapshot = decision.decode_snapshot(processed.snapshot)
    rows = processed.root["actions"]
    return {
        row["slot"]: replay.execute_from_snapshot(
            session.env, snapshot, spec_for(row), session.evaluation
        )
        for row in reversed(rows)
    }


def test_reverse_order_and_repeat_reproduce_every_record(processed, reversed_records):
    for outcome in processed.root["outcomes"]:
        record = reversed_records[outcome["slot"]]
        # The full execution identity is the same here, so even record_id is reproduced.
        assert record.identity.identity_id == outcome["identity_id"]
        assert record.record_id == outcome["record_id"]
        if outcome["slot"] in processed.audit:
            retained = replay.decode_replay(processed.audit[outcome["slot"]])
            assert replay.compare_replays(retained, record).verdict == "identical"


def test_a_provenance_only_identity_change_alters_record_ids_not_the_execution(
    monkeypatch, session, processed, reversed_records
):
    snapshot = decision.decode_snapshot(processed.snapshot)
    row = processed.root["actions"][1]
    before = reversed_records[1]
    assert "robot_uncertainty.dataset.validate" in sys.modules
    monkeypatch.delitem(sys.modules, "robot_uncertainty.dataset.validate")  # loaded_modules
    record = replay.execute_from_snapshot(session.env, snapshot, spec_for(row), session.evaluation)
    assert record.identity.implementation_id == before.identity.implementation_id
    assert record.identity.identity_id != before.identity.identity_id
    assert record.record_id != before.record_id  # record_id includes identity_id
    comparison = replay.compare_replays(record, before)
    assert comparison.verdict == "identical" and comparison.prerequisites == ()


def fail_once(monkeypatch, owner, name, call):
    real, count = getattr(owner, name), {"n": 0}

    def wrapper(*args, **kwargs):
        count["n"] += 1
        if count["n"] == call:
            raise RuntimeError(f"injected failure in {name}")
        return real(*args, **kwargs)

    monkeypatch.setattr(owner, name, wrapper)


def commit_and_check(tmp_path, config, planned, result, session):
    ds = storage.Dataset(tmp_path)
    ds.ensure_dirs()
    storage.write_root(
        ds, result, config=config, plan_sha256="0" * 64, implementation_id=session.implementation_id
    )
    root_dir = ds.root_dir(planned["root_id"])
    storage.validate_marker(
        ds,
        planned,
        config=config,
        plan_sha256="0" * 64,
        implementation_id=session.implementation_id,
        quota_slot=planned["root_id"],
    )
    check_root(tmp_path, config, root_dir, result.root, session.implementation_id)
    return root_dir


def test_a_technical_failure_with_a_partial_record_is_kept_unlabelled(
    monkeypatch, tmp_path, config, session, beside
):
    with monkeypatch.context() as patch:
        fail_once(patch, primitives.OSCArm, "move_to", 3)
        result = session.process(beside, beside["root_id"])
    first, second = result.root["outcomes"]
    assert first["status"] == "technical" and first["y"] is None
    assert first["technical_cause"] == "execution_failed" and "injected failure" in first["error"]
    assert first["record_id"] and first["identity_source"] == "record"
    assert first["audit"] == "audit/a0.replay" and 0 in result.audit
    assert replay.decode_replay(result.audit[0]).status == "incomplete"
    assert second["status"] in ("success", "abort") and second["y"] in (0, 1)  # the other ran
    assert result.root["pair_status"] == "incomplete:a0=execution_failed"
    commit_and_check(tmp_path, config, beside, result, session)


def test_a_technical_failure_without_a_record_uses_session_provenance(
    monkeypatch, tmp_path, config, session, beside
):
    with monkeypatch.context() as patch:
        fail_once(patch, replay._Tracer, "freeze", 1)
        result = session.process(beside, beside["root_id"])
    first = result.root["outcomes"][0]
    assert first["status"] == "technical" and first["record_id"] is None
    assert first["identity_source"] == "session" and first["audit"] is None
    assert first["identity_id"] == session.identity.identity_id and 0 not in result.audit
    assert result.root["outcomes"][1]["y"] in (0, 1)
    root_dir = commit_and_check(tmp_path, config, beside, result, session)
    # A valid session identity from another environment cannot stand in for this one.
    from robot_uncertainty.dataset.execution import identity_json
    from robot_uncertainty.dataset.files import dumps

    fields = identity_json(session.identity)
    fields.pop("status"), fields.pop("implementation_id"), fields.pop("identity_id")
    fields["compatibility_id"] = "9" * 64
    forged = replay._new_identity(**{k: execution_tuples(v) for k, v in fields.items()})
    (tmp_path / "identities" / f"{forged.identity_id}.json").write_bytes(
        dumps(identity_json(forged))
    )
    root = loads(read_bytes(root_dir / "root.json"))
    root["outcomes"][0]["identity_id"] = forged.identity_id
    with pytest.raises(IntegrityError, match="compatibility_id"):
        check_root(tmp_path, config, root_dir, root, session.implementation_id)


def test_restoration_mismatches_are_fatal_and_nothing_is_committed(monkeypatch, session, beside):
    with monkeypatch.context() as patch:

        def mismatch(env, snapshot, action, evaluation=None):
            raise decision.DecisionMismatch(["qpos"])

        patch.setattr(replay, "execute_from_snapshot", mismatch)
        with pytest.raises(IntegrityError, match="DecisionMismatch"):
            session.process(beside, beside["root_id"])
    real = decision.restore_decision
    with monkeypatch.context() as patch:

        def drifted(env, snapshot):
            import dataclasses

            observation = real(env, snapshot)
            return dataclasses.replace(observation, gripper_width=observation.gripper_width + 1e-12)

        patch.setattr(decision, "restore_decision", drifted)
        with pytest.raises(IntegrityError, match="gripper_width"):
            session.process(beside, beside["root_id"])


def test_codec_and_feature_inconsistencies_are_fatal(monkeypatch, session, beside):
    real_encode = replay.encode_replay
    with monkeypatch.context() as patch:
        calls = {"n": 0}

        def unstable(record):
            calls["n"] += 1
            return real_encode(record) + (b"x" if calls["n"] % 2 == 0 else b"")

        patch.setattr(replay, "encode_replay", unstable)
        with pytest.raises((IntegrityError, replay.ReplayError)):
            session.process(beside, beside["root_id"])
    real_heading = execution.resolved_heading
    with monkeypatch.context() as patch:
        patch.setattr(execution, "resolved_heading", lambda pre, a: real_heading(pre, a) + 1e-9)
        with pytest.raises(IntegrityError, match="not the pre-action resolved heading"):
            session.process(beside, beside["root_id"])


def pin_git(patch, *, modified: bool) -> None:
    """Pin what R4's identity probe reads from git, as test_replay pins replay._git, so a
    test's provenance does not depend on whether the working tree happens to be committed.
    R4 still derives the status itself: "modified" from a reported change, "clean" from
    none (spec: identity status is clean only for committed, unmodified sources)."""
    real = replay._git

    def git(*args):
        if args[:1] == ("status",):
            return " M src/robot_uncertainty/dataset/pinned_edit.py" if modified else ""
        if args[:2] == ("rev-parse", "HEAD"):
            return "f" * 40
        return real(*args)

    patch.setattr(replay, "_git", git)


def statuses(out):
    """The R4 identity statuses a dataset directory's stored identities carry."""
    from robot_uncertainty.dataset.execution import identity_from_json

    return {identity_from_json(loads(read_bytes(p))).status for p in (out / "identities").iterdir()}


@pytest.fixture(scope="module")
def executed(plan_dir, session, tmp_path_factory):
    """The two smoke roots, executed once (4 executions) with diagnostic (modified)
    provenance established explicitly; tests copy it before changing it."""
    out = tmp_path_factory.mktemp("executed") / "smoke"
    shutil.copytree(plan_dir, out)
    with pytest.MonkeyPatch.context() as patch:
        pin_git(patch, modified=True)
        storage.execute(out, session)
    assert statuses(out) == {"modified"}
    return out


def test_the_pipeline_assembles_validates_and_regenerates(
    monkeypatch, tmp_path, config, executed, session
):
    out1, out2 = tmp_path / "one", tmp_path / "two"
    shutil.copytree(executed, out1)
    storage.write_plan(out2, config)
    assert read_bytes(out1 / "plan" / "plan.json") == read_bytes(out2 / "plan" / "plan.json")
    assert statuses(out1) == {"modified"}  # diagnostic provenance, established by the fixture
    with pytest.raises(DatasetError, match="diagnostic"):
        storage.assemble(out1)  # not an analysis dataset without the explicit opt-in
    real_rename = os.rename
    with monkeypatch.context() as patch:  # killed between staging and the rename

        def rename(src, dst):
            if os.path.basename(dst) == "dataset":
                raise Crash("killed before the rename")
            real_rename(src, dst)

        patch.setattr(storage.os, "rename", rename)
        with pytest.raises(Crash):
            storage.assemble(out1, allow_diagnostic=True)
    assert (out1 / "dataset.partial").is_dir() and not (out1 / "FINALISED").exists()
    provenance = storage.assemble(out1, allow_diagnostic=True)
    assert provenance["diagnostic"] is True and not (out1 / "dataset.partial").exists()
    report = validate_dataset(out1)
    assert report["roots"] == 2 and report["examples"] == 4 and report["diagnostic"]
    with pytest.raises(DatasetError, match="diagnostic"):
        open_for_analysis(out1)
    assert open_for_analysis(out1, allow_diagnostic=True) == out1 / "dataset"

    with monkeypatch.context() as patch:  # an independent regeneration, same full identity
        pin_git(patch, modified=True)
        storage.execute(out2, session)
    real_write = storage.atomic_write
    with monkeypatch.context() as patch:  # killed after the rename, before FINALISED

        def write(path, data):
            if path.name == "provenance.json":
                raise Crash("killed before provenance")
            real_write(path, data)

        patch.setattr(storage, "atomic_write", write)
        with pytest.raises(Crash):
            storage.assemble(out2, allow_diagnostic=True)
    assert (out2 / "dataset").is_dir() and not (out2 / "FINALISED").exists()
    storage.assemble(out2, allow_diagnostic=True)
    validate_dataset(out2)
    m1 = loads(read_bytes(out1 / "dataset" / "MANIFEST.json"))
    m2 = loads(read_bytes(out2 / "dataset" / "MANIFEST.json"))
    assert m1["deterministic_sha256"] == m2["deterministic_sha256"]
    assert m1["files"]["timing.jsonl"] != m2["files"]["timing.jsonl"]  # wall clock only
    for rid in os.listdir(out1 / "roots"):
        c1 = loads(read_bytes(out1 / "roots" / rid / "COMPLETE.json"))
        c2 = loads(read_bytes(out2 / "roots" / rid / "COMPLETE.json"))
        assert c1["deterministic_sha256"] == c2["deterministic_sha256"]
        for slot in ("a0", "a1"):
            path = f"audit/{slot}.replay"
            if path in c1["files"]:
                left = replay.decode_replay(read_bytes(out1 / "roots" / rid / path))
                right = replay.decode_replay(read_bytes(out2 / "roots" / rid / path))
                assert replay.compare_replays(left, right).verdict == "identical"

    tampered = out2 / "dataset" / "outcomes.jsonl"
    tampered.write_bytes(tampered.read_bytes().replace(b'"y":1', b'"y":0', 1))
    with pytest.raises(IntegrityError):
        validate_module.validate_dataset(out2)

    out3 = tmp_path / "three"
    storage.write_plan(out3, config)
    with pytest.raises(IntegrityError, match="unresolved"):
        storage.collect(out3)  # no finalisation while required roots are unresolved


# --- adversarial integrity cases (genuine roots, tampered, rehashed, reassembled) -------------

BROAD, GRASP = "smoke-broad-000000", "smoke-grasp-000000"


def reseal(out, rid):
    """Recompute a root's marker hashes after an edit, as a forger with write access would."""
    from robot_uncertainty.dataset.files import dumps, sha256

    root_dir = out / "roots" / rid
    marker = loads(read_bytes(root_dir / "COMPLETE.json"))
    marker["files"] = {p: sha256(read_bytes(root_dir / p)) for p in marker["files"]}
    marker["deterministic_sha256"] = storage.deterministic_sha256(marker["files"])
    (root_dir / "COMPLETE.json").write_bytes(dumps(marker))


def tampered_copy(executed, tmp_path):
    out = tmp_path / "forged"
    shutil.copytree(executed, out)
    return out


def edit_observation(out, rid, change):
    """Change the stored observation, then recompute flat42 and the marker consistently."""
    import numpy as np

    from robot_uncertainty.dataset.execution import action_rows, pre_action
    from robot_uncertainty.dataset.files import load_npz, npz_bytes
    from robot_uncertainty.dataset.observations import flat42_arrays, from_arrays

    root_dir = out / "roots" / rid
    arrays = {k: np.array(v) for k, v in load_npz(read_bytes(root_dir / "observation.npz")).items()}
    change(arrays, loads(read_bytes(root_dir / "root.json")))
    (root_dir / "observation.npz").write_bytes(npz_bytes(arrays))
    pre = from_arrays(load_npz(read_bytes(root_dir / "observation.npz")))
    rows = action_rows(pre, rid)
    root = loads(read_bytes(root_dir / "root.json"))
    assert [r["closing_heading"] for r in rows] == [a["closing_heading"] for a in root["actions"]]
    flat = flat42_arrays([flat42(pre, pre_action(r)) for r in rows])
    (root_dir / "flat42.npz").write_bytes(npz_bytes(flat))
    reseal(out, rid)


def set_joint_to_label(arrays, root):
    arrays["joint_positions"][0] = float(root["outcomes"][0]["y"])  # an outcome in the input


def swap_object_positions(arrays, root):
    arrays["object_position"] = arrays["object_position"][::-1].copy()


def nudge_goal(arrays, root):
    arrays["goal_position"][0] += 1e-12


def nudge_eef(arrays, root):
    arrays["eef_position"][2] += 1e-12


def flip_signed_zero(arrays, root):
    """0.0 <-> -0.0 in a witnessed value: equal as numbers, different as R3 evidence."""
    for name in ("eef_position", "goal_position", "joint_positions", "object_position"):
        flat = arrays[name].reshape(-1)
        zeros = np.flatnonzero(flat == 0.0)
        if len(zeros):
            flat[zeros[0]] = -flat[zeros[0]]
            return
    raise AssertionError("no exact zero to flip in the witnessed arrays")


import numpy as np  # noqa: E402


@pytest.mark.parametrize(
    "change",
    [set_joint_to_label, swap_object_positions, nudge_goal, nudge_eef, flip_signed_zero],
    ids=lambda f: f.__name__,
)
def test_observations_that_disagree_with_the_r3_witness_are_rejected(executed, tmp_path, change):
    out = tampered_copy(executed, tmp_path)
    edit_observation(out, BROAD, change)
    with pytest.raises(IntegrityError, match="observation"):
        storage.assemble(out, allow_diagnostic=True)


def test_reordered_object_rows_remain_a_valid_observation(executed, tmp_path):
    out = tampered_copy(executed, tmp_path)

    def reorder(arrays, root):
        for name in (
            "object_name",
            "object_role",
            "object_position",
            "object_yaw",
            "object_size",
            "object_placed",
        ):
            arrays[name] = arrays[name][::-1].copy()

    edit_observation(out, BROAD, reorder)
    storage.assemble(out, allow_diagnostic=True)
    validate_dataset(out)


def edit_outcome(out, rid, slot, **changes):
    from robot_uncertainty.dataset.files import dumps

    root_dir = out / "roots" / rid
    root = loads(read_bytes(root_dir / "root.json"))
    root["outcomes"][slot].update(changes)
    (root_dir / "root.json").write_bytes(dumps(root))
    reseal(out, rid)


def retained_outcome(out):
    root = loads(read_bytes(out / "roots" / BROAD / "root.json"))
    outcome = next(o for o in root["outcomes"] if o["audit"])
    assert outcome["status"] == "success"
    return outcome


@pytest.mark.parametrize(
    "changes",
    [
        {"outcome_id": "0" * 64},
        {"final_state_id": "1" * 64},
        {"control_steps": -7},
        {"sim_time": -1.0},
        {"flags": ["invented_failure"]},
        "control_steps+1",
        "sim_time+",
        {"flags": ["collision_object"]},
        {"status": "failure", "y": 0, "failure_stage": "placement", "flags": ["placement_failure"]},
    ],
    ids=[
        "outcome_id",
        "final_state_id",
        "negative_steps",
        "negative_time",
        "unknown_flag",
        "steps_off_by_one",
        "time_shifted",
        "plausible_flag",
        "consistent_relabel",
    ],
)
def test_outcome_summaries_must_match_their_retained_record(executed, tmp_path, changes):
    out = tampered_copy(executed, tmp_path)
    o = retained_outcome(out)
    if changes == "control_steps+1":
        changes = {"control_steps": o["control_steps"] + 1}
    elif changes == "sim_time+":
        changes = {"sim_time": o["sim_time"] + 0.05}
    edit_outcome(out, BROAD, o["slot"], **changes)
    with pytest.raises(IntegrityError):
        storage.assemble(out, allow_diagnostic=True)


def test_an_identity_from_another_environment_is_rejected(executed, tmp_path):
    from robot_uncertainty.dataset.execution import identity_from_json, identity_json
    from robot_uncertainty.dataset.files import dumps

    out = tampered_copy(executed, tmp_path)
    root = loads(read_bytes(out / "roots" / BROAD / "root.json"))
    outcome = next(o for o in root["outcomes"] if not o["audit"])  # not retained
    genuine = identity_from_json(
        loads(read_bytes(out / "identities" / f"{outcome['identity_id']}.json"))
    )
    fields = identity_json(genuine)
    fields.pop("status"), fields.pop("implementation_id"), fields.pop("identity_id")
    fields["compatibility_id"] = "9" * 64
    forged = replay._new_identity(**{k: execution_tuples(v) for k, v in fields.items()})
    assert forged.implementation_id == genuine.implementation_id  # individually valid
    (out / "identities" / f"{forged.identity_id}.json").write_bytes(dumps(identity_json(forged)))
    edit_outcome(out, BROAD, outcome["slot"], identity_id=forged.identity_id)
    with pytest.raises(IntegrityError, match="compatib"):
        storage.assemble(out, allow_diagnostic=True)


def execution_tuples(v):
    return tuple(execution_tuples(x) for x in v) if type(v) is list else v


def test_analysis_entry_points_refuse_a_falsely_clean_provenance(executed, tmp_path):
    from robot_uncertainty.dataset.files import dumps, sha256

    out = tampered_copy(executed, tmp_path)
    storage.assemble(out, allow_diagnostic=True)
    provenance = loads(read_bytes(out / "provenance.json"))
    # The identities say modified, so the honest provenance is diagnostic; claiming otherwise
    # is a contradiction whatever the state of the working tree.
    assert statuses(out) == {"modified"} and provenance["diagnostic"] is True
    provenance["diagnostic"] = False
    data = dumps(provenance)
    (out / "provenance.json").write_bytes(data)
    finalised = loads(read_bytes(out / "FINALISED"))
    finalised["provenance_sha256"] = sha256(data)
    (out / "FINALISED").write_bytes(dumps(finalised))
    with pytest.raises(IntegrityError):
        open_for_analysis(out)
    with pytest.raises(IntegrityError):  # opting in to diagnostics never excuses contradictions
        open_for_analysis(out, allow_diagnostic=True)


def test_a_clean_provenance_dataset_is_analysis_ready(plan_dir, session, tmp_path):
    """Clean provenance, established explicitly (4 executions of the same two roots): no
    opt-in is needed, and the opposite contradiction (clean identities, provenance claiming
    diagnostic) is refused."""
    from robot_uncertainty.dataset.files import dumps, sha256
    from robot_uncertainty.dataset.validate import load_flat42

    out = tmp_path / "clean"
    shutil.copytree(plan_dir, out)
    with pytest.MonkeyPatch.context() as patch:
        pin_git(patch, modified=False)
        storage.execute(out, session)
    assert statuses(out) == {"clean"}
    provenance = storage.assemble(out)  # no diagnostic opt-in needed
    assert provenance["diagnostic"] is False
    assert validate_dataset(out)["diagnostic"] is False
    assert open_for_analysis(out) == out / "dataset"
    assert load_flat42(out)["x"].shape == (4, 42)
    provenance = loads(read_bytes(out / "provenance.json"))
    provenance["diagnostic"] = True
    data = dumps(provenance)
    (out / "provenance.json").write_bytes(data)
    finalised = loads(read_bytes(out / "FINALISED"))
    finalised["provenance_sha256"] = sha256(data)
    (out / "FINALISED").write_bytes(dumps(finalised))
    with pytest.raises(IntegrityError):
        open_for_analysis(out, allow_diagnostic=True)


# --- Datasets hold deterministic executions only ------------------------------------------
#
# Genuine perturbed R4 records, refused where they enter a dataset: the producer (a perturbed
# execution injected into Session.process) and assembly and validation (a retained record
# replaced by a perturbed execution of the same action, its summary consistent). Each
# refusal is evidence.require_unperturbed's: the control disables it and shows what the
# other checks make of the same record.

from robot_uncertainty.dataset import evidence  # noqa: E402
from robot_uncertainty.sim.perturbation import (  # noqa: E402
    manual_perturbation,
    sample_perturbation,
    zero_perturbation,
)

PERTURBED = "perturbed execution"
PERTURBATIONS = {
    "planar": manual_perturbation(0.004, -0.003, 0.0),
    "zero": zero_perturbation(),
    "sampled_planar": sample_perturbation(0.002, 0.0, ("tests", "dataset", "0")),
    "yaw": manual_perturbation(0.0, 0.0, 0.05),
}


def without_the_restriction(patch) -> None:
    patch.setattr(evidence, "require_unperturbed", lambda record: None)


@pytest.mark.parametrize("name", list(PERTURBATIONS))
def test_the_producer_refuses_a_perturbed_execution(monkeypatch, session, beside, processed, name):
    perturbation = PERTURBATIONS[name]
    real = replay.execute_from_snapshot

    def perturbed(*args, **kwargs):
        return real(*args, **kwargs, perturbation=perturbation)

    with monkeypatch.context() as patch:
        patch.setattr(replay, "execute_from_snapshot", perturbed)
        with pytest.raises(IntegrityError, match=PERTURBED):
            session.process(beside, beside["root_id"])
        if name == "planar":
            return  # its control is the assembly test's
        without_the_restriction(patch)
        if name == "yaw":
            with pytest.raises(IntegrityError, match="not the pre-action resolved heading"):
                session.process(beside, beside["root_id"])
            return
        result = session.process(beside, beside["root_id"])  # nothing else refuses it
    outcomes = result.root["outcomes"]
    if name == "zero":  # the same execution, bit for bit, under another execution identity
        for got, expected in zip(outcomes, processed.root["outcomes"], strict=True):
            assert got["record_id"] != expected["record_id"]
            for key in ("status", "y", "final_state_id", "outcome_id", "grasp_yaw", "sim_time"):
                assert got[key] == expected[key]


@pytest.fixture(scope="module")
def perturbed_dataset(executed, session, tmp_path_factory):
    """The executed smoke dataset with BROAD's retained (success) record replaced by a genuine
    planar-only perturbed execution of the same action, its outcome summary made consistent
    with it and the root resealed: only its perturbation is foreign to a dataset."""
    out = tmp_path_factory.mktemp("perturbed") / "smoke"
    shutil.copytree(executed, out)
    root_dir = out / "roots" / BROAD
    o = retained_outcome(out)
    row = loads(read_bytes(root_dir / "root.json"))["actions"][o["slot"]]
    snapshot = decision.decode_snapshot(read_bytes(root_dir / "snapshot.r3"))
    with pytest.MonkeyPatch.context() as patch:
        pin_git(patch, modified=True)  # the fixture's provenance
        record = replay.execute_from_snapshot(
            session.env,
            snapshot,
            spec_for(row),
            session.evaluation,
            perturbation=PERTURBATIONS["planar"],
        )
    assert record.identity.identity_id == o["identity_id"]
    assert record.status == o["status"] == "success"
    assert execution.f8_bytes(record.outcome.grasp_yaw) == execution.f8_bytes(
        row["executed_heading"]
    )  # planar only: the heading checks cannot see it
    (root_dir / o["audit"]).write_bytes(replay.encode_replay(record))
    with pytest.MonkeyPatch.context() as patch:
        without_the_restriction(patch)
        summary = evidence.record_summary(record)
    edit_outcome(out, BROAD, o["slot"], **summary)  # and reseal
    assert summary["record_id"] != o["record_id"]
    return out


def test_assembly_and_validation_refuse_a_retained_perturbed_record(perturbed_dataset, tmp_path):
    refused, control = tmp_path / "refused", tmp_path / "control"
    shutil.copytree(perturbed_dataset, refused)
    shutil.copytree(perturbed_dataset, control)
    with pytest.raises(IntegrityError, match=PERTURBED):
        storage.assemble(refused, allow_diagnostic=True)
    with pytest.MonkeyPatch.context() as patch:
        without_the_restriction(patch)
        storage.assemble(control, allow_diagnostic=True)  # nothing else refuses it
        validate_dataset(control)
    with pytest.raises(IntegrityError, match=PERTURBED):
        validate_dataset(control)  # a finalised dataset holding one is refused too
