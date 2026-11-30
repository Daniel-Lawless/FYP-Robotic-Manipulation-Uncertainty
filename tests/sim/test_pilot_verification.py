import os
import shutil

import pytest

pytest.importorskip("robosuite")

from robot_uncertainty.analysis import pilot_audit as pa  # noqa: E402
from robot_uncertainty.analysis.outputs import tree_digest  # noqa: E402
from robot_uncertainty.analysis.regeneration import (  # noqa: E402
    PROVENANCE_ONLY_FIELDS,
    compare_execution,
    selected_examples,
    verify_dataset,
)
from robot_uncertainty.dataset import storage  # noqa: E402
from robot_uncertainty.dataset import validate as _validate  # noqa: E402,F401
from robot_uncertainty.dataset.config import make_config  # noqa: E402
from robot_uncertainty.dataset.execution import Session, spec_for  # noqa: E402
from robot_uncertainty.dataset.files import (  # noqa: E402
    DatasetError,
    dumps,
    loads,
    loads_lines,
    read_bytes,
)
from robot_uncertainty.sim import decision, primitives, replay  # noqa: E402

# Genuine diagnostic evidence: a tiny dataset of the two "smoke" roots (pool 101), executed
# once with pinned modified provenance. Its audit rule selects one action (an already
# known retained success). About seven further executions exercise the runner.
QUOTAS = {"broad": {"id": 1}, "grasp": {"id": 1}}
SELECTED = "smoke-broad-000000/a0"


def pin_git(patch, *, modified: bool) -> None:
    """As tests/sim/test_dataset_execution.py: pin what R4's identity probe reads."""
    real = replay._git

    def git(*args):
        if args[:1] == ("status",):
            return " M src/robot_uncertainty/dataset/pinned_edit.py" if modified else ""
        if args[:2] == ("rev-parse", "HEAD"):
            return "f" * 40
        return real(*args)

    patch.setattr(replay, "_git", git)


@pytest.fixture(scope="module")
def config():
    return make_config("smoke", quotas=QUOTAS, pool_code=101, role="development")


@pytest.fixture(scope="module")
def dataset(config, tmp_path_factory):
    out = tmp_path_factory.mktemp("verification") / "smoke"
    storage.write_plan(out, config)
    session = Session(config, diagnostic=True)
    try:
        with pytest.MonkeyPatch.context() as patch:
            pin_git(patch, modified=True)
            storage.execute(out, session)
    finally:
        session.close()
    storage.assemble(out, allow_diagnostic=True)
    return out


@pytest.fixture(scope="module")
def verified(dataset, tmp_path_factory):
    out = tmp_path_factory.mktemp("v1") / "verification"
    with pytest.MonkeyPatch.context() as patch:
        pin_git(patch, modified=True)  # the same full identity as the original run
        report = verify_dataset(dataset, out, allow_diagnostic=True)
    return out, report


def test_the_runner_reexecutes_exactly_the_predeclared_selection(dataset, verified, config):
    out, report = verified
    examples = loads_lines(read_bytes(dataset / "dataset" / "examples.jsonl"))
    assert report["selection"]["selected"] == selected_examples(config, examples) == [SELECTED]
    assert report["selection"]["planned_examples"] == 4
    assert report["plan"]["regenerated_byte_equal"] and report["original_unchanged"]
    assert (report["dataset_id"], report["config_id"]) == ("smoke", config["config_id"])
    (item,) = report["items"]
    assert item["result"] == "approved" and item["observation_differences"] == []
    assert item["flat42_match"] and item["action_id_match"] and item["evaluation_id_match"]
    assert item["regenerated_record_id"] == item["original_record_id"]
    counts = report["counts"]
    assert (counts["selected"], counts["executed"], counts["comparable"]) == (1, 1, 1)
    assert counts["approved"] == 1 and counts["mismatch"] == counts["unresolved"] == 0
    assert (out / item["replay_file"]).is_file()
    # The regenerated plan, with the same dataset, root and action identities.
    assert read_bytes(out / "plan" / "roots_planned.jsonl") == read_bytes(
        dataset / "plan" / "roots_planned.jsonl"
    )


def test_a_provenance_only_identity_difference_is_established_through_r4(dataset, tmp_path):
    with pytest.MonkeyPatch.context() as patch:
        pin_git(patch, modified=False)  # clean status: git fields differ, sources do not
        report = verify_dataset(dataset, tmp_path / "v", allow_diagnostic=True)
    (item,) = report["items"]
    assert item["result"] == "approved_provenance_only"
    assert {"git_changes", "status", "identity_id"} <= set(item["identity_differences"])
    assert set(item["identity_differences"]) <= PROVENANCE_ONLY_FIELDS
    assert item["regenerated_record_id"] != item["original_record_id"]


def test_a_different_trace_is_a_mismatch_even_with_the_same_outcome(dataset, tmp_path):
    real = primitives.OSCArm.move_to

    def nudged(self, name, target_pos, *args, **kwargs):
        return real(self, name, target_pos + 1e-9, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        pin_git(patch, modified=True)  # unchanged full identity
        patch.setattr(primitives.OSCArm, "move_to", nudged)
        report = verify_dataset(dataset, tmp_path / "v", allow_diagnostic=True)
    (item,) = report["items"]
    assert item["regenerated_status"] == "success"  # the summary label is unchanged
    assert item["result"] == "mismatch" and "trace_mismatch" in item["detail"]
    assert item["regenerated_record_id"] != item["original_record_id"]
    assert report["counts"]["mismatch"] == 1 and report["counts"]["approved"] == 0


def fail_once(patch, owner, name, call):
    real, count = getattr(owner, name), {"n": 0}

    def wrapper(*args, **kwargs):
        count["n"] += 1
        if count["n"] == call:
            raise RuntimeError(f"injected failure in {name}")
        return real(*args, **kwargs)

    patch.setattr(owner, name, wrapper)


def test_incomplete_executions_are_never_approved(dataset, tmp_path, config):
    with pytest.MonkeyPatch.context() as patch:
        pin_git(patch, modified=True)
        fail_once(patch, primitives.OSCArm, "move_to", 3)
        report = verify_dataset(dataset, tmp_path / "v", allow_diagnostic=True)
    (item,) = report["items"]
    assert item["regenerated_status"] == "incomplete" and item["result"] == "mismatch"
    assert item["regenerated_cause"] == "execution_failed"  # structured, not message text
    # Two genuine incomplete records with the same injected failure: reproduced, not approved.
    outcome = next(
        o
        for o in loads_lines(read_bytes(dataset / "dataset" / "outcomes.jsonl"))
        if o["example_id"] == SELECTED
    )
    root_dir = dataset / "roots" / outcome["root_id"]
    snapshot = decision.decode_snapshot(read_bytes(root_dir / "snapshot.r3"))
    row = next(
        a
        for a in loads(read_bytes(root_dir / "root.json"))["actions"]
        if a["example_id"] == SELECTED
    )
    original = replay.decode_replay(read_bytes(root_dir / outcome["audit"]))
    session = Session(config, diagnostic=True)
    records = []
    try:
        for _ in range(2):
            with pytest.MonkeyPatch.context() as patch:
                pin_git(patch, modified=True)
                fail_once(patch, primitives.OSCArm, "move_to", 3)
                with pytest.raises(replay.ExecutionFailed) as caught:
                    replay.execute_from_snapshot(
                        session.env, snapshot, spec_for(row), session.evaluation
                    )
            records.append(caught.value.record)
    finally:
        session.close()
    same = {"original_cause": "execution_failed", "regenerated_cause": "execution_failed"}
    assert compare_execution("technical", *records, **same)["result"] == "matched_incomplete"
    # Matching partial traces with a different structured cause are not a reproduction,
    # and missing cause evidence stays unresolved.
    changed = {"original_cause": "execution_failed", "regenerated_cause": "incomplete_trace"}
    assert compare_execution("technical", *records, **changed)["result"] == "mismatch"
    missing = {"original_cause": "execution_failed", "regenerated_cause": None}
    assert compare_execution("technical", *records, **missing)["result"] == "unresolved"
    assert compare_execution("technical", *records)["result"] == "unresolved"
    assert compare_execution("success", original, records[0])["result"] == "mismatch"
    assert compare_execution("technical", records[0], original, **same)["result"] == "mismatch"
    assert compare_execution("technical", None, None, **same)["result"] == "unresolved"
    assert compare_execution("success", None, original)["result"] == "missing_evidence"


def history(tmp_path, config):
    (tmp_path / "execute.log").write_text("reviewed generation log")
    path = tmp_path / "history.json"
    path.write_bytes(
        dumps(
            {
                "evidence_version": 1,
                "dataset_id": config["dataset_id"],
                "config_id": config["config_id"],
                "generation_logs": ["execute.log"],
                "fatal_integrity_errors": [],
                "operator_conclusion": "no fatal integrity error",
                "reviewed_at": "2026-12-01",
            }
        )
    )
    return path


def test_the_audit_ingests_verification_through_the_guarded_loader(
    dataset, verified, config, tmp_path
):
    out, _ = verified
    before = tree_digest(dataset)
    report = pa.run_audit(
        dataset,
        tmp_path / "audit",
        plots=False,
        allow_diagnostic=True,
        verification=out,
        history=history(tmp_path, config),
    )
    gates = {g["gate"]: g for g in report["gates"]}
    for name in (
        "current dataset validation",
        "historical fatal integrity errors",
        "independent plan regeneration",
        "stored projection consistency",
        "execution regeneration of audit-selected actions",
    ):
        assert gates[name]["status"] == pa.PASS, (name, gates[name]["explanation"])
    evidence = report["evidence"]["independent_execution_evidence"]
    assert evidence["counts"]["approved"] == 1 and evidence["problems"] == []
    assert "cannot prove" in evidence["statement"]
    assert tree_digest(dataset) == before
    assert loads(read_bytes(tmp_path / "audit" / "audit.json"))["gates"] == report["gates"]


def test_tampered_or_incomplete_verification_evidence_is_not_a_pass(
    dataset, verified, config, tmp_path
):
    out, report = verified
    forged = tmp_path / "forged"
    shutil.copytree(out, forged)
    altered = loads(read_bytes(forged / "verification.json"))
    altered["items"][0]["result"] = "unresolved"  # not what the evidence gives
    (forged / "verification.json").write_bytes(dumps(altered))
    audit = pa.run_audit(
        dataset, tmp_path / "a1", plots=False, allow_diagnostic=True, verification=forged
    )
    gate = {g["gate"]: g for g in audit["gates"]}[
        "execution regeneration of audit-selected actions"
    ]
    assert gate["status"] == pa.FAIL and "reported unresolved" in gate["explanation"]
    missing = tmp_path / "missing"
    shutil.copytree(out, missing)
    os.remove(missing / report["items"][0]["replay_file"])
    audit = pa.run_audit(
        dataset, tmp_path / "a2", plots=False, allow_diagnostic=True, verification=missing
    )
    gate = {g["gate"]: g for g in audit["gates"]}[
        "execution regeneration of audit-selected actions"
    ]
    assert gate["status"] == pa.NOT_ESTIMABLE


def test_same_path_and_alias_inputs_are_rejected(dataset, verified, tmp_path):
    with pytest.raises(DatasetError, match="protected input"):
        verify_dataset(dataset, dataset / "verification", allow_diagnostic=True)
    os.symlink(dataset, tmp_path / "alias")
    with pytest.raises(DatasetError, match="protected input"):
        verify_dataset(dataset, tmp_path / "alias" / "v", allow_diagnostic=True)
    with pytest.raises(DatasetError, match="alias of"):
        pa.run_audit(
            dataset,
            tmp_path / "a",
            plots=False,
            allow_diagnostic=True,
            verification=tmp_path / "alias",
        )
    assert not (dataset / "verification").exists()


def test_a_decision_that_does_not_reproduce_is_a_recorded_mismatch(dataset, tmp_path):
    real = primitives.OSCArm.step

    def nudged(self, target_pos, target_rot, gripper, max_speed):  # also moves the settle
        return real(self, target_pos + 1e-9, target_rot, gripper, max_speed)

    before = tree_digest(dataset)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(primitives.OSCArm, "step", nudged)
        report = verify_dataset(dataset, tmp_path / "v", allow_diagnostic=True)
    (item,) = report["items"]
    assert item["result"] == "mismatch" and item["regenerated_status"] == "no_record"
    assert item["observation_differences"][0].startswith("restoration failed: DecisionMismatch")
    assert report["original_unchanged"] and tree_digest(dataset) == before


# --- verification-evidence ingestion -------------------------------------------------------


def evidence(dataset, config, vdir):
    from robot_uncertainty.analysis.regeneration import check_verification

    examples = loads_lines(read_bytes(dataset / "dataset" / "examples.jsonl"))
    outcomes = loads_lines(read_bytes(dataset / "dataset" / "outcomes.jsonl"))
    return check_verification(vdir, dataset, config, examples, outcomes)


def edit_report(directory, change):
    report = loads(read_bytes(directory / "verification.json"))
    change(report)
    (directory / "verification.json").write_bytes(dumps(report))


def duplicate(report, **changes):
    report["items"].append({**report["items"][0], **changes})


def symlink_replay(directory):
    item = loads(read_bytes(directory / "verification.json"))["items"][0]
    target = directory.parent / "outside.replay"
    os.replace(directory / item["replay_file"], target)
    os.symlink(target, directory / item["replay_file"])


FORGERIES = {
    "deleted plan file": (lambda d: os.remove(d / "plan" / "plan.json"), "saved regenerated plan"),
    "altered plan file": (
        lambda d: (d / "plan" / "roots_planned.jsonl").write_bytes(
            read_bytes(d / "plan" / "roots_planned.jsonl") + b"\n"
        ),
        "saved regenerated plan",
    ),
    "duplicate item": (lambda d: edit_report(d, duplicate), "duplicate items"),
    "conflicting item": (
        lambda d: edit_report(d, lambda r: duplicate(r, result="mismatch")),
        "duplicate items",
    ),
    "missing item": (lambda d: edit_report(d, lambda r: r.update(items=[])), "missing items"),
    "unexpected item": (
        lambda d: edit_report(d, lambda r: duplicate(r, example_id="smoke-grasp-000000/a1")),
        "unexpected items",
    ),
    "contradictory counts": (
        lambda d: edit_report(d, lambda r: r["counts"].update(approved=0, mismatch=1)),
        "counts disagree",
    ),
    "contradictory regenerated status": (
        lambda d: edit_report(d, lambda r: r["items"][0].update(regenerated_status="abort")),
        "regenerated record is not the reported",
    ),
    "contradictory regenerated record": (
        lambda d: edit_report(d, lambda r: r["items"][0].update(regenerated_record_id="0" * 64)),
        "regenerated record is not the reported",
    ),
    "contradictory original record": (
        lambda d: edit_report(d, lambda r: r["items"][0].update(original_record_id="1" * 64)),
        "original status or record id",
    ),
    "contradictory slot": (
        lambda d: edit_report(d, lambda r: r["items"][0].update(slot=1)),
        "root or slot",
    ),
    "wrong field type": (
        lambda d: edit_report(d, lambda r: r["items"][0].update(slot="0")),
        "wrong type",
    ),
    "relative escape": (
        lambda d: edit_report(d, lambda r: r["items"][0].update(replay_file="../outside.replay")),
        "replay path",
    ),
    "absolute path": (
        lambda d: edit_report(d, lambda r: r["items"][0].update(replay_file="/tmp/outside.replay")),
        "replay path",
    ),
    "external symlink": (symlink_replay, "symlink"),
}


@pytest.mark.parametrize("forgery", sorted(FORGERIES))
def test_forged_verification_evidence_is_named_and_never_passes(
    dataset, verified, config, tmp_path, forgery
):
    out, _ = verified
    copy = tmp_path / "forged"
    shutil.copytree(out, copy)
    change, expected = FORGERIES[forgery]
    change(copy)
    found = evidence(dataset, config, copy)
    assert any(expected in p for p in found["problems"]), found["problems"]
    if "plan" in forgery:
        assert found["plan_regenerated"] is False
    assert evidence(dataset, config, out)["problems"] == []  # the genuine report stays clean


def test_zero_selected_actions_give_no_execution_evidence(dataset, verified, config, tmp_path):
    from robot_uncertainty.analysis.regeneration import _counts

    out, _ = verified
    copy = tmp_path / "none"
    shutil.copytree(out, copy)
    nothing = {**config, "audit": {**config["audit"], "rate": 0.0}}  # selects no action
    edit_report(
        copy,
        lambda r: r.update(
            items=[], counts=_counts([]), selection={**r["selection"], "selected": []}
        ),
    )
    found = evidence(dataset, nothing, copy)
    assert found["problems"] == [] and found["counts"]["selected"] == 0
    assert found["counts"]["approved"] == found["counts"]["approved_provenance_only"] == 0
