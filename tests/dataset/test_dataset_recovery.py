import os

import numpy as np
import pytest

from robot_uncertainty.dataset import files as files_module
from robot_uncertainty.dataset import storage
from robot_uncertainty.dataset.config import make_config
from robot_uncertainty.dataset.execution import (
    RootResult,
    action_rows,
    base_root_json,
    pre_action,
)
from robot_uncertainty.dataset.files import (
    DatasetError,
    IntegrityError,
    dumps,
    loads,
    loads_lines,
    read_bytes,
    sha256,
)
from robot_uncertainty.dataset.observations import ObjectRow, PreActionObservation, flat42
from robot_uncertainty.dataset.storage import RecurringCrash, execute, write_plan

IMPL = "a" * 64
QUOTAS = {"broad": {"id": 3}, "grasp": {"id": 1}}


class Crash(Exception):
    """Stands in for a process death: it is not caught by the generator."""


def fake_pre() -> PreActionObservation:
    return PreActionObservation(
        objects=(
            ObjectRow("target", "target", [0.0, -0.05, 0.84], 0.3, [0.04, 0.04, 0.08], False),
            ObjectRow(
                "distractor", "distractor", [0.07, 0.0, 0.855], 1.0, [0.05, 0.05, 0.11], False
            ),
        ),
        goal_position=[0.0, 0.18, 0.8],
        goal_radius=0.05,
        eef_position=[-0.1, 0.0, 1.0],
        eef_yaw=1.5712849681603749,
        gripper_width=0.08,
        joint_positions=[0.0] * 7,
        robot_base_position=[-0.56, 0.0, 0.912],
        robot_base_rotation=np.eye(3),
        decision_index=0,
        targets_remaining=1,
        decisions_remaining=1,
        observation_model="exact",
    )


class FakeProcessor:
    """A simulator-free processor: synthetic artifacts, for the storage protocol only."""

    def __init__(self, config, inadmissible=(), implementation_id=IMPL, fail_on=None):
        self.config, self.inadmissible = config, set(inadmissible)
        self.implementation_id, self.fail_on = implementation_id, fail_on
        self.calls = []

    def bootstrap(self, planned):
        return None

    def process(self, planned, quota_slot):
        self.calls.append(planned["root_id"])
        if self.fail_on is not None and self.fail_on(planned["root_id"]):
            raise Crash("killed while processing, before any artifact")
        root = base_root_json(self.config, planned, quota_slot)
        if planned["root_id"] in self.inadmissible:
            root.update(admitted=False, inadmissible=["blocks interpenetrate"])
            return RootResult(root=root, timing={"construction_seconds": 0.1, "slots": []})
        pre = fake_pre()
        rows = action_rows(pre, planned["root_id"])
        root.update(
            admitted=True,
            snapshot_id="b" * 64,
            state_id="c" * 64,
            compatibility_id="d" * 64,
            actions=rows,
            legacy_tie=False,
            outcomes=[{"slot": r["slot"], "y": 1} for r in rows],
            pair_status="complete",
        )
        return RootResult(
            root=root,
            snapshot=b"synthetic snapshot",
            pre=pre,
            flat=[flat42(pre, pre_action(r)) for r in rows],
            timing={"construction_seconds": 0.1, "slots": []},
        )


@pytest.fixture
def ds(tmp_path):
    config = make_config("rec", quotas=QUOTAS, pool_code=110, role="development")
    out = tmp_path / "rec"
    write_plan(out, config)
    return out, config


def planned_roots(out):
    return loads_lines(read_bytes(out / "plan" / "roots_planned.jsonl"))


def tree(path):
    """Every file under path, with its bytes (directories included as entries)."""
    out = {}
    for current, dirs, names in os.walk(path):
        for d in dirs:
            out[os.path.relpath(os.path.join(current, d), path) + "/"] = None
        for n in names:
            full = os.path.join(current, n)
            out[os.path.relpath(full, path)] = read_bytes(full)
    return out


def test_a_complete_run_commits_every_root_and_a_rerun_skips_them(ds):
    out, config = ds
    walk = execute(out, FakeProcessor(config))
    roots = planned_roots(out)
    slots = [r for r in roots if r["slot_role"] == "quota"]
    assert [a["root_id"] for a in walk.attempts] == [r["root_id"] for r in slots]
    for r in slots:
        marker = loads(read_bytes(out / "roots" / r["root_id"] / "COMPLETE.json"))
        assert marker["implementation_id"] == IMPL and marker["admitted"] is True
    again = FakeProcessor(config)
    execute(out, again)
    assert again.calls == []


# --- interrupted writes (marker absent) ------------------------------------------------------


def crash_on_write(monkeypatch, n):
    real, count = storage.atomic_write, {"n": 0}

    def writer(path, data):
        count["n"] += 1
        if count["n"] == n:
            raise Crash(f"killed before writing {path.name}")
        real(path, data)

    monkeypatch.setattr(storage, "atomic_write", writer)


def crash_on_replace(monkeypatch, name):
    real = os.replace

    def replace(src, dst):
        if os.path.basename(dst) == name:
            raise Crash(f"killed after writing {name}.tmp")
        real(src, dst)

    monkeypatch.setattr(files_module.os, "replace", replace)


@pytest.mark.parametrize(
    "interrupt",
    [
        "write:1",
        "write:2",
        "write:3",
        "write:4",
        "write:5",
        "write:6",
        "replace:flat42.npz",
        "replace:COMPLETE.json",
    ],
)
def test_every_interrupted_write_is_abandoned_whole_and_redone(ds, monkeypatch, interrupt):
    out, config = ds
    kind, arg = interrupt.split(":")
    first = planned_roots(out)[0]["root_id"]
    with monkeypatch.context() as patch:
        if kind == "write":
            crash_on_write(patch, int(arg))
        else:
            crash_on_replace(patch, arg)
        with pytest.raises(Crash):
            execute(out, FakeProcessor(config))
    partial = tree(out / "roots" / first)
    assert "COMPLETE.json" not in partial
    if interrupt == "replace:COMPLETE.json":
        assert "COMPLETE.json.tmp" in partial and "root.json" in partial
    execute(out, FakeProcessor(config))
    assert tree(out / "abandoned" / f"{first}.1") == partial  # preserved byte for byte
    storage.validate_marker(
        storage.Dataset(out),
        planned_roots(out)[0],
        config=config,
        plan_sha256=sha256(read_bytes(out / "plan" / "plan.json")),
        implementation_id=IMPL,
        quota_slot=first,
    )


def test_orphan_artifacts_without_a_marker_are_an_uncommitted_attempt(ds):
    out, config = ds
    first = planned_roots(out)[0]["root_id"]
    orphan = out / "roots" / first
    (orphan / "audit").mkdir(parents=True)
    (orphan / "snapshot.r3").write_bytes(b"orphan")
    (orphan / "audit" / "a0.replay").write_bytes(b"orphan replay")
    execute(out, FakeProcessor(config))
    assert (out / "abandoned" / f"{first}.1" / "audit" / "a0.replay").read_bytes() == (
        b"orphan replay"
    )
    assert (out / "roots" / first / "COMPLETE.json").is_file()


def test_a_crash_before_any_artifact_leaves_no_attempt_to_count(ds):
    out, config = ds
    first = planned_roots(out)[0]["root_id"]
    with pytest.raises(Crash):
        execute(out, FakeProcessor(config, fail_on=lambda rid: rid == first))
    assert not (out / "roots" / first).exists() and not any((out / "abandoned").iterdir())
    execute(out, FakeProcessor(config))  # simply processed again: nothing was persisted


def test_recurring_abandoned_attempts_stop_without_inventing_evidence(ds, monkeypatch):
    out, config = ds
    first = planned_roots(out)[0]["root_id"]
    for _ in range(2):
        with monkeypatch.context() as patch:
            crash_on_write(patch, 2)
            with pytest.raises(Crash):
                execute(out, FakeProcessor(config))
    with pytest.raises(RecurringCrash) as stopped:
        execute(out, FakeProcessor(config))
    assert stopped.value.root_id == first and len(stopped.value.attempts) == 2
    assert not (out / "roots" / first).exists()
    preserved = tree(out / "abandoned")
    with pytest.raises(RecurringCrash):  # the guard stops before touching anything
        execute(out, FakeProcessor(config))
    assert tree(out / "abandoned") == preserved
    with pytest.raises(IntegrityError, match="unresolved"):
        storage.collect(out)  # so the dataset can never be finalised


# --- present markers: always validated, never touched ------------------------------------------


def mutate_marker(change):
    def apply(root_dir):
        marker = loads(read_bytes(root_dir / "COMPLETE.json"))
        change(marker)
        (root_dir / "COMPLETE.json").write_bytes(dumps(marker))

    return apply


def write_marker(data):
    def apply(root_dir):
        (root_dir / "COMPLETE.json").write_bytes(data)

    return apply


def edit_root_json(root_dir):
    root = loads(read_bytes(root_dir / "root.json"))
    root["split"] = "calibration" if root["split"] != "calibration" else "train"
    data = dumps(root)
    (root_dir / "root.json").write_bytes(data)
    marker = loads(read_bytes(root_dir / "COMPLETE.json"))
    marker["files"]["root.json"] = sha256(data)
    marker["deterministic_sha256"] = storage.deterministic_sha256(marker["files"])
    (root_dir / "COMPLETE.json").write_bytes(dumps(marker))


INVALID = {
    "truncated": (
        lambda d: (d / "COMPLETE.json").write_bytes(read_bytes(d / "COMPLETE.json")[:-7]),
        1,
    ),
    "null": (write_marker(b"null"), 2),
    "empty object": (write_marker(b"{}"), 2),
    "duplicate keys": (
        lambda d: (d / "COMPLETE.json").write_bytes(
            read_bytes(d / "COMPLETE.json")[:-1] + b',"admitted":true}'
        ),
        1,
    ),
    "files null": (mutate_marker(lambda m: m.update(files=None)), 2),
    "admitted str": (mutate_marker(lambda m: m.update(admitted="yes")), 2),
    "non-hex hash": (mutate_marker(lambda m: m["files"].update({"root.json": "xyz"})), 2),
    "missing key": (mutate_marker(lambda m: m.pop("plan_sha256")), 2),
    "extra key": (mutate_marker(lambda m: m.update(note="hi")), 2),
    "marker version": (mutate_marker(lambda m: m.update(marker_version=2)), 3),
    "dataset id": (mutate_marker(lambda m: m.update(dataset_id="other")), 3),
    "root id": (mutate_marker(lambda m: m.update(root_id="rec-broad-999999")), 3),
    "config id": (mutate_marker(lambda m: m.update(config_id="e" * 64)), 3),
    "plan hash": (mutate_marker(lambda m: m.update(plan_sha256="e" * 64)), 3),
    "implementation": (mutate_marker(lambda m: m.update(implementation_id="e" * 64)), 3),
    "absolute path": (mutate_marker(lambda m: m["files"].update({"/etc/passwd": "0" * 64})), 4),
    "dotdot path": (mutate_marker(lambda m: m["files"].update({"../x": "0" * 64})), 4),
    "tmp path": (mutate_marker(lambda m: m["files"].update({"root.json.tmp": "0" * 64})), 4),
    "listed file missing": (lambda d: (d / "flat42.npz").unlink(), 5),
    "unlisted file": (lambda d: (d / "extra.txt").write_bytes(b"x"), 5),
    "leftover marker tmp": (lambda d: (d / "COMPLETE.json.tmp").write_bytes(b"{}"), 5),
    "altered file": (
        lambda d: (d / "observation.npz").write_bytes(read_bytes(d / "observation.npz") + b"\0"),
        6,
    ),
    "root.json inconsistent": (edit_root_json, 7),
}


@pytest.mark.parametrize("case", sorted(INVALID))
def test_a_present_invalid_marker_is_fatal_and_leaves_the_root_untouched(ds, case):
    out, config = ds
    execute(out, FakeProcessor(config))
    target = out / "roots" / planned_roots(out)[1]["root_id"]
    damage, check = INVALID[case]
    damage(target)
    before, abandoned = tree(target), tree(out / "abandoned")
    with pytest.raises(IntegrityError, match=f"check {check} "):
        execute(out, FakeProcessor(config))
    assert tree(target) == before and tree(out / "abandoned") == abandoned


def test_a_symlinked_root_directory_is_refused(ds, tmp_path):
    out, config = ds
    execute(out, FakeProcessor(config))
    rid = planned_roots(out)[0]["root_id"]
    elsewhere = tmp_path / "elsewhere"
    os.rename(out / "roots" / rid, elsewhere)
    os.symlink(elsewhere, out / "roots" / rid)
    with pytest.raises(IntegrityError, match="real directory"):
        execute(out, FakeProcessor(config))


def test_markers_from_another_implementation_are_fatal(ds):
    out, config = ds
    execute(out, FakeProcessor(config))
    with pytest.raises(IntegrityError, match="check 3"):
        execute(out, FakeProcessor(config, implementation_id="f" * 64))


def test_a_finalised_dataset_is_never_executed_again(ds):
    out, config = ds
    execute(out, FakeProcessor(config))
    (out / "FINALISED").write_bytes(b"{}")
    with pytest.raises(DatasetError, match="finalised"):
        execute(out, FakeProcessor(config))
    with pytest.raises(DatasetError, match="already finalised"):
        storage.assemble(out)


# --- reserves and accounting -----------------------------------------------------------------


def test_replacement_chains_keep_the_quota_slot_and_count_once(ds):
    out, config = ds
    roots = planned_roots(out)
    cell = [r for r in roots if (r["component"], r["band"]) == ("broad", "id")]
    slot = cell[0]
    same = [r for r in cell[3:] if r["split"] == slot["split"]]
    assert len(same) >= 2
    walk = execute(out, FakeProcessor(config, inadmissible={slot["root_id"], same[0]["root_id"]}))
    cell_count = walk.accounting["broad/id"]
    assert cell_count["slots"] == 3 and cell_count["fulfilled"] == 3 and cell_count["short"] == 0
    assert cell_count["attempts"] == 5 and cell_count["inadmissible"] == 2
    assert cell_count["reserves_attempted"] == 2
    assert len(cell_count["unused_reserves"]) == len(cell) - 3 - 2
    filled = loads(read_bytes(out / "roots" / same[1]["root_id"] / "root.json"))
    assert filled["quota_slot"] == slot["root_id"] and filled["split"] == slot["split"]
    refused = loads(read_bytes(out / "roots" / slot["root_id"] / "root.json"))
    assert refused["admitted"] is False and refused["inadmissible"]
    assert sorted(os.listdir(out / "roots" / slot["root_id"])) == [
        "COMPLETE.json",
        "root.json",
        "timing.json",
    ]
    again = FakeProcessor(config, inadmissible={slot["root_id"], same[0]["root_id"]})
    assert execute(out, again).accounting == walk.accounting and again.calls == []


def test_reserve_exhaustion_records_a_short_slot_without_extending_the_plan(ds):
    out, config = ds
    plan_before = tree(out / "plan")
    roots = planned_roots(out)
    cell = [r for r in roots if (r["component"], r["band"]) == ("broad", "id")]
    slot = cell[0]
    refused = {slot["root_id"]} | {r["root_id"] for r in cell[3:] if r["split"] == slot["split"]}
    walk = execute(out, FakeProcessor(config, inadmissible=refused))
    cell_count = walk.accounting["broad/id"]
    assert cell_count["short"] == 1 and cell_count["short_slots"] == [slot["root_id"]]
    assert cell_count["fulfilled"] == 2 and cell_count["slots"] == 3
    assert tree(out / "plan") == plan_before


def test_a_projection_that_does_not_recompute_from_storage_is_never_committed(ds):
    out, config = ds

    class Wrong(FakeProcessor):
        def process(self, planned, quota_slot):
            result = super().process(planned, quota_slot)
            result.flat = [np.zeros(42) for _ in result.flat]
            return result

    with pytest.raises(IntegrityError, match="flat42 does not recompute"):
        execute(out, Wrong(config))
    first = planned_roots(out)[0]["root_id"]
    assert not (out / "roots" / first / "COMPLETE.json").exists()
