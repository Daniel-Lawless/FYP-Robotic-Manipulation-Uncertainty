"""Simulator-free regression tests of the M3.1 scalability correction: the stage index
(validate.StageIndex) against verbatim copies of the previous linear-scan lookups, main-scale
schedule and task construction, the absence of per-root re-indexing, the in-invocation reuse
of a verified plan (run.VerifiedPlan) and its refusal when inputs changed, record-presence
rules, truncated bundle tables and unsafe plan entries."""

import dataclasses
import json
import os
from pathlib import Path

import pytest

pytest.importorskip("mujoco")

import dev_synthetic as DS  # noqa: E402
import stochastic_synthetic as S  # noqa: E402

from robot_uncertainty.dataset.files import IntegrityError  # noqa: E402
from robot_uncertainty.stochastic import devplan, devset, validate  # noqa: E402
from robot_uncertainty.stochastic import plan as planning  # noqa: E402
from robot_uncertainty.stochastic import run as running  # noqa: E402

# --- the previous implementation (verbatim, for parity) ----------------------------------------


def _previous_stage_roots(plan):
    by_id = {r["root_id"]: r for r in plan["roots"]}
    return [by_id[x["root_id"]] for x in validate.stage_definition(plan)["roots"]]


def _previous_root_units(plan, root):
    rid = root["root_id"]
    spec = validate.study_spec(plan)
    stage = validate.stage_definition(plan)
    planned = next(x for x in stage["roots"] if x["root_id"] == rid)
    repeat = next((r for r in stage["repeats"] if r["root_id"] == rid), None)
    by_rollout = {p["rollout"]: p for p in root["perturbations"]}
    actions = {a["slot"]: a for a in root["actions"]}
    units = []

    def unit(kind, slot, rollout, uid, retain):
        p = None if rollout is None else by_rollout[rollout]
        units.append(
            {
                "index": len(units),
                "unit_id": uid,
                "root_id": rid,
                "count": root["count"],
                "component": root["component"],
                "kind": kind,
                "slot": slot,
                "is_baseline": actions[slot]["is_baseline"],
                "rollout": rollout,
                "seed_key": None if p is None else list(planning.seed_key(spec, rid, rollout)),
                "perturbation": None
                if p is None
                else {k: p[k] for k in ("perturbation_id", "dx", "dy", "dyaw")},
                "perturbation_id": None if p is None else p["perturbation_id"],
                "action_id": actions[slot]["action_id"],
                "snapshot_id": root["snapshot"]["snapshot_id"],
                "retain": retain,
            }
        )

    if planned["references"]:
        for s in (0, 1):
            unit("reference", s, None, f"{rid}/ref/a{s}", [])
    for r in range(*planned["rollouts"]):
        for s in (0, 1):
            retain = []
            if r == planned["audit_rollout"]:
                retain.append("audit")
            if repeat and r == repeat["rollout"]:
                retain.append("repeat_original")
            unit("stochastic", s, r, f"{rid}/r{r:02d}/a{s}", retain)
    if repeat:
        r = repeat["rollout"]
        for s in repeat["order"]:
            unit("repeat", s, r, f"{rid}/rep{r:02d}/a{s}", ["repeat"])
    return units


def _previous_schedule(plan):
    return [u for r in _previous_stage_roots(plan) for u in _previous_root_units(plan, r)]


def _plans():
    """Stage A, Stage B (a stage view) and Stage D plans."""
    a = S.synthetic_plan(stage_a_prefix={"broad": 2, "focused_grasp": 1})
    b = validate.stage_view(a, validate.stage_b_definition(a))
    d = DS.schedule_plan(DS.scaled_spec(40, study=DS.TEST.study))
    return {"A": a, "B": b, "D": d}


@pytest.fixture(autouse=True)
def _specs(monkeypatch):
    monkeypatch.setitem(devplan.SPECS, DS.TEST.study, DS.TEST)
    for n in (40, 200, 1000):
        spec = DS.scaled_spec(n)
        monkeypatch.setitem(devplan.SPECS, spec.study, spec)


# --- parity -------------------------------------------------------------------------------------


@pytest.mark.parametrize("stage", ["A", "B", "D"])
def test_indexed_schedule_and_units_equal_the_previous_implementation(stage):
    plan = _plans()[stage]
    idx = validate.stage_index(plan)
    assert validate.schedule(plan) == validate.schedule(plan, idx) == _previous_schedule(plan)
    assert validate.stage_roots(plan, idx) == _previous_stage_roots(plan)
    assert [r["root_id"] for r in idx.roots] == [x["root_id"] for x in idx.stage["roots"]]
    for root in plan["roots"]:
        if root["root_id"] in idx.planned:
            assert validate.root_units(plan, root, idx) == _previous_root_units(plan, root)
            assert idx.root(root["root_id"]) is root
        else:  # a plan root outside the stage (Stage A prefix) is not a stage root
            assert idx.root(root["root_id"]) is None
            with pytest.raises(StopIteration):
                _previous_root_units(plan, root)
            with pytest.raises(validate.RunError, match="not a root of the plan's stage"):
                validate.root_units(plan, root, idx)
    assert digest_of(plan) == validate.digest(_previous_schedule(plan))


def digest_of(plan):
    return validate.digest(validate.schedule(plan, validate.stage_index(plan)))


def test_lookups_keep_the_first_stage_entry_and_repeat_as_next_did():
    plan = _plans()["D"]
    rid = plan["stage"]["roots"][3]["root_id"]
    dup = dict(plan["stage"]["roots"][3], audit_rollout="second")
    view = validate.stage_view(plan, {**plan["stage"], "roots": [*plan["stage"]["roots"], dup]})
    idx = validate.stage_index(view)
    assert idx.planned[rid]["audit_rollout"] != "second"
    root = idx.by_id[rid]
    assert validate.root_units(view, root, idx) == _previous_root_units(view, root)


def test_an_index_of_another_plan_or_view_is_refused():
    plans = _plans()
    a_index = validate.stage_index(plans["A"])
    with pytest.raises(validate.RunError, match="another plan"):
        validate.schedule(plans["B"], a_index)
    with pytest.raises(validate.RunError, match="another plan"):
        validate.root_units(plans["B"], plans["B"]["roots"][0], a_index)
    with pytest.raises(validate.RunError, match="another plan"):
        running.make_task(Path("."), {}, plans["B"], "x", [], "i", a_index)


def test_make_task_binds_the_same_units_as_before(tmp_path):
    plan = _plans()["D"]
    idx = validate.stage_index(plan)
    run = {
        "plan_dir": "p",
        "plan_sha256": "s",
        "run_id": "r",
        "implementation_id": "i",
        "mode": "diagnostic",
        "stage": "D",
        "stop_conditions": {"technical_halt": 0},
    }
    for root in idx.roots:
        task = running.make_task(tmp_path, run, plan, root["root_id"], [], "inv", idx)
        assert task["units_sha256"] == validate.digest(_previous_root_units(plan, root))
        assert task == running.make_task(tmp_path, run, plan, root["root_id"], [], "inv")


def test_a_non_formal_task_never_reads_technical_approvals(tmp_path, monkeypatch):
    """Stages A, B and D (historical): no approval is read, with or without a supplied
    collection, and the task is the one built before."""
    plan = _plans()["D"]
    idx = validate.stage_index(plan)
    run = {
        "plan_dir": "p",
        "plan_sha256": "s",
        "run_id": "r",
        "implementation_id": "i",
        "mode": "diagnostic",
        "stage": "D",
        "stop_conditions": {"technical_halt": 0},
    }
    (tmp_path / validate.APPROVALS).mkdir()

    def refuse(*a, **k):
        raise AssertionError("a non-formal stage read technical approvals")

    monkeypatch.setattr(validate, "required_units", refuse)
    monkeypatch.setattr(validate, "approved_technical", refuse)
    rid = idx.roots[0]["root_id"]
    task = running.make_task(tmp_path, run, plan, rid, [], "inv", idx)
    assert task["technical_approved"] == [] and not task["formal"]
    assert task == running.make_task(
        tmp_path, run, plan, rid, [], "inv", idx, technical_approved=[]
    )


# --- main scale -----------------------------------------------------------------------------


def test_main_scale_schedule_and_tasks_index_the_plan_once(monkeypatch, tmp_path):
    plan = DS.schedule_plan(devplan.M3_DEV)
    calls = {"n": 0}
    real = validate.stage_index

    def counted(p):
        calls["n"] += 1
        return real(p)

    monkeypatch.setattr(validate, "stage_index", counted)
    idx = validate.stage_index(plan)
    units = validate.schedule(plan, idx)
    run = {
        "plan_dir": "p",
        "plan_sha256": "s",
        "run_id": "r",
        "implementation_id": "i",
        "mode": "diagnostic",
        "stage": "D",
        "stop_conditions": {"technical_halt": 300},
    }
    tasks = [
        running.make_task(tmp_path, run, plan, r["root_id"], [], "inv", idx) for r in idx.roots
    ]
    assert calls["n"] == 1  # one index for the schedule and 15,000 tasks
    assert len(idx.roots) == 15_000 and len(tasks) == 15_000
    assert len(units) == 30_060 and len({u["unit_id"] for u in units}) == 30_060
    assert validate.technical_halt("D", len(units)) == 300
    # a sample of roots: the units bound in each task are the previous implementation's
    for k in range(0, 15_000, 1499):
        root = idx.roots[k]
        assert tasks[k]["units_sha256"] == validate.digest(_previous_root_units(plan, root))


def _count_indexing(monkeypatch):
    calls = {"n": 0}
    real = validate.stage_index

    def counted(p):
        calls["n"] += 1
        return real(p)

    monkeypatch.setattr(validate, "stage_index", counted)
    return calls


@pytest.mark.parametrize("per_count", [3, 12])
def test_execution_and_aggregation_index_per_invocation_not_per_root(
    tmp_path, monkeypatch, per_count
):
    """The number of stage indexings of create + execute + aggregate (+ validate_aggregate)
    does not depend on the number of roots."""
    spec = dataclasses.replace(
        DS.TEST,
        splits=(("training", per_count), ("validation", per_count), ("calibration", per_count)),
        training_subsets=(per_count,),
    )
    monkeypatch.setitem(devplan.SPECS, spec.study, spec)
    plan, data = DS.build_plan(spec=spec)
    plan_dir = DS.write_plan(tmp_path, plan, data)
    DS.install(monkeypatch, plan, plan_dir, DS.script())
    calls = _count_indexing(monkeypatch)
    run, verified = running.create_run_verified(plan_dir, tmp_path / "run", "diagnostic", 1, "D")
    after_create = calls["n"]
    out = S.execute(tmp_path / "run", 1)
    assert out["complete"]
    validate.validate_aggregate(tmp_path / "run", *running.load_run(tmp_path / "run"))
    # create 1; execute: load_run's schedule 1, the invocation 1, the worker's plan view 1,
    # aggregate's load_run 1 and aggregate 1; then load_run 1 and validate_aggregate 1:
    # the same for 15 and 60 roots
    assert (after_create, calls["n"]) == (1, 8)


def test_the_worker_indexes_its_plan_view_once(monkeypatch, tmp_path):
    plan, data = DS.build_plan()
    plan_dir = DS.write_plan(tmp_path, plan, data)
    DS.install(monkeypatch, plan, plan_dir, DS.script())
    calls = _count_indexing(monkeypatch)
    task = {
        "plan_dir": str(plan_dir),
        "plan_sha256": planning.sha256_bytes((plan_dir / "plan.json").read_bytes()),
        "stage_sha256": None,
    }
    for _ in range(5):
        running._plan(task)
    assert calls["n"] == 1


# --- reuse of a verified plan within one invocation -------------------------------------------


def _counting_verifier(monkeypatch, plan, plan_dir):
    calls = {"n": 0}
    sha = planning.sha256_bytes((plan_dir / "plan.json").read_bytes())

    def verify(d):
        calls["n"] += 1
        if planning.sha256_bytes((Path(d) / "plan.json").read_bytes()) != sha:
            raise planning.PlanError("the plan does not verify")
        return plan, sha

    monkeypatch.setattr(running, "verify_any_plan", verify)
    return calls


def _setup(tmp_path, monkeypatch):
    plan, data = DS.build_plan()
    plan_dir = DS.write_plan(tmp_path, plan, data)
    DS.install(monkeypatch, plan, plan_dir, DS.script())
    calls = _counting_verifier(monkeypatch, plan, plan_dir)
    return plan, plan_dir, calls


def test_run_reuses_its_verification_through_execution_and_aggregation(tmp_path, monkeypatch):
    plan, plan_dir, calls = _setup(tmp_path, monkeypatch)
    run, verified = running.create_run_verified(plan_dir, tmp_path / "run", "diagnostic", 1, "D")
    assert verified is not None and verified.plan_dir == str(plan_dir.resolve())
    assert calls["n"] == 1
    out = S.execute(tmp_path / "run", 1, verified=verified)
    assert out["complete"] and calls["n"] == 1  # create only: execute and aggregate reuse it


def test_resume_without_a_verification_verifies_once_and_aggregation_reuses_it(
    tmp_path, monkeypatch
):
    plan, plan_dir, calls = _setup(tmp_path, monkeypatch)
    running.create_run(plan_dir, tmp_path / "run", "diagnostic", 1, stage="D")
    out = S.execute(tmp_path / "run", 1)
    assert out["complete"] and calls["n"] == 2  # create, then the resume entry point


@pytest.mark.parametrize(
    "change",
    ["plan.json", "observations", "extra file", "removed file", "symlink", "other directory"],
)
def test_changed_inputs_are_verified_again(tmp_path, monkeypatch, change):
    plan, plan_dir, calls = _setup(tmp_path, monkeypatch)
    run, verified = running.create_run_verified(plan_dir, tmp_path / "run", "diagnostic", 1, "D")
    if change == "plan.json":
        (plan_dir / "plan.json").write_bytes((plan_dir / "plan.json").read_bytes() + b"\n")
    elif change == "observations":
        p = plan_dir / devplan.OBSERVATIONS_FILE
        p.write_bytes(p.read_bytes() + b"\0")
    elif change == "extra file":
        (plan_dir / "extra.json").write_bytes(b"{}")
    elif change == "removed file":
        (plan_dir / devplan.OBSERVATIONS_FILE).unlink()
    elif change == "symlink":
        (tmp_path / "elsewhere").write_bytes(b"x")
        (plan_dir / "link").symlink_to(tmp_path / "elsewhere")
    else:
        verified = dataclasses.replace(verified, plan_dir=str(tmp_path / "another"))
    if change == "plan.json":
        with pytest.raises(planning.PlanError):
            S.execute(tmp_path / "run", 1, verified=verified)
    else:
        S.execute(tmp_path / "run", 1, verified=verified)
    # the complete verification ran again; a plan holding a link is never fingerprinted,
    # so aggregation verifies it once more
    assert calls["n"] == (3 if change == "symlink" else 2)


def test_a_plan_changed_during_verification_is_never_reused(tmp_path, monkeypatch):
    plan, plan_dir, calls = _setup(tmp_path, monkeypatch)
    real = running.verify_any_plan

    def verify_then_change(d):
        out = real(d)
        (plan_dir / "late.json").write_bytes(b"{}")
        return out

    monkeypatch.setattr(running, "verify_any_plan", verify_then_change)
    run, verified = running.create_run_verified(plan_dir, tmp_path / "run", "diagnostic", 1, "D")
    assert verified is None


def test_reuse_does_not_skip_the_implementation_preflight(tmp_path, monkeypatch):
    plan, plan_dir, calls = _setup(tmp_path, monkeypatch)
    sc = DS.script()
    monkeypatch.setattr(running, "_attempt", sc.attempt)
    run, verified = running.create_run_verified(plan_dir, tmp_path / "run", "diagnostic", 1, "D")
    fields = {
        f.name: getattr(DS.REAL, f.name)
        for f in dataclasses.fields(DS.REAL)
        if f.name not in ("status", "implementation_id", "identity_id")
    }
    fields["sources"] = (("src/robot_uncertainty/sim/replay.py", "2" * 64),)
    other = running.replay._new_identity(**fields)
    monkeypatch.setattr(running.replay, "execution_identity", lambda c: other)
    with pytest.raises(running.RunError, match="preflight"):
        S.execute(tmp_path / "run", 1, verified=verified)
    assert sum(sc.calls.values()) == 0


def test_the_fingerprint_refuses_links_and_missing_directories(tmp_path):
    d = tmp_path / "plan"
    d.mkdir()
    (d / "a").write_bytes(b"1")
    assert running.plan_fingerprint(d) == (("a", planning.sha256_bytes(b"1")),)
    assert running.plan_fingerprint(tmp_path / "missing") is None
    (tmp_path / "alias").symlink_to(d)
    assert running.plan_fingerprint(tmp_path / "alias") is None
    (d / "b").symlink_to(d / "a")
    assert running.plan_fingerprint(d) is None


# --- record presence ----------------------------------------------------------------------------


def _summary(**kw):
    unit = validate.root_units(_plans()["D"], _plans()["D"]["roots"][0])[0]
    s = running._base_summary(unit)
    s.update(kw)
    return unit, s


RUN = {"implementation_id": "i" * 64, "mode": "diagnostic"}
TECH = {"status": "technical", "y": None, "technical_cause": "IncompleteTrace", "error": "x"}
WITH = {
    "record_id": "a" * 64,
    "identity_id": "b" * 64,
    "implementation_id": "i" * 64,
    "identity_status": "modified",
}


@pytest.mark.parametrize(
    "fields, problem",
    [
        ({**TECH, "has_record": True, **WITH}, None),
        ({**TECH, "has_record": False, "record_id": None}, None),
        ({**TECH, "has_record": True, **WITH, "record_id": None}, "valid record_id"),
        ({**TECH, "has_record": True, **WITH, "record_id": "x"}, "valid record_id"),
        ({**TECH, "has_record": True, **WITH, "identity_id": None}, "valid record_id"),
        ({**TECH, "has_record": True, **WITH, "identity_status": None}, "identity status"),
        ({**TECH, "has_record": False, "identity_id": "b" * 64}, "without a record"),
        ({**TECH, "has_record": False, "record_id": "a" * 64}, "without a record"),
        ({**TECH, "has_record": None}, "not a boolean"),
        ({**TECH, "has_record": "yes", **WITH}, "not a boolean"),
    ],
)
def test_record_presence_rules_for_technical_attempts(fields, problem):
    unit, s = _summary(**fields)
    problems = validate.summary_problems(unit, s, RUN)
    if problem is None:
        assert problems == []
    else:
        assert any(problem in p for p in problems), problems


def _technical_bundle(tmp_path, monkeypatch):
    spec = dataclasses.replace(
        DS.TEST,
        study="m3_dev_v1_synthetic_big",
        splits=(("training", 20), ("validation", 20), ("calibration", 20)),
        training_subsets=(10, 20),
    )
    monkeypatch.setitem(devplan.SPECS, spec.study, spec)
    plan, data = DS.build_plan(spec=spec)
    rid = plan["roots"][0]["root_id"]
    outcomes = {f"{rid}/r00/a0": "technical", f"{rid}/r00/a1": "partial"}
    *_, bundle, _ = DS.run_to_bundle(tmp_path, monkeypatch, outcomes, plan=(plan, data))
    return spec, bundle


def _reseal(bundle, name, rows, spec):
    for p in bundle.iterdir():
        os.chmod(p, 0o644)
    raw = {n: (bundle / n).read_bytes() for n in devset.FILES}
    raw[name] = devset.dumps_lines(rows)
    all_rows = {
        k: devset.loads_lines(raw[f"{k}.jsonl"])
        for k in ("roots", "examples", "outcomes", "diagnostics", "repeats")
    }
    acc = json.loads(raw["accounting.json"])
    try:
        raw["accounting.json"] = devset.dumps(
            {"planning": acc["planning"], **devset.accounting(spec, all_rows)}
        )
    except (ValueError, KeyError):  # truncated rows cannot be accounted: leave it
        pass
    for n, b in raw.items():
        (bundle / n).write_bytes(b)
    manifest = devset.dumps(
        {"schema": devset.SCHEMA, "files": {n: devset.sha256(raw[n]) for n in sorted(raw)}}
    )
    (bundle / devset.MANIFEST).write_bytes(manifest)
    (bundle / devset.MARKER).write_bytes(
        devset.dumps({"schema": devset.SCHEMA, "manifest_sha256": devset.sha256(manifest)})
    )


@pytest.mark.parametrize(
    "slot, change, message",
    [
        (0, {"record_id": "a" * 64}, "without a record"),  # no record, yet a record id
        (0, {"identity_id": "b" * 64}, "without a record"),
        (1, {"record_id": None}, "valid record_id"),  # partial record without its id
        (1, {"identity_status": None}, "identity status"),
        (1, {"has_record": 1}, "not a boolean"),
    ],
)
def test_bundles_refuse_inconsistent_technical_record_presence(
    tmp_path, monkeypatch, slot, change, message
):
    spec, bundle = _technical_bundle(tmp_path, monkeypatch)
    rows = devset.loads_lines((bundle / "outcomes.jsonl").read_bytes())
    assert rows[slot]["status"] == "technical"
    rows[slot].update(change)
    _reseal(bundle, "outcomes.jsonl", rows, spec)
    with pytest.raises(IntegrityError, match=message):
        devset.check_bundle(bundle)


@pytest.mark.parametrize("table", ["outcomes", "diagnostics", "examples", "roots"])
def test_truncated_tables_are_integrity_errors(tmp_path, monkeypatch, table):
    *_, bundle, _ = DS.run_to_bundle(tmp_path, monkeypatch)
    rows = devset.loads_lines((bundle / f"{table}.jsonl").read_bytes())
    _reseal(bundle, f"{table}.jsonl", rows[:-1], DS.TEST)
    with pytest.raises(IntegrityError):
        devset.check_bundle(bundle)


# --- unsafe development plan entries -------------------------------------------------------------


@pytest.mark.parametrize("where", ["file", "directory", "plan"])
def test_development_plan_verification_refuses_symlinks(tmp_path, where):
    plan, data = DS.build_plan()
    d = DS.write_plan(tmp_path, plan, data)
    (d / "SHA256SUMS").write_text(
        "".join(
            f"{planning.sha256_bytes((d / n).read_bytes())}  {n}\n"
            for n in ("plan.json", devplan.OBSERVATIONS_FILE)
        )
    )
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside" / "x.snapshot").write_bytes(b"x")
    if where == "file":
        (d / "snapshots").mkdir()
        (d / "snapshots" / "a.snapshot").symlink_to(tmp_path / "outside" / "x.snapshot")
        target = d
    elif where == "directory":
        (d / "snapshots").symlink_to(tmp_path / "outside")
        target = d
    else:
        (tmp_path / "alias").symlink_to(d)
        target = tmp_path / "alias"
    with pytest.raises(planning.PlanError, match="unsafe|not a real"):
        devplan.verify_plan(target, log=lambda m: None)
