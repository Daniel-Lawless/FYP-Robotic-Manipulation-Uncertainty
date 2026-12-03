"""Durable attempts, recovery, stops, semantic validation and reproducibility accounting of
the Stage A runner, on synthetic runs (threads stand in for worker processes; the runner's
commit, recovery, stop, validation and aggregation code is the real code)."""

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

import stochastic_synthetic as synthetic  # noqa: E402
from stochastic_synthetic import (  # noqa: E402
    Script,
    execute,
    install,
    make_run,
    record_dict,
    synthetic_plan,
    task_for,
    to_record,
    wait_for,
)

from robot_uncertainty.stochastic import acceptance, analyse, diagnostics, validate  # noqa: E402
from robot_uncertainty.stochastic import run as running  # noqa: E402


class Killed(BaseException):
    """Ends a synthetic worker abruptly, as SIGKILL would (not caught by execute_shard)."""


def one_root(draws=3, count=0):
    return synthetic_plan(draws=draws, per_count={count: {"broad": 1}})


def tech_rollout(plan):
    """A rollout of the first root that is not its repeat's (so the repeat is resolvable)."""
    rid = plan["roots"][0]["root_id"]
    rep = next(r for r in plan["stage_a"]["repeats"] if r["root_id"] == rid)["rollout"]
    return next(r for r in range(3) if r != rep)


def tech_uid(plan):
    return f"{plan['roots'][0]['root_id']}/r{tech_rollout(plan):02d}/a0"


@pytest.fixture
def complete_run(tmp_path, monkeypatch):
    plan = synthetic_plan(draws=3, per_count={0: {"broad": 1}, 1: {"broad": 1, "focused_grasp": 1}})
    run_dir, run = make_run(tmp_path, plan)
    t = tech_uid(plan)
    script = Script({t: "technical", t[:-1] + "1": "failure"})
    install(monkeypatch, plan, run, script)
    out = execute(run_dir, 2)
    assert out["complete"], out
    return run_dir, run, plan, script


def units_of(plan, i=0):
    return validate.root_units(plan, plan["roots"][i])


# --- a complete run --------------------------------------------------------------------------


def test_a_complete_run_has_one_validated_result_per_planned_attempt(complete_run):
    run_dir, run, plan, script = complete_run
    v = validate.validate_aggregate(run_dir, run, plan)
    planned = [u["unit_id"] for u in validate.schedule(plan)]
    assert [e["unit_id"] for e in v["executions"]] == planned
    assert set(script.calls.values()) == {1} and sorted(script.calls) == sorted(planned)
    assert v["aggregate"]["complete"] and v["aggregate"]["executions"] == len(planned)
    assert v["repeats"]["approved"] == v["repeats"]["planned"] == 4  # one per count, 2 rows


# --- durable attempts and recovery ---------------------------------------------------------------


def interrupted_root(tmp_path, monkeypatch, outcomes, kill_index):
    plan = one_root()
    run_dir, run = make_run(tmp_path, plan)
    units = units_of(plan)

    def kill(unit):
        raise Killed()

    script = Script(outcomes, hooks={units[kill_index]["unit_id"]: kill})
    install(monkeypatch, plan, run, script)
    with pytest.raises(Killed):
        running.execute_shard(task_for(run_dir, run, plan, units[0]["root_id"], "first"))
    script.hooks = {}
    return run_dir, run, plan, units, script


def test_a_committed_technical_attempt_is_never_executed_again(tmp_path, monkeypatch):
    plan = one_root()
    units = units_of(plan)
    outcomes = {units[2]["unit_id"]: "technical", units[3]["unit_id"]: "partial"}
    run_dir, run, plan, units, script = interrupted_root(tmp_path, monkeypatch, outcomes, 5)
    d = validate.shard_dir(run_dir, units[0]["root_id"])
    before = {p.name: p.read_bytes() for p in (d / "attempts").iterdir()}
    replays = {p.name: p.read_bytes() for p in (d / "replays").iterdir()}
    assert sorted(before) == [f"{i:03d}.json" for i in range(5)]
    assert json.loads((d / "INFLIGHT.json").read_bytes())["unit_id"] == units[5]["unit_id"]
    out = execute(run_dir, 1)
    assert out["complete"]
    assert {
        p.name: p.read_bytes() for p in (d / "attempts").iterdir() if p.name in before
    } == before
    assert {n: (d / "replays" / n).read_bytes() for n in replays} == replays
    calls = {u["unit_id"]: script.calls[u["unit_id"]] for u in units}
    assert calls[units[2]["unit_id"]] == calls[units[3]["unit_id"]] == 1  # technical: once
    assert calls[units[5]["unit_id"]] == 2  # interrupted: no result, executed again
    assert all(n == 1 for uid, n in calls.items() if uid != units[5]["unit_id"])
    v = validate.validate_aggregate(run_dir, run, plan)
    assert [e["unit_id"] for e in v["executions"]] == [u["unit_id"] for u in units]
    tech = v["executions"][2]
    assert (tech["status"], tech["technical_cause"], tech["has_record"]) == (
        "technical",
        "ExecutionFailed",
        False,
    )
    partial = v["executions"][3]
    assert partial["has_record"] and "technical" in partial["retained"]["reasons"]
    (manifest,) = [
        json.loads(p.read_bytes()) for p in (run_dir / "interrupted").rglob("MANIFEST.json")
    ]
    assert manifest["inflight"]["unit_id"] == units[5]["unit_id"]
    assert manifest["committed_attempts"] == 5
    assert manifest["classification"].startswith("interrupted attempt")
    assert (run_dir / "interruptions.jsonl").read_text().count("\n") == 1
    invocations = [
        json.loads((d / "attempts" / f"{i:03d}.json").read_bytes())["executed"]["invocation"]
        for i in range(len(units))
    ]
    assert invocations[:5] == ["first"] * 5 and len(set(invocations[5:])) == 1


def test_recovery_validates_committed_evidence_before_restarting_anything(tmp_path, monkeypatch):
    run_dir, run, plan, units, script = interrupted_root(tmp_path, monkeypatch, {}, 5)
    d = validate.shard_dir(run_dir, units[0]["root_id"])
    p = d / "attempts" / "002.json"
    a = json.loads(p.read_bytes())
    a["summary"]["y"] = 0  # contradicts the status
    p.write_bytes(json.dumps(a).encode())
    with pytest.raises(validate.EvidenceError, match="label"):
        execute(run_dir, 1)
    assert (d / "INFLIGHT.json").exists() and not (run_dir / "interrupted").exists()
    assert sum(script.calls.values()) == 6  # 5 committed + the killed one; none after


def test_unexplained_replay_evidence_is_refused(tmp_path, monkeypatch):
    run_dir, run, plan, units, script = interrupted_root(tmp_path, monkeypatch, {}, 5)
    d = validate.shard_dir(run_dir, units[0]["root_id"])
    (d / "replays" / "r09.a0.replay").write_bytes(b"?")
    with pytest.raises(running.RunError, match="unexplained replay"):
        execute(run_dir, 1)


def test_a_half_written_replay_of_the_interrupted_attempt_is_preserved(tmp_path, monkeypatch):
    plan = one_root()
    units = units_of(plan)
    audit = next(u for u in units if "audit" in u["retain"] and u["index"] >= 2)
    run_dir, run, plan, units, script = interrupted_root(tmp_path, monkeypatch, {}, audit["index"])
    d = validate.shard_dir(run_dir, units[0]["root_id"])
    (d / validate.replay_file(audit)).write_bytes(b"half")  # replay written, attempt not
    out = execute(run_dir, 1)
    assert out["complete"]
    (m,) = [json.loads(p.read_bytes()) for p in (run_dir / "interrupted").rglob("MANIFEST.json")]
    assert validate.replay_file(audit) in m["moved"]
    validate.validate_aggregate(run_dir, run, plan)


def test_an_attempt_is_committed_once(tmp_path):
    p = tmp_path / "000.json"
    running._write_new(p, b"a")
    with pytest.raises(running._Fatal, match="duplicate"):
        running._write_new(p, b"b")
    assert p.read_bytes() == b"a"


def test_one_process_at_a_time(tmp_path, monkeypatch):
    plan = one_root()
    run_dir, run = make_run(tmp_path, plan)
    install(monkeypatch, plan, run, Script())
    held = running._lock(run_dir)
    try:
        with pytest.raises(running.RunError, match="another process"):
            execute(run_dir, 1)
    finally:
        held.close()


# --- semantic validation of rehashed evidence ---------------------------------------------------


def tampered(run_dir, run, plan, unit_id, fn, executions=None):
    acceptance._edit_attempt(run_dir, unit_id, fn)
    acceptance._reseal(run_dir, executions)
    with pytest.raises(validate.EvidenceError) as error:
        validate.validate_aggregate(run_dir, run, plan)
    return str(error.value)


@pytest.mark.parametrize(
    "field, value",
    [
        ("slot", 1),
        ("is_baseline", False),
        ("kind", "reference"),
        ("rollout", 2),
        ("perturbation", None),
        ("action_id", "a" * 64),
        ("snapshot_id", "s" * 64),
        ("seed_key", ["x"]),
        ("count", 3),
        ("component", "focused_grasp"),
    ],
)
def test_altered_associations_fail_semantically_after_rehashing(complete_run, field, value):
    run_dir, run, plan, _ = complete_run
    uid = tech_uid(plan)  # the technical attempt (no record)

    def edit(d, a):
        a["summary"][field] = value

    assert f"{field}:" in tampered(run_dir, run, plan, uid, edit)


def retained_unit(plan, reason="repeat_original"):
    return next(u for u in units_of(plan) if reason in u["retain"] and u["kind"] == "stochastic")


def test_a_contradictory_retained_outcome_fails(complete_run):
    run_dir, run, plan, _ = complete_run

    def edit(d, a):
        a["summary"].update(status="failure", y=0)

    msg = tampered(run_dir, run, plan, retained_unit(plan)["unit_id"], edit)
    assert "contradicts its record" in msg


def test_a_missing_mandatory_replay_fails(complete_run):
    run_dir, run, plan, _ = complete_run

    def edit(d, a):
        (d / a["replay"]["file"]).unlink()
        a["summary"]["retained"], a["replay"] = None, None

    assert "is not the required" in tampered(
        run_dir, run, plan, retained_unit(plan)["unit_id"], edit
    )


def test_a_mandatory_replay_deleted_without_editing_fails(complete_run):
    run_dir, run, plan, _ = complete_run
    u = retained_unit(plan)
    (validate.shard_dir(run_dir, u["root_id"]) / validate.replay_file(u)).unlink()
    with pytest.raises(validate.EvidenceError, match="missing"):
        validate.validate_aggregate(run_dir, run, plan)


def test_a_substituted_record_fails(complete_run):
    run_dir, run, plan, _ = complete_run
    u = retained_unit(plan)
    other = next(
        x
        for x in units_of(plan)
        if x["kind"] == "stochastic" and x["rollout"] == u["rollout"] and x["slot"] != u["slot"]
    )

    def edit(d, a):
        payload = (d / validate.replay_file(other)).read_bytes()
        (d / a["replay"]["file"]).write_bytes(payload)
        a["replay"]["sha256"] = validate.planning.sha256_bytes(payload)

    msg = tampered(run_dir, run, plan, u["unit_id"], edit)
    assert "record_id is not the summary's" in msg and "record action" in msg


def test_a_relabelled_technical_attempt_fails(complete_run):
    run_dir, run, plan, _ = complete_run

    def edit(d, a):
        a["summary"].update(status="failure", y=0, outcome_id="o" * 64)

    msg = tampered(run_dir, run, plan, tech_uid(plan), edit)
    assert "without its complete record" in msg


def test_a_local_replay_reference_is_enforced(complete_run):
    run_dir, run, plan, _ = complete_run
    u = retained_unit(plan)

    def edit(d, a):
        a["summary"]["retained"]["file"] = "../elsewhere.replay"
        a["replay"]["file"] = "../elsewhere.replay"

    assert "is not the required" in tampered(run_dir, run, plan, u["unit_id"], edit)


def test_an_incomplete_aggregate_fails(complete_run):
    run_dir, run, plan, _ = complete_run
    ex = [json.loads(x) for x in (run_dir / "executions.jsonl").read_text().splitlines()]
    acceptance._reseal(run_dir, ex[:-1])
    with pytest.raises(validate.EvidenceError, match="aggregate"):
        validate.validate_aggregate(run_dir, run, plan)
    with pytest.raises(validate.EvidenceError):
        analyse.analyse(run_dir)


def test_a_stopped_run_is_not_a_complete_experiment(complete_run):
    run_dir, run, plan, _ = complete_run
    (run_dir / "HALTED.json").write_text("{}")
    with pytest.raises(validate.EvidenceError, match="stopped"):
        validate.validate_aggregate(run_dir, run, plan)
    with pytest.raises(validate.EvidenceError, match="stopped"):
        running.aggregate(run_dir)


# --- reproducibility ---------------------------------------------------------------------


@pytest.fixture
def records(monkeypatch):
    from stochastic_synthetic import compare

    monkeypatch.setattr(validate, "compare", compare)
    plan = one_root()
    u = units_of(plan)[6]  # r02/a0

    def pair(status, record=True, salt=""):
        d = record_dict(u, status, salt)
        s = {
            "unit_id": u["unit_id"],
            "status": "technical" if status in ("technical", "incomplete") else status,
            "record_id": d["record_id"] if record else None,
            "technical_cause": "ExecutionFailed",
        }
        return s, (to_record(d) if record else None)

    return pair


def test_two_recordless_technical_outcomes_are_unresolved(records):
    r = validate.repeat_resolution(records("technical", False), records("technical", False))
    assert r["resolution"] == "unresolved" and not r["approved"] and len(r["reasons"]) == 2


def test_a_missing_and_a_partial_record_are_unresolved(records):
    r = validate.repeat_resolution(records("technical", False), records("incomplete"))
    assert r["resolution"] == "unresolved" and r["verdict"] is None


def test_a_complete_record_against_a_missing_one_is_unresolved(records):
    r = validate.repeat_resolution(records("success"), records("success", record=False))
    assert r["resolution"] == "unresolved" and "repeat record unavailable" in r["reasons"]


def test_identical_complete_records_are_approved_and_different_ones_disagree(records):
    assert (
        validate.repeat_resolution(records("success"), records("success"))["resolution"]
        == "approved"
    )
    assert (
        validate.repeat_resolution(records("success"), records("success", salt="x"))["resolution"]
        == "disagree"
    )


def test_absent_repeat_rows_stay_unresolved():
    plan = synthetic_plan(draws=3, per_count={0: {"broad": 1}, 1: {"broad": 1}})
    out = validate.repeat_accounting(plan, [])
    assert (out["planned"], out["approved"], out["unresolved"]) == (4, 0, 4)
    assert all(r["reasons"] == ["repeat row absent"] for r in out["rows"])


def test_a_technical_original_leaves_its_repeat_unresolved_without_stopping(tmp_path, monkeypatch):
    plan = one_root()
    units = units_of(plan)
    rep = next(u for u in units if u["kind"] == "repeat")
    orig = units[validate.original_index(units, rep)]
    run_dir, run = make_run(tmp_path, plan)
    install(monkeypatch, plan, run, Script({orig["unit_id"]: "technical"}))
    assert execute(run_dir, 1)["complete"]
    v = validate.validate_aggregate(run_dir, run, plan)
    assert v["repeats"]["unresolved"] == 1 and v["repeats"]["approved"] == 1
    r = analyse.review(
        {
            "accounting": {"fatal": False, "technical_rate": 0.0},
            "reproducibility": v["repeats"],
            "d0_reliability": {"rate": 1.0},
            "diagnostics": {
                "held_reconstruction_exact": 0,
                "held_evaluated": 0,
                "anomaly_counts": {},
                "wrist_by_outcome": {},
                "successes_with_scene_diagnostics": [],
            },
            "interior_coverage_broad": {"ID": None, "OOD": None},
        }
    )
    assert r[1]["met"] is False and "1 unresolved" in r[1]["value"]


def test_a_disagreeing_repeat_is_fatal_with_durable_evidence(tmp_path, monkeypatch):
    plan = one_root()
    units = units_of(plan)
    rep = next(u for u in units if u["kind"] == "repeat")
    run_dir, run = make_run(tmp_path, plan)
    install(monkeypatch, plan, run, Script(salts={rep["unit_id"]: "different"}))
    out = execute(run_dir, 1)
    assert out["stopped"] == "FATAL.json" and not out["complete"]
    d = validate.shard_dir(run_dir, rep["root_id"])
    evidence = json.loads((d / "FATAL.json").read_bytes())
    assert evidence["unit_id"] == rep["unit_id"] and (d / evidence["record_file"]).is_file()
    assert (run_dir / "FATAL.json").exists() and not (run_dir / "aggregate.json").exists()
    (run_dir / "FATAL.json").unlink()  # the shard evidence alone still stops recovery
    with pytest.raises(running.RunError, match="stopped"):
        execute(run_dir, 1)


# --- stops ---------------------------------------------------------------------------------------


def test_technical_halt_boundary(tmp_path, monkeypatch):
    plan = one_root(draws=5)
    units = units_of(plan)
    tech = [u["unit_id"] for u in units if u["kind"] == "stochastic"][:3]
    monkeypatch.setitem(validate.TECHNICAL_HALT, "A", 2)  # a reduced policy
    run_dir, run = make_run(tmp_path, plan)
    script = Script({t: "technical" for t in tech})
    install(monkeypatch, plan, run, script)
    out = execute(run_dir, 1)
    assert out["stopped"] == "HALTED.json" and not out["complete"]
    third = next(u for u in units if u["unit_id"] == tech[2])
    assert sum(script.calls.values()) == third["index"] + 1  # stopped right after the 3rd
    assert "3 technical failures > 2" in (run_dir / "HALTED.json").read_text()
    assert not (run_dir / "executions.jsonl").exists()


def test_two_technical_failures_at_a_threshold_of_two_do_not_halt(tmp_path, monkeypatch):
    plan = one_root(draws=5)
    tech = [u["unit_id"] for u in units_of(plan) if u["kind"] == "stochastic"][:2]
    monkeypatch.setitem(validate.TECHNICAL_HALT, "A", 2)  # a reduced policy
    run_dir, run = make_run(tmp_path, plan)
    install(monkeypatch, plan, run, Script({t: "technical" for t in tech}))
    assert execute(run_dir, 1)["complete"]


@pytest.mark.parametrize("below, halted", [(1, True), (0, False)])
def test_disk_threshold_boundary_before_dispatch(tmp_path, monkeypatch, below, halted):
    plan = one_root()
    run_dir, run = make_run(tmp_path, plan)
    script = Script()
    install(monkeypatch, plan, run, script)
    script.free = running.MIN_FREE_BYTES - below  # one byte below the minimum, or exactly it
    out = execute(run_dir, 1)
    assert (out["stopped"] == "HALTED.json") == halted
    assert (sum(script.calls.values()) == 0) == halted


def test_disk_exhaustion_between_attempts_stops_at_the_next_boundary(tmp_path, monkeypatch):
    plan = one_root()
    units = units_of(plan)
    run_dir, run = make_run(tmp_path, plan)
    script = Script()

    def fill(unit):
        script.free = 0

    script.hooks = {units[3]["unit_id"]: fill}
    install(monkeypatch, plan, run, script)
    out = execute(run_dir, 1)
    assert out["stopped"] == "HALTED.json"
    assert sum(script.calls.values()) == 4  # the in-flight attempt is committed, no more


def test_existing_stop_records_refuse_dispatch(tmp_path, monkeypatch):
    plan = one_root()
    run_dir, run = make_run(tmp_path, plan)
    script = Script()
    install(monkeypatch, plan, run, script)
    (run_dir / "HALTED.json").write_text('{"reason": "review"}')
    with pytest.raises(running.RunError, match="stopped"):
        execute(run_dir, 1)
    assert not script.calls


def overshoot_run(tmp_path, monkeypatch, trigger):
    """Five roots, three workers; the first attempt of every dispatched root is held until
    all three are in flight; one of them triggers a stop; the other two finish only after
    the stop record exists."""
    plan = synthetic_plan(draws=2, per_count={0: {"broad": 5}})
    monkeypatch.setitem(validate.TECHNICAL_HALT, "A", 0)  # a reduced policy
    run_dir, run = make_run(tmp_path, plan)
    first = [validate.root_units(plan, r)[0]["unit_id"] for r in plan["roots"]]
    barrier = threading.Barrier(3, timeout=10)
    stop_file = run_dir / ("HALTED.json" if trigger == "technical" else "FATAL.json")

    def gate(unit):
        if unit["unit_id"] in first:
            barrier.wait()
            if unit["unit_id"] != first[0]:
                wait_for(stop_file.exists)
            elif trigger == "fatal":
                raise running._Fatal("synthetic integrity failure")

    script = Script({first[0]: "technical"} if trigger == "technical" else {}, hooks={"*": gate})
    install(monkeypatch, plan, run, script)
    out = execute(run_dir, 3)
    committed = sorted(
        p.parent.parent.name + "/" + p.name for p in (run_dir / "shards").glob("*/attempts/*.json")
    )
    return out, committed, script, run_dir


def test_a_technical_halt_overshoots_by_at_most_two_attempts_under_three_workers(
    tmp_path, monkeypatch
):
    out, committed, script, run_dir = overshoot_run(tmp_path, monkeypatch, "technical")
    assert out["stopped"] == "HALTED.json" and not out["complete"]
    assert out["max_outstanding"] == 3 and out["not_dispatched"] == 2
    assert len(committed) == 3  # the trigger and the two in flight, all kept
    assert sum(script.calls.values()) == 3
    assert not list((run_dir / "shards").glob("*/INFLIGHT.json"))


def test_a_fatal_stop_keeps_the_in_flight_results_of_other_workers(tmp_path, monkeypatch):
    out, committed, script, run_dir = overshoot_run(tmp_path, monkeypatch, "fatal")
    assert out["stopped"] == "FATAL.json" and not out["complete"]
    assert len(committed) == 2 and sum(script.calls.values()) == 3
    fatal = [json.loads(p.read_bytes()) for p in (run_dir / "shards").glob("*/FATAL.json")]
    assert len(fatal) == 1 and "synthetic integrity failure" in fatal[0]["error"]


def test_outstanding_roots_never_exceed_the_workers(tmp_path, monkeypatch):
    plan = synthetic_plan(draws=1, per_count={0: {"broad": 7}})
    run_dir, run = make_run(tmp_path, plan)
    install(monkeypatch, plan, run, Script())
    out = execute(run_dir, 2)
    assert out["complete"] and out["max_outstanding"] == 2 and out["dispatched"] == 7


# --- analysis ------------------------------------------------------------------------------------


def test_marginal_and_complete_pair_contrasts_are_reported_separately(complete_run):
    run_dir, run, plan, _ = complete_run
    v = validate.validate_aggregate(run_dir, run, plan)
    cands = analyse.candidates(plan, v["executions"])
    row = next(
        r
        for r in analyse.paired(plan, v["executions"], cands)["roots"]
        if r["root_id"] == plan["roots"][0]["root_id"]
    )
    # one draw is (technical, 0), the other two (1, 1); baseline slot 0
    assert row["joint"] == {"11": 2, "10": 0, "01": 0, "00": 0}
    assert (row["complete_pairs"], row["incomplete_pairs"]) == (2, 1)
    assert row["crn_contrast"] == 0.0
    assert (row["valid_baseline"], row["valid_alternative"]) == (2, 3)
    assert row["marginal_difference"] == pytest.approx(2 / 3 - 1.0)
    assert row["denominators_differ"]


def test_equal_count_summaries_expose_missing_counts_and_candidates():
    cands = [
        {"component": "broad", "count": 1, "root_id": "a", "q_hat": 0.5, "technical": 0},
        {"component": "broad", "count": 2, "root_id": "b", "q_hat": None, "technical": 20},
        {"component": "broad", "count": 3, "root_id": "c", "q_hat": 1.0, "technical": 0},
    ]
    r = analyse.population_summary(cands, "broad")["by_regime"]["nonzero ID (D 1-4)"]
    assert r["declared_counts"] == [1, 2, 3, 4]
    assert r["counts_with_estimates"] == [1, 3] and r["missing_counts"] == [2, 4]
    assert r["candidates_without_estimate"] == 1 and r["weight_per_count"] == 0.5
    assert r["mean_q_hat_equal_count"] == pytest.approx(0.75)


# --- diagnostics corrections --------------------------------------------------------------------


def test_saturation_counts_control_steps_not_the_restored_row():
    from types import SimpleNamespace as NS

    limits = {
        "arm_qpos": list(range(7)),
        "joint_lo": [-1.0] * 7,
        "joint_hi": [1.0] * 7,
        "arm_actuators": list(range(7)),
        "ctrl_lo": [-1.0] * 7,
        "ctrl_hi": [1.0] * 7,
    }
    ctrl = np.zeros((3, 7))
    ctrl[0, 2] = 1.0  # row 0 (the restored decision state) at the bound only
    record = NS(
        trace=NS(control=(("qpos", np.zeros((3, 7))), ("ctrl", ctrl)), commands=np.zeros((2, 7)))
    )
    w = diagnostics.wrist_controller(record, limits)
    assert w["actuator_saturated_steps"] == 0 and w["control_steps"] == 2
    ctrl = np.zeros((3, 7))
    ctrl[1, 2] = -1.0  # control step 1 at the bound
    record.trace.control = (("qpos", np.zeros((3, 7))), ("ctrl", ctrl))
    assert diagnostics.wrist_controller(record, limits)["actuator_saturated_steps"] == 1


def test_scene_names_the_placement_proxy_and_final_versus_peak_displacement():
    leaf = {"result.objects#len": 1, "result.unintended_contacts#len": 0}
    obj = {
        "name": "distractor_0",
        "role": "distractor",
        "final_displacement": 0.002,
        "max_displacement": 0.009,
    }
    for k in diagnostics.OBJECT_FIELDS:
        leaf[f"result.objects[0].{k}"] = obj.get(k, False)
    leaf["result.objects[0].name"], leaf["result.objects[0].role"] = obj["name"], obj["role"]
    for k, v in {
        "in_goal": True,
        "upright": True,
        "on_table": True,
        "at_rest": False,
        "centre_error": 0.0,
        "tilt": 0.0,
    }.items():
        leaf[f"result.placement.{k}"] = v
    sc = diagnostics.scene(leaf)
    assert sc["target_placement_proxy"] is True  # a proxy: at_rest is not part of it
    assert sc["max_distractor_final_displacement_mm"] == pytest.approx(2.0)
    assert sc["max_distractor_peak_displacement_mm"] == pytest.approx(9.0)
    assert "target_in_goal_upright" not in sc and "max_distractor_displacement_mm" not in sc


# --- worker ownership ------------------------------------------------------------------------


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # a zombie (exited, not reaped) holds no locks
    with open(f"/proc/{pid}/stat") as f:
        return f.read().split(")")[-1].split()[0] != "Z"


def test_a_surviving_worker_of_a_killed_coordinator_blocks_recovery(tmp_path, monkeypatch):
    """Spawned processes, no simulation: the coordinator is SIGKILLed while its worker is in
    an attempt; recovery is refused while the worker lives; after it ends, recovery is safe
    and every planned attempt has exactly one result."""
    plan = one_root(draws=2)
    run_dir, run = make_run(tmp_path, plan)
    gate = tmp_path / "gate"
    gate.mkdir()
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    (tmp_path / "run.json").write_text(json.dumps(run))
    here = Path(__file__).parent
    coordinator = subprocess.Popen(
        [
            sys.executable,
            "-c",
            synthetic.COORDINATOR,
            str(here),
            str(tmp_path / "plan.json"),
            str(tmp_path / "run.json"),
            str(run_dir),
            str(gate),
        ],
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    worker = None
    try:
        wait_for(lambda: (gate / "worker.pid").exists(), timeout=120)
        worker = int((gate / "worker.pid").read_text())
        inflight = validate.shard_dir(run_dir, plan["roots"][0]["root_id"]) / "INFLIGHT.json"
        assert inflight.exists()
        os.kill(coordinator.pid, signal.SIGKILL)  # the coordinator only
        coordinator.wait(timeout=30)
        assert alive(worker)
        install(monkeypatch, plan, run, Script())
        with pytest.raises(running.RunError, match="still hold the run"):
            execute(run_dir, 1)
        assert inflight.exists() and not (run_dir / "interrupted").exists()  # untouched
        (gate / "release").touch()  # the worker finishes its root, then ends its ownership

        def recoverable():
            try:
                running.take_ownership(run_dir, "probe")
                return True
            except running.RunError:
                return False

        wait_for(recoverable, timeout=60)
        out = execute(run_dir, 1)
        assert out["complete"]
        v = validate.validate_aggregate(run_dir, run, plan)
        assert [e["unit_id"] for e in v["executions"]] == [u["unit_id"] for u in units_of(plan)]
    finally:
        for pid in (coordinator.pid, worker):
            if pid and alive(pid):
                os.kill(pid, signal.SIGKILL)


def test_a_task_of_a_superseded_coordinator_writes_nothing(tmp_path, monkeypatch):
    plan = one_root()
    run_dir, run = make_run(tmp_path, plan)
    script = Script()
    install(monkeypatch, plan, run, script)
    task = task_for(run_dir, run, plan, plan["roots"][0]["root_id"], "old")
    running.take_ownership(run_dir, "new")  # a later coordinator took over before it started
    out = running.execute_shard(task)
    assert out["status"] == "stale" and not script.calls
    assert not validate.shard_dir(run_dir, plan["roots"][0]["root_id"]).exists()


# --- recovered technical halt ----------------------------------------------------------------


def two_technical(tmp_path, monkeypatch):
    plan = one_root(draws=5)
    tech = [u["unit_id"] for u in units_of(plan) if u["kind"] == "stochastic"][:2]
    monkeypatch.setitem(validate.TECHNICAL_HALT, "A", 1)  # a reduced policy
    run_dir, run = make_run(tmp_path, plan)
    script = Script({t: "technical" for t in tech})
    install(monkeypatch, plan, run, script)
    return plan, run_dir, run, script, tech


def resumed_halts(run_dir, script, calls):
    out = execute(run_dir, 1)
    assert out["stopped"] == "HALTED.json" and not out["complete"] and out["dispatched"] == 0
    assert sum(script.calls.values()) == calls  # nothing dispatched
    assert "2 technical failures > 1" in (run_dir / "HALTED.json").read_text()


@pytest.mark.parametrize("dies", ["before the marker", "before the halt is published"])
def test_an_interruption_after_the_crossing_commit_still_halts(tmp_path, monkeypatch, dies):
    plan, run_dir, run, script, tech = two_technical(tmp_path, monkeypatch)
    real_write, real_halt = running._write_new, running._technical_halt

    def write(path, data):
        if dies == "before the marker" and path.name == tech[1].replace("/", "__"):
            raise Killed()
        return real_write(path, data)

    def halt(run_dir, n, unit_id, limit):
        if dies == "before the halt is published" and n > limit:
            raise Killed()
        return real_halt(run_dir, n, unit_id, limit)

    monkeypatch.setattr(running, "_write_new", write)
    monkeypatch.setattr(running, "_technical_halt", halt)
    with pytest.raises(Killed):
        running.execute_shard(task_for(run_dir, run, plan, plan["roots"][0]["root_id"]))
    monkeypatch.setattr(running, "_write_new", real_write)
    monkeypatch.setattr(running, "_technical_halt", real_halt)
    assert not (run_dir / "HALTED.json").exists()
    calls = sum(script.calls.values())
    resumed_halts(run_dir, script, calls)
    assert running.technical_count(run_dir) == 2  # the missing marker restored


def test_deleting_the_halt_record_does_not_reset_the_threshold(tmp_path, monkeypatch):
    plan, run_dir, run, script, tech = two_technical(tmp_path, monkeypatch)
    assert execute(run_dir, 1)["stopped"] == "HALTED.json"
    calls = sum(script.calls.values())
    (run_dir / "HALTED.json").unlink()
    resumed_halts(run_dir, script, calls)


def test_temporary_marker_files_are_not_counted(tmp_path, monkeypatch):
    plan, run_dir, run, script, tech = two_technical(tmp_path, monkeypatch)
    script.outcomes = {tech[0]: "technical"}  # one technical failure: at the threshold
    (run_dir / "technical").mkdir()
    (run_dir / "technical" / ".stale.tmp-1-2").write_bytes(b"")
    assert execute(run_dir, 1)["complete"]
    assert running.technical_count(run_dir) == 1


# --- local inventory and identity status --------------------------------------------------------


def test_a_symlinked_replay_file_is_rejected(complete_run, tmp_path):
    run_dir, run, plan, _ = complete_run
    u = retained_unit(plan)
    path = validate.shard_dir(run_dir, u["root_id"]) / validate.replay_file(u)
    outside = tmp_path / "outside.replay"
    outside.write_bytes(path.read_bytes())  # the same bytes: every hash still matches
    path.unlink()
    path.symlink_to(outside)
    with pytest.raises(validate.EvidenceError, match="symlinks escape"):
        validate.validate_aggregate(run_dir, run, plan)


def test_a_symlinked_replay_directory_is_rejected(complete_run, tmp_path):
    run_dir, run, plan, _ = complete_run
    d = validate.shard_dir(run_dir, retained_unit(plan)["root_id"])
    outside = tmp_path / "outside-replays"
    shutil.copytree(d / "replays", outside)
    shutil.rmtree(d / "replays")
    (d / "replays").symlink_to(outside, target_is_directory=True)
    with pytest.raises(validate.EvidenceError, match="symlinks escape"):
        validate.validate_aggregate(run_dir, run, plan)


def test_a_summary_identity_status_contradicting_its_record_fails(complete_run):
    run_dir, run, plan, _ = complete_run

    def edit(d, a):
        a["summary"]["identity_status"] = "clean"

    msg = tampered(run_dir, run, plan, retained_unit(plan)["unit_id"], edit)
    assert "identity_status contradicts its record" in msg


def test_scientific_cleanliness_is_enforced_from_the_decoded_identity(complete_run):
    run_dir, run, plan, _ = complete_run
    for p in (run_dir / "shards").glob("*/attempts/*.json"):  # every summary claims clean
        a = json.loads(p.read_bytes())
        if a["summary"].get("has_record"):
            a["summary"]["identity_status"] = "clean"
        p.write_bytes(json.dumps(a).encode())
    acceptance._reseal(run_dir)
    with pytest.raises(validate.EvidenceError) as error:
        validate.validate_aggregate(run_dir, dict(run, mode="scientific"), plan)
    assert "record identity not clean in a scientific run" in str(error.value)
