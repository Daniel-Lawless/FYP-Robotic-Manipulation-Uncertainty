"""Stage B and the combined analysis on synthetic runs: the exact Stage B and combined
schedules, CRN and outcome-blind selections, independent validation with an immutable Stage
A, the binding and physical-contract checks, stage-specific stops and recovery, and the
combined estimates (the runner's own create/load/execute/validate code runs; plan files,
R4 records and attempts are synthetic)."""

import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import pytest

pytest.importorskip("mujoco")

from stochastic_synthetic import (  # noqa: E402
    Script,
    as_identity,
    execute,
    identity,
    install_stages,
    make_run,
    synthetic_plan,
    task_for,
)

from robot_uncertainty.stochastic import combined, validate  # noqa: E402
from robot_uncertainty.stochastic import plan as planning  # noqa: E402
from robot_uncertainty.stochastic import run as running  # noqa: E402

FULL = {0: {"broad": 8}} | {d: {"broad": 12, "focused_grasp": 4} for d in range(1, 9)}
PREFIX = {"broad": 4, "focused_grasp": 2}
CLEAN_A = identity(status="clean", implementation_id="a" * 64, identity_id="e" * 64)
# Stage B's implementation differs from Stage A's in a runner source only.
CLEAN_B = identity(
    status="clean",
    implementation_id="b" * 64,
    identity_id="f" * 64,
    sources={"src/robot_uncertainty/stochastic/run.py": "9" * 64},
)


def study_plan():
    return synthetic_plan(draws=20, per_count=FULL, stage_a_prefix=PREFIX)


def b_view(plan):
    return validate.stage_view(plan, validate.stage_b_definition(plan))


# --- schedules -----------------------------------------------------------------------------------


def test_stage_b_and_combined_schedules_are_exact():
    plan = study_plan()
    a, b = validate.schedule(plan), validate.schedule(b_view(plan))
    assert len(a) == 2202 and len(b) == 11706
    assert Counter(u["kind"] for u in b) == {"stochastic": 11520, "reference": 168, "repeat": 18}
    ids_a, ids_b = [u["unit_id"] for u in a], [u["unit_id"] for u in b]
    assert len(set(ids_b)) == len(ids_b) and not set(ids_a) & set(ids_b)  # no re-execution
    both = Counter(u["kind"] for u in a + b)
    assert both == {"stochastic": 13600, "reference": 272, "repeat": 36}
    definition = validate.stage_b_definition(plan)
    assert set(ids_a) | set(ids_b) == combined.design_ids(
        plan, validate.stage_a_definition(plan), definition
    )
    for r in plan["roots"]:
        units = validate.root_units(b_view(plan), r)
        rollouts = sorted({u["rollout"] for u in units if u["kind"] == "stochastic"})
        refs = [u for u in units if u["kind"] == "reference"]
        if r["stage_a"]:
            assert rollouts == list(range(20, 50)) and not refs
        else:
            assert rollouts == list(range(50)) and len(refs) == 2


def test_stage_b_keeps_root_action_draw_identities_and_common_random_numbers():
    plan = study_plan()
    spec = planning.STUDY
    by_root = {r["root_id"]: r for r in plan["roots"]}
    pairs = {}
    for u in validate.schedule(b_view(plan)):
        if u["kind"] != "stochastic":
            continue
        root = by_root[u["root_id"]]
        planned = root["perturbations"][u["rollout"]]
        assert u["seed_key"] == list(planning.seed_key(spec, u["root_id"], u["rollout"]))
        assert u["perturbation_id"] == planned["perturbation_id"]
        assert u["action_id"] == root["actions"][u["slot"]]["action_id"]
        assert u["unit_id"] == f"{u['root_id']}/r{u['rollout']:02d}/a{u['slot']}"
        pairs.setdefault((u["root_id"], u["rollout"]), set()).add(u["perturbation_id"])
    assert all(len(p) == 1 for p in pairs.values())  # both actions share each draw


def test_stage_b_selections_are_stable_outcome_blind_and_new_executions():
    plan = study_plan()
    d = validate.stage_b_definition(plan)
    assert d == validate.stage_b_definition(study_plan())  # a function of the plan alone
    assert [r["count"] for r in d["repeats"]] == list(range(9))
    b_ids = {u["unit_id"] for u in validate.schedule(b_view(plan))}
    a_ids = {u["unit_id"] for u in validate.schedule(plan)}
    for rep in d["repeats"]:
        assert rep["rollout"] >= 20 and rep["order"] == [1, 0]
        for s in (0, 1):
            original = f"{rep['root_id']}/r{rep['rollout']:02d}/a{s}"
            assert original in b_ids and original not in a_ids
    assert [x["root_id"] for x in d["roots"]] == [r["root_id"] for r in plan["roots"]]
    for x in d["roots"]:
        lo, hi = x["rollouts"]
        assert lo <= x["audit_rollout"] < hi


# --- two synthetic runs --------------------------------------------------------------------------


def small_plan():
    return synthetic_plan(
        draws=2,
        per_count={0: {"broad": 2}, 1: {"broad": 1, "focused_grasp": 1}},
        stage_a_prefix={"broad": 1, "focused_grasp": 1},
    )


def outcomes_with_repeats(plan, definition, outcomes):
    """The same scripted outcome for a repeat as for its original (an approved repeat)."""
    out = dict(outcomes)
    for rep in definition["repeats"]:
        for s in rep["order"]:
            original = f"{rep['root_id']}/r{rep['rollout']:02d}/a{s}"
            if original in out:
                out[f"{rep['root_id']}/rep{rep['rollout']:02d}/a{s}"] = out[original]
    return out


def tree_hash(path: Path) -> dict:
    return {
        str(p.relative_to(path)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(path.rglob("*"))
        if p.is_file()
    }


def b_outcomes(plan):
    """Stage B: the alternative of d0-broad-1 fails 10 draws (contrast -0.2), the baseline of
    d1-broad-0 fails 5 draws (+0.1), and one technical failure leaves an incomplete pair."""
    d = validate.stage_b_definition(plan)
    reps = {(r["root_id"], r["rollout"]) for r in d["repeats"]}
    new, old = "x-d0-broad-1", "x-d1-broad-0"
    free = [k for k in range(2, 50) if (new, k) not in reps and (old, k) not in reps]
    out = {f"{new}/r{k:02d}/a1": "failure" for k in free[:10]}
    out |= {f"{old}/r{k:02d}/a0": "abort" for k in free[:5]}
    out[f"{old}/r{free[10]:02d}/a1"] = "technical"
    return outcomes_with_repeats(plan, d, out)


def _create(tmp_path, monkeypatch):
    """A scientific Stage A run, then a Stage B run created from it by create_run."""
    plan = small_plan()
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.setenv(k, "1")
    a_dir, _ = make_run(tmp_path, plan, mode="scientific", name="stage-a", impl="a" * 64)
    install_stages(monkeypatch, plan, Script(ident=CLEAN_A))
    assert execute(a_dir, 2)["complete"]
    before = tree_hash(a_dir)
    monkeypatch.setattr(running.replay, "execution_identity", lambda c: as_identity(CLEAN_B))
    b_dir = tmp_path / "stage-b"
    b_run = running.create_run(
        tmp_path / "plan", b_dir, "scientific", 2, stage="B", stage_a_run=a_dir
    )
    script = Script(b_outcomes(plan), ident=CLEAN_B)
    install_stages(monkeypatch, plan, script)
    return {
        "plan": plan,
        "a_dir": a_dir,
        "b_dir": b_dir,
        "b_run": b_run,
        "script": script,
        "a_before": before,
        "tmp": tmp_path,
    }


@pytest.fixture
def stages(tmp_path, monkeypatch):
    """Stage A complete, Stage B created and not yet executed."""
    return _create(tmp_path, monkeypatch)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """Both runs complete, built once per module (Stage B executes 394 synthetic attempts)."""
    with pytest.MonkeyPatch.context() as mp:
        s = _create(tmp_path_factory.mktemp("built"), mp)
        assert execute(s["b_dir"], 2)["complete"]
        s["calls"] = Counter(s["script"].calls)
    return s


@pytest.fixture
def done(built, tmp_path, monkeypatch):
    """A private copy of the two complete runs, with the substitutions installed."""
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.setenv(k, "1")
    s = dict(built, tmp=tmp_path)
    for name in ("a_dir", "b_dir"):
        s[name] = Path(shutil.copytree(built[name], tmp_path / built[name].name))
    s["a_before"] = tree_hash(s["a_dir"])
    install_stages(monkeypatch, s["plan"], Script(b_outcomes(s["plan"]), ident=CLEAN_B))
    return s


def test_stage_b_is_created_frozen_and_bound_without_touching_stage_a(stages):
    s = stages
    b_run, b_dir, plan = s["b_run"], s["b_dir"], s["plan"]
    stage = b_dir / running.STAGE_FILE
    assert stage.stat().st_mode & 0o222 == 0  # read-only
    assert planning.sha256_bytes(stage.read_bytes()) == b_run["stage_definition_sha256"]
    assert json.loads(stage.read_bytes()) == validate.stage_b_definition(plan)
    assert b_run["units"] == len(validate.schedule(b_view(plan)))
    assert b_run["stop_conditions"]["technical_halt"] == 117
    a_run, a_plan = running.load_run(s["a_dir"])
    v = validate.validate_aggregate(s["a_dir"], a_run, a_plan)
    assert b_run["stage_a"] == validate.stage_a_binding(s["a_dir"], a_run, v)
    assert b_run["compatibility"]["compatible"]
    assert b_run["compatibility"]["runner_sources_changed"] == [
        "src/robot_uncertainty/stochastic/run.py"
    ]
    assert not list((b_dir / "shards").iterdir())  # nothing executed or imported
    assert tree_hash(s["a_dir"]) == s["a_before"]


def test_stage_b_executes_only_its_own_units_and_combines_exactly(done):
    s = done
    a_ids = {u["unit_id"] for u in validate.schedule(s["plan"])}
    b_ids = {u["unit_id"] for u in validate.schedule(b_view(s["plan"]))}
    assert set(s["calls"]) == b_ids and not set(s["calls"]) & a_ids
    assert set(s["calls"].values()) == {1}
    report_dir = combined.write_report(s["a_dir"], s["b_dir"], s["tmp"] / "combined")
    r = json.loads((report_dir / "analysis.json").read_bytes())
    expected = combined.design(
        s["plan"], validate.stage_a_definition(s["plan"]), validate.stage_b_definition(s["plan"])
    )
    assert r["accounting"]["kind_counts"] == dict(sorted(expected.items()))
    assert r["compatibility"]["compatible"]
    assert r["reproducibility"]["approved"] == r["reproducibility"]["planned"] == 8
    lines = [json.loads(x) for x in (report_dir / "executions.jsonl").read_text().splitlines()]
    assert Counter(e["source"]["stage"] for e in lines) == {
        "A": s["b_run"]["stage_a"]["units"],
        "B": s["b_run"]["units"],
    }
    for c in r["candidates"]:
        stage_a = next(x for x in s["plan"]["roots"] if x["root_id"] == c["root_id"])["stage_a"]
        assert c["planned"] == 50
        assert c["draws_by_stage"] == ({"A": 2, "B": 48} if stage_a else {"B": 50})
    assert tree_hash(s["a_dir"]) == s["a_before"]  # Stage A was only ever read


# --- rejection of combined evidence -------------------------------------------------------------


def _parts(s):
    a_run, a_plan = running.load_run(s["a_dir"])
    b_run, b_plan = running.load_run(s["b_dir"])
    va = validate.validate_aggregate(s["a_dir"], a_run, a_plan)
    vb = validate.validate_aggregate(s["b_dir"], b_run, b_plan)
    return a_run, a_plan, va["executions"], b_run, b_plan, vb["executions"]


@pytest.mark.parametrize("fault", ["duplicate", "omission", "substitution", "in both runs"])
def test_combine_rejects_duplicates_omissions_and_substitutions(done, fault):
    s = done
    a_run, a_plan, a_ex, b_run, b_plan, b_ex = _parts(s)
    b_ex = [dict(e) for e in b_ex]
    if fault == "duplicate":
        b_ex.insert(5, b_ex[4])
    elif fault == "omission":
        del b_ex[7]
    elif fault == "substitution":  # a Stage B row carrying another draw's identity
        b_ex[9]["perturbation"] = b_ex[11]["perturbation"]
    else:  # Stage A's plan view twice: every Stage A unit would be executed twice
        b_run, b_plan, b_ex = a_run, a_plan, a_ex
    with pytest.raises(validate.EvidenceError):
        combined.combine(s["plan"], [(a_run, a_plan, a_ex), (b_run, b_plan, b_ex)])


def test_combine_rejects_a_union_short_of_the_design(done):
    s = done
    a_run, a_plan, a_ex, b_run, b_plan, b_ex = _parts(s)
    short = json.loads(json.dumps(b_plan["stage"]))
    short["roots"][0]["rollouts"][1] -= 1  # one draw of one root never planned
    view = validate.stage_view(s["plan"], short)
    units = {u["unit_id"] for u in validate.schedule(view)}
    rows = [e for e in b_ex if e["unit_id"] in units]
    with pytest.raises(validate.EvidenceError, match="union is not the design"):
        combined.combine(s["plan"], [(a_run, a_plan, a_ex), (b_run, view, rows)])


def test_a_stage_b_bound_to_other_stage_a_evidence_is_rejected(done):
    s = done
    path = s["b_dir"] / "run.json"
    run = json.loads(path.read_bytes())
    run["stage_a"]["aggregate_sha256"] = "0" * 64
    path.write_bytes(planning.canonical_json(run))
    with pytest.raises(validate.EvidenceError, match="not bound"):
        combined.analyse_combined(s["a_dir"], s["b_dir"])


PREFLIGHT = {
    "simulator source": {"sources": {"src/robot_uncertainty/sim/replay.py": "8" * 64}},
    "runtime threads": {"runtime": [["system", "Linux"], ["OMP_NUM_THREADS", "4"]]},
    "dependency": {"dependencies": [["mujoco", "3.3.0", "mismatch: 1"]]},
    "provenance": {"status": "modified"},
    "runner after creation": {
        "implementation_id": "c" * 64,
        "sources": {"src/robot_uncertainty/stochastic/run.py": "7" * 64},
    },
}


@pytest.mark.parametrize("what", sorted(PREFLIGHT))
def test_the_preflight_refuses_a_changed_implementation_before_any_execution(
    stages, monkeypatch, what
):
    """Created compatible; at execution the implementation or runtime differs."""
    s = stages
    change = PREFLIGHT[what]
    now = {**CLEAN_B, **{k: v for k, v in change.items() if k != "sources"}}
    if "sources" in change:
        merged = {**dict(map(tuple, CLEAN_B["sources"])), **change["sources"]}
        now["sources"] = [list(x) for x in sorted(merged.items())]
    script = Script(ident=now)
    install_stages(monkeypatch, s["plan"], script)
    with pytest.raises(running.RunError, match="preflight refused"):
        execute(s["b_dir"], 2)
    assert not script.calls and not list((s["b_dir"] / "shards").iterdir())
    assert tree_hash(s["a_dir"]) == s["a_before"]


def test_the_preflight_refuses_changed_stage_a_evidence(stages):
    s = stages
    (s["a_dir"] / "aggregate.json").write_bytes(b"{}\n")  # Stage A no longer validates
    with pytest.raises(running.RunError):
        execute(s["b_dir"], 2)
    assert not s["script"].calls and not list((s["b_dir"] / "shards").iterdir())


def test_the_preflight_runs_again_on_resume(stages, monkeypatch):
    s = stages
    assert execute(s["b_dir"], 2, max_roots=1)["dispatched"] == 1  # a partial run
    calls = Counter(s["script"].calls)
    install_stages(monkeypatch, s["plan"], Script(ident={**CLEAN_B, "status": "x"}))
    with pytest.raises(running.RunError, match="preflight refused"):
        execute(s["b_dir"], 2)
    assert Counter(s["script"].calls) == calls


@pytest.mark.parametrize(
    "change, compatible",
    [
        ({"sources": {"src/robot_uncertainty/stochastic/run.py": "9" * 64}}, True),
        ({"sources": {"src/robot_uncertainty/stochastic/combined.py": "9" * 64}}, True),
        ({}, True),
        ({"sources": {"src/robot_uncertainty/sim/replay.py": "9" * 64}}, False),
        ({"sources": {"src/robot_uncertainty/stochastic/plan.py": "9" * 64}}, False),
        ({"sources": {"src/robot_uncertainty/stochastic/diagnostics.py": "9" * 64}}, False),
        ({"sources": {"src/robot_uncertainty/sim/new_module.py": "9" * 64}}, False),
        ({"dependencies": [["mujoco", "3.3.1", "verified"]]}, False),
        ({"versions": [["python", "3.12.4"], ["mujoco", "3.3.0"]]}, False),
        ({"runtime": [["system", "Linux"], ["OMP_NUM_THREADS", "4"]]}, False),
        ({"configuration": [["pyproject.toml", "6" * 64]]}, False),
        ({"semantic_versions": [["record", 4], ["outcome", 2]]}, False),
        # v2 and v3 outcome rules (the held criterion) never combine: its sources and
        # its semantic version are both part of the contract.
        ({"sources": {"src/robot_uncertainty/sim/pick_place.py": "9" * 64}}, False),
        ({"sources": {"src/robot_uncertainty/sim/primitives.py": "9" * 64}}, False),
        (
            {"semantic_versions": [["record", 3], ["outcome", 2], ["outcome_rules", 3]]},
            False,
        ),
        ({"status": "modified"}, False),
    ],
)
def test_the_physical_contract_permits_only_runner_differences(change, compatible):
    a = as_identity(identity(status="clean"))
    b = as_identity(identity(**{"status": "clean", "implementation_id": "b" * 64, **change}))
    out = validate.contract_compatibility([a], [b])
    assert out["compatible"] == compatible, out["problems"]


def test_a_scientific_stage_b_with_another_physical_contract_is_refused(stages, monkeypatch):
    s = stages
    other = identity(status="clean", sources={"src/robot_uncertainty/sim/replay.py": "8" * 64})
    monkeypatch.setattr(running.replay, "execution_identity", lambda c: as_identity(other))
    target = s["tmp"] / "stage-b-2"
    with pytest.raises(running.RunError, match="physical contract differs"):
        running.create_run(
            s["tmp"] / "plan", target, "scientific", 2, stage="B", stage_a_run=s["a_dir"]
        )
    assert not target.exists()


# --- stage-specific stops and recovery ---------------------------------------------------------


def test_stage_b_uses_its_own_threshold_through_recovery(stages, monkeypatch):
    """117 technical failures do not halt Stage B; the 118th does, and recovery halts
    again before any dispatch after HALTED.json is deleted."""
    s = stages
    reps = {(r["root_id"], r["rollout"]) for r in validate.stage_b_definition(s["plan"])["repeats"]}
    tech = [
        u["unit_id"]
        for u in validate.schedule(b_view(s["plan"]))
        if u["kind"] == "stochastic" and (u["root_id"], u["rollout"]) not in reps
    ][:118]
    script = Script({t: "technical" for t in tech}, ident=CLEAN_B)
    install_stages(monkeypatch, s["plan"], script)
    out = execute(s["b_dir"], 1)
    assert out["stopped"] == "HALTED.json"
    assert "118 technical failures > 117" in (s["b_dir"] / "HALTED.json").read_text()
    assert running.technical_count(s["b_dir"]) == 118
    calls = sum(script.calls.values())
    (s["b_dir"] / "HALTED.json").unlink()
    out = execute(s["b_dir"], 1)
    assert out["stopped"] == "HALTED.json" and out["dispatched"] == 0
    assert sum(script.calls.values()) == calls


class Killed(BaseException):
    pass


def test_an_interrupted_stage_b_attempt_resumes_from_its_planned_draw(stages):
    s = stages
    run, view = running.load_run(s["b_dir"])
    rid = run["roots"][0]
    victim = validate.root_units(view, next(r for r in view["roots"] if r["root_id"] == rid))[3]

    def die(unit):
        raise Killed()

    s["script"].hooks = {victim["unit_id"]: die}
    with pytest.raises(Killed):
        running.execute_shard(task_for(s["b_dir"], run, view, rid, "first"))
    s["script"].hooks = {}
    assert execute(s["b_dir"], 2)["complete"]
    assert s["script"].calls[victim["unit_id"]] == 2  # interrupted once, then executed
    assert (s["b_dir"] / "interruptions.jsonl").exists()
    v = validate.validate_aggregate(s["b_dir"], run, view)
    assert [e["unit_id"] for e in v["executions"]] == [
        u["unit_id"] for u in validate.schedule(view)
    ]


POLICIES = {
    "altered threshold": {"technical_halt": 200, "min_free_bytes": 5 * 2**30},
    "Stage A's threshold": {"technical_halt": 22, "min_free_bytes": 5 * 2**30},
    "threshold as text": {"technical_halt": "117", "min_free_bytes": 5 * 2**30},
    "threshold as float": {"technical_halt": 117.0, "min_free_bytes": 5 * 2**30},
    "threshold as bool": {"technical_halt": True, "min_free_bytes": 5 * 2**30},
    "altered disk policy": {"technical_halt": 117, "min_free_bytes": 0},
    "missing disk policy": {"technical_halt": 117},
    "extra key": {"technical_halt": 117, "min_free_bytes": 5 * 2**30, "override": True},
    "not a mapping": [117, 5 * 2**30],
}


def _set_policy(run_dir, policy):
    path = run_dir / "run.json"
    run = json.loads(path.read_bytes())
    run["stop_conditions"] = policy
    path.write_bytes(planning.canonical_json(run))
    return run


@pytest.mark.parametrize("what", sorted(POLICIES))
def test_an_altered_stop_policy_is_refused_before_dispatch(stages, what):
    s = stages
    _set_policy(s["b_dir"], POLICIES[what])
    with pytest.raises(running.RunError, match="stop policy"):
        execute(s["b_dir"], 2)
    assert not s["script"].calls and not list((s["b_dir"] / "shards").iterdir())


@pytest.mark.parametrize("what", ["altered threshold", "threshold as text", "altered disk policy"])
def test_an_altered_stop_policy_is_refused_by_complete_run_analysis(done, what):
    s = done
    run = _set_policy(s["b_dir"], POLICIES[what])
    with pytest.raises(running.RunError, match="stop policy"):
        combined.analyse_combined(s["a_dir"], s["b_dir"])
    with pytest.raises(validate.EvidenceError, match="stop policy"):
        validate.validate_run(s["b_dir"], run, b_view(s["plan"]))
    run = _set_policy(s["a_dir"], {"technical_halt": 23, "min_free_bytes": 5 * 2**30})
    with pytest.raises(validate.EvidenceError, match="stop policy"):
        validate.validate_run(s["a_dir"], run, s["plan"])


def test_the_historical_stage_a_policy_validates_unchanged():
    historical = {  # stage-a-run/run.json as written on 2026-12-02
        "stage": "A",
        "stop_conditions": {"min_free_bytes": 5368709120, "technical_halt": 22},
    }
    assert validate.stop_policy_problems(historical) == []
    assert validate.stop_policy_problems({**historical, "stage": "C"})


# --- destinations never inside the inputs --------------------------------------------------------


def _destinations(s):
    alias = s["tmp"] / "alias-of-stage-a"
    alias.symlink_to(s["a_dir"], target_is_directory=True)
    plan = Path(json.loads((s["a_dir"] / "run.json").read_bytes())["plan_dir"])  # the runs'
    plan_alias = s["tmp"] / "alias-of-plan"
    plan_alias.symlink_to(plan, target_is_directory=True)
    return {
        "Stage A itself": s["a_dir"],
        "Stage A descendant": s["a_dir"] / "shards" / "new-report",
        "Stage A through an alias": alias / "new",
        "Stage A via ..": s["tmp"] / "elsewhere" / ".." / s["a_dir"].name / "x",
        "the plan": plan,
        "a plan descendant": plan / "snapshots" / "new",
        "the plan through an alias": plan_alias / "x",
    }


def test_a_stage_b_run_inside_an_input_is_refused_before_any_write(stages):
    s = stages
    dests = _destinations(s)
    before = tree_hash(s["tmp"])
    for name, dest in dests.items():
        with pytest.raises(running.RunError, match="refused"):
            running.create_run(
                s["tmp"] / "plan", dest, "scientific", 2, stage="B", stage_a_run=s["a_dir"]
            )
        assert not Path(dest).exists() or Path(dest).resolve() == s["a_dir"].resolve(), name
    assert tree_hash(s["tmp"]) == before  # the aliases are symlinks, not files


def test_a_combined_report_inside_an_input_is_refused_before_any_write(done):
    s = done
    dests = _destinations(s) | {
        "Stage B itself": s["b_dir"],
        "Stage B descendant": s["b_dir"] / "shards" / "new-report",
    }
    before = tree_hash(s["tmp"])
    for name, dest in dests.items():
        with pytest.raises(running.RunError, match="refused"):
            combined.write_report(s["a_dir"], s["b_dir"], dest)
        assert tree_hash(s["tmp"]) == before, name
    assert tree_hash(s["a_dir"]) == s["a_before"]


def test_a_changed_stage_definition_is_refused(tmp_path, monkeypatch):
    plan = small_plan()
    view = b_view(plan)
    b_dir, run = make_run(tmp_path, view, name="stage-b")
    install_stages(monkeypatch, plan, Script())
    changed = json.loads(json.dumps(view["stage"]))
    changed["repeats"][0]["rollout"] += 1
    stage = b_dir / running.STAGE_FILE
    stage.write_bytes(planning.canonical_json(changed))
    with pytest.raises(running.RunError, match="frozen Stage B definition"):
        running.load_run(b_dir)
    run["stage_definition_sha256"] = planning.sha256_bytes(stage.read_bytes())  # rehashed
    (b_dir / "run.json").write_bytes(planning.canonical_json(run))
    with pytest.raises(running.RunError, match="not the plan's Stage B"):
        running.load_run(b_dir)


# --- combined estimates ------------------------------------------------------------------------


def test_the_combined_report_separates_populations_and_missingness(done):
    s = done
    r = combined.analyse_combined(s["a_dir"], s["b_dir"])
    broad, focused = r["populations"]["broad"], r["populations"]["focused_grasp"]
    assert focused["structure"]["structurally_absent_counts"] == [0]
    idr = focused["distribution"]["by_regime"]["ID (D 0-4)"]
    assert idr["structurally_absent_counts"] == [0]
    assert idr["counts_without_estimates"] == [2, 3, 4]  # cells that exist but are absent here
    d0 = broad["contrasts"]["by_count"][0]["complete_pair_crn"]
    assert d0["harmful_le_-0.20"] == 1 and d0["harmful_le_-0.10"] == 1
    d1 = broad["contrasts"]["by_count"][1]
    crn, marginal = d1["complete_pair_crn"], d1["marginal_valid_only"]
    assert crn["beneficial_ge_0.10"] == 1 and crn["beneficial_ge_0.20"] == 0
    row = next(
        x
        for x in r["populations"]["broad"]["paired_totals"]["intervention_opportunities"]
        if x["root_id"] == "x-d1-broad-0"
    )
    assert row["complete_pairs"] == 49 and row["valid_alternative"] == 49
    assert row["crn_contrast"] == pytest.approx(5 / 49)  # complete pairs only
    assert marginal["mean_signed_equal_count"] == pytest.approx(1.0 - 45 / 50)  # own denominators
    assert broad["contrasts"]["by_regime"]["all (D 0-8)"]["roots_with_incomplete_pairs"] == 1
    assert r["accounting"]["fatal"] is False and "FATAL or HALTED" in r["accounting"]["fatal_basis"]
    names = [c["criterion"] for c in r["review_criteria"]]
    assert any(n.startswith("Stage B technical failure rate < 0.5%") for n in names)
    assert any(n.startswith("combined technical failure rate < 0.5%") for n in names)
    assert "development" in r["interpretation"].lower()
    assert combined.markdown(r).startswith("# Combined Stage A + Stage B")


def test_strata_and_bands_have_exact_boundaries():
    labels = combined._strata_labels
    assert labels(0.0)[0] == "q_hat = 0" and labels(1.0)[0] == "q_hat = 1"
    assert "stratum [0.10, 0.30)" in labels(5 / 50) and "[0.10, 0.90]" in labels(5 / 50)
    assert "[0.15, 0.85]" not in labels(0.14) and "[0.15, 0.85]" in labels(0.86 - 0.01)
    assert "stratum [0.30, 0.50)" in labels(15 / 50) and "stratum [0.10, 0.30)" not in labels(0.3)
    assert "stratum [0.70, 0.90]" in labels(45 / 50)
    assert labels(0.95) == ["0 < q_hat < 1"] and labels(None) == ["no estimate"]


def test_contrasts_are_signed_inclusive_and_equal_count_weighted():
    rows = [
        {"count": 0, "c": 0.3 - 0.2},  # 0.0999...: at the 0.10 threshold
        {"count": 0, "c": 0.1},
        {"count": 0, "c": 0.1},
        {"count": 1, "c": -0.2},
        {"count": 1, "c": None},
    ]
    out = combined.contrast_summary(rows, "c")
    assert out["beneficial_ge_0.10"] == 3 and out["harmful_le_-0.10"] == 1
    assert out["beneficial_ge_0.20"] == 0 and out["harmful_le_-0.20"] == 1
    assert out["roots_without_contrast"] == 1
    assert out["mean_signed_equal_count"] == pytest.approx((0.1 + -0.2) / 2)  # per count
    assert out["mean_absolute_equal_count"] == pytest.approx((0.1 + 0.2) / 2)
    assert out["oracle_headroom_equal_count"] == pytest.approx((0.1 + 0.0) / 2)


def test_regimes_weigh_counts_equally_despite_unequal_quotas():
    from robot_uncertainty.stochastic import analyse

    cands = [
        {"root_id": f"d0-{i}", "count": 0, "component": "broad", "q_hat": 1.0, "technical": 0}
        for i in range(8)
    ] + [{"root_id": "d1-0", "count": 1, "component": "broad", "q_hat": 0.0, "technical": 0}]
    pop = analyse.population_summary(cands, "broad")
    assert pop["by_regime"]["ID (D 0-4)"]["mean_q_hat_equal_count"] == pytest.approx(0.5)
