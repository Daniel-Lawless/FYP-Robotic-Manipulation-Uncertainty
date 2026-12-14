"""The formal stages through the unchanged runner, with scripted attempts."""

import concurrent.futures as cf
import contextlib
import json
import os
import threading
import time
from types import SimpleNamespace as NS

import formal_synthetic as F
import numpy as np
import pytest
import stochastic_synthetic as S

from robot_uncertainty.dataset.files import IntegrityError
from robot_uncertainty.formal import (
    calibration,
    compatibility,
    config,
    execution,
    instruments,
    outcomes,
    population,
    schedule,
)
from robot_uncertainty.stochastic import run as running
from robot_uncertainty.stochastic import validate
from robot_uncertainty.stochastic.run import RunError


@pytest.fixture(scope="module")
def plan_dir(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    F.install_plan(mp)
    d = F.write_plan(tmp_path_factory.mktemp("exec") / "plan")
    plan, sha = population.verify_plan(d)
    yield d, plan, sha
    mp.undo()


@pytest.fixture
def rig(plan_dir, monkeypatch):
    d, plan, sha = plan_dir
    sc = F.script()
    F.install_plan(monkeypatch)
    F.install_run(monkeypatch, sc)
    # verify_plan itself is covered by test_population; here it is done once per module.
    monkeypatch.setattr(population, "verify_plan", lambda p: (plan, sha))
    monkeypatch.setattr(
        execution,
        "_package",
        lambda p, path, mode, accepted=None: {"directory": str(path), "sha256": "c"},
    )
    return NS(dir=d, plan=plan, script=sc)


def rows(run_dir):
    return [json.loads(x) for x in (run_dir / "executions.jsonl").read_text().splitlines()]


def test_all_stages_execute_the_planned_inventory(rig, tmp_path):
    F.stage_run(rig.dir, tmp_path / "C", "C")
    F.stage_run(rig.dir, tmp_path / "R", "R", tmp_path / "cal")
    F.stage_run(rig.dir, tmp_path / "K", "K", tmp_path / "R", workers=2)
    got = [r for s in "CRK" for r in rows(tmp_path / s)]
    scientific = [r for r in got if r["kind"] != "repeat"]
    units = {u["execution_id"]: u for u in schedule.scientific_units(rig.plan)}
    assert {r["execution_id"] for r in scientific} == set(units)
    assert len(got) == rig.plan["counts"]["planned"] == sum(rig.script.calls.values())
    assert max(rig.script.calls.values()) == 1
    roots = {r["root_id"]: r for r in rig.plan["roots"]}
    draws = {}
    for r in got:
        root = roots[r["root_id"]]
        assert (r["parent_root_id"], r["snapshot_id"]) == (
            root["parent_root_id"],
            root["snapshot"]["snapshot_id"],
        )
        draws.setdefault((r["parent_root_id"], r["rollout"]), set()).add(
            r["perturbation"]["perturbation_id"]
        )
    assert all(len(v) == 1 for v in draws.values())  # shared by actions, scenes and repeats
    assert len(set.union(*draws.values())) == len(draws)
    for s in "CRK":
        run, plan = running.load_run(tmp_path / s)
        v = validate.validate_aggregate(tmp_path / s, run, plan)
        assert v["repeats"]["approved"] == v["repeats"]["planned"]
    # Repeats follow every scientific unit of their scene, in reversed order.
    scene = next(x["root_id"] for x in rig.plan["stages"]["K"]["repeats"] if x["order"] == [1, 0])
    k = [r for r in rows(tmp_path / "K") if r["root_id"] == scene]
    kinds = [r["kind"] == "repeat" for r in k]
    assert kinds == sorted(kinds) and [r["slot"] for r in k if r["kind"] == "repeat"] == [1, 0]


def test_stage_order_and_prerequisites(rig, tmp_path):
    create = running.create_run_verified
    with pytest.raises(RunError, match="takes the calibration package"):
        create(rig.dir, tmp_path / "R", "diagnostic", 1, "R")
    with pytest.raises(RunError, match="takes the complete Stage R run"):
        create(rig.dir, tmp_path / "K", "diagnostic", 1, "K")
    with pytest.raises(RunError, match="takes no prerequisite"):
        create(rig.dir, tmp_path / "C", "diagnostic", 1, "C", prerequisite=tmp_path / "x")
    for stage in ("A", "D"):
        with pytest.raises(RunError):
            create(rig.dir, tmp_path / stage, "diagnostic", 1, stage)
    F.stage_run(rig.dir, tmp_path / "C", "C")
    with pytest.raises(RunError, match="not a Stage R run"):
        create(rig.dir, tmp_path / "K", "diagnostic", 1, "K", prerequisite=tmp_path / "C")
    with pytest.raises(RunError, match="refused"):  # shortfalls and a diagnostic plan
        create(rig.dir, tmp_path / "S", "scientific", 1, "C")


def test_stage_definition_is_frozen(rig, tmp_path):
    running.create_run(rig.dir, tmp_path / "C", "diagnostic", 1, stage="C")
    stage = json.loads((tmp_path / "C" / "stage.json").read_bytes())
    assert stage == rig.plan["stages"]["C"]
    stage["roots"].pop()
    (tmp_path / "C" / "stage.json").chmod(0o644)
    (tmp_path / "C" / "stage.json").write_text(json.dumps(stage))
    with pytest.raises(RunError, match="stage.json"):
        running.load_run(tmp_path / "C")


def required(plan, stage):
    """(root, rollout, slot) of every member of a required original-repeat comparison."""
    return {
        (x["root_id"], x["rollout"], s)
        for x in plan["stages"][stage]["repeats"]
        for s in x["order"]
    }


def free_units(plan, stage, n):
    """n first-rollout units of the stage that no required comparison involves."""
    busy = required(plan, stage)
    out = [
        f"{e['root_id']}/r00/a{s}"
        for e in plan["stages"][stage]["roots"]
        for s in e["slots"]
        if (e["root_id"], 0, s) not in busy
    ]
    assert len(out) >= n
    return out[:n]


def test_technical_failure_suspends_until_the_owner_approves(rig, tmp_path):
    unit = free_units(rig.plan, "C", 4)[3]
    rig.script.outcomes[unit] = "technical"
    run_dir = tmp_path / "C"
    out = F.stage_run(rig.dir, run_dir, "C")
    assert not out["complete"] and (run_dir / "HALTED.json").exists()
    executed = dict(rig.script.calls)
    with pytest.raises(RunError, match="review before resuming"):
        S.execute(run_dir)
    for wrong in ([], [unit, "other"], ["other"]):
        with pytest.raises(RunError, match="exactly the open failures"):
            running.approve_technical(run_dir, wrong, "owner note")
    with pytest.raises(RunError, match="reference"):
        running.approve_technical(run_dir, [unit], " ")
    running.approve_technical(run_dir, [unit], "owner note 2026-12-13")
    out = S.execute(run_dir)
    assert out["complete"]
    assert rig.script.calls[unit] == 1  # never executed again
    assert all(rig.script.calls[u] == n for u, n in executed.items())
    failed = [r for r in rows(run_dir) if r["status"] == "technical"]
    assert [(r["unit_id"], r["y"]) for r in failed] == [(unit, None)]
    kept = json.loads(next((run_dir / "technical-approvals").glob("*.json")).read_bytes())
    assert kept["unit_ids"] == [unit] and kept["halted"]["reason"]
    run, _ = running.load_run(run_dir)
    assert (kept["run_id"], kept["plan_sha256"]) == (run["run_id"], run["plan_sha256"])


def test_a_second_technical_failure_halts_again(rig, tmp_path):
    units = free_units(rig.plan, "C", 4)[::2]
    rig.script.outcomes.update(dict.fromkeys(units, "technical"))
    run_dir = tmp_path / "C"
    F.stage_run(rig.dir, run_dir, "C")
    running.approve_technical(run_dir, units[:1], "first")
    S.execute(run_dir)
    assert (run_dir / "HALTED.json").exists()
    # the new failure suspends the run although an earlier one is approved
    assert json.loads((run_dir / "HALTED.json").read_bytes())["unit_id"] == units[1]
    running.approve_technical(run_dir, units[1:], "second")
    assert S.execute(run_dir)["complete"]
    assert rig.script.calls[units[0]] == rig.script.calls[units[1]] == 1


def halted_run(rig, tmp_path, units):
    rig.script.outcomes.update(dict.fromkeys(units, "technical"))
    run_dir = tmp_path / "C"
    assert not F.stage_run(rig.dir, run_dir, "C", workers=1)["complete"]
    return run_dir


def approvals(run_dir):
    return sorted((run_dir / validate.APPROVALS).glob("*.json"))


def test_concurrent_failures_are_approved_together_and_coverage_is_by_identity(rig, tmp_path):
    """Failures committed before the halt took effect (two workers) are approved by name;
    each approval covers exactly its units, never a numerical allowance."""
    units = free_units(rig.plan, "C", 4)[::2]
    rig.script.outcomes.update(dict.fromkeys(units, "technical"))
    run_dir = tmp_path / "C"
    F.stage_run(rig.dir, run_dir, "C", workers=3)
    committed = sorted(validate.technical_markers(run_dir))
    assert committed and set(committed) <= set(units)
    with pytest.raises(RunError, match="exactly the open failures"):
        running.approve_technical(run_dir, committed[:-1], "partial")
    running.approve_technical(run_dir, committed, "decision 1")
    while not S.execute(run_dir)["complete"]:
        open_ = sorted(
            validate.technical_markers(run_dir)
            - validate.approved_technical(run_dir, running.load_run(run_dir)[0])
        )
        running.approve_technical(run_dir, open_, "decision 2")
    run, _ = running.load_run(run_dir)
    assert validate.approved_technical(run_dir, run) == set(units)
    assert all(rig.script.calls[u] == 1 for u in units)


@pytest.mark.parametrize(
    "fault",
    [
        "another run",
        "another plan",
        "unrelated unit",
        "duplicated",
        "malformed",
        "no halt",
        "unsorted",
        "not json",
    ],
)
def test_stale_unrelated_duplicated_or_malformed_approvals_refuse_the_run(rig, tmp_path, fault):
    units = free_units(rig.plan, "C", 2)
    run_dir = halted_run(rig, tmp_path, units[:1])
    record = running.approve_technical(run_dir, units[:1], "owner note")
    path = approvals(run_dir)[0]
    bad = dict(record)
    name = f"{time.time_ns()}.json"
    if fault == "another run":
        bad["run_id"] = "0" * 64
    elif fault == "another plan":
        bad["plan_sha256"] = "0" * 64
    elif fault == "unrelated unit":
        bad["unit_ids"] = [units[1]]  # not a committed technical failure of this run
        bad["halted"] = {**bad["halted"], "unit_id": units[1]}
    elif fault == "duplicated":
        pass  # the same units in a second record
    elif fault == "malformed":
        del bad["reference"]
    elif fault == "no halt":
        bad["halted"] = {"reason": "disk", "unit_id": None}
    elif fault == "unsorted":
        bad["unit_ids"] = [units[0], units[0]]
    path.chmod(0o644)
    if fault in ("duplicated", "unrelated unit"):
        (run_dir / validate.APPROVALS / name).write_text(json.dumps(bad))
    elif fault == "not json":
        (run_dir / validate.APPROVALS / name).write_text("{")
    else:
        path.write_text(json.dumps(bad))
    with pytest.raises(validate.EvidenceError, match="does not validate"):
        S.execute(run_dir)


def test_an_interrupted_approval_publication_completes_with_the_same_decision(
    rig, tmp_path, monkeypatch
):
    unit = free_units(rig.plan, "C", 1)[0]
    run_dir = halted_run(rig, tmp_path, [unit])
    real = running.os.unlink

    def crash(path, *a, **k):
        if str(path).endswith("HALTED.json"):
            raise KeyboardInterrupt  # between publishing the record and removing the halt
        return real(path, *a, **k)

    monkeypatch.setattr(running.os, "unlink", crash)
    with pytest.raises(KeyboardInterrupt):
        running.approve_technical(run_dir, [unit], "owner note")
    monkeypatch.setattr(running.os, "unlink", real)
    assert (run_dir / "HALTED.json").exists() and len(approvals(run_dir)) == 1
    with pytest.raises(RunError, match="review before resuming"):
        S.execute(run_dir)
    with pytest.raises(RunError, match="another decision"):
        running.approve_technical(run_dir, [unit], "a different note")
    first = json.loads(approvals(run_dir)[0].read_bytes())
    assert running.approve_technical(run_dir, [unit], "owner note") == first
    assert len(approvals(run_dir)) == 1 and not (run_dir / "HALTED.json").exists()
    assert S.execute(run_dir)["complete"] and rig.script.calls[unit] == 1


@pytest.mark.parametrize("member", ["original", "repeat"])
def test_a_technical_failure_in_a_required_comparison_suspends_without_waiver(
    rig, tmp_path, member
):
    """Protocol 31.3: a missing required comparison suspends collection. The failure stays
    committed (never re-executed) and the owner's ordinary approval cannot waive it."""
    entry = next(x for x in rig.plan["stages"]["C"]["repeats"])
    prefix = "rep" if member == "repeat" else "r"
    unit = f"{entry['root_id']}/{prefix}{entry['rollout']:02d}/a{entry['order'][0]}"
    rig.script.outcomes[unit] = "technical"
    run_dir = tmp_path / "C"
    out = F.stage_run(rig.dir, run_dir, "C", workers=1)
    assert not out["complete"] and (run_dir / "FATAL.json").exists()
    assert (
        "required repeat comparison" in json.loads((run_dir / "FATAL.json").read_bytes())["error"]
    )
    assert unit in validate.technical_markers(run_dir)  # committed, permanently
    with pytest.raises(RunError, match="not a technical halt"):
        running.approve_technical(run_dir, [unit], "owner note")
    with pytest.raises(RunError, match="review before resuming"):
        S.execute(run_dir)
    assert rig.script.calls[unit] == 1


def test_disk_reserve(rig, tmp_path):
    rig.script.free = config.DISK["launch"] - 1
    with pytest.raises(RunError, match="GiB free"):
        running.create_run(rig.dir, tmp_path / "C", "diagnostic", 1, stage="C")


def identity(**changes):
    sources = {p: "0" * 64 for p in compatibility.KNOWN}
    sources.update(changes.pop("sources", {}))
    base = {f: () for f in compatibility.FIELDS}
    return NS(sources=tuple(sorted((k, v) for k, v in sources.items() if v)), **{**base, **changes})


def test_physical_contract(monkeypatch):
    base = identity()
    monkeypatch.setattr(
        compatibility, "DEVELOPMENT_CONTRACT_SHA256", compatibility.contract_sha256(base)
    )
    assert compatibility.problems(base) == []
    p = compatibility.PREFIX
    fine = identity(sources={p + "stochastic/run.py": "1" * 64, p + "formal/new.py": "1" * 64})
    assert compatibility.problems(fine) == []
    for bad in (
        identity(sources={p + "sim/replay.py": "1" * 64}),
        identity(sources={p + "sim/new.py": "1" * 64}),
        identity(sources={p + "stochastic/plan.py": None}),
        identity(versions=(("mujoco", "3.9.1"),)),
        identity(runtime=(("OMP_NUM_THREADS", "2"),)),
    ):
        assert compatibility.problems(bad)


# --- a scientific Stage K and its Stage R's calibration freeze ------------------------------------

REFUSED = (RunError, validate.EvidenceError, IntegrityError, OSError)
DEVELOPMENT = {"population": "development calibration", "manifest_sha256": "d" * 64,
               "study": "syn_dev"}  # fmt: skip


class FrozenStandIn(F.SyntheticModel):
    """The test model declared frozen: not synthetic, with the feature contract's support."""

    synthetic = False
    identity = {"frozen": "synthetic stand-in for config.MODEL"}

    def member_logits(self, inputs):
        z, _ = super().member_logits(inputs)
        shapes = instruments.production_support(len(z))
        return z, {k.removeprefix("support_"): np.zeros(s, bool) for k, s in shapes.items()}


def science(monkeypatch, sc, plan, sha):
    """Scientific mode for the synthetic plan. Only admission gates tested on their own elsewhere
    are opened (classification, shortfalls and physical compatibility, the compatibility record,
    the frozen model's identity and members, the development manifest and the study name). The
    runner, validator, calibration package, freeze and every binding under test are the
    production code."""
    from robot_uncertainty.sim import replay

    F.install_plan(monkeypatch)
    F.install_run(monkeypatch, sc)
    monkeypatch.setattr(population, "verify_plan", lambda p: (plan, sha))
    for k in replay.THREAD_VARIABLES:
        monkeypatch.setenv(k, "1")
    monkeypatch.setattr(config, "FORMAL", F.TEST)
    monkeypatch.setattr(execution, "scientific_plan", lambda plan: True)
    monkeypatch.setattr(execution, "admission_problems", lambda plan, identity: [])
    monkeypatch.setattr(compatibility, "problems", lambda identity: [])
    monkeypatch.setattr(
        execution, "_compatibility", lambda *a: {"file": "compatibility.json", "sha256": "0" * 64}
    )
    monkeypatch.setattr(config, "MODEL", dict(FrozenStandIn.identity))
    monkeypatch.setitem(config.DEVELOPMENT, "manifest_sha256", DEVELOPMENT["manifest_sha256"])
    monkeypatch.setattr(instruments, "check_members", lambda model: None)


@pytest.fixture(scope="module")
def chain(plan_dir, tmp_path_factory):
    """A scientific C, calibration predictions, package and accepted freeze, and a scientific R
    after it. Built once; tests restore whatever they alter."""
    d, plan, sha = plan_dir
    root = tmp_path_factory.mktemp("chain")
    mp = pytest.MonkeyPatch()
    try:
        science(mp, F.script(), plan, sha)
        loaded = population.load(d)
        create = running.create_run_verified
        compat = {"compatibility": root / "compatibility.json"}
        _, verified = create(d, root / "C", "scientific", 1, "C", formal_inputs=compat)
        assert S.execute(root / "C", 1, verified=verified)["complete"]
        predictions = instruments.predict_plan(
            loaded, "calibration", FrozenStandIn(), root / "calibration"
        )
        _, ood = outcomes.calibration_evidence(loaded, root / "C")
        populations = {
            "ood": F.population_data("ood", 160, 11, informative=2.0),
            "id": F.population_data("id", 100, 11, informative=2.0),
        }
        bindings = calibration.package_bindings(loaded, predictions, predictions, ood, DEVELOPMENT)
        assert not bindings["synthetic"]
        package = root / "package"
        calibration.write_package(package, calibration.build_package(populations, bindings))
        freeze = calibration.write_freeze(
            package, loaded, root / "C", root / "calibration", root / "calibration"
        )
        inputs = {**compat, "accepted_freeze": freeze}
        _, verified = create(d, root / "R", "scientific", 1, "R", prerequisite=package,
                             formal_inputs=inputs)  # fmt: skip
        assert S.execute(root / "R", 1, verified=verified)["complete"]
    finally:
        mp.undo()
    return NS(root=root, dir=d, plan=plan, sha=sha, loaded=loaded, package=package,
              freeze=freeze, R=root / "R", C=root / "C",
              predictions=root / "calibration")  # fmt: skip


@pytest.fixture
def sci(chain, monkeypatch):
    sc = F.script()
    science(monkeypatch, sc, chain.plan, chain.sha)
    return NS(**vars(chain), script=sc)


def create_k(sci, run_dir):
    return running.create_run_verified(
        sci.dir, run_dir, "scientific", 1, "K", prerequisite=sci.R,
        formal_inputs={"compatibility": sci.root / "compatibility.json"},
    )  # fmt: skip


def never(workers):
    raise AssertionError("a refused run reached dispatch")


@contextlib.contextmanager
def rewritten(path, change):
    """path rewritten by change(value) (JSON) or change(bytes), restored afterwards."""
    data, mode = path.read_bytes(), path.stat().st_mode
    path.chmod(0o644)
    if path.suffix == ".json":
        value = json.loads(data)
        change(value)
        path.write_bytes(json.dumps(value).encode())
    else:
        path.write_bytes(change(data))
    try:
        yield
    finally:
        path.chmod(0o644)
        path.write_bytes(data)
        path.chmod(mode)


@contextlib.contextmanager
def moved(path):
    away = path.with_name(path.name + ".moved")
    os.rename(path, away)
    try:
        yield
    finally:
        os.rename(away, path)


def last_line_changed(data: bytes) -> bytes:
    lines = data.decode().splitlines()
    row = json.loads(lines[-1])
    row["executed_heading"] = row.get("executed_heading", 0.0) + 1e-9
    return ("\n".join([*lines[:-1], json.dumps(row, sort_keys=True)]) + "\n").encode()


CHAIN_FAULTS = {
    "package removed": lambda s: moved(s.package),
    "coefficients altered": lambda s: rewritten(
        s.package / calibration.PACKAGE_FILE, F.shift_first_alpha
    ),
    "freeze altered": lambda s: rewritten(
        s.package / calibration.FREEZE_FILE, lambda v: v["development"].update(study="other")
    ),
    "calibration predictions altered": lambda s: rewritten(
        s.predictions / "predictions.json", lambda v: v["bindings"].update(study="other")
    ),
    "Stage C evidence altered": lambda s: rewritten(s.C / "executions.jsonl", last_line_changed),
    "Stage R evidence altered": lambda s: rewritten(s.R / "executions.jsonl", last_line_changed),
}


def test_a_scientific_k_binds_its_exact_stage_r_and_accepted_freeze(sci, tmp_path):
    run, verified = create_k(sci, tmp_path / "K")
    bound = run["formal"]["prerequisite"]
    r, _ = running.load_run(sci.R)
    assert set(bound) == execution.K_KEYS
    assert (bound["run_id"], bound["binding_sha256"]) == (r["run_id"], r["binding_sha256"])
    assert bound["plan_identity"] == sci.plan["plan_identity"]
    assert bound["package"] == r["formal"]["prerequisite"]
    assert bound["package"]["freeze_sha256"] == sci.freeze
    assert S.execute(tmp_path / "K", 1, verified=verified)["complete"]
    out = execution.check_collection(sci.loaded, sci.R, tmp_path / "K", sci.package)
    assert out["freeze_sha256"] == sci.freeze
    outcomes.evaluation_evidence(sci.loaded, sci.R, tmp_path / "K")


@pytest.mark.parametrize("fault", CHAIN_FAULTS)
def test_a_scientific_k_is_refused_when_the_r_chain_changed_before_creation(sci, tmp_path, fault):
    with CHAIN_FAULTS[fault](sci), pytest.raises(REFUSED):
        create_k(sci, tmp_path / "K")
    assert not (tmp_path / "K").exists()


@pytest.mark.parametrize("fault", CHAIN_FAULTS)
def test_a_scientific_k_is_refused_when_the_r_chain_changed_before_resumption(sci, tmp_path, fault):
    create_k(sci, tmp_path / "K")
    with CHAIN_FAULTS[fault](sci), pytest.raises(REFUSED):
        running.execute(tmp_path / "K", 1, pool_factory=never)
    assert not list((tmp_path / "K" / "shards").iterdir()) and not sci.script.calls
    assert S.execute(tmp_path / "K", 1, max_roots=1)["dispatched"] == 1  # restored: it runs


def rebound(run_dir, change):
    """run.json changed, with its binding digest recomputed to agree."""
    path = run_dir / "run.json"
    run = json.loads(path.read_bytes())
    change(run)
    run["binding_sha256"] = running.binding_digest(run)
    path.chmod(0o644)
    path.write_bytes(json.dumps(run).encode())


K_FAULTS = {
    "another Stage R run id": (
        lambda r: r["formal"]["prerequisite"].update(run_id="0" * 64),
        "changed since K",
    ),
    "no package field": (lambda r: r["formal"]["prerequisite"].pop("package"), "exact Stage R"),
    "the M3.4c form": (
        lambda r: r["formal"].update(
            prerequisite={k: r["formal"]["prerequisite"][k] for k in execution.LEGACY_K_KEYS}
        ),
        "exact Stage R",
    ),  # fmt: skip
    "a package without its freeze": (
        lambda r: r["formal"]["prerequisite"]["package"].pop("freeze_sha256"),
        "accepted calibration package",
    ),
    "another creation time": (lambda r: r.update(created="2026-01-01T00:00:00+0000"), "run id"),
}


@pytest.mark.parametrize("fault", K_FAULTS)
def test_an_inconsistent_scientific_k_binding_is_refused_before_dispatch(sci, tmp_path, fault):
    create_k(sci, tmp_path / "K")
    change, message = K_FAULTS[fault]
    rebound(tmp_path / "K", change)
    with pytest.raises(RunError, match=message):
        running.execute(tmp_path / "K", 1, pool_factory=never)
    assert not list((tmp_path / "K" / "shards").iterdir()) and not sci.script.calls


def test_evaluation_inference_and_analysis_reconcile_the_same_chain(sci, tmp_path):
    _, verified = create_k(sci, tmp_path / "K")
    assert S.execute(tmp_path / "K", 1, verified=verified)["complete"]
    args = (sci.loaded, sci.R, tmp_path / "K", sci.package)
    execution.check_collection(*args)
    for fault in ("coefficients altered", "calibration predictions altered", "package removed"):
        with CHAIN_FAULTS[fault](sci), pytest.raises(REFUSED):
            execution.check_collection(*args)
    rebound(tmp_path / "K", K_FAULTS["another Stage R run id"][0])
    with pytest.raises(RunError, match="another Stage R run"):
        execution.check_collection(*args)
    with pytest.raises(IntegrityError, match="another Stage R run"):
        outcomes.evaluation_evidence(sci.loaded, sci.R, tmp_path / "K")


# --- technical approvals, markers and completed stages --------------------------------------------


def strip_binding(record):
    return {k: v for k, v in record.items() if k not in validate.APPROVAL_BINDING}


def test_an_approval_without_its_run_and_plan_binding_is_refused(rig, tmp_path):
    unit = free_units(rig.plan, "C", 1)[0]
    run_dir = halted_run(rig, tmp_path, [unit])
    record = running.approve_technical(run_dir, [unit], "owner note")
    path = approvals(run_dir)[0]
    path.chmod(0o644)
    path.write_text(json.dumps(strip_binding(record)))
    with pytest.raises(validate.EvidenceError, match="names its version, run and plan"):
        S.execute(run_dir)
    run, _ = running.load_run(run_dir)
    assert not validate.historical_diagnostic(run)
    # Only an M3.4c diagnostic run (no binding digest) keeps its version-less records.
    historical = {k: v for k, v in run.items() if k != "binding_sha256"}
    assert validate.approved_technical(run_dir, historical) == {unit}
    with pytest.raises(validate.EvidenceError, match="names its version"):
        validate.approved_technical(run_dir, {**historical, "mode": "scientific"})


def test_an_approval_of_another_run_with_the_same_units_is_refused(rig, tmp_path, monkeypatch):
    unit = free_units(rig.plan, "C", 1)[0]
    rig.script.outcomes[unit] = "technical"
    first, second = tmp_path / "C1", tmp_path / "C2"
    real = running.time.strftime
    with monkeypatch.context() as m:  # both created in the same second
        m.setattr(running.time, "strftime", lambda f, *a: "2026-12-13T00:00:00+0000")
        for run_dir in (first, second):
            running.create_run(rig.dir, run_dir, "diagnostic", 1, stage="C")
    assert running.time.strftime is real
    for run_dir in (first, second):
        assert not S.execute(run_dir)["complete"]
    runs = [running.load_run(d)[0] for d in (first, second)]
    assert runs[0]["created"] == runs[1]["created"]
    assert runs[0]["run_id"] != runs[1]["run_id"]  # the instance nonce separates them
    record = running.approve_technical(first, [unit], "owner note")
    folder = second / validate.APPROVALS
    folder.mkdir()
    for copied in (record, strip_binding(record)):
        (folder / "1.json").write_text(json.dumps(copied))
        with pytest.raises(validate.EvidenceError, match="another run|names its version"):
            validate.approved_technical(second, runs[1])
        with pytest.raises(validate.EvidenceError):
            running.approve_technical(second, [unit], "owner note")
    assert rig.script.calls[unit] == 2  # once in each run, never again


@pytest.fixture
def completed(rig, tmp_path):
    unit = free_units(rig.plan, "C", 1)[0]
    run_dir = halted_run(rig, tmp_path, [unit])
    running.approve_technical(run_dir, [unit], "owner note")
    assert S.execute(run_dir)["complete"]
    run, plan = running.load_run(run_dir)
    validate.validate_aggregate(run_dir, run, plan)
    return NS(dir=run_dir, run=run, plan=plan, unit=unit)


@pytest.mark.parametrize("fault", ["deleted approval", "missing marker", "extra marker"])
def test_a_completed_stage_reconciles_failures_markers_and_approvals(completed, fault):
    d = completed.dir
    if fault == "deleted approval":
        os.unlink(approvals(d)[0])
    elif fault == "missing marker":
        os.unlink(running.technical_marker(d, completed.unit))
    else:
        other = next(u for u in free_units(completed.plan, "C", 3) if u != completed.unit)
        running.technical_marker(d, other).touch()
    with pytest.raises(validate.EvidenceError, match="differ|does not validate"):
        validate.validate_aggregate(d, completed.run, completed.plan)


def test_an_approval_never_covers_a_required_comparison(rig, tmp_path):
    entry = rig.plan["stages"]["C"]["repeats"][0]
    unit = f"{entry['root_id']}/r{entry['rollout']:02d}/a{entry['order'][0]}"
    rig.script.outcomes[unit] = "technical"
    run_dir = tmp_path / "C"
    F.stage_run(rig.dir, run_dir, "C", workers=1)
    assert (run_dir / "FATAL.json").exists()
    run, plan = running.load_run(run_dir)
    assert unit in validate.required_units(plan)
    forged = {
        "approval_version": validate.APPROVAL_VERSION, "run_id": run["run_id"],
        "plan_sha256": run["plan_sha256"], "unit_ids": [unit], "reference": "forged",
        "halted": {"reason": "1 technical failures > 0", "unit_id": unit, "time": 0.0},
        "time": 0.0,
    }  # fmt: skip
    (run_dir / validate.APPROVALS).mkdir()
    (run_dir / validate.APPROVALS / "1.json").write_text(json.dumps(forged))
    with pytest.raises(validate.EvidenceError, match="never waivable"):
        running.approved(run_dir, run, plan)  # every dispatch and recovery count reads this
    with pytest.raises((RunError, validate.EvidenceError)):
        running.approve_technical(run_dir, [unit], "owner note")
    with pytest.raises(RunError, match="review before resuming"):
        S.execute(run_dir)
    assert rig.script.calls[unit] == 1


def concurrent_failures(rig, tmp_path):
    """Two technical failures committed by two workers before the halt took effect,
    deterministically: each waits for the other inside its attempt."""
    run_dir = tmp_path / "C"
    _, verified = running.create_run_verified(rig.dir, run_dir, "diagnostic", 2, "C")
    _, view = running.load_run(run_dir)
    idx = validate.stage_index(view)
    required = validate.required_units(view, idx)
    free = [
        [u["unit_id"] for u in validate.root_units(view, root, idx)
         if u["unit_id"] not in required and u["kind"] == "stochastic"]
        for root in idx.roots
    ]  # fmt: skip
    a, b = [units[0] for units in free if units][:2]  # a's root is dispatched first
    started = threading.Event()

    def first(unit):
        started.set()
        for _ in range(3000):
            if running.technical_marker(run_dir, b).exists():
                return
            time.sleep(0.01)
        raise AssertionError("the second failure was never committed")

    def second(unit):
        assert started.wait(30)

    rig.script.outcomes.update({a: "technical", b: "technical"})
    rig.script.hooks.update({a: first, b: second})
    assert not S.execute(run_dir, 2, verified=verified)["complete"]
    assert validate.technical_markers(run_dir) == {a, b}
    assert json.loads((run_dir / "HALTED.json").read_bytes())["unit_id"] == b
    return run_dir, a, b


def test_two_committed_failures_take_one_exact_decision(rig, tmp_path):
    run_dir, a, b = concurrent_failures(rig, tmp_path)
    for partial in ([a], [b]):
        with pytest.raises(RunError, match="exactly the open failures"):
            running.approve_technical(run_dir, partial, "owner note")
    running.approve_technical(run_dir, [a, b], "owner note")
    assert S.execute(run_dir)["complete"]
    assert rig.script.calls[a] == rig.script.calls[b] == 1


def test_an_interruption_before_every_marker_is_published_is_reconciled(rig, tmp_path):
    """The first failure's attempt is committed but its marker never written, and the halt of
    the second prevents ordinary recovery: the decision reconciles it from the validated attempt
    and must name both. Nothing is executed again."""
    run_dir, a, b = concurrent_failures(rig, tmp_path)
    os.unlink(running.technical_marker(run_dir, a))
    with pytest.raises(RunError, match="review before resuming"):
        S.execute(run_dir)
    with pytest.raises(RunError, match="exactly the open failures"):
        running.approve_technical(run_dir, [b], "owner note")
    assert validate.technical_markers(run_dir) == {a, b}  # reconciled, not re-executed
    running.approve_technical(run_dir, [a, b], "owner note")
    assert S.execute(run_dir)["complete"]
    assert rig.script.calls[a] == rig.script.calls[b] == 1
    run, plan = running.load_run(run_dir)
    validate.validate_aggregate(run_dir, run, plan)


# Approval validation per invocation


class Captured:
    """A pool that records every dispatched task and executes nothing."""

    def __init__(self):
        self.tasks = []

    def __call__(self, workers):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def submit(self, fn, task):
        assert fn is running.execute_shard
        self.tasks.append(task)
        future = cf.Future()
        future.set_result({"status": "stopped", "root_id": task["root_id"], "reason": "captured"})
        return future


def counted_required_units(monkeypatch):
    calls = []
    real = validate.required_units

    def counted(plan, index=None):
        calls.append(plan["plan_sha256"] if "plan_sha256" in plan else None)
        return real(plan, index)

    monkeypatch.setattr(validate, "required_units", counted)
    return calls


class Forbidden(Exception):
    pass


def forbid(monkeypatch, *names):
    def refuse(*a, **k):
        raise Forbidden

    for name in names:
        monkeypatch.setattr(validate, name, refuse)


def dispatch(run_dir, max_roots, calls):
    """The tasks one execute invocation dispatches, and its required_units evaluations."""
    pool = Captured()
    del calls[:]
    out = running.execute(run_dir, 1, max_roots, pool_factory=pool)
    assert not out["complete"] and out["dispatched"] == len(pool.tasks)
    return pool.tasks, len(calls)


@pytest.mark.parametrize("approved_first", [False, True], ids=["no approvals", "approved"])
def test_formal_dispatch_validates_approvals_once_whatever_the_pending_roots(
    rig, tmp_path, monkeypatch, approved_first
):
    """Task construction evaluated required_units (a scan of every root of the stage) once
    per pending root: quadratic in the roots before the first dispatch. Now it is evaluated
    once per invocation when approvals exist, never when none do, and every invocation
    validates again."""
    unit = free_units(rig.plan, "C", 1)[0]
    if approved_first:
        run_dir = halted_run(rig, tmp_path, [unit])
        running.approve_technical(run_dir, [unit], "owner note")
    else:
        run_dir = tmp_path / "C"
        running.create_run_verified(rig.dir, run_dir, "diagnostic", 1, "C")
    run, view = running.load_run(run_dir)
    expected = [unit] if approved_first else []
    assert running.approved(run_dir, run, view) == expected
    calls = counted_required_units(monkeypatch)
    one, n_one = dispatch(run_dir, 1, calls)
    every, n_every = dispatch(run_dir, None, calls)
    assert len(one) == 1 and len(every) >= 3  # the pending roots grow; the scans do not
    assert n_one == n_every == (1 if approved_first else 0)
    assert all(t["technical_approved"] == expected for t in every)
    if not approved_first:  # identical to standalone construction (nothing committed yet)
        assert all(
            t == running.make_task(run_dir, run, view, t["root_id"], [], t["invocation"])
            for t in every
        )
    # recalculated by the next invocation: an approval revoked on disk is no longer granted
    if approved_first:
        os.unlink(approvals(run_dir)[0])
        assert dispatch(run_dir, None, calls) == ([], 1)  # suspended before any dispatch
        halted = json.loads((run_dir / "HALTED.json").read_bytes())
        assert halted["reason"] == "1 technical failures > 0" and halted["unit_id"] is None


def test_without_an_approvals_folder_nothing_scans_the_stage(rig, tmp_path, monkeypatch):
    run_dir = tmp_path / "C"
    running.create_run_verified(rig.dir, run_dir, "diagnostic", 1, "C")
    run, view = running.load_run(run_dir)
    rid = validate.stage_index(view).roots[0]["root_id"]
    forbid(monkeypatch, "required_units", "approved_technical")
    assert running.approved(run_dir, run, view) == []
    assert running.make_task(run_dir, run, view, rid, [], "inv")["technical_approved"] == []
    (run_dir / validate.APPROVALS).mkdir()  # a present folder is always validated in full
    with pytest.raises(Forbidden):
        running.approved(run_dir, run, view)


def test_a_supplied_approval_collection_is_reused_and_none_still_validates(
    rig, tmp_path, monkeypatch
):
    unit = free_units(rig.plan, "C", 1)[0]
    run_dir = halted_run(rig, tmp_path, [unit])
    running.approve_technical(run_dir, [unit], "owner note")
    run, view = running.load_run(run_dir)
    rid = validate.stage_index(view).roots[-1]["root_id"]
    calls = counted_required_units(monkeypatch)
    standalone = running.make_task(run_dir, run, view, rid, [], "inv")  # None: validated here
    assert standalone["technical_approved"] == [unit] and len(calls) == 1
    forbid(monkeypatch, "required_units", "approved_technical")
    supplied = running.make_task(run_dir, run, view, rid, [], "inv", technical_approved=[unit])
    assert supplied == standalone
    empty = running.make_task(run_dir, run, view, rid, [], "inv", technical_approved=[])
    assert empty["technical_approved"] == []  # empty is a collection, not a request to compute
    assert empty == {**standalone, "technical_approved": []}


@pytest.mark.parametrize("fault", ["malformed", "another run", "required comparison"])
def test_an_invalid_approval_is_refused_before_any_task_is_built(rig, tmp_path, monkeypatch, fault):
    units = free_units(rig.plan, "C", 1)
    run_dir = halted_run(rig, tmp_path, units)
    record = running.approve_technical(run_dir, units, "owner note")
    path = approvals(run_dir)[0]
    path.chmod(0o644)
    bad = dict(record)
    if fault == "malformed":
        del bad["reference"]
    elif fault == "another run":
        bad["run_id"] = "0" * 64
    else:  # protocol 31.3: never waivable, however the approval was published
        real = validate.required_units
        monkeypatch.setattr(validate, "required_units", lambda p, i=None: real(p, i) | set(units))
    path.write_text(json.dumps(bad))
    built = []
    monkeypatch.setattr(running, "make_task", lambda *a, **k: built.append(a))
    with pytest.raises(validate.EvidenceError, match="does not validate"):
        running.execute(run_dir, 1, pool_factory=never)
    assert built == []
