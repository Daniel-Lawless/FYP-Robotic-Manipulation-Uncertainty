"""Phase A: one synthetic study from its plan to a reproduced report, through the production
planner, runner, validator, calibration, predictor interface, analysis and reporting. Only the
simulator, the implementation identity and the neural members are substituted."""

import copy
import dataclasses
import json
import shutil
import subprocess
import sys
from pathlib import Path

import formal_synthetic as F
import numpy as np
import pytest

from robot_uncertainty.dataset.files import DatasetError, IntegrityError
from robot_uncertainty.formal import (
    __main__ as cli,
)
from robot_uncertainty.formal import (
    analysis,
    calibration,
    config,
    execution,
    figures,
    instruments,
    outcomes,
    population,
    report,
    schedule,
)
from robot_uncertainty.stochastic import run as running
from robot_uncertainty.stochastic.validate import EvidenceError, RunError

REFUSED = (DatasetError, EvidenceError, RunError)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    w = F.build_world(tmp_path_factory.mktemp("world"), mp)
    w.inputs = report.load_inputs(*w.paths)
    w.results = report.results(**w.inputs)
    w.manifest = report.publish(w.root / "report", w.inputs)
    yield w
    mp.undo()


def test_every_planned_execution_has_its_scripted_label(world):
    evidence = world.inputs["evidence"]
    planned = [u for u in schedule.scientific_units(world.loaded.plan) if u["stage"] != "C"]
    assert set(evidence.labels) == {u["execution_id"] for u in planned}
    for u in planned:
        uid = f"{u['scene_id']}/r{u['rollout']:02d}/a{u['slot']}"
        assert evidence.labels[u["execution_id"]] == outcomes.LABEL[world.script.outcomes[uid]]
    missing = [u for u in planned if evidence.labels[u["execution_id"]] is None]
    assert len(missing) == len(world.lost) == 2


def test_variants_of_a_family_share_perturbations_and_draws_are_independent(world):
    draws = {}
    for r in world.loaded.plan["roots"]:
        ids = [p["perturbation_id"] for p in r["perturbations"]]
        draws.setdefault(r["parent_root_id"], []).append(ids)
    for family in draws.values():
        longest = max(family, key=len)
        assert all(ids == longest[: len(ids)] for ids in family)
        assert len(set(longest)) == len(longest)
    first = [family[0][0] for family in draws.values()]
    assert len(set(first)) == len(first)


def test_the_controlled_endpoint_is_reproduced_from_raw_files(world):
    """H2a-c from executions.jsonl and predictions.npz with explicit loops, joined by
    (scene, action, rollout) without the production table."""
    y = {}
    for stage in "RK":
        for line in (world.root / stage / "executions.jsonl").read_text().splitlines():
            e = json.loads(line)
            if e["kind"] != "repeat":
                y[e["root_id"], e["slot"], e["rollout"]] = e["y"]
    z = np.load(world.root / "evaluation" / "predictions.npz")
    p = {
        (s, a): (1 / (1 + np.exp(-v))).mean(axis=1)
        for s, a, v in zip(z["scene_id"], z["slot"].tolist(), z["logits"], strict=True)
    }
    ends = []
    for pick in (min, max):
        counts = {}
        for c in world.loaded.plan["controlled"]:
            if c["parent_count"] == 4:
                continue
            a, options = c["slot"], []
            scenes = ((c["parent_root_id"], 1), (c["scene_id"], -1))
            labels = [y[s, a, j] for s, _ in scenes for j in (0, 1)]
            fills = [(0, 1) if v is None else (v,) for v in labels]
            for y0 in fills[0]:
                for y1 in fills[1]:
                    for y2 in fills[2]:
                        for y3 in fills[3]:
                            q0, q1 = (p[s, a] for s, _ in scenes)
                            options.append(np.mean((q0 - y0) * (q0 - y1) - (q1 - y2) * (q1 - y3)))
            roots = counts.setdefault(c["parent_count"], {})
            roots.setdefault(c["parent_root_id"], []).append(pick(options))
        ends.append(np.mean([np.mean([np.mean(v) for v in r.values()]) for r in counts.values()]))
    row = next(e for e in world.results["confirmatory"]["endpoints"] if e["endpoint"] == "H2a-c")
    assert [row["estimate_lower"], row["estimate_upper"]] == pytest.approx(ends, abs=1e-12)
    assert row["missing"]["missing"] >= 1


def test_the_report_keeps_unfavourable_and_unsupported_results(world):
    r, text = world.results, (world.root / "report" / "REPORT.md").read_text()
    assert not r["scientific"] and "DIAGNOSTIC OUTPUT" in text
    endpoints = r["confirmatory"]["endpoints"]
    assert [e["endpoint"] for e in endpoints] == ["H1c", "H2a-c", "H3", "H4"]
    assert r["confirmatory"]["h4_support"]["informative_roots"] < 20
    h4 = endpoints[-1]
    assert h4["p"] == 1 and h4["findings"] == ["inconclusive"] and h4["estimate_lower"] is not None
    assert "fewer than 20" in text
    assert not r["confirmatory"]["certificate"]["certified"] and "not certified" in text
    for e in endpoints:
        assert f"| {e['endpoint']} | {e['family']} |" in text
    assert "confirmatory simultaneous" in text and "ordinary precision" in text
    accounting = {(a["stage"], a["block"]): a for a in r["execution"]}
    blocks = world.loaded.plan["counts"]["by_block"]
    for (_, block), a in accounting.items():
        if block != "operational repeats":
            assert a["planned"] == blocks[block]
            assert a["planned"] == a["success"] + a["failure"] + a["unresolved"]
    assert all(x in text for x in (*report.LIMITATIONS, *report.DISCLOSURES))


def test_the_analysis_inputs_are_published_by_execution_identity(world):
    z = np.load(world.root / "report" / "analysis_inputs.npz")
    units = world.inputs["evidence"].units
    pairs = [c for c in world.loaded.plan["controlled"] if c["parent_count"] in (6, 7, 8)]
    assert len(pairs) == len(z["controlled_execution_ids"])
    for c, ids in zip(pairs, z["controlled_execution_ids"].tolist(), strict=True):
        got = [(units[i]["scene_id"], units[i]["slot"], units[i]["rollout"]) for i in ids]
        full, reduced = c["parent_root_id"], c["scene_id"]
        assert got == [(s, c["slot"], j) for s in (full, reduced) for j in (0, 1)]
    k = world.results["confirmatory"]["h4_support"]["k"]
    for name in ("risk_only_switch", "augmented_switch"):
        assert z[name].sum(axis=0).tolist() == [k] * 5
    assert len(z["missing_execution_ids"]) == 2
    identities = world.results["identities"]
    assert set(identities) == {"trainer", "simulator", "predictor", "calibrator", "analyser"}


def test_every_prespecified_figure_is_published(world):
    files = {p.name for p in (world.root / "report" / "figures").iterdir()}
    assert len(files) == 11 and files == {f"{n}.png" for n in figures.FIGURES}


def test_a_fresh_process_reproduces_the_report_without_executing(world):
    script = """
import sys
sys.path.insert(0, sys.argv[1])
import pytest, formal_synthetic as F
from robot_uncertainty.formal import report
from robot_uncertainty.stochastic import run as running
mp = pytest.MonkeyPatch()
F.install_plan(mp, F.WORLD)
F.install_run(mp, F.script({}))
def never(*a, **k):
    raise AssertionError("an execution or fit was attempted")
mp.setattr(running, "_attempt", never)
mp.setattr(running, "execute", never)
mp.setattr("robot_uncertainty.formal.calibration.fit_logistic", never)
print(report.verify(sys.argv[2], report.load_inputs(*sys.argv[3:8])))
"""
    here = str(Path(__file__).parent)
    out = subprocess.run(
        [sys.executable, "-c", script, here, str(world.root / "report"), *map(str, world.paths)],
        capture_output=True, text=True, timeout=600,
    )  # fmt: skip
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.split()[-1] == world.manifest


def test_an_altered_report_is_not_reproduced(world, tmp_path):
    copy = tmp_path / "report"
    shutil.copytree(world.root / "report", copy)
    text = copy / "REPORT.md"
    text.chmod(0o644)
    text.write_text(text.read_text().replace("inconclusive", "favourable", 1))
    with pytest.raises(IntegrityError, match="REPORT.md"):
        report.verify(copy, world.inputs)
    (copy / "extra.txt").write_text("x")
    with pytest.raises(IntegrityError, match="inventory"):
        report.verify(copy, world.inputs)


def test_calibration_and_evaluation_evidence_are_isolated(world):
    labels, binding = outcomes.calibration_evidence(world.loaded, world.root / "C")
    roots = {r["root_id"] for r in world.loaded.plan["roots"] if r["role"] == "calibration"}
    assert {k[0] for k in labels} == roots and binding["mode"] == "diagnostic"
    evaluated = {u["parent_root_id"] for u in world.inputs["evidence"].units.values()}
    assert not evaluated & roots
    for run, stage in (("R", "C"), ("K", "C")):
        with pytest.raises(IntegrityError, match=f"not Stage {stage}"):
            outcomes.calibration_evidence(world.loaded, world.root / run)
    with pytest.raises(IntegrityError, match="not Stage R"):
        outcomes.evaluation_evidence(world.loaded, world.root / "C", world.root / "K")


def test_small_support_takes_the_recorded_fallback_and_missingness_suspends(world):
    """Eleven roots cannot support a paired policy: nothing is relaxed, the prespecified
    fallback and its reason are recorded. One missing label of 22 exceeds the caps."""
    labels, _ = outcomes.calibration_evidence(world.loaded, world.root / "C")
    data = calibration.calibration_data("ood", "syn", world.calibration, labels)
    record, _ = calibration.calibrate(data)
    for r in record["repetitions"]:
        assert not r["intervention"]["paired_feasibility"]["feasible"]
        kinds = {c["kind"] for c in r["intervention"]["candidates"] if c["valid"]}
        assert "paired" not in kinds
    lost = dict(labels)
    lost[next(iter(lost))] = None
    with pytest.raises(calibration.CalibrationSuspended):
        calibration.calibrate(calibration.calibration_data("ood", "syn", world.calibration, lost))


def test_another_package_or_prediction_set_is_refused(world, tmp_path):
    other = F.synthetic_package(world.loaded, world.calibration, tmp_path / "p", seed=12)
    with pytest.raises(IntegrityError, match="another calibration package"):
        analysis.Inputs.bind(world.loaded, world.evaluation, other, world.inputs["evidence"])
    with pytest.raises(IntegrityError, match="planned candidates"):
        report.load_inputs(*world.paths[:3], world.root / "calibration", world.paths[4])


def test_altered_evidence_is_refused(world, tmp_path):
    run = tmp_path / "R"
    shutil.copytree(world.root / "R", run)
    path = run / "executions.jsonl"
    path.chmod(0o644)
    rows = path.read_text().splitlines()
    i = next(i for i, x in enumerate(rows) if json.loads(x)["y"] == 0)
    row = json.loads(rows[i]) | {"y": 1, "status": "success"}
    rows[i] = json.dumps(row)
    path.write_text("\n".join(rows) + "\n")
    with pytest.raises(REFUSED):
        outcomes.evaluation_evidence(world.loaded, run, world.root / "K")


def test_the_development_calibration_split_needs_the_accepted_bundle(world, tmp_path, monkeypatch):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "MANIFEST.json").write_text("{}")
    with pytest.raises(IntegrityError, match="not the accepted"):
        outcomes.development_calibration(bundle, F.SyntheticModel(), tmp_path / "out")
    sha = instruments.planning.sha256_bytes(b"{}")
    monkeypatch.setitem(config.DEVELOPMENT, "manifest_sha256", sha)
    with pytest.raises(IntegrityError, match="never opens the accepted"):
        outcomes.development_calibration(
            bundle, F.SyntheticModel(), tmp_path / "out", diagnostic=True
        )


def test_the_development_calibration_path_reads_only_its_split(tmp_path, monkeypatch):
    import dev_synthetic as D

    plan, *_, bundle, _ = D.run_to_bundle(tmp_path, monkeypatch)
    predictions, labels, binding = outcomes.development_calibration(
        bundle, F.SyntheticModel(), tmp_path / "out", diagnostic=True
    )
    roots = {r["root_id"] for r in plan["roots"] if r["split"] == "calibration"}
    assert roots and {k[0] for k in labels} == roots == set(predictions.arrays["scene_id"].tolist())
    assert len(labels) == predictions.meta["rows"] == 2 * len(roots)
    assert binding["population"] == "development calibration"


# --- command line -------------------------------------------------------------------------------


@pytest.fixture
def threads(monkeypatch):
    for k in cli.THREADS:
        monkeypatch.setenv(k, "1")


def test_the_command_line_reports_and_verifies(world, threads, tmp_path, capsys):
    names = ("--plan", "--run-r", "--run-k", "--predictions", "--calibration")
    inputs = [x for pair in zip(names, map(str, world.paths), strict=True) for x in pair]
    out = ["--out", str(tmp_path / "cli")]
    assert cli.main(["report", *inputs, *out]) == 0
    assert json.loads(capsys.readouterr().out)["manifest_sha256"] == world.manifest
    assert cli.main(["verify-report", *inputs, *out]) == 0
    with pytest.raises(SystemExit, match="already exists"):
        cli.main(["report", *inputs, *out])


def test_the_command_line_needs_one_thread_and_outputs_outside_the_repository(
    threads, monkeypatch, tmp_path
):
    plan = ["plan", "--study", config.FORMAL.study, "--inventory", str(tmp_path / "i.json"),
            "--protocol", str(F.PROTOCOL), "--out"]  # fmt: skip
    (tmp_path / "i.json").write_text(json.dumps(F.empty_inventory()))
    inside = Path(cli.__file__).resolve().parents[3] / "formal_out"
    with pytest.raises(SystemExit, match="outside the repository"):
        cli.main([*plan, str(inside)])
    # The scientific population cannot be planned from an incomplete predecessor inventory.
    assert cli.main([*plan, str(tmp_path / "plan")]) == 1 and not (tmp_path / "plan").exists()
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    with pytest.raises(SystemExit, match="must all be 1"):
        cli.main([*plan, str(tmp_path / "plan")])


def test_the_command_line_calibrates_a_diagnostic_plan(world, threads, tmp_path, monkeypatch):
    """calibrate: Stage C labels, a development bundle's calibration split (a synthetic bundle:
    a diagnostic plan never opens the accepted one), predictions, package and its bindings."""
    import dev_synthetic as D

    from robot_uncertainty.stochastic import plan as planning
    from robot_uncertainty.stochastic import run as running

    originals = running.verify_any_plan, planning.load_plan
    spec = D.scaled_spec(34, base=D.TEST, study="syn_dev_cal")  # 6 calibration roots per count
    monkeypatch.setitem(D.devplan.SPECS, spec.study, spec)
    *_, bundle, _ = D.run_to_bundle(tmp_path, monkeypatch, plan=D.build_plan(spec))
    # The bundle's plan substitutions must not answer for the formal plan.
    monkeypatch.setattr(running, "verify_any_plan", originals[0])
    monkeypatch.setattr(planning, "load_plan", originals[1])
    monkeypatch.setattr(instruments, "load_model", lambda root: F.SyntheticModel())
    out = tmp_path / "package"
    args = ["calibrate", "--plan", world.paths[0], "--predictions", world.root / "calibration",
            "--run-c", world.root / "C", "--development-bundle", bundle, "--model", tmp_path,
            "--development-predictions", tmp_path / "id", "--out", out]  # fmt: skip
    assert cli.main([str(a) for a in args]) == 0
    package = calibration.load_package(out)
    b = package.content["bindings"]
    assert b["synthetic"] and b["plan_identity"] == world.loaded.plan["plan_identity"]
    assert b["populations"]["id"]["evidence"]["population"] == "development calibration"
    assert b["populations"]["ood"]["evidence"]["mode"] == "diagnostic"
    assert set(package.content["strategies"]) == {"ood", "id"}


# --- stage order, restricted access and the calibration freeze ------------------------------------


class Opened(AssertionError):
    pass


@pytest.fixture
def sentinels(monkeypatch):
    """Every restricted input fails the test if it is opened: Stage C outcomes, the development
    calibration split (and its bundle), the model and a new prediction package."""

    def opened(name):
        def fail(*a, **k):
            raise Opened(f"{name} was opened before its prerequisites were verified")

        return fail

    for name in ("calibration_evidence", "development_calibration", "stage_evidence"):
        monkeypatch.setattr(outcomes, name, opened(name))
    monkeypatch.setattr(instruments, "predict_plan", opened("predict_plan"))
    return opened


def follow_flag(monkeypatch, spec):
    """This code's configuration of the test study, scientific where the recorded configuration
    says so: the authoritative classification (execution.scientific_plan) of the views below."""
    monkeypatch.setattr(config, "check_configuration", lambda c: dataclasses.replace(
        spec, diagnostic=c["spec"]["diagnostic"]))  # fmt: skip


def scientific_copy(plan):
    plan = copy.deepcopy(plan)
    plan["configuration"]["spec"]["diagnostic"] = plan["spec"]["diagnostic"] = False
    return plan


def scientific_view(world, monkeypatch):
    """The world's plan as a scientific one: what a scientific plan's commands see."""
    plan = scientific_copy(world.loaded.plan)
    loaded = dataclasses.replace(world.loaded, plan=plan)
    monkeypatch.setattr(population, "load", lambda d: loaded)
    monkeypatch.setattr(population, "verify_plan", lambda d: (plan, world.loaded.sha256))
    follow_flag(monkeypatch, world.spec)
    return loaded


class Frozen:
    synthetic = False
    identity = {**config.MODEL, "members": "checked elsewhere"}


def refused(argv) -> bool:
    try:
        return cli.main([str(a) for a in argv]) == 1
    except SystemExit:
        return True


def calibrate_args(world, tmp_path, **change):
    args = {"--plan": world.paths[0], "--predictions": world.root / "calibration",
            "--run-c": world.root / "C", "--development-bundle": tmp_path / "bundle",
            "--model": tmp_path, "--development-predictions": tmp_path / "id",
            "--out": tmp_path / "package"} | change  # fmt: skip
    return ["calibrate", *[x for kv in args.items() for x in kv]]


class OtherModel(F.SyntheticModel):
    identity = {"synthetic": "test model 2"}


@pytest.mark.parametrize(
    "case", ["another model", "other predictions", "another stage", "incomplete Stage C"]
)
def test_calibration_refuses_before_any_restricted_outcome(
    world, threads, tmp_path, monkeypatch, sentinels, case
):
    model = OtherModel() if case == "another model" else F.SyntheticModel()
    monkeypatch.setattr(instruments, "load_model", lambda root: model)
    change = {}
    if case == "other predictions":
        change["--predictions"] = world.root / "evaluation"
    if case == "another stage":
        change["--run-c"] = world.root / "R"
    if case == "incomplete Stage C":
        partial = tmp_path / "C"
        shutil.copytree(world.root / "C", partial)
        (partial / "aggregate.json").unlink()
        change["--run-c"] = partial
    assert refused(calibrate_args(world, tmp_path, **change))
    assert not (tmp_path / "package" / calibration.PACKAGE_FILE).exists()


def test_a_scientific_calibration_needs_the_frozen_model_and_a_scientific_stage_c(
    world, threads, tmp_path, monkeypatch, sentinels
):
    scientific_view(world, monkeypatch)
    monkeypatch.setattr(instruments, "load_model", lambda root: F.SyntheticModel())
    assert refused(calibrate_args(world, tmp_path))  # a synthetic model
    monkeypatch.setattr(instruments, "load_model", lambda root: Frozen())
    assert refused(calibrate_args(world, tmp_path, **{"--out": tmp_path / "p2",
        "--development-predictions": tmp_path / "id2"}))  # synthetic predictions  # fmt: skip
    seen = []

    def bound(loaded, population, directory):
        seen.append(population)
        return F.NS(meta={"model": Frozen.identity, "synthetic": False})

    monkeypatch.setattr(instruments, "load_plan_predictions", bound)
    with pytest.raises(
        (IntegrityError, RunError), match="scientific Stage C only|mode of the plan"
    ):
        cli.calibrate(cli.parser().parse_args([str(a) for a in calibrate_args(
            world, tmp_path, **{"--out": tmp_path / "p3",
                                "--development-predictions": tmp_path / "id3"})]))  # fmt: skip
    assert seen == ["calibration"]  # it got that far, and no further


def test_scientific_predictions_follow_their_stages(
    world, threads, tmp_path, monkeypatch, sentinels
):
    scientific_view(world, monkeypatch)
    monkeypatch.setattr(instruments, "load_model", sentinels("load_model"))
    base = ["predict", "--plan", world.paths[0], "--model", tmp_path]
    for i, extra in enumerate(
        [
            ["--population", "calibration"],
            ["--population", "calibration", "--run-c", world.root / "C"],  # diagnostic Stage C
            ["--population", "evaluation"],
            [
                "--population",
                "evaluation",
                "--run-r",
                world.root / "R",
                "--run-k",
                world.root / "K",
                "--calibration",
                world.root / "package",
            ],  # diagnostic R and K
        ]  # fmt: skip
    ):
        assert refused([*base, *extra, "--out", tmp_path / f"out{i}"])
        assert not (tmp_path / f"out{i}").exists()


def test_the_collection_chain_is_one_package_one_r_and_its_k(world, tmp_path):
    assert set(execution.check_collection(world.loaded, *world.paths[1:3], world.paths[4])) == {
        "R", "K",
    }  # fmt: skip
    with pytest.raises(REFUSED + (IntegrityError,)):
        execution.check_collection(world.loaded, world.paths[2], world.paths[1], world.paths[4])
    other = F.synthetic_package(world.loaded, world.calibration, tmp_path / "other", seed=12)
    assert other.sha256 != world.package.sha256
    with pytest.raises(RunError, match="another calibration package"):
        execution.check_collection(world.loaded, *world.paths[1:3], tmp_path / "other")


def run_json(path):
    return json.loads((Path(path) / "run.json").read_bytes())


@pytest.mark.parametrize(
    "fault, message",
    [
        (lambda r: r["formal"].update(plan_identity="x"), "plan identity"),
        (lambda r: r["formal"].update(protocol_sha256="0" * 64), "protocol"),
        (lambda r: r["formal"].update(prerequisite=None), "prerequisite of the stage"),
        (lambda r: r.update(mode="scientific"), "mode of the plan"),
        (lambda r: r["formal"].update(compatibility={"file": "f", "sha256": "0"}), "digest"),
        (lambda r: r["formal"].pop("compatibility"), "binding digest"),
        (lambda r: r["formal"].update(extra=1), "malformed"),
        (lambda r: r.update(units=r["units"] - 1), "binding digest"),
    ],
)
def test_an_altered_run_binding_is_refused(world, fault, message):
    run = run_json(world.root / "R")
    assert "binding_sha256" in run
    execution.check_binding(run, world.loaded.plan)
    fault(run)
    with pytest.raises(RunError, match=message):
        execution.check_binding(run, world.loaded.plan)


def test_a_scientific_run_records_its_compatibility_and_freeze(world, monkeypatch):
    follow_flag(monkeypatch, world.spec)
    plan = scientific_copy(world.loaded.plan)
    run = run_json(world.root / "R")
    run["mode"] = "scientific"
    run["formal"]["compatibility"] = None
    run["binding_sha256"] = running.binding_digest(run)
    with pytest.raises(RunError, match="compatibility and binding digest.*accepted freeze"):
        execution.check_binding(run, plan)


def test_a_scientific_plan_refuses_diagnostic_execution(world, tmp_path, monkeypatch):
    follow_flag(monkeypatch, world.spec)
    plan = scientific_copy(world.loaded.plan)
    with pytest.raises(RunError, match="scientific mode only"):
        execution.bind("C", plan, world.loaded.sha256, None, "diagnostic", tmp_path / "C", None)
    with pytest.raises(RunError, match="only Stage R"):
        execution.bind("C", plan, "s", None, "scientific", tmp_path, None,
                       inputs={"accepted_freeze": "x"})  # fmt: skip
    with pytest.raises(RunError, match="unknown formal inputs"):
        execution.bind("C", plan, "s", None, "scientific", tmp_path, None, inputs={"other": 1})
    with pytest.raises(RunError, match="compatibility record"):
        execution._compatibility(plan, None, None, "scientific")


def test_a_scientific_stage_r_takes_only_the_accepted_freeze(world, monkeypatch):
    plan = world.loaded.plan
    with pytest.raises(RunError, match="synthetic"):
        execution._package(plan, world.paths[4], "scientific", "x")
    real = F.NS(content={"bindings": {"plan_identity": plan["plan_identity"], "synthetic": False}},
                sha256="p")  # fmt: skip
    monkeypatch.setattr(calibration, "load_package", lambda path: real)
    monkeypatch.setattr(calibration, "verify_freeze", lambda *a, **k: {"sha256": "frozen"})
    with pytest.raises(RunError, match="accepted calibration freeze digest"):
        execution._package(plan, world.paths[4], "scientific", None)
    with pytest.raises(RunError, match="not the accepted freeze"):
        execution._package(plan, world.paths[4], "scientific", "another")
    assert execution._package(plan, world.paths[4], "scientific", "frozen")["freeze_sha256"]


@pytest.fixture
def frozen(world, tmp_path):
    out = tmp_path / "package"
    shutil.copytree(world.paths[4], out)
    for f in out.iterdir():
        f.chmod(0o644)
    c = world.root / "calibration"
    sha = calibration.write_freeze(out, world.loaded, world.root / "C", c, c)
    (out / calibration.FREEZE_FILE).chmod(0o644)
    return out, sha


def rewrite_json(path, change):
    value = json.loads(path.read_bytes())
    change(value)
    path.write_bytes(instruments.planning.canonical_json(value))


def test_the_freeze_binds_its_package_and_evidence(world, frozen):
    out, sha = frozen
    f = calibration.verify_freeze(out, world.loaded.plan, scientific=False)
    assert f["sha256"] == sha and f["synthetic"] and f["stage_c"]["mode"] == "diagnostic"
    with pytest.raises(IntegrityError, match="does not verify"):  # never a scientific freeze
        calibration.verify_freeze(out, world.loaded.plan, scientific=True)


def swap(value):
    s = value["strategies"]
    s["ood"], s["id"] = s["id"], s["ood"]


FREEZE_FAULTS = {
    "altered coefficients": ("package", F.shift_first_alpha, "package"),
    "substituted strategy": ("package", swap, "procedures"),
    "synthetic declaration": ("freeze", lambda f: f.update(synthetic=False), "synthetic"),
    "another Stage C": ("freeze", None, "stage C|not a Stage C run"),
    "another model": ("freeze", lambda f: f.update(model_sha256="0" * 64), "model"),
    "another procedure setting": ("freeze", lambda f: f.update(settings_sha256="0"), "settings"),
    "other predictions": (
        "freeze",
        lambda f: f["predictions"]["ood"].update(sha256="0"),
        "predictions",
    ),  # fmt: skip
}


@pytest.mark.parametrize("name", FREEZE_FAULTS)
def test_an_altered_freeze_or_package_is_refused(world, frozen, name):
    out, _ = frozen
    target, change, message = FREEZE_FAULTS[name]
    if name == "another Stage C":
        change = lambda f: f["stage_c"].update(directory=str(world.root / "R"))  # noqa: E731
    path = out / (calibration.PACKAGE_FILE if target == "package" else calibration.FREEZE_FILE)
    rewrite_json(path, change)
    with pytest.raises((IntegrityError, RunError), match=message):
        calibration.verify_freeze(out, world.loaded.plan, scientific=False)


def test_a_freeze_of_another_plan_is_refused(world, frozen):
    out, _ = frozen
    plan = {**world.loaded.plan, "plan_identity": "another"}
    with pytest.raises(IntegrityError, match="plan"):
        calibration.verify_freeze(out, plan, scientific=False)


# --- authoritative classification and reporting ---------------------------------------------------


def rehashed_plan(world, out, change) -> Path:
    """A copy of the world's plan with plan.json changed, resealed and listed again in SHA256SUMS:
    every ordinary internal hash agrees with the change."""
    F.resealed_plan(world.paths[0], out, population.PLAN_FILE, change)
    population.check_files(out)
    return out


def classified(diagnostic: bool, where=("configuration", "spec")):
    def change(plan):
        if "configuration" in where:
            plan["configuration"]["spec"]["diagnostic"] = diagnostic
        if "spec" in where:
            plan["spec"]["diagnostic"] = diagnostic

    return change


@pytest.mark.parametrize("where", [("configuration", "spec"), ("configuration",)])
def test_a_relabelled_scientific_plan_is_refused_before_any_model_or_output(
    world, threads, tmp_path, monkeypatch, sentinels, where
):
    """The world's study declared scientific by this code; its frozen plan relabelled diagnostic
    with plan identity and checksums recomputed. predict must not take the label's word for it."""
    monkeypatch.setitem(
        config.SPECS, world.spec.study, dataclasses.replace(world.spec, diagnostic=False)
    )
    monkeypatch.setattr(instruments, "load_model", sentinels("load_model"))
    scientific = rehashed_plan(world, tmp_path / "scientific", classified(False))
    assert execution.scientific_plan(population.load(scientific).plan)
    relabelled = rehashed_plan(world, tmp_path / "relabelled", classified(True, where))
    with pytest.raises(RunError, match="specification"):
        execution.scientific_plan(population.load(relabelled).plan)
    for i, plan in enumerate((scientific, relabelled)):
        out = tmp_path / f"out{i}"
        argv = ["predict", "--plan", plan, "--population", "evaluation", "--model", tmp_path]
        assert refused([*argv, "--out", out])  # before the model (sentinel) and any output
        assert not out.exists()


def test_both_scientific_reliability_representations_are_published(world, monkeypatch):
    """Protocol 22.5: the fixed-bin diagrams and the tie-preserving equal-frequency sensitivity."""
    rows = world.results["descriptive"]["predictive_performance"]["predictors"]
    rows = [r for r in rows if "repetitions" in r]
    assert rows
    for r in rows:
        for p in r["repetitions"]:
            assert set(p["reliability"]) == set(figures.RELIABILITY)
            for kind in figures.RELIABILITY:
                cells = p["reliability"][kind]
                assert sum(b["count"] for b in cells) == r["candidates"] - r["unresolved"]
    for name in list(figures.SERIES)[:3]:
        row = figures._performance(world.results, name)
        assert all(figures.reliability_points(row, kind) for kind in figures.RELIABILITY)
    titles = []

    def data(canvas):
        titles.extend(axis.get_title(loc="left") for axis in canvas.axes)
        return b""

    monkeypatch.setattr(figures._Canvas, "data", data)
    figures.reliability(world.results)
    assert len(titles) == 4 and "equal-frequency" in titles[-1]


def test_an_unsupported_endpoint_has_no_boundary_difference(world):
    record = world.results["confirmatory"]["resampling"]["H4"]
    assert record["unsupported"] and record["boundary_differences"] == []
    text = (world.root / "report" / "REPORT.md").read_text()
    assert "not applicable (unsupported: p = 1 by convention)" in text
