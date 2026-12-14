"""python -m robot_uncertainty.formal COMMAND ...; COMMAND --help gives its complete syntax.

Run in the repository virtual environment with OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and
MKL_NUM_THREADS all set to 1. Every output is a new file or directory outside the repository.

Planning (no outcome, model or action): inventory, plan, verify-plan, compatibility.
Execution, in the order Stage C, R, K: run, resume, approve-technical.
Frozen instruments, calibration and analysis (nothing executed or trained): predict, calibrate,
report, verify-report.

A scientific run takes the plan's physical compatibility record (--compatibility). Stage R takes
the calibration package (--prerequisite) and the sha256 of its owner-accepted FREEZE.json
(--accepted-freeze); Stage K takes the complete Stage R run. calibrate opens the restricted
calibration outcomes: only after the owner's explicit authorisation. For a scientific plan,
calibration predictions need the complete validated Stage C (--run-c), and evaluation
predictions the complete Stage R and K chain of the accepted freeze (--run-r --run-k
--calibration).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from robot_uncertainty.formal import config

THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def _new(path: Path) -> Path:
    import robot_uncertainty

    path = Path(path).resolve()
    repo = Path(robot_uncertainty.__file__).resolve().parents[2]
    if path == repo or repo in path.parents:
        raise SystemExit(f"outputs must stay outside the repository {repo}")
    if path.exists():
        raise SystemExit(f"{path} already exists")
    return path


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m robot_uncertainty.formal",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = p.add_subparsers(dest="command", required=True)

    def command(name, *paths, **optional):
        q = sub.add_parser(name)
        for path in paths:
            q.add_argument(f"--{path}", type=Path, required=True)
        for path in optional.get("paths", ()):
            q.add_argument(f"--{path}", type=Path)
        return q

    q = command("inventory", "inputs", "out")
    q.add_argument("--exclude-plan", type=Path, action="append", default=[])
    q = command("plan", "inventory", "protocol", "out")
    q.add_argument("--study", required=True, choices=sorted(config.SPECS))
    q = command("verify-plan", "plan")
    q.add_argument("--rebuild", type=int, default=0)
    command("compatibility", "plan", "development-identities", "out")
    q = command("run", "plan", "run", paths=("prerequisite", "compatibility"))
    q.add_argument("--accepted-freeze", help="Stage R: the owner-accepted FREEZE.json sha256")
    q.add_argument("--stage", required=True, choices=("C", "R", "K"))
    q.add_argument("--workers", type=int, required=True)
    q.add_argument("--diagnostic", action="store_true")
    q.add_argument("--create-only", action="store_true")
    q = command("resume", "run")
    q.add_argument("--workers", type=int, required=True)
    q = command("approve-technical", "run")
    q.add_argument("--unit", action="append", required=True)
    q.add_argument("--reference", required=True)
    q = command("predict", "plan", "model", "out", paths=("run-c", "run-r", "run-k", "calibration"))
    q.add_argument("--population", required=True, choices=("calibration", "evaluation"))
    command(
        "calibrate", "plan", "predictions", "run-c", "development-bundle", "model",
        "development-predictions", "out",
    )  # fmt: skip
    for name in ("report", "verify-report"):
        command(name, "plan", "run-r", "run-k", "predictions", "calibration", "out")
    return p


def build_inventory(args) -> dict:
    from robot_uncertainty.formal import population, predecessors
    from robot_uncertainty.stochastic import plan as planning

    extra = {}
    for directory in args.exclude_plan:
        population.check_files(directory)
        loaded = population.load(directory)
        extra[loaded.plan["spec"]["study"]] = predecessors.plan_layouts(
            loaded.plan, loaded.variants
        )
    out = _new(args.out)
    inventory = predecessors.build(json.loads(args.inputs.read_bytes()), extra)
    data = planning.canonical_json(inventory)
    out.write_bytes(data)
    os.chmod(out, 0o444)
    return {
        "sha256": planning.sha256_bytes(data),
        "entries": inventory["entries"],
        "distinct": inventory["distinct"],
        "sources": {s["name"]: len(s["layouts"]) for s in inventory["sources"]},
    }


def plan(args) -> dict:
    from robot_uncertainty.formal import population

    inventory = json.loads(args.inventory.read_bytes())
    out = _new(args.out)
    digest = population.write_plan(out, config.SPECS[args.study], inventory, args.protocol)
    frozen = population.check_files(out)
    return {
        "plan_sha256": digest,
        "plan_identity": frozen["plan_identity"],
        "counts": frozen["counts"],
        "eligibility": frozen["eligibility"],
        "shortfalls": frozen["shortfalls"],
    }


def verify_plan(args) -> dict:
    from robot_uncertainty.formal import population

    value, digest = population.verify_plan(args.plan, log=print)
    rebuilt = population.rebuild_check(args.plan, args.rebuild) if args.rebuild else 0
    return {"plan_sha256": digest, "counts": value["counts"], "rebuilt_scenes": rebuilt}


def compatibility(args) -> dict:
    from robot_uncertainty.formal import compatibility as compat
    from robot_uncertainty.formal import population
    from robot_uncertainty.sim import replay
    from robot_uncertainty.stochastic import plan as planning

    frozen = population.check_files(args.plan)
    out = _new(args.out)
    identity = replay.execution_identity(frozen["roots"][0]["snapshot"]["compatibility_id"])
    record = compat.record(identity, args.development_identities, frozen)
    out.write_bytes(planning.canonical_json(record))
    return {k: record[k] for k in ("compatible", "problems", "contract_sha256", "identity_status")}


def run(args) -> dict:
    from robot_uncertainty.stochastic import run as running

    created, verified = running.create_run_verified(
        args.plan,
        _new(args.run),
        "diagnostic" if args.diagnostic else "scientific",
        args.workers,
        stage=args.stage,
        prerequisite=args.prerequisite,
        formal_inputs={
            k: v
            for k, v in (
                ("compatibility", args.compatibility),
                ("accepted_freeze", args.accepted_freeze),
            )
            if v is not None
        },
    )
    if args.create_only:
        return {k: created.get(k) for k in ("run_id", "stage", "mode", "units", "formal")}
    out = running.execute(args.run.resolve(), args.workers, verified=verified)
    return {k: v for k, v in out.items() if k != "results"}


def resume(args) -> dict:
    from robot_uncertainty.stochastic import run as running

    out = running.execute(args.run.resolve(), args.workers)
    return {k: v for k, v in out.items() if k != "results"}


def approve_technical(args) -> dict:
    from robot_uncertainty.stochastic import run as running

    return running.approve_technical(args.run, args.unit, args.reference)


def predict(args) -> dict:
    """Protocol 33: a scientific plan's calibration predictions follow the complete validated
    Stage C, its evaluation predictions the complete R and K chain of the accepted freeze. A
    diagnostic plan may predict at any time. Every check precedes the model and the output."""
    from robot_uncertainty.formal import execution, instruments, outcomes, population
    from robot_uncertainty.stochastic import validate

    population.check_files(args.plan)
    loaded = population.load(args.plan)
    if execution.scientific_plan(loaded.plan):
        if args.population == "calibration":
            if args.run_c is None:
                raise SystemExit("scientific calibration predictions need --run-c")
            run, view, _ = outcomes.stage_ready(loaded, args.run_c, "C", True)
            v = validate.validate_aggregate(Path(args.run_c), run, view)
            if v["repeats"]["approved"] != v["repeats"]["planned"]:
                raise SystemExit("Stage C has operational repeats without an identical comparison")
        else:
            if None in (args.run_r, args.run_k, args.calibration):
                raise SystemExit(
                    "scientific evaluation predictions need --run-r --run-k --calibration"
                )
            execution.check_collection(loaded, args.run_r, args.run_k, args.calibration)
    out = _new(args.out)
    model = instruments.load_model(args.model)
    p = instruments.predict_plan(loaded, args.population, model, out)
    return {"predictions_sha256": p.sha256, "rows": p.meta["rows"]}


def calibrate(args) -> dict:
    """Protocol 33 step 4, in order: the plan; the frozen model, the calibration predictions
    bound to it and the scientific mode; Stage C complete and of the plan's mode (run.json
    only); then Stage C's outcomes, validated; only then the development calibration split.
    Every refusal comes before the restricted input it protects."""
    from robot_uncertainty.formal import calibration, instruments, outcomes, population

    population.check_files(args.plan)
    loaded = population.load(args.plan)
    spec = config.check_configuration(loaded.plan["configuration"])
    scientific = not spec.diagnostic
    if scientific:
        population.verify_plan(args.plan)
    out, development = _new(args.out), _new(args.development_predictions)
    model = instruments.load_model(args.model)
    if scientific and model.synthetic:
        raise SystemExit("a scientific calibration takes the frozen model")
    predictions = instruments.load_plan_predictions(loaded, "calibration", args.predictions)
    if predictions.meta["model"] != model.identity:
        raise SystemExit("the calibration predictions are not this model's")
    if scientific and predictions.meta["synthetic"]:
        raise SystemExit("a scientific calibration takes the frozen model's predictions")
    outcomes.stage_ready(loaded, args.run_c, "C", scientific)
    if scientific:
        calibration.check_software()
    labels, ood = outcomes.calibration_evidence(loaded, args.run_c)  # Stage C outcomes
    own, own_labels, identity = outcomes.development_calibration(
        args.development_bundle, model, development, diagnostic=not scientific
    )
    populations = {
        "ood": calibration.calibration_data("ood", spec.calibration.study, predictions, labels),
        "id": calibration.calibration_data("id", identity["study"], own, own_labels),
    }
    files = calibration.build_package(
        populations,
        calibration.package_bindings(loaded, predictions, own, ood, identity),
    )
    digest = calibration.write_package(out, files)
    freeze = calibration.write_freeze(out, loaded, args.run_c, args.predictions, development)
    return {"calibration_package_sha256": digest, "freeze_sha256": freeze}


def report(args) -> dict:
    from robot_uncertainty.formal import report as reporting

    inputs = reporting.load_inputs(
        args.plan, args.run_r, args.run_k, args.predictions, args.calibration
    )
    if args.command == "report":
        return {"manifest_sha256": reporting.publish(_new(args.out), inputs)}
    return {"manifest_sha256": reporting.verify(args.out, inputs), "reproduced": True}


COMMANDS = {
    "inventory": build_inventory,
    "plan": plan,
    "verify-plan": verify_plan,
    "compatibility": compatibility,
    "run": run,
    "resume": resume,
    "approve-technical": approve_technical,
    "predict": predict,
    "calibrate": calibrate,
    "report": report,
    "verify-report": report,
}


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    threads = {k: os.environ.get(k) for k in THREADS}
    if any(v != "1" for v in threads.values()):
        raise SystemExit(f"thread variables must all be 1 before NumPy loads: {threads}")
    from robot_uncertainty.dataset.files import DatasetError, IntegrityError
    from robot_uncertainty.formal.calibration import CalibrationSuspended
    from robot_uncertainty.formal.population import PlanningError
    from robot_uncertainty.stochastic.plan import PlanError
    from robot_uncertainty.stochastic.validate import EvidenceError, RunError

    refusals = (
        DatasetError, IntegrityError, CalibrationSuspended, PlanningError, PlanError,
        EvidenceError, RunError, OSError,
    )  # fmt: skip
    try:
        out = COMMANDS[args.command](args)
    except refusals as error:
        print(f"refused: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print(json.dumps(out, indent=1, default=str))
    if args.command in ("run", "resume") and "complete" in out and not out["complete"]:
        print("NOT complete (stopped or incomplete): review, then resume", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
