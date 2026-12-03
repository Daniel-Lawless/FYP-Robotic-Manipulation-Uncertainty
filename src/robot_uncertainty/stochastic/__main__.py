"""python -m robot_uncertainty.stochastic COMMAND (repository .venv; run with
OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1).

  plan        --out PLAN_DIR [--study stoch_pilot_v1]   plan and freeze (refuses an existing plan)
  verify-plan --plan PLAN_DIR [--rebuild N]             verify; N > 0 rebuilds N roots per count
  run         --plan PLAN_DIR --run RUN_DIR --workers W [--diagnostic]
              [--stage B --stage-a STAGE_A_RUN_DIR] [--create-only]
              create the run and execute its stage (A by default; scientific unless
              --diagnostic: a scientific run requires a clean committed implementation and
              the study plan; Stage B also a complete, validated Stage A run and the same
              physical contract). --create-only freezes and checks without executing; then
              execute with resume
  resume      --run RUN_DIR --workers W                 recover and continue an interrupted run
  analyse     --run RUN_DIR [--out DIR]                 the Stage A report of a complete run
  combined    --stage-a RUN_DIR --stage-b RUN_DIR --out DIR
              the combined Stage A + Stage B feasibility report (both runs validated)
  acceptance  --out DIR --study-plan PLAN_DIR [--probe GEOMETRY_PROBE_PY] [--workers W]
              bounded acceptance verification (diagnostic roots and seeds only)
  acceptance-recovery --out DIR --study-plan PLAN_DIR [--workers W]
              the bounded physical acceptance of durable recovery only (diagnostic)
  acceptance-stage-b --out DIR [--workers W]
              one bounded physical check of the Stage B worker path (diagnostic plan)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _outside_repo(path: Path) -> Path:
    import robot_uncertainty

    path = Path(path).resolve()
    repo = Path(robot_uncertainty.__file__).resolve().parents[2]
    if path == repo or repo in path.parents:
        raise SystemExit(f"outputs must stay outside the repository {repo}")
    return path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m robot_uncertainty.stochastic",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)
    a = sub.add_parser("plan")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--study", default="stoch_pilot_v1")
    a = sub.add_parser("verify-plan")
    a.add_argument("--plan", type=Path, required=True)
    a.add_argument("--rebuild", type=int, default=0)
    a = sub.add_parser("run")
    a.add_argument("--plan", type=Path, required=True)
    a.add_argument("--run", type=Path, required=True)
    a.add_argument("--workers", type=int, required=True)
    a.add_argument("--diagnostic", action="store_true")
    a.add_argument("--stage", choices=("A", "B"), default="A")
    a.add_argument("--stage-a", type=Path)
    a.add_argument("--create-only", action="store_true")
    a = sub.add_parser("resume")
    a.add_argument("--run", type=Path, required=True)
    a.add_argument("--workers", type=int, required=True)
    a = sub.add_parser("analyse")
    a.add_argument("--run", type=Path, required=True)
    a.add_argument("--out", type=Path)
    a = sub.add_parser("combined")
    a.add_argument("--stage-a", type=Path, required=True)
    a.add_argument("--stage-b", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a = sub.add_parser("acceptance")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--study-plan", type=Path, required=True)
    a.add_argument("--probe", type=Path)
    a.add_argument("--workers", type=int, default=3)
    a = sub.add_parser("acceptance-recovery")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--study-plan", type=Path, required=True)
    a.add_argument("--workers", type=int, default=3)
    a = sub.add_parser("acceptance-stage-b")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--workers", type=int, default=2)
    args = parser.parse_args(argv)

    if args.command == "plan":
        from robot_uncertainty.stochastic import plan as planning

        if args.study not in planning.SPECS:
            raise SystemExit(f"unknown study {args.study}: {sorted(planning.SPECS)}")
        sha = planning.write_plan(_outside_repo(args.out), planning.SPECS[args.study])
        print(f"plan frozen: sha256 {sha}")
    elif args.command == "verify-plan":
        from robot_uncertainty.stochastic import plan as planning

        plan, sha = planning.verify_plan(args.plan, rebuild=args.rebuild)
        print(
            f"plan verifies: sha256 {sha}, {len(plan['roots'])} roots, "
            f"{len(plan['stage_a']['roots'])} in Stage A"
        )
    elif args.command in ("run", "resume"):
        from robot_uncertainty.stochastic import run as running

        run_dir = _outside_repo(args.run)
        if args.command == "run":
            run = running.create_run(
                args.plan,
                run_dir,
                "diagnostic" if args.diagnostic else "scientific",
                args.workers,
                stage=args.stage,
                stage_a_run=args.stage_a,
            )
            if args.create_only:
                keys = ("run_id", "stage", "units", "schedule_sha256", "stop_conditions")
                print(json.dumps({k: run.get(k) for k in keys}, indent=1))
                if run["stage"] == "B":
                    print(json.dumps(run["compatibility"], indent=1))
                return 0
        out = running.execute(run_dir, args.workers)
        print(json.dumps({k: v for k, v in out.items() if k != "results"}, indent=1))
        if not out["complete"]:
            print("NOT a complete experiment (stopped or incomplete); review, then resume")
        return 0 if out["complete"] else 2
    elif args.command == "analyse":
        from robot_uncertainty.stochastic import analyse

        out = analyse.write_report(args.run, _outside_repo(args.out) if args.out else None)
        print(f"report: {out / 'REPORT.md'}")
    elif args.command == "combined":
        from robot_uncertainty.stochastic import combined

        out = combined.write_report(args.stage_a, args.stage_b, _outside_repo(args.out))
        print(f"report: {out / 'REPORT.md'}")
    elif args.command == "acceptance":
        from robot_uncertainty.stochastic import acceptance

        result = acceptance.run_acceptance(
            _outside_repo(args.out), args.study_plan, args.probe, args.workers
        )
        print(json.dumps(result["checks"], indent=1))
        return 0 if result["passed"] else 1
    elif args.command == "acceptance-recovery":
        from robot_uncertainty.stochastic import acceptance

        result = acceptance.recovery_acceptance(
            _outside_repo(args.out), args.study_plan, args.workers
        )
        print(json.dumps({k: v["passed"] for k, v in result["checks"].items()}, indent=1))
        return 0 if result["passed"] else 1
    elif args.command == "acceptance-stage-b":
        from robot_uncertainty.stochastic import acceptance

        result = acceptance.stage_b_acceptance(_outside_repo(args.out), args.workers)
        print(json.dumps({k: v["passed"] for k, v in result["checks"].items()}, indent=1))
        return 0 if result["passed"] else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
