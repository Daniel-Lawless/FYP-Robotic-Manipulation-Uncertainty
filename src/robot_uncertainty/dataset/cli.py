from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from robot_uncertainty.dataset.config import QUOTA_BANDS, make_config
from robot_uncertainty.dataset.files import DatasetError, loads, read_bytes, sha256

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PROTECTED = ("data/validation", "tests/sim/data")


def _predecessors(values: list[str]) -> dict[str, Path]:
    out = {}
    for value in values or []:
        name, sep, path = value.partition("=")
        if not sep or not name or not path or name in out:
            raise DatasetError(f"--predecessor expects a unique DATASET_ID=PATH, not {value!r}")
        out[name] = Path(path)
    return out


def _declared(paths: dict[str, Path]) -> list[dict]:
    declared = []
    for name, path in sorted(paths.items()):
        config = loads(read_bytes(path / "config.json"))
        declared.append(
            {
                "dataset_id": name,
                "config_id": config.get("config_id"),
                "plan_sha256": sha256(read_bytes(path / "plan" / "plan.json")),
            }
        )
    return declared


def _safe_out(path: Path) -> Path:
    resolved = path.resolve()
    for protected in PROTECTED:
        if resolved.is_relative_to((PROJECT_ROOT / protected).resolve()):
            raise DatasetError(f"refusing to write inside {protected}")
    return path


def _quotas(text: str | None) -> dict | None:
    if text is None:
        return None
    value = json.loads(text)
    if type(value) is not dict:
        raise DatasetError("--quotas must be a JSON object {component: {band: count}}")
    for component, bands in value.items():
        if type(bands) is not dict or set(bands) - set(QUOTA_BANDS):
            raise DatasetError(f"--quotas: bad entry for {component!r}")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="generate_m2_dataset", description="M2 datasets")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "execute", "assemble", "validate"):
        p = sub.add_parser(name)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--predecessor", action="append", default=[], metavar="ID=PATH")
        if name == "plan":
            p.add_argument("--dataset-id", required=True)
            p.add_argument("--quotas", help="JSON {component: {id|ood: count}}")
            p.add_argument("--pool-code", type=int)
            p.add_argument("--role", choices=("design_pilot", "development", "final"))
        if name in ("execute", "assemble"):
            p.add_argument(
                "--diagnostic",
                action="store_true",
                help="allow a non-clean implementation identity (marked diagnostic)",
            )
    args = parser.parse_args(argv)
    try:
        predecessors = _predecessors(args.predecessor)
        out = _safe_out(args.out)
        if args.command == "plan":
            from robot_uncertainty.dataset.storage import write_plan

            if out.exists() and any(out.iterdir()):
                raise DatasetError(f"{out} is not empty; plan writes only to a fresh directory")
            config = make_config(
                args.dataset_id,
                quotas=_quotas(args.quotas),
                pool_code=args.pool_code,
                role=args.role,
                predecessors=_declared(predecessors),
            )
            plan = write_plan(out, config, predecessors)
            print(
                f"planned {config['dataset_id']} ({config['config_id']}); "
                f"plan_sha256 {plan.plan_sha256}"
            )
        elif args.command == "execute":
            from robot_uncertainty.dataset.config import load_config
            from robot_uncertainty.dataset.execution import Session
            from robot_uncertainty.dataset.storage import execute

            session = Session(
                load_config(read_bytes(out / "config.json")), diagnostic=args.diagnostic
            )
            try:
                walk = execute(out, session, predecessor_paths=predecessors)
            finally:
                session.close()
            print(json.dumps(walk.accounting, indent=1))
        elif args.command == "assemble":
            from robot_uncertainty.dataset.storage import assemble

            provenance = assemble(
                out, predecessor_paths=predecessors, allow_diagnostic=args.diagnostic
            )
            print(f"finalised; diagnostic={provenance['diagnostic']}")
        else:
            from robot_uncertainty.dataset.validate import validate_dataset

            report = validate_dataset(out, predecessors)
            print("\n".join(report["checks"]))
            print(f"valid; diagnostic={report['diagnostic']}")
    except (DatasetError, OSError, ValueError) as error:  # IntegrityError is a DatasetError
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
