"""Commands for the M3.3 relational ensembles (scripts/train_m3_relational.py).

Each command does one bounded thing; none launches the programme implicitly.

  probe      bounded real-data integration and throughput probe (acceptance seeds)
  fit        individual (--members 1) or ensemble fitting with acceptance seeds
  manifest   create a programme directory holding only the frozen search manifest
  screen     screening stage (24 member fits)            needs: manifest
  select     selection stage (30 member fits)            needs: screening record
  final      final repetitions (25 member fits)          needs: selection record
  curve      25% and 50% learning-curve fits (50)        needs: final record
  predict    validation inference from saved fit directories (no refitting)
  reproduce  refit one saved fit under its recorded identity and compare bitwise

Every dataset-reading command performs one guarded load of the scientific bundle with its
expected bindings. Calibration rows are never predicted or scored by these commands.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from robot_uncertainty.dataset.files import DatasetError, create_new, dumps, npz_bytes
from robot_uncertainty.ensemble import relational as rel
from robot_uncertainty.ensemble import relational_training as rt
from robot_uncertainty.ensemble import search

EXIT_ERROR, EXIT_CHECK_FAILED = 1, 2


def _out(path: Path, dataset: Path | None) -> Path:
    from robot_uncertainty.analysis.outputs import prepare_output_dir

    search._check_location(path, dataset)
    return prepare_output_dir(path, [dataset])


def _settings(max_epochs: int | None) -> rt.Settings:
    return rt.SPEC if max_epochs is None else rt.Settings(max_epochs=max_epochs)


def cmd_probe(args, opener, runtime) -> dict:
    out = _out(args.out, args.dataset)
    report = rt.run_probe(
        out,
        opener=opener,
        dataset=args.dataset,
        runtime=runtime,
        max_epochs=args.epochs,
        seconds=args.seconds,
    )
    create_new(out / "probe.json", dumps(report))
    return {k: report[k] for k in ("timings", "peak_memory_mib")} | {
        "probes": {
            n: {k: p[k] for k in ("status", "mean_epoch_seconds", "best_epoch")}
            for n, p in report["probes"].items()
        }
    }


def cmd_fit(args, opener, runtime) -> dict:
    config = (
        rel.RelationalConfig.from_json(json.loads(args.config.read_text()))
        if args.config
        else rel.DEFAULT_CONFIG
    )
    out = _out(args.out, args.dataset)
    ds, identity, accounting = opener(args.dataset)
    ws = search.Workspace(ds, identity, accounting, runtime, _settings(args.max_epochs))
    records = []
    for k in range(args.members):
        spec = search.FitSpec(
            "acceptance", "acceptance", config.config_id, args.subset, args.repetition, k
        )
        records.append(
            ws.fit(out / f"r{args.repetition}m{k}", spec, config, {"kind": "fit command"}, False)
        )
    z = np.stack([r.validation_logits for r in records], axis=1)
    prevalence = float(ws.subset(args.subset).train.y.mean())
    report = {
        "config_id": config.config_id,
        "accounting": accounting,
        "validation": rt.evaluate(z, ws.validation, prevalence),
        "fits": [str(r.directory) for r in records],
    }
    create_new(out / "report.json", dumps(report))
    return {"config_id": config.config_id, "validation": report["validation"]["all"]}


def cmd_manifest(args, opener, runtime) -> dict:
    manifest = search.write_manifest(args.out, args.search_seed)
    return {
        "programme": str(args.out),
        "configurations": [(e["origin"], e["config_id"][:16]) for e in manifest["configurations"]],
        "schedule": manifest["schedule"],
    }


def cmd_stage(args, opener, runtime) -> dict:
    programme = search.Programme.open(args.programme, args.dataset)
    ds, identity, accounting = opener(args.dataset)
    ws = search.Workspace(ds, identity, accounting, runtime, rt.SPEC)
    record = search.STAGES[args.command](programme, ws, recover=args.recover)
    return {k: v for k, v in record.items() if k not in ("fits",)}


def cmd_predict(args, opener, runtime) -> dict:
    ensemble = rt.load_ensemble(args.fit)
    out = _out(args.out, args.dataset)
    ds, identity, accounting = opener(args.dataset)
    if identity != ensemble.records[0].identity["dataset"]:
        raise DatasetError("the fits were trained on another dataset")
    prepared = rt.prepare(ds)
    val = prepared.validation
    z = ensemble.logits(val.features, args.chunk_size)
    support = ensemble.support(val.features)
    prevalence_rows = ensemble.records[0].identity["rows"]["training"]
    data = rt.SubsetData.build(prepared, ensemble.records[0].identity["training_subset"])
    if data.train.rows_identity() != prevalence_rows:
        raise DatasetError("the training rows are not the fits' training rows")
    arrays = {
        "example_id": val.example_id,
        "root_id": val.root_id,
        "scene_count": val.scene_count.astype("<i8"),
        "unsupported": support["any"],
        **rt.signal_arrays(z),
    }
    create_new(out / "validation_predictions.npz", npz_bytes(arrays))
    report = {
        "split": "validation",
        "fits": [str(d) for d in args.fit],
        "validation": rt.evaluate(z, val, float(data.train.y.mean())),
        "unsupported_rows": int(support["any"].sum()),
        "stored_logits_identical": bool(
            np.array_equal(z, np.stack([r.validation_logits for r in ensemble.records], 1))
        ),
    }
    create_new(out / "report.json", dumps(report))
    return {k: report[k] for k in ("unsupported_rows", "stored_logits_identical")}


def cmd_reproduce(args, opener, runtime) -> dict:
    original = rt.read_fit(args.fit)
    i = original.identity
    out = _out(args.out, args.dataset)
    ds, identity, accounting = opener(args.dataset)
    s = i["settings"]
    settings = rt.settings_from_json(s)
    ws = search.Workspace(ds, identity, accounting, runtime, settings)
    e = i["experiment"]
    seeds = rel.model_seeds(i["phase"], e["repetition"], e["member"])
    if seeds != i["seeds"]:
        raise DatasetError("the recorded seeds are not the namespace's seeds for this fit")
    data = ws.subset(i["training_subset"])
    member = rt.train_member(data, original.config, seeds, settings)
    checks = {
        "dataset_identical": identity == i["dataset"],
        "rows_identical": {
            "training": data.train.rows_identity(),
            "validation": data.validation.rows_identity(),
        }
        == i["rows"],
        "preprocessing_identical": data.preprocessor.sha256() == i["preprocessing_sha256"],
        "best_epoch_identical": member.fit.best_epoch == original.result["best_epoch"],
        "state_identical": sorted(member.state) == sorted(original.state)
        and all(np.array_equal(member.state[k], original.state[k]) for k in member.state),
        "validation_logits_identical": bool(
            np.array_equal(member.validation_logits, original.validation_logits)
        ),
        "trainer_identical": ws.trainer == i["trainer"],
    }
    must = [k for k in checks if k != "trainer_identical"]
    report = {"original": str(args.fit), **checks, "identical": all(checks[k] for k in must)}
    create_new(out / "reproduction.json", dumps(report))
    return report


COMMANDS = {
    "probe": cmd_probe,
    "fit": cmd_fit,
    "manifest": cmd_manifest,
    "screen": cmd_stage,
    "select": cmd_stage,
    "final": cmd_stage,
    "curve": cmd_stage,
    "predict": cmd_predict,
    "reproduce": cmd_reproduce,
}


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be a positive int, not {value}")
    return value


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="train_m3_relational", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)

    def with_dataset(q):
        q.add_argument("--dataset", type=Path, default=rt.SCIENTIFIC_DATASET)

    q = sub.add_parser("probe")
    with_dataset(q)
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--epochs", type=int, default=rt.PROBE_EPOCHS)
    q.add_argument("--seconds", type=float, default=rt.PROBE_SECONDS)
    q = sub.add_parser("fit")
    with_dataset(q)
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--config", type=Path, help="configuration JSON (default: provisional)")
    q.add_argument("--members", type=int, default=1)
    q.add_argument("--repetition", type=int, default=0)
    q.add_argument("--subset", type=int, default=search.FULL_SUBSET)
    q.add_argument("--max-epochs", type=int)
    q = sub.add_parser("manifest")
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--search-seed", type=int, required=True)
    for name in search.STAGES:
        q = sub.add_parser(name)
        with_dataset(q)
        q.add_argument("--programme", type=Path, required=True)
        q.add_argument(
            "--recover",
            action="store_true",
            help="rerun a failed or interrupted fit under identical settings (preserved)",
        )
    q = sub.add_parser("predict")
    with_dataset(q)
    q.add_argument("--fit", type=Path, nargs="+", required=True)
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--chunk-size", type=positive_int, default=4096)
    q = sub.add_parser("reproduce")
    with_dataset(q)
    q.add_argument("--fit", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    return p


def main(argv: list[str] | None = None, *, opener=rt.open_scientific) -> int:
    args = parser().parse_args(argv)
    started = time.perf_counter()
    try:
        runtime = rt.configure_runtime() if args.command != "manifest" else {}
        summary = COMMANDS[args.command](args, opener, runtime)
    except (DatasetError, OSError, ValueError) as error:
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr)
        return EXIT_ERROR
    summary = {"command": args.command, "seconds": time.perf_counter() - started, **summary}
    print(json.dumps(summary, indent=1, default=str))
    if args.command == "reproduce" and not summary["identical"]:
        return EXIT_CHECK_FAILED
    return 0
