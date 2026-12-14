"""From validated run evidence to outcomes bound to planned scientific executions (protocol
section 26). Operational repeats never leave this module: they are verified, counted and dropped.

evaluation_evidence() reads Stages R and K; calibration_evidence() reads Stage C or the
development calibration split. Nothing reads both, so calibration can never see an evaluation
outcome and the evaluation never reads a calibration one.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from robot_uncertainty.analysis.missing_outcomes import OutcomeTable
from robot_uncertainty.dataset.files import IntegrityError, read_bytes
from robot_uncertainty.formal import config, schedule
from robot_uncertainty.stochastic import plan as planning

LABEL = {"success": 1, "failure": 0, "abort": 0, "technical": None}


@dataclass(frozen=True)
class Evidence:
    """One label (or None, unresolved) per planned scientific execution of the stages read."""

    units: dict[str, dict]  # execution_id -> planned unit
    labels: dict[str, int | None]
    bindings: dict  # stage -> run identity and evidence digests
    accounting: list[dict]

    @property
    def table(self) -> OutcomeTable:
        """The authoritative table: unresolved executions are missing, never failures."""
        return OutcomeTable.build(self.units, self.labels)

    def by_position(self) -> dict[tuple[str, int, int], str]:
        """(scene, slot, rollout) -> execution_id."""
        return {(u["scene_id"], u["slot"], u["rollout"]): i for i, u in self.units.items()}


def join(planned: list[dict], executions: list[dict], plan: dict) -> dict[str, int | None]:
    """Labels by scientific execution identity. Every planned execution has exactly one
    committed resolution, and each resolution is checked against the plan field by field."""
    units = {u["execution_id"]: u for u in planned}
    roots = {r["root_id"]: r for r in plan["roots"]}
    labels: dict[str, int | None] = {}
    for e in executions:
        if e["kind"] == "repeat":
            continue
        eid = e.get("execution_id")
        u = units.get(eid)
        if u is None:
            raise IntegrityError(f"{e.get('unit_id')}: a committed execution outside the plan")
        if eid in labels:
            raise IntegrityError(f"{e['unit_id']}: a scientific execution is committed twice")
        root = roots[u["scene_id"]]
        action = next(a for a in root["actions"] if a["slot"] == u["slot"])
        want = {
            "root_id": u["scene_id"],
            "parent_root_id": u["parent_root_id"],
            "slot": u["slot"],
            "rollout": u["rollout"],
            "block": u["block"],
            "action_id": action["action_id"],
            "snapshot_id": root["snapshot"]["snapshot_id"],
            "count": root["count"],
        }
        bad = sorted(k for k, v in want.items() if e.get(k) != v)
        if (
            e["perturbation"]["perturbation_id"]
            != (root["perturbations"][u["rollout"]]["perturbation_id"])
        ):
            bad.append("perturbation")
        if e["status"] not in LABEL or e["y"] != LABEL[e["status"]]:
            bad.append("status and label")
        if bad:
            raise IntegrityError(f"{e['unit_id']}: evidence bound to another execution: {bad}")
        labels[eid] = e["y"]
    absent = sorted(u["scene_id"] for i, u in units.items() if i not in labels)
    if absent:
        raise IntegrityError(f"{len(absent)} planned executions have no final status: {absent[:3]}")
    return labels


def stage_ready(loaded, run_dir: Path, stage: str, scientific: bool):
    """Before any outcome of a stage is opened: run.json belongs to this plan and stage, its
    binding validates, its mode is the plan's, and the run finished (its aggregate exists).
    Reads no execution evidence. Returns (run, stage view, verified plan)."""
    from robot_uncertainty.stochastic import run as running

    run, view, verified = running.load_run_verified(Path(run_dir))
    if run["stage"] != stage or run["plan_sha256"] != loaded.sha256:
        raise IntegrityError(f"{run_dir} is not Stage {stage} of this plan")
    if scientific and run["mode"] != "scientific":
        raise IntegrityError(f"a scientific plan reads a scientific Stage {stage} only")
    if not (Path(run_dir) / "aggregate.json").exists():
        raise IntegrityError(f"Stage {stage} is not complete: {run_dir}")
    return run, view, verified


def stage_evidence(loaded, run_dir: Path, stage: str, verified=None):
    """(labels, units, binding, accounting, verified plan) of one complete, validated stage."""
    from robot_uncertainty.stochastic import run as running
    from robot_uncertainty.stochastic import validate

    run, view, verified = running.load_run_verified(Path(run_dir), verified)
    if run["stage"] != stage or run["plan_sha256"] != loaded.sha256:
        raise IntegrityError(f"{run_dir} is not Stage {stage} of this plan")
    v = validate.validate_aggregate(Path(run_dir), run, view)
    if v["repeats"]["approved"] != v["repeats"]["planned"]:
        raise IntegrityError(
            f"Stage {stage}: {v['repeats']['approved']} of {v['repeats']['planned']} operational "
            "repeats reproduced identically"
        )
    planned = [u for u in schedule.scientific_units(loaded.plan) if u["stage"] == stage]
    labels = join(planned, v["executions"], loaded.plan)
    binding = {
        "run_id": run["run_id"],
        "mode": run["mode"],
        "plan_sha256": run["plan_sha256"],
        "implementation_id": run["implementation_id"],
        "executions_sha256": v["aggregate"]["executions_sha256"],
        "formal": run["formal"],
        "technical_approvals": sorted(validate.approved_technical(Path(run_dir), run)),
    }
    blocks: dict[str, dict] = {}
    for u in planned:
        b = blocks.setdefault(
            u["block"], {"planned": 0, "success": 0, "failure": 0, "unresolved": 0}
        )
        b["planned"] += 1
        y = labels[u["execution_id"]]
        b["unresolved" if y is None else "success" if y else "failure"] += 1
    accounting = [{"stage": stage, "block": b, **n} for b, n in blocks.items()]
    accounting.append(
        {
            "stage": stage,
            "block": "operational repeats",
            "planned": v["repeats"]["planned"],
            "identical": v["repeats"]["approved"],
        }
    )
    return labels, planned, binding, accounting, verified


def evaluation_evidence(loaded, run_r: Path, run_k: Path) -> Evidence:
    """Stages R and K of one plan, K bound to R, under one physical contract."""
    units, labels, bindings, accounting, verified = {}, {}, {}, [], None
    for stage, path in (("R", run_r), ("K", run_k)):
        got, planned, binding, counts, verified = stage_evidence(loaded, path, stage, verified)
        units |= {u["execution_id"]: u for u in planned}
        labels |= got
        bindings[stage] = binding
        accounting += counts
    r, k = bindings["R"], bindings["K"]
    if k["formal"]["prerequisite"]["executions_sha256"] != r["executions_sha256"]:
        raise IntegrityError("Stage K was not run after this Stage R")
    if k["formal"]["prerequisite"]["run_id"] != r["run_id"]:
        raise IntegrityError("Stage K was run after another Stage R run")
    if k["formal"]["physical_contract_sha256"] != r["formal"]["physical_contract_sha256"]:
        raise IntegrityError("Stages R and K have different physical contracts")
    return Evidence(units, labels, bindings, accounting)


def calibration_evidence(loaded, run_c: Path) -> tuple[dict, dict]:
    """({(root, slot): label or None}, binding) of the independent OOD calibration run."""
    labels, planned, binding, accounting, _ = stage_evidence(loaded, run_c, "C")
    out = {(u["scene_id"], u["slot"]): labels[u["execution_id"]] for u in planned}
    return out, {**binding, "accounting": accounting}


def development_calibration(bundle: Path, model, out: Path, *, diagnostic: bool = False):
    """(predictions, {(root, slot): label}, binding) of the development calibration split, for
    the secondary ID strategy. This opens a restricted split: it belongs to the authorised
    calibration step alone. diagnostic: synthetic bundles only, never the accepted one."""
    from robot_uncertainty.formal import instruments
    from robot_uncertainty.stochastic import devset

    manifest = planning.sha256_bytes(read_bytes(Path(bundle) / devset.MANIFEST))
    accepted = manifest == config.DEVELOPMENT["manifest_sha256"]
    if accepted == diagnostic:  # checked before any outcome file is opened
        raise IntegrityError(
            f"{bundle} is not the accepted development dataset"
            if not diagnostic
            else "a diagnostic calibration never opens the accepted development dataset"
        )
    contents = devset.check_bundle(Path(bundle))
    if contents["bindings"]["diagnostic"] and not diagnostic:
        raise IntegrityError(f"{bundle} is a diagnostic bundle")
    rows, observations = instruments.development_rows(contents, "calibration")
    binding = {
        "population": "development calibration",
        "manifest_sha256": manifest,
        "study": contents["bindings"]["study"],
    }
    files = instruments.predict(rows, observations, model, binding)
    instruments.write_predictions(out, files)
    predictions = instruments.load_predictions(out, rows)
    keys = {(r["scene_id"], r["slot"]) for r in rows}
    labels = {
        (e["root_id"], e["slot"]): o["y"]
        for e, o in zip(contents["rows"]["examples"], contents["rows"]["outcomes"], strict=True)
        if (e["root_id"], e["slot"]) in keys
    }
    return predictions, labels, binding
