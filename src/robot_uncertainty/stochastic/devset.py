"""stochastic_relational_dataset/v1: assembly, validation and guarded loading of a
development dataset bundle from its frozen plan (devplan.py) and its complete, validated
stage-D run (run.py). Nothing here executes the simulator.

The bundle is a new directory (never inside the plan or the run) of deterministic files,
written once, read-only, listed with their sha256 in MANIFEST.json and sealed by
FINALISED.json:
  bindings.json     schema, study, diagnostic flag, the resolved physical configuration,
                    plan/schedule/stage/run/aggregate/execution hashes, implementation id,
                    semantic versions and physical-contract digest
  roots.jsonl       one row per root, plan order: ids (root, family, scene), split, count,
                    population, proposal index and ranks, observation row and digest,
                    snapshot association, planned perturbation
  observations.npz  the raw decision observations, once per root, in the shared ragged
                    PreActionObservation representation (the plan's bytes, unchanged)
  examples.jsonl    one row per (root, action): nominal action, action id, baseline
                    designation, training-subset rank
  outcomes.jsonl    aligned with examples: status, nullable label, failure stage and flags,
                    technical cause, record/outcome/identity associations
  diagnostics.jsonl aligned with examples: realised perturbation and seed key, the v3
                    held-criterion checks, proximity, scene, placement, timeouts,
                    controller diagnostics, anomalies and the retained replay reference
  repeats.jsonl     the predetermined repeat executions and their R4 resolutions (never
                    labels)
  identities.jsonl  the execution identities of the retained records
  accounting.json   planning, exclusion, admission, split, status, technical, pair,
                    repeat, retention and anomaly accounting
Replays and snapshots are referenced (run-relative and plan-relative paths with hashes),
never copied.

Information boundary. load() returns three separate things: model inputs (the stored
decision observation without object names, and the nominal action: closing heading and
the target's object row), labels (y and an explicit labelled mask) and metadata
(everything else). Perturbations, seeds, ids, splits, populations, action slots, baseline
designations, trajectories and post-action information never enter the inputs. batch()
pads variable numbers of objects (D = 0 included) with an explicit object mask; nothing is
normalised or projected.
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from robot_uncertainty.dataset.execution import identity_from_json, identity_json
from robot_uncertainty.dataset.files import (
    DatasetError,
    IntegrityError,
    dumps,
    dumps_lines,
    list_files,
    loads,
    loads_lines,
    read_bytes,
    require_real_dir,
    sha256,
)
from robot_uncertainty.dataset.observations import PER_ROOT_ARRAYS, TASK_FIELDS
from robot_uncertainty.stochastic import devplan, validate

SCHEMA = devplan.SCHEMA
FILES = (
    "bindings.json",
    "roots.jsonl",
    "observations.npz",
    "examples.jsonl",
    "outcomes.jsonl",
    "diagnostics.jsonl",
    "repeats.jsonl",
    "identities.jsonl",
    "accounting.json",
)
MANIFEST = "MANIFEST.json"
MARKER = "FINALISED.json"
OUTCOME_FIELDS = (
    "status", "y", "failure_stage", "abort", "dropped", "flags", "technical_cause", "error",
    "record_id", "outcome_id", "final_state_id", "identity_id", "implementation_id",
    "identity_status", "has_record",
)  # fmt: skip
# Model inputs: the stored decision observation minus identifiers and format metadata
# (object_name, observation_model), and the nominal action.
INPUT_OBJECT_ARRAYS = (
    "object_role",
    "object_position",
    "object_yaw",
    "object_size",
    "object_placed",
)
INPUT_ROOT_ARRAYS = (*PER_ROOT_ARRAYS, *TASK_FIELDS)
INPUT_ACTION_ARRAYS = ("action_closing_heading", "action_target_object")
RETAINED = re.compile(r"shards/([A-Za-z0-9_.-]+)/replays/([A-Za-z0-9_.-]+)\.replay")


def primary_unit(root_id: str, slot: int) -> str:
    return f"{root_id}/r{devplan.ROLLOUT:02d}/a{slot}"


def example_id(root_id: str, slot: int) -> str:
    return f"{root_id}/a{slot}"


# --- assembly -----------------------------------------------------------------------------------


def build_files(plan_dir: Path, plan: dict, run_dir: Path, run: dict, v: dict) -> dict[str, bytes]:
    """The bundle's files from a verified plan and its validated run (v: validate_aggregate),
    with the alignment checks that need the plan or the records. Deterministic."""
    from robot_uncertainty.sim import decision

    spec = devplan.SPECS[plan["spec"]["study"]]
    plan_dir, run_dir = Path(plan_dir), Path(run_dir)
    obs_bytes = read_bytes(plan_dir / devplan.OBSERVATIONS_FILE)
    if sha256(obs_bytes) != plan["observations"]["sha256"]:
        raise IntegrityError("the plan's observations.npz is not the plan's")
    observations = dict(devplan.ragged_observations(obs_bytes))
    by_unit = {e["unit_id"]: e for e in v["executions"]}
    if len(by_unit) != len(v["executions"]):
        raise IntegrityError("duplicate unit ids in the run")
    roots, examples, outcomes, diagnostics, repeats = [], [], [], [], []
    for r in plan["roots"]:
        rid = r["root_id"]
        complete = loads(read_bytes(validate.shard_dir(run_dir, rid) / "COMPLETE.json"))
        replays = complete["replays"]
        planned = r["perturbations"][0]
        roots.append(
            {
                "root_id": rid,
                "family_id": r["family_id"],
                "scene_id": r["scene_id"],
                "count": r["count"],
                "population": r["component"],
                "proposal_index": r["index"],
                "position": r["position"],
                "split": r["split"],
                "split_rank": r["split_rank"],
                "subset_rank": r["subset_rank"],
                "audit": r["audit"],
                "repeat": r["repeat"],
                "observation_row": r["observation"]["row"],
                "observation_digest": r["observation"]["digest"],
                "hand_half_extent": r["observed"]["hand_half_extent"],
                "snapshot": r["snapshot"],
                "perturbation": planned,
            }
        )
        pre = observations[rid]
        for a in sorted(r["actions"], key=lambda a: a["slot"]):
            slot = a["slot"]
            s = by_unit[primary_unit(rid, slot)]
            _check_alignment(r, a, s)
            ex = example_id(rid, slot)
            examples.append(
                {
                    "example_id": ex,
                    "root_id": rid,
                    "slot": slot,
                    "unit_id": s["unit_id"],
                    "target": devplan.TARGET,
                    "approach": "top",
                    "closing_heading": a["closing_heading"],
                    "action_id": a["action_id"],
                    "is_baseline": a["is_baseline"],
                    "executed_heading": a["executed_heading"],
                    "wrist_turn": a["wrist_turn"],
                    "c_grasp_mm": a["c_grasp_mm"],
                    "subset_rank": r["subset_rank"],
                }
            )
            outcomes.append(
                {"example_id": ex, "unit_id": s["unit_id"]} | {k: s.get(k) for k in OUTCOME_FIELDS}
            )
            diagnostics.append(_diagnostic_row(ex, rid, s, replays))
            if s.get("retained"):
                _check_retained_witness(run_dir, rid, s, pre, r["count"], decision)
        for slot in (1, 0) if r["repeat"] else ():
            uid = f"{rid}/rep{devplan.ROLLOUT:02d}/a{slot}"
            s = by_unit[uid]
            ret = s.get("retained")
            repeats.append(
                {
                    "unit_id": uid,
                    "root_id": rid,
                    "slot": slot,
                    "of": s["repeat"]["of"],
                    "status": s["status"],
                    "record_id": s.get("record_id"),
                    "outcome_id": s.get("outcome_id"),
                    "resolution": s["repeat"]["resolution"],
                    "verdict": s["repeat"]["verdict"],
                    "approved": s["repeat"]["approved"],
                    "same_record_id": s["repeat"]["same_record_id"],
                    "anomalies": s.get("anomalies", []),
                    "retained": None
                    if ret is None
                    else {"file": f"shards/{rid}/{ret['file']}", "sha256": replays[ret["file"]]},
                }
            )
    expected = {e["unit_id"] for e in examples} | {x["unit_id"] for x in repeats}
    if expected != set(by_unit):
        raise IntegrityError("the run's executions are not exactly the bundle's units")
    if v["repeats"]["approved"] != v["repeats"]["planned"]:
        raise DatasetError(
            f"R4 reproduction incomplete: {v['repeats']['approved']}/{v['repeats']['planned']} "
            "repeats approved; the bundle requires every predetermined repeat to reproduce"
        )
    identities = v["identities"]
    contracts = {validate.digest(validate.physical_contract(i)) for i in identities}
    if len(contracts) != 1:
        raise IntegrityError(f"the retained records have {len(contracts)} physical contracts")
    statuses = sorted({i.status for i in identities})
    diagnostic = spec.diagnostic or run["mode"] != "scientific" or statuses != ["clean"]
    bindings = {
        "schema": SCHEMA,
        "diagnostic": diagnostic,
        "study": spec.study,
        "spec": spec.as_json(),
        "plan_sha256": run["plan_sha256"],
        "dev_plan_version": plan["dev_plan_version"],
        "physical_configuration": plan["physical"],
        "physical_configuration_sha256": validate.digest(plan["physical"]),
        "compatibility_ids": plan["compatibility_ids"],
        "predecessors": plan["predecessors"],
        "predecessor_geometry_sha256": plan["predecessor_geometry_sha256"],
        "observations_sha256": plan["observations"]["sha256"],
        "stage_sha256": validate.digest(plan["stage"]),
        "schedule_sha256": run["schedule_sha256"],
        "units": run["units"],
        "run_id": run["run_id"],
        "run_mode": run["mode"],
        "implementation_id": run["implementation_id"],
        "identity_statuses": statuses,
        "physical_contract_sha256": contracts.pop(),
        "semantic_versions": [list(x) for x in identities[0].semantic_versions],
        "aggregate_sha256": sha256(read_bytes(run_dir / "aggregate.json")),
        "executions_sha256": v["aggregate"]["executions_sha256"],
    }
    files = {
        "bindings.json": dumps(bindings),
        "roots.jsonl": dumps_lines(roots),
        "observations.npz": obs_bytes,
        "examples.jsonl": dumps_lines(examples),
        "outcomes.jsonl": dumps_lines(outcomes),
        "diagnostics.jsonl": dumps_lines(diagnostics),
        "repeats.jsonl": dumps_lines(repeats),
        "identities.jsonl": dumps_lines(identity_json(i) for i in identities),
    }
    # the rows in memory are what was serialised (JSON values: the accounting reads only
    # strings, numbers, booleans and lists), so they are not parsed back
    rows = {
        "roots": roots,
        "examples": examples,
        "outcomes": outcomes,
        "diagnostics": diagnostics,
        "repeats": repeats,
    }
    files["accounting.json"] = dumps(
        {"planning": planning_accounting(plan), **accounting(spec, rows)}
    )
    return files


def _check_alignment(root: dict, action: dict, s: dict) -> None:
    """The executed attempt is the planned action from the root's decision state."""
    problems = []
    if s["root_id"] != root["root_id"] or s["slot"] != action["slot"]:
        problems.append("root/slot")
    if s["snapshot_id"] != root["snapshot"]["snapshot_id"]:
        problems.append("snapshot_id")
    if s["action_id"] != action["action_id"] or s["is_baseline"] != action["is_baseline"]:
        problems.append("action")
    p = root["perturbations"][0]
    if s["perturbation"] != {k: p[k] for k in ("perturbation_id", "dx", "dy", "dyaw")}:
        problems.append("perturbation")
    if s["seed_key"] != p["seed_key"]:
        problems.append("seed_key")
    if problems:
        raise IntegrityError(f"{s['unit_id']}: not aligned with its planned root: {problems}")


def _check_retained_witness(run_dir, rid, s, pre, count, decision) -> None:
    """A retained record's decision state witnesses the stored observation exactly."""
    payload = read_bytes(validate.shard_dir(run_dir, rid) / s["retained"]["file"])
    record = validate.decode(payload)
    snapshot = decision.decode_snapshot(record.snapshot)
    problems = devplan.witness_problems(pre, snapshot, count)
    if problems:
        raise IntegrityError(
            f"{s['unit_id']}: the stored observation is not the executed one: {problems}"
        )


def _diagnostic_row(ex: str, rid: str, s: dict, replays: dict) -> dict:
    skip = set(validate.UNIT_FIELDS) | set(OUTCOME_FIELDS) | {"retained"}
    ret = s.get("retained")
    return {
        "example_id": ex,
        "unit_id": s["unit_id"],
        "perturbation": s["perturbation"],
        "seed_key": s["seed_key"],
        "retained": None
        if ret is None
        else {
            "file": f"shards/{rid}/{ret['file']}",
            "sha256": replays[ret["file"]],
            "reasons": ret["reasons"],
        },
        "summary": {k: v for k, v in s.items() if k not in skip},
    }


def planning_accounting(plan: dict) -> dict:
    reasons = Counter(x["reason"] for x in plan["exclusions"])
    return {
        "per_count": plan["accounting"],
        "inadmissible": len(plan["inadmissible"]),
        "exclusions": dict(sorted(reasons.items())),
        "predecessors": plan["predecessors"],
    }


def accounting(spec, rows: dict) -> dict:
    """Row-derived accounting (recomputed by every load)."""
    root_of = {r["root_id"]: r for r in rows["roots"]}
    cells: dict[str, Counter] = {}
    pairs: dict[str, list[bool]] = {}
    for e, o in zip(rows["examples"], rows["outcomes"], strict=True):
        r = root_of[e["root_id"]]
        key = f"{r['split']}|d{r['count']}"
        c = cells.setdefault(key, Counter())
        c["examples"] += 1
        c[f"status:{o['status']}"] += 1
        c["labelled"] += o["y"] is not None
        c[f"labelled:{'baseline' if e['is_baseline'] else 'alternative'}"] += o["y"] is not None
        if o["technical_cause"]:
            c[f"technical:{o['technical_cause']}"] += 1
        pairs.setdefault(e["root_id"], []).append(o["y"] is not None)
    for rid, labelled in pairs.items():
        r = root_of[rid]
        c = cells[f"{r['split']}|d{r['count']}"]
        c["roots"] += 1
        c[
            "pairs:"
            + ("complete" if all(labelled) else "incomplete" if any(labelled) else "unlabelled")
        ] += 1
    anomalies = Counter(a for d in rows["diagnostics"] for a in d["summary"].get("anomalies", []))
    repeat_anomalies = Counter(a for x in rows["repeats"] for a in x["anomalies"])
    resolutions = Counter(x["resolution"] for x in rows["repeats"])
    return {
        "cells": {k: dict(sorted(c.items())) for k, c in sorted(cells.items())},
        "examples": len(rows["examples"]),
        "labelled": sum(o["y"] is not None for o in rows["outcomes"]),
        "technical": sum(o["status"] == "technical" for o in rows["outcomes"]),
        "status": dict(sorted(Counter(o["status"] for o in rows["outcomes"]).items())),
        "anomalies": dict(sorted(anomalies.items())),
        "repeat_anomalies": dict(sorted(repeat_anomalies.items())),
        "repeats": {"planned": len(rows["repeats"]), **dict(sorted(resolutions.items()))},
        "retained_replays": sum(d["retained"] is not None for d in rows["diagnostics"])
        + sum(x["retained"] is not None for x in rows["repeats"]),
        "executions": len(rows["examples"]) + len(rows["repeats"]),
    }


def assemble(plan_dir: Path, run_dir: Path, out: Path, *, diagnostic: bool = False) -> dict:
    """Assemble and finalise a bundle from a complete, validated stage-D run. A diagnostic
    bundle (a diagnostic spec or run, or any identity that is not clean) needs
    diagnostic=True; a scientific one refuses it. Returns the bindings."""
    from robot_uncertainty.stochastic import run as running

    plan_dir, run_dir = Path(plan_dir).resolve(), Path(run_dir).resolve()
    out = validate.outside_inputs(out, {"plan": plan_dir, "run": run_dir})
    if os.path.lexists(out):
        raise DatasetError(f"{out} exists: assemble into a new directory")
    run, plan = running.load_run(run_dir)
    if run.get("stage") != devplan.STAGE or not devplan.is_dev_plan(plan):
        raise DatasetError("not a development (stage D) run")
    if Path(run["plan_dir"]).resolve() != plan_dir:
        raise DatasetError(f"the run's plan is {run['plan_dir']}, not {plan_dir}")
    v = validate.validate_aggregate(run_dir, run, plan)
    files = build_files(plan_dir, plan, run_dir, run, v)
    bindings = loads(files["bindings.json"])
    if bindings["diagnostic"] != diagnostic:
        raise DatasetError(
            f"the evidence makes a {'diagnostic' if bindings['diagnostic'] else 'scientific'} "
            f"bundle; diagnostic={diagnostic} was requested"
        )
    staging = out.parent / f".{out.name}.partial"
    if os.path.lexists(staging):
        raise DatasetError(f"{staging} exists: an earlier assembly was interrupted; remove it")
    staging.mkdir(parents=True)
    for name, data in files.items():
        (staging / name).write_bytes(data)
    manifest = dumps({"schema": SCHEMA, "files": {n: sha256(d) for n, d in sorted(files.items())}})
    (staging / MANIFEST).write_bytes(manifest)
    (staging / MARKER).write_bytes(dumps({"schema": SCHEMA, "manifest_sha256": sha256(manifest)}))
    for name in [*files, MANIFEST, MARKER]:
        with open(staging / name, "rb") as f:
            os.fsync(f.fileno())
        os.chmod(staging / name, 0o444)
    os.rename(staging, out)
    validate.fsync_dir(out.parent)
    return bindings


# --- validation -----------------------------------------------------------------------------------


def _fail(message: str):
    raise IntegrityError(message)


def check_bundle(bundle: Path) -> dict:
    """Validate a finalised bundle on its own (no plan or run needed) and return its parsed
    contents. Refuses: a wrong schema or inventory; changed bytes; v2 (or any other
    unsupported) outcome-rule versions; identities that do not rebuild or do not share one
    physical contract; a physical configuration that is not this code's; misaligned or
    colliding rows; observations that are not the bound ones or do not give the planned
    nominal actions; labels that contradict their status; unsafe or misattributed replay
    references; and accounting that is not the rows'."""
    from robot_uncertainty.sim import replay

    bundle = Path(bundle)
    require_real_dir(bundle, "bundle")
    present, problems = list_files(bundle)
    if problems or sorted(present) != sorted([*FILES, MANIFEST, MARKER]):
        _fail(
            f"the bundle holds {present} ({problems}), not exactly "
            f"{sorted([*FILES, MANIFEST, MARKER])}"
        )
    raw = {n: read_bytes(bundle / n) for n in present}
    marker = loads(raw[MARKER])
    if marker != {"schema": SCHEMA, "manifest_sha256": sha256(raw[MANIFEST])}:
        _fail("FINALISED.json does not seal this schema's manifest")
    manifest = loads(raw[MANIFEST])
    if manifest != {"schema": SCHEMA, "files": {n: sha256(raw[n]) for n in sorted(FILES)}}:
        _fail("the files are not the manifest's")
    b = loads(raw["bindings.json"])
    if b.get("schema") != SCHEMA:
        _fail(f"schema {b.get('schema')!r} is not {SCHEMA}")
    if b["semantic_versions"] != [list(x) for x in replay.SEMANTIC_VERSIONS]:
        _fail(f"semantic versions {b['semantic_versions']} are not this code's (v2 labels refused)")
    outcome_rules = dict(map(tuple, b["semantic_versions"]))["outcome_rules"]
    if outcome_rules != replay.OUTCOME_RULES_VERSION:
        _fail(f"outcome rules {outcome_rules} are not {replay.OUTCOME_RULES_VERSION}")
    spec = devplan.SPECS.get(b["study"])
    if spec is None or spec.as_json() != b["spec"]:
        _fail(f"study {b['study']!r} is not a development spec of this code")
    if b["physical_configuration"] != devplan.physical_configuration(spec):
        _fail("the bound physical configuration is not this code's")
    if b["physical_configuration_sha256"] != validate.digest(b["physical_configuration"]):
        _fail("the physical configuration digest")
    identities = []
    for value in loads_lines(raw["identities.jsonl"]):
        identities.append(identity_from_json(value))  # refuses unsupported semantic versions
    ids = [i.identity_id for i in identities]
    if not identities or len(set(ids)) != len(ids):
        _fail("identities missing or repeated")
    if {validate.digest(validate.physical_contract(i)) for i in identities} != {
        b["physical_contract_sha256"]
    }:
        _fail("the identities do not share the bound physical contract")
    if {i.implementation_id for i in identities} != {b["implementation_id"]}:
        _fail("the identities are not the bound implementation")
    if sorted({i.status for i in identities}) != b["identity_statuses"]:
        _fail("identity statuses")
    if b["diagnostic"] != (
        spec.diagnostic or b["run_mode"] != "scientific" or b["identity_statuses"] != ["clean"]
    ):
        _fail("the diagnostic flag contradicts the evidence")
    rows = {
        k: loads_lines(raw[f"{k}.jsonl"])
        for k in ("roots", "examples", "outcomes", "diagnostics", "repeats")
    }
    observations = devplan.ragged_observations(raw["observations.npz"])
    if sha256(raw["observations.npz"]) != b["observations_sha256"]:
        _fail("observations.npz is not the bound observations")
    _check_rows(spec, b, rows, observations, set(ids))
    acc = loads(raw["accounting.json"])
    if {k: v for k, v in acc.items() if k != "planning"} != accounting(spec, rows):
        _fail("accounting.json is not the rows' accounting")
    if type(acc.get("planning")) is not dict:
        _fail("planning accounting missing")
    return {"bindings": b, "rows": rows, "observations": observations, "identities": identities}


def _check_rows(spec, b: dict, rows: dict, observations: list, identity_ids: set) -> None:
    roots, examples, outcomes = rows["roots"], rows["examples"], rows["outcomes"]
    diagnostics, repeats = rows["diagnostics"], rows["repeats"]
    rids = [r["root_id"] for r in roots]
    if len(set(rids)) != len(rids) or len({r["family_id"] for r in roots}) != len(roots):
        _fail("root or family ids collide")
    if [rid for rid, _ in observations] != rids:
        _fail("the observation rows are not the roots in order")
    snaps = [r["snapshot"]["snapshot_id"] for r in roots]
    if len(set(snaps)) != len(snaps):
        _fail("snapshot ids collide")
    quotas = dict(spec.splits)
    for count in spec.counts:
        here = [r for r in roots if r["count"] == count]
        got = Counter(r["split"] for r in here)
        if dict(got) != {k: n for k, n in quotas.items() if n}:
            _fail(f"D={count}: split quotas {dict(got)} are not {quotas}")
        training = sorted(r["subset_rank"] for r in here if r["split"] == "training")
        if training != list(range(quotas["training"])):
            _fail(f"D={count}: training-subset ranks are not 0..{quotas['training'] - 1}")
        if any(r["subset_rank"] is not None for r in here if r["split"] != "training"):
            _fail(f"D={count}: a subset rank outside training")
        for split, _ in spec.splits:
            cell = [r for r in here if r["split"] == split]
            audit = sum(r["audit"] for r in cell)
            rep = sum(r["repeat"] for r in cell)
            if audit != min(spec.audit_per_cell, len(cell)) or any(
                r["repeat"] and not r["audit"] for r in cell
            ):
                _fail(f"({split}, D={count}): audit roots")
            want = min(spec.repeat_per_cell, audit) if split in spec.repeat_splits else 0
            if rep != want:
                _fail(f"({split}, D={count}): repeat roots")
    if any(r["count"] not in spec.counts or r["population"] != spec.component for r in roots):
        _fail("a root outside the population")
    by_root = {}
    for i, ((rid, pre), r) in enumerate(zip(observations, roots, strict=True)):
        if r["observation_row"] != i or devplan.observation_digest(pre) != r["observation_digest"]:
            _fail(f"{rid}: the observation is not the bound one")
        if len(pre.objects) != r["count"] + 1:
            _fail(f"{rid}: {len(pre.objects)} observed objects for D={r['count']}")
        by_root[rid] = (r, pre, devplan.actions_from_observation(pre, r["hand_half_extent"]))
    if [(e["root_id"], e["slot"]) for e in examples] != [(rid, s) for rid in rids for s in (0, 1)]:
        _fail("examples are not both actions of every root in root order")
    for e in examples:
        r, _, actions = by_root[e["root_id"]]
        derived = actions[e["slot"]]
        if (
            e["example_id"] != example_id(e["root_id"], e["slot"])
            or e["unit_id"] != primary_unit(e["root_id"], e["slot"])
            or e["subset_rank"] != r["subset_rank"]
            or e["target"] != devplan.TARGET
            or any(
                e[k] != derived[k]
                for k in (
                    "closing_heading",
                    "action_id",
                    "is_baseline",
                    "executed_heading",
                    "wrist_turn",
                    "c_grasp_mm",
                )
            )
        ):
            _fail(f"{e['example_id']}: the example is not its root's planned action")
    baselines = Counter(e["root_id"] for e in examples if e["is_baseline"])
    if set(baselines.values()) != {1} or len(baselines) != len(roots):
        _fail("not exactly one baseline action per root")
    if len(outcomes) != len(examples) or len(diagnostics) != len(examples):
        _fail(
            f"table lengths: {len(examples)} examples, {len(outcomes)} outcomes, "
            f"{len(diagnostics)} diagnostics"
        )
    records = []
    for e, o, d in zip(examples, outcomes, diagnostics, strict=True):
        if o["example_id"] != e["example_id"] or d["example_id"] != e["example_id"]:
            _fail(f"{e['example_id']}: outcome or diagnostic rows are misaligned")
        if o["unit_id"] != e["unit_id"] or d["unit_id"] != e["unit_id"]:
            _fail(f"{e['example_id']}: unit ids are misaligned")
        status = o["status"]
        if status not in validate.LABELS or o["y"] != validate.LABELS[status]:
            _fail(f"{e['example_id']}: label {o['y']!r} contradicts status {status!r}")
        if (status == "technical") != (o["technical_cause"] is not None):
            _fail(f"{e['example_id']}: technical cause")
        if status == "technical" and o["technical_cause"] not in validate.TECHNICAL_CAUSES:
            _fail(f"{e['example_id']}: technical cause {o['technical_cause']!r}")
        # the runner's summary rules (validate.summary_problems): a technical attempt carries
        # an error and no outcome; a labelled one its complete record and outcome
        if status == "technical":
            if o["outcome_id"] is not None or not isinstance(o["error"], str) or not o["error"]:
                _fail(f"{e['example_id']}: a technical row with an outcome or without its error")
        elif o["has_record"] is not True or not o["record_id"] or not o["outcome_id"]:
            _fail(f"{e['example_id']}: a labelled row without its complete record")
        elif o["error"] is not None or o["technical_cause"] is not None:
            _fail(f"{e['example_id']}: a labelled row with a technical error")
        presence = validate.record_presence_problems(o)
        if presence:
            _fail(f"{e['example_id']}: {presence[0]}")
        if o["has_record"]:
            if (
                o["identity_id"] not in identity_ids
                or o["implementation_id"] != b["implementation_id"]
            ):
                _fail(f"{e['example_id']}: identity association")
            records.append(o["record_id"])
        elif o["record_id"] is not None or status != "technical":
            _fail(f"{e['example_id']}: record association")
        r = by_root[e["root_id"]][0]
        p = r["perturbation"]
        if (
            d["perturbation"] != {k: p[k] for k in ("perturbation_id", "dx", "dy", "dyaw")}
            or d["seed_key"] != p["seed_key"]
        ):
            _fail(f"{e['example_id']}: realised perturbation is not the planned draw")
        if p["seed_key"] != [
            spec.study,
            spec.noise_label,
            e["root_id"],
            f"rollout={devplan.ROLLOUT}",
        ]:
            _fail(f"{e['example_id']}: seed key")
        _check_reference(d["retained"], e["root_id"])
    if len(set(records)) != len(records):
        _fail("record ids collide")
    position = {rid: i for i, rid in enumerate(rids)}
    want = [(rid, s) for rid in rids if by_root[rid][0]["repeat"] for s in (1, 0)]
    if [(x["root_id"], x["slot"]) for x in repeats] != want:
        _fail("repeat rows are not the predetermined repeats")
    for x in repeats:
        if (
            x["unit_id"] != f"{x['root_id']}/rep00/a{x['slot']}"
            or x["of"] != primary_unit(x["root_id"], x["slot"])
            or x["resolution"] != "approved"
            or x["approved"] is not True
            or x["verdict"] != "identical"
            or x["same_record_id"] is not True
        ):
            _fail(f"{x['unit_id']}: not an approved reproduction of its original")
        original = outcomes[2 * position[x["root_id"]] + x["slot"]]
        if (x["record_id"], x["outcome_id"], x["status"]) != (
            original["record_id"],
            original["outcome_id"],
            original["status"],
        ) or not x["record_id"]:
            _fail(f"{x['unit_id']}: the repeat's record is not its original's")
        _check_reference(x["retained"], x["root_id"])


def _check_reference(ref, rid: str) -> None:
    if ref is None:
        return
    m = RETAINED.fullmatch(ref["file"]) if type(ref.get("file")) is str else None
    if m is None or m.group(1) != rid or ".." in ref["file"] or len(ref.get("sha256", "")) != 64:
        _fail(f"{rid}: unsafe or misattributed replay reference {ref!r}")


def validate_bundle(bundle: Path, plan_dir: Path, run_dir: Path) -> dict:
    """Full validation: the bundle on its own (check_bundle), then the plan verified, the
    run validated completely (every root, attempt and retained record), and the bundle's
    files re-derived byte for byte from them, retained records' decision witnesses included."""
    from robot_uncertainty.stochastic import run as running

    contents = check_bundle(bundle)
    run, plan = running.load_run(Path(run_dir))
    if Path(run["plan_dir"]).resolve() != Path(plan_dir).resolve():
        _fail("the run is not of this plan")
    v = validate.validate_aggregate(Path(run_dir), run, plan)
    files = build_files(Path(plan_dir), plan, Path(run_dir), run, v)
    changed = [n for n in FILES if read_bytes(Path(bundle) / n) != files[n]]
    if changed:
        _fail(f"the bundle is not its re-derivation from the plan and run: {changed}")
    return {
        "bindings": contents["bindings"],
        "files": len(FILES),
        "examples": len(contents["rows"]["examples"]),
    }


# --- guarded loading ------------------------------------------------------------------------------


@dataclass(frozen=True)
class LoadedDataset:
    """inputs: model inputs only; labels: y (nan when unlabelled) and the labelled mask;
    metadata: everything else (never inputs)."""

    inputs: dict
    labels: dict
    metadata: dict


def load(bundle: Path, *, purpose: str = "training") -> LoadedDataset:
    """Validate the bundle once (check_bundle) and load it. purpose "training" refuses a
    diagnostic bundle; "diagnostic" loads either. Never writes."""
    if purpose not in ("training", "diagnostic"):
        raise DatasetError(f"purpose must be training or diagnostic, not {purpose!r}")
    contents = check_bundle(bundle)
    b = contents["bindings"]
    if purpose == "training" and b["diagnostic"]:
        raise DatasetError(
            f"{bundle} is a diagnostic bundle ({b['study']}); the training loader refuses it"
        )
    rows, observations = contents["rows"], contents["observations"]
    from robot_uncertainty.dataset.observations import to_arrays

    arrays = [to_arrays(pre) for _, pre in observations]
    counts = [len(a["object_name"]) for a in arrays]
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype("<i8")
    objects = {k: np.concatenate([a[k] for a in arrays]) for k in INPUT_OBJECT_ARRAYS}
    per_root = {k: np.stack([a[k] for a in arrays]) for k in INPUT_ROOT_ARRAYS}
    row_of = {r["root_id"]: i for i, r in enumerate(rows["roots"])}
    names = [a["object_name"] for a in arrays]
    examples = rows["examples"]
    root_row = np.array([row_of[e["root_id"]] for e in examples], dtype="<i8")
    target = np.array(
        [int(np.flatnonzero(names[row_of[e["root_id"]]] == e["target"])[0]) for e in examples],
        dtype="<i8",
    )
    heading = np.array([e["closing_heading"] for e in examples], dtype="<f8")
    y = np.array([math.nan if o["y"] is None else float(o["y"]) for o in rows["outcomes"]])
    labelled = np.array([o["y"] is not None for o in rows["outcomes"]], dtype=bool)
    for a in (
        *objects.values(),
        *per_root.values(),
        offsets,
        root_row,
        target,
        heading,
        y,
        labelled,
    ):
        a.setflags(write=False)
    root_meta = {r["root_id"]: r for r in rows["roots"]}
    meta_examples = [
        {
            **{
                k: e[k]
                for k in (
                    "example_id",
                    "root_id",
                    "slot",
                    "unit_id",
                    "action_id",
                    "is_baseline",
                    "subset_rank",
                )
            },
            **{
                k: root_meta[e["root_id"]][k]
                for k in ("split", "count", "family_id", "scene_id", "population")
            },
            "status": o["status"],
        }
        for e, o in zip(examples, rows["outcomes"], strict=True)
    ]
    return LoadedDataset(
        inputs={
            "objects": objects,
            "object_offset": offsets,
            "roots": per_root,
            "example_root": root_row,
            "action_closing_heading": heading,
            "action_target_object": target,
        },
        labels={"y": y, "labelled": labelled},
        metadata={
            "bindings": b,
            "examples": meta_examples,
            "roots": rows["roots"],
            "object_name": np.concatenate(names),
            "observation_model": [str(a["observation_model"]) for a in arrays],
            "outcomes": rows["outcomes"],
            "diagnostics": rows["diagnostics"],
            "repeats": rows["repeats"],
        },
    )


def select(
    ds: LoadedDataset,
    split: str,
    *,
    training_subset: int | None = None,
    labelled_only: bool = False,
) -> np.ndarray:
    """Example indices of a split (in row order); training_subset n takes the frozen nested
    subset (training roots with subset_rank < n, n a declared size)."""
    spec = devplan.SPECS[ds.metadata["bindings"]["study"]]
    if split not in dict(spec.splits):
        raise DatasetError(f"unknown split {split!r}")
    if training_subset is not None and (
        split != "training" or training_subset not in spec.training_subsets
    ):
        raise DatasetError(f"training subsets are {spec.training_subsets} of the training split")
    keep = []
    for i, m in enumerate(ds.metadata["examples"]):
        if m["split"] != split:
            continue
        if training_subset is not None and m["subset_rank"] >= training_subset:
            continue
        if labelled_only and not ds.labels["labelled"][i]:
            continue
        keep.append(i)
    return np.array(keep, dtype="<i8")


def batch(ds: LoadedDataset, indices) -> tuple[dict, dict]:
    """(inputs, labels) for the examples at indices: objects padded to the batch's largest
    object count with an explicit boolean object_mask (padding is zero / empty and masked
    out), per-root arrays and the nominal action stacked; labels with their mask."""
    indices = np.asarray(indices, dtype="<i8")
    roots = ds.inputs["example_root"][indices]
    offsets = ds.inputs["object_offset"]
    n = int((offsets[roots + 1] - offsets[roots]).max()) if len(roots) else 0
    mask = np.zeros((len(roots), n), dtype=bool)
    objects = {}
    for k, a in ds.inputs["objects"].items():
        objects[k] = np.zeros((len(roots), n, *a.shape[1:]), dtype=a.dtype)
    for b, r in enumerate(roots):
        lo, hi = int(offsets[r]), int(offsets[r + 1])
        mask[b, : hi - lo] = True
        for k, a in ds.inputs["objects"].items():
            objects[k][b, : hi - lo] = a[lo:hi]
    inputs = {
        "objects": objects,
        "object_mask": mask,
        "roots": {k: a[roots] for k, a in ds.inputs["roots"].items()},
        "action_closing_heading": ds.inputs["action_closing_heading"][indices],
        "action_target_object": ds.inputs["action_target_object"][indices],
    }
    labels = {"y": ds.labels["y"][indices], "labelled": ds.labels["labelled"][indices]}
    return inputs, labels


def bundle_planning(bundle: Path) -> dict:
    """The planning accounting of a validated bundle (convenience for reports)."""
    check_bundle(bundle)
    return loads(read_bytes(Path(bundle) / "accounting.json"))["planning"]
