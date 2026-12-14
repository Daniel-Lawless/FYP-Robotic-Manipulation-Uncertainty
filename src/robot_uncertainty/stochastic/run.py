"""Stage A, Stage B and development (stage D) execution: every planned execution (attempt)
through R4, one shard per root. A development dataset's plan (devplan.py) defines its own
single stage D (one shared draw of both actions per root, audit roots and predetermined
repeats, no references); it runs through exactly the machinery below, with its technical
halt bound to its schedule (validate.technical_halt) and an implementation preflight before
every dispatch. A run executes one stage (validate.py defines both); Stage B is a separate run
directory, created only from a validated Stage A run whose identities and aggregate it
binds in run.json, with its frozen stage definition (stage.json, hash in run.json). Stage A
evidence is never copied into, imported by or written from a Stage B run, and no run or
report destination may resolve to or beneath the plan or an input run. Before every
dispatch (initial execution and resume) a Stage B run's preflight revalidates the Stage A
binding and the implementation now against the pinned one; run.json's stop policy is
validated strictly (validate.stop_policy_problems) whenever a run is loaded or validated.

Schedule (per root of the stage, in this order, all from the root's canonical R3 snapshot):
  ref/a0, ref/a1                       deterministic references (perturbation None; Stage A
                                       roots in Stage A, the other roots in Stage B)
  r<lo>/a0, r<lo>/a1, ..., r<hi>/a1    stochastic: planned draw r, shared by both actions
                                       (Stage A 0..19; Stage B 20..49 on Stage A roots and
                                       0..49 on the others)
  rep<r>/a1, rep<r>/a0                 reproducibility repeat (selected roots only), reversed
Each execution restores the snapshot inside R4, so its result does not depend on what ran
before it (the repeats check this against different preceding histories).

Durable attempts (layout in validate.py). Before an attempt starts its INFLIGHT.json marker
is written; when it ends, its retained replay and then its attempt file are written once
(fsynced) and the marker is removed. So every attempt is exactly one of:
- committed: attempts/NNN.json exists. It is validated on every resume and never executed
  again, technical failures included (their cause and any partial record are kept);
- interrupted: the marker exists without the attempt. Recovery first validates all committed
  evidence, then moves the marker and any half-written files to interrupted/ with a manifest
  (and interruptions.jsonl). The attempt produced no result; it is executed from the same
  planned draw when the root resumes;
- not started.
A root is complete when COMPLETE.json binds all its attempts. Each root is executed by one
worker at a time, and a run directory by one process at a time (an exclusive lock).

Pre-declared stopping conditions. Stop records are FATAL.json and HALTED.json in the run
directory; FATAL evidence is also kept in the shard (FATAL.json, fatal-evidence/).
FATAL (the run cannot be resumed until the owner investigates):
- any R3/R4 integrity exception (DecisionMismatch, InadmissibleDecision, SnapshotError,
  IncompatibleEnvironment, ReplayError, TypeError) or any unexpected exception;
- a record that is not the planned execution (decision ids, action_id, perturbation binding,
  nominal grasp yaw, implementation_id, scientific identity) or fails to round-trip;
- a reproducibility repeat whose complete records disagree under R4;
- evidence that does not validate, a second commit of an attempt, a worker process failure.
HALT (HALTED.json):
- more committed technical failures than the run's stop_conditions.technical_halt, which is
  TECHNICAL_HALT[stage]: 1% of the stage's executions, rounded down (22 of Stage A's 2,202;
  117 of Stage B's 11,706). This is the operational halt; the < 0.5% technical rate is a
  separate review criterion of the analysis. The count is of canonical markers of committed
  technical attempts (temporary files excluded), and recovery recomputes it from the
  validated committed attempts and halts again before any dispatch, so neither an
  interruption between the crossing commit and the halt's publication nor deleting
  HALTED.json resumes a run above the threshold (there is no override);
- free disk space below MIN_FREE_BYTES (resumable once space is freed and HALTED.json is
  removed after review).
The stop takes effect when its record is published. Workers check the stop records and free
disk space before every attempt; after every technical commit a worker counts the committed
markers and publishes HALTED.json before it checks again. The main process checks before
dispatching every root and keeps at most `workers` roots outstanding. After publication no
attempt starts; attempts already executing finish and are committed (results kept), so at
most workers - 1 attempts commit after publication (2 with three workers). Attempts other
workers commit between the crossing commit and its publication (one marker write and one
directory listing) are not bounded by that figure, but each worker commits at most one
technical attempt once the count exceeds the threshold, so a technical halt leaves at most
threshold + workers technical failures (25 in Stage A and 120 in Stage B with three).
Ownership. The coordinator holds LOCK exclusively for its lifetime and, before recovery,
takes WORKERS.lock exclusively (refusing if any worker holds it) and publishes OWNER.json
with its invocation. A worker holds WORKERS.lock shared for the whole of a task and executes
only if OWNER.json names its own invocation (checked while holding the lock), so workers
surviving a killed coordinator block recovery until they end, and a worker of a superseded
coordinator that starts late writes nothing.
A worker process that dies loses only its in-flight attempt (recovered as interrupted).
A stopped run is never aggregated or analysed as a complete experiment.
Technical failures (ExecutionFailed, IncompleteTrace) are recorded with their typed cause and
partial record, never labelled, never retried and never replaced by another draw.
"""

from __future__ import annotations

import concurrent.futures as cf
import fcntl
import json
import multiprocessing
import os
import resource
import shutil
import sys
import time
import traceback
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

from robot_uncertainty.dataset.files import list_files
from robot_uncertainty.sim import decision, primitives, replay
from robot_uncertainty.sim.actions import GraspAction
from robot_uncertainty.stochastic import devplan, diagnostics, validate
from robot_uncertainty.stochastic import plan as planning
from robot_uncertainty.stochastic.validate import (  # noqa: F401  (re-exported)
    ANOMALY_CAP,
    MIN_FREE_BYTES,
    RETAINED_ANOMALIES,
    RUN_VERSION,
    TECHNICAL_HALT,
    EvidenceError,
    RunError,
    digest,
    root_units,
    schedule,
)

STAGES = validate.STAGES
STAGE_FILE = "stage.json"
FROZEN_STAGES = ("B", *validate.FORMAL_STAGES)  # defined apart from the plan's own stage
MODES = ("scientific", "diagnostic")
FATAL_TYPES = (
    decision.DecisionMismatch,
    decision.InadmissibleDecision,
    decision.SnapshotError,
    decision.IncompatibleEnvironment,
    replay.ReplayError,
    TypeError,
)
TECHNICAL_TYPES = (replay.ExecutionFailed, replay.IncompleteTrace)


class _Fatal(Exception):
    def __init__(self, message: str, payload: bytes | None = None):
        super().__init__(message)
        self.payload = payload


# --- durable files ----------------------------------------------------------------------------


def _write_new(path: Path, data: bytes) -> None:
    """Write a file once: fsynced temporary file, then a hard link that fails if the name
    exists (no attempt, replay or completion is ever overwritten)."""
    tmp = path.parent / f".{path.name}.tmp-{os.getpid()}-{time.time_ns()}"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(tmp, path)
    except FileExistsError as error:
        raise _Fatal(f"{path} already exists (duplicate commit)") from error
    finally:
        os.unlink(tmp)
    validate.fsync_dir(path.parent)


def _write_replace(path: Path, data: bytes) -> None:
    tmp = path.parent / f".{path.name}.tmp-{os.getpid()}-{time.time_ns()}"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    validate.fsync_dir(path.parent)


def _create_once(path: Path, value: dict) -> bool:
    """Create a stop record if none exists; True if this call created it."""
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        return False
    with os.fdopen(fd, "wb") as f:
        f.write(planning.canonical_json(value))
        f.flush()
        os.fsync(f.fileno())
    validate.fsync_dir(path.parent)
    return True


def free_bytes(path: Path) -> int:
    return shutil.disk_usage(path).free


def stop_reason(run_dir: Path) -> str | None:
    """The stop record in force, creating HALTED.json first if free disk space is low."""
    run_dir = Path(run_dir)
    for name in ("FATAL.json", "HALTED.json"):
        if (run_dir / name).exists():
            return name
    free = free_bytes(run_dir)
    if free < MIN_FREE_BYTES:
        _create_once(
            run_dir / "HALTED.json",
            {
                "reason": "free disk space below minimum",
                "free_bytes": free,
                "min_free_bytes": MIN_FREE_BYTES,
                "time": time.time(),
            },
        )
        return "HALTED.json"
    return None


def technical_marker(run_dir: Path, unit_id: str) -> Path:
    return Path(run_dir) / "technical" / unit_id.replace("/", "__")


def technical_count(run_dir: Path) -> int:
    """Committed technical markers; temporary files (leading '.') are not markers."""
    folder = Path(run_dir) / "technical"
    return sum(not n.startswith(".") for n in os.listdir(folder)) if folder.is_dir() else 0


def technical_limit(run_dir: Path, run: dict) -> int:
    """The run's threshold on unapproved committed technical failures."""
    return run["stop_conditions"]["technical_halt"]


def approved(run_dir: Path, run: dict, plan: dict, index=None) -> list[str]:
    """The owner-approved technical failures of a formal run (validated by identity; none may
    leave a required repeat comparison unavailable)."""
    if run.get("stage") not in validate.FORMAL_STAGES:
        return []
    if not (Path(run_dir) / validate.APPROVALS).is_dir():
        return []  # nothing approved: no scan of every root's required comparisons
    return sorted(validate.approved_technical(run_dir, run, validate.required_units(plan, index)))


def unapproved_count(run_dir: Path, approved_units) -> int:
    """Committed technical failures the owner has not approved (by unit identity)."""
    return len(validate.technical_markers(run_dir) - set(approved_units))


def _technical_halt(run_dir: Path, n: int, unit_id: str | None, limit: int) -> None:
    if n > limit:
        _create_once(
            Path(run_dir) / "HALTED.json",
            {
                "reason": f"{n} technical failures > {limit}",
                "unit_id": unit_id,
                "time": time.time(),
            },
        )


# --- the worker -------------------------------------------------------------------------------

_W: dict = {"started": time.time(), "plan": None, "env": None, "count": None, "shards": 0}


def _plan(task: dict) -> dict:
    """The plan as the run's stage sees it, each file checked against the run's hash."""
    key = (task["plan_sha256"], task["stage_sha256"])
    if _W["plan"] is None or _W["plan"][1] != key:
        plan, sha = planning.load_plan(Path(task["plan_dir"]))
        if sha != task["plan_sha256"]:
            raise _Fatal(f"the plan changed: {sha} is not the run's {task['plan_sha256']}")
        if task["stage_sha256"] is not None:
            data = Path(task["stage_file"]).read_bytes()
            if planning.sha256_bytes(data) != task["stage_sha256"]:
                raise _Fatal("the stage definition is not the run's")
            plan = validate.stage_view(plan, json.loads(data))
        _W["plan"] = (plan, key, validate.stage_index(plan))  # indexed once per plan view
    return _W["plan"][0]


def env_limits(env) -> dict:
    robot = env.robots[0]
    model = env.sim.model._model
    joints = [model.joint(j).id for j in robot.robot_joints]
    actuators = list(robot._ref_arm_joint_actuator_indexes)
    grip = primitives.grip_geoms(env)
    return {
        "arm_qpos": [int(i) for i in robot._ref_joint_pos_indexes],
        "joint_lo": [float(model.jnt_range[j][0]) for j in joints],
        "joint_hi": [float(model.jnt_range[j][1]) for j in joints],
        "arm_actuators": [int(i) for i in actuators],
        "ctrl_lo": [float(model.actuator_ctrlrange[a][0]) for a in actuators],
        "ctrl_hi": [float(model.actuator_ctrlrange[a][1]) for a in actuators],
        # Geoms for the held criterion's reconstruction (primitives.grip_geoms, the
        # primitive's own source), and every block's contact geoms.
        "grip_left": sorted(grip.left),
        "grip_right": sorted(grip.right),
        "grip_robot": sorted(grip.robot),
        "block_geoms": {
            name: sorted(int(model.geom(g).id) for g in obj.contact_geoms)
            for name, obj in env.blocks.items()
        },
    }


def _env(root: dict):
    """One env per worker, rebuilt only when the distractor count changes."""
    built = 0.0
    if _W["env"] is None or _W["count"] != root["count"]:
        if _W["env"] is not None:
            _W["env"].close()
            _W["env"] = None
        t0 = time.perf_counter()
        _W["env"] = planning.make_env(root["count"], root["layout"])
        _W["count"] = root["count"]
        _W["limits"] = env_limits(_W["env"])
        built = time.perf_counter() - t0
    return _W["env"], _W["limits"], built


def _run_one(env, snapshot, action, evaluation, perturbation):
    record = technical = fatal = None
    try:
        record = replay.execute_from_snapshot(env, snapshot, action, evaluation, perturbation)
    except TECHNICAL_TYPES as error:
        technical, record = error, error.record
    except FATAL_TYPES as error:
        fatal = error
    return record, technical, fatal


def make_task(
    run_dir: Path,
    run: dict,
    plan: dict,
    root_id: str,
    committed: list[dict],
    invocation: str,
    index: validate.StageIndex | None = None,
    *,
    technical_approved: list[str] | None = None,
) -> dict:
    """technical_approved: the run's validated approvals (approved()), as _execute computes
    them once per invocation; None validates them here. An empty list is a collection."""
    idx = validate._index(plan, index)
    root = idx.by_id[root_id]
    return {
        "plan_dir": run["plan_dir"],
        "plan_sha256": run["plan_sha256"],
        "run_dir": str(run_dir),
        "run_id": run["run_id"],
        "root_id": root_id,
        "units_sha256": digest(root_units(plan, root, idx)),
        "committed": len(committed),
        "committed_sha256": digest(committed),
        "implementation_id": run["implementation_id"],
        "mode": run["mode"],
        "invocation": invocation,
        "stage_file": str(Path(run_dir) / STAGE_FILE)
        if run.get("stage") in FROZEN_STAGES
        else None,
        "stage_sha256": run.get("stage_definition_sha256"),
        "technical_halt": technical_limit(run_dir, run),
        "technical_approved": approved(run_dir, run, plan, idx)
        if technical_approved is None
        else list(technical_approved),
        "formal": run.get("stage") in validate.FORMAL_STAGES,
    }


def execute_shard(task: dict) -> dict:
    """Execute a root's remaining attempts. Never raises: returns complete, stopped (at an
    attempt boundary) or fatal (its evidence preserved and FATAL.json created)."""
    started = time.time()
    current: dict = {"unit": None}
    try:
        owner = _join(task)
    except RunError as error:
        return {
            "status": "stale",
            "root_id": task["root_id"],
            "error": str(error),
            "worker": _worker_stats(started),
        }
    try:
        out = _execute_shard(task, current)
    except Exception as error:
        payload = error.payload if isinstance(error, _Fatal) else None
        message = str(error) if isinstance(error, _Fatal) else f"{type(error).__name__}: {error}"
        out = {
            "status": "fatal",
            "root_id": task["root_id"],
            "error": message,
            "unit_id": None if current["unit"] is None else current["unit"]["unit_id"],
        }
        try:
            _preserve_fatal(task, current["unit"], message, traceback.format_exc(), payload)
        except Exception as again:  # the main process records FATAL.json in any case
            out["preservation_error"] = f"{type(again).__name__}: {again}"
    finally:
        owner.close()  # releases the shared WORKERS.lock
    out["worker"] = _worker_stats(started)
    return out


def _join(task: dict):
    """Hold WORKERS.lock shared, and proceed only for the coordinator that owns the run."""
    run_dir = Path(task["run_dir"])
    f = open(run_dir / "WORKERS.lock", "a")
    fcntl.flock(f, fcntl.LOCK_SH)
    try:
        owner = json.loads((run_dir / "OWNER.json").read_bytes())["invocation"]
    except (OSError, ValueError, KeyError):
        owner = None
    if owner != task["invocation"]:
        f.close()
        raise RunError(f"the run is owned by {owner}, not this task's {task['invocation']}")
    return f


def take_ownership(run_dir: Path, invocation: str) -> None:
    """Refuse while any worker holds WORKERS.lock; otherwise publish OWNER.json."""
    run_dir = Path(run_dir)
    f = open(run_dir / "WORKERS.lock", "a")
    try:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RunError(
                "workers of an earlier coordinator still hold the run; recover after they end"
            ) from error
        _write_replace(
            run_dir / "OWNER.json",
            planning.canonical_json(
                {"invocation": invocation, "pid": os.getpid(), "time": time.time()}
            ),
        )
    finally:
        f.close()


def _preserve_fatal(task, unit, message, trace, payload) -> None:
    run_dir = Path(task["run_dir"])
    d = validate.shard_dir(run_dir, task["root_id"])
    d.mkdir(parents=True, exist_ok=True)
    evidence = {
        "root_id": task["root_id"],
        "unit_id": None if unit is None else unit["unit_id"],
        "error": message,
        "traceback": trace,
        "invocation": task["invocation"],
        "pid": os.getpid(),
        "time": time.time(),
        "record_file": None,
    }
    if payload is not None:
        (d / "fatal-evidence").mkdir(exist_ok=True)
        name = f"fatal-evidence/{time.time_ns()}.replay"
        _write_new(d / name, payload)
        evidence["record_file"] = name
    if not _create_once(d / "FATAL.json", evidence):
        _write_new(d / f"FATAL-{time.time_ns()}.json", planning.canonical_json(evidence))
    _create_once(run_dir / "FATAL.json", {k: v for k, v in evidence.items() if k != "traceback"})


def _worker_stats(started: float) -> dict:
    return {
        "pid": os.getpid(),
        "process_started": _W["started"],
        "shard_started": started,
        "shard_finished": time.time(),
        "max_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "shards_done_in_process": _W["shards"],
    }


def _prepare(task: dict) -> dict:
    """The root's frozen inputs, each checked against the plan; the env for its count."""
    plan = _plan(task)
    idx = _W["plan"][2]
    spec = idx.spec
    root = idx.by_id[task["root_id"]]
    units = root_units(plan, root, idx)
    if digest(units) != task["units_sha256"]:
        raise _Fatal(f"{root['root_id']}: the unit schedule is not the run's")
    payload = (Path(task["plan_dir"]) / root["snapshot"]["file"]).read_bytes()
    if planning.sha256_bytes(payload) != root["snapshot"]["sha256"]:
        raise _Fatal(f"{root['root_id']}: snapshot bytes are not the plan's")
    snapshot = decision.decode_snapshot(payload)
    env, limits, built = _env(root)
    evaluation = replay.make_evaluation()
    if evaluation.evaluation_id != plan["evaluation_id"]:
        raise _Fatal("the evaluation is not the plan's")
    actions = {}
    for a in root["actions"]:
        spec_a = replay.make_action_spec(
            target=planning.TARGET,
            grasp=GraspAction(planning.TARGET, a["closing_heading"]),
            params=planning.PLACE_PARAMS,
        )
        if spec_a.action_id != a["action_id"]:
            raise _Fatal(f"{root['root_id']} a{a['slot']}: action_id is not the plan's")
        actions[a["slot"]] = (spec_a, a)
    return {
        "plan": plan,
        "spec": spec,
        "root": root,
        "units": units,
        "snapshot": snapshot,
        "env": env,
        "limits": limits,
        "evaluation": evaluation,
        "actions": actions,
        "env_build_seconds": built,
    }


def _execute_shard(task: dict, current: dict) -> dict:
    ctx = _prepare(task)
    units, rid = ctx["units"], task["root_id"]
    run_dir = Path(task["run_dir"])
    d = validate.shard_dir(run_dir, rid)
    (d / "attempts").mkdir(parents=True, exist_ok=True)
    (d / "replays").mkdir(exist_ok=True)
    if (d / "INFLIGHT.json").exists():
        raise _Fatal(f"{rid}: an in-flight attempt was not recovered")
    attempts = validate.read_attempts(d, units)
    summaries = [a["summary"] for a in attempts]
    if len(attempts) != task["committed"] or digest(summaries) != task["committed_sha256"]:
        raise _Fatal(f"{rid}: committed attempts changed after recovery")
    counts: Counter = Counter()
    for u, s in zip(units, summaries, strict=False):
        validate.expected_reasons(u, s, counts)
    executed = 0
    for unit in units[len(attempts) :]:
        reason = stop_reason(run_dir)
        if reason:
            return {
                "status": "stopped",
                "reason": reason,
                "root_id": rid,
                "committed": len(summaries),
                "executed": executed,
            }
        current["unit"] = unit
        _write_replace(
            d / "INFLIGHT.json",
            planning.canonical_json(
                {
                    "index": unit["index"],
                    "unit_id": unit["unit_id"],
                    "pid": os.getpid(),
                    "invocation": task["invocation"],
                    "started": time.time(),
                }
            ),
        )
        started = time.time()
        s, record, payload, timing = _attempt(task, ctx, unit)
        reasons = validate.expected_reasons(unit, s, counts)
        s["retained"] = (
            {"file": validate.replay_file(unit), "reasons": reasons} if reasons else None
        )
        if unit["kind"] == "repeat":
            s["repeat"] = _resolve_repeat(d, units, summaries, unit, s, record)
            if s["repeat"]["resolution"] == "disagree":
                raise _Fatal(
                    f"{unit['unit_id']}: the repeat does not reproduce its original "
                    f"({s['repeat']['reasons']})",
                    payload,
                )
        _commit_attempt(d, unit, s, payload, timing, task, started)
        summaries.append(s)
        executed += 1
        current["unit"] = None
        if s["status"] == "technical":
            marker = technical_marker(run_dir, unit["unit_id"])
            marker.parent.mkdir(exist_ok=True)
            _write_new(marker, b"")
            _technical_halt(
                run_dir,
                unapproved_count(run_dir, task["technical_approved"]),
                unit["unit_id"],
                task["technical_halt"],
            )
            if task["formal"] and validate.in_required_comparison(units, unit):
                raise _Fatal(  # protocol 31.3: not a missing label the owner can approve
                    f"{unit['unit_id']}: a committed technical failure leaves a required "
                    "repeat comparison unavailable; scientific collection is suspended"
                )
    if not (d / "COMPLETE.json").exists():
        attempts = validate.read_attempts(d, units)
        run = {"plan_sha256": task["plan_sha256"], "run_id": task["run_id"]}
        _write_new(
            d / "COMPLETE.json",
            planning.canonical_json(validate.complete_content(run, rid, units, attempts)),
        )
    _W["shards"] += 1
    return {
        "status": "complete",
        "root_id": rid,
        "executed": executed,
        "units": len(units),
        "env_build_seconds": ctx["env_build_seconds"],
    }


def _resolve_repeat(d, units, summaries, unit, s, record) -> dict:
    """Resolve against the original's durable evidence (its retained record)."""
    i = validate.original_index(units, unit)
    first = summaries[i]
    first_record = None
    if first.get("retained"):
        first_record = validate.decode((d / first["retained"]["file"]).read_bytes())
    return validate.repeat_resolution((first, first_record), (s, record))


def _commit_attempt(d, unit, s, payload, timing, task, started) -> None:
    ref = None
    if s["retained"] is not None:
        if payload is None:
            raise _Fatal(f"{unit['unit_id']}: a required replay has no record")
        _write_new(d / s["retained"]["file"], payload)
        ref = {"file": s["retained"]["file"], "sha256": planning.sha256_bytes(payload)}
    attempt = {
        "index": unit["index"],
        "unit_id": unit["unit_id"],
        "summary": s,
        "replay": ref,
        "timing": timing,
        "executed": {
            "pid": os.getpid(),
            "invocation": task["invocation"],
            "started": started,
            "finished": time.time(),
        },
    }
    _write_new(validate.attempt_path(d, unit["index"]), planning.canonical_json(attempt))
    os.unlink(d / "INFLIGHT.json")
    validate.fsync_dir(d)


def _base_summary(unit: dict) -> dict:
    return {k: unit[k] for k in validate.unit_fields(unit)}


def _attempt(task, ctx, unit) -> tuple[dict, object, bytes | None, dict]:
    """Execute one planned attempt: (summary without retention, record, encoded record,
    timing). Raises _Fatal when the execution is not the planned one."""
    slot = unit["slot"]
    action, planned_action = ctx["actions"][slot]
    perturbation = None
    if unit["kind"] != "reference":
        planned = ctx["root"]["perturbations"][unit["rollout"]]
        key_spec, key_root = validate.seed_source(ctx["spec"], ctx["root"])
        perturbation = planning.draw(key_spec, key_root, unit["rollout"])
        if not (
            perturbation.perturbation_id == unit["perturbation_id"]
            and perturbation.perturbation_id == planned["perturbation_id"]
            and (perturbation.dx, perturbation.dy, perturbation.dyaw)
            == (planned["dx"], planned["dy"], planned["dyaw"])
        ):
            raise _Fatal(f"{unit['unit_id']}: the perturbation is not the planned draw")
    t0 = time.perf_counter()
    record, technical, fatal = _run_one(
        ctx["env"], ctx["snapshot"], action, ctx["evaluation"], perturbation
    )
    seconds = time.perf_counter() - t0
    if fatal is not None:
        raise _Fatal(f"{unit['unit_id']}: {type(fatal).__name__}: {fatal}")
    s = _base_summary(unit)
    payload = None
    if record is None:
        s.update(
            status="technical",
            y=None,
            technical_cause=type(technical).__name__,
            error=str(technical),
            record_id=None,
            has_record=False,
        )
    else:
        payload = replay.encode_replay(record)
        _check_record(
            task, unit, ctx["snapshot"], planned_action, perturbation, record, technical, payload
        )
        if replay.decode_replay(payload).record_id != record.record_id:
            raise _Fatal(f"{unit['unit_id']}: the record does not round-trip its encoding", payload)
        counters = dict(record.trace.counters)
        s.update(
            record_id=record.record_id,
            identity_id=record.identity.identity_id,
            implementation_id=record.identity.implementation_id,
            identity_status=record.identity.status,
            has_record=True,
            trace_counters={
                k: counters[k] for k in ("untracked_physics", "mujoco_warnings", "discontinuities")
            },
            trace_errors=list(record.trace.errors),
        )
        if technical is not None:
            s.update(
                status="technical",
                y=None,
                technical_cause=type(technical).__name__,
                error=str(technical),
                anomalies=["technical"],
            )
        else:
            s.update(outcome_id=record.outcome.outcome_id, final_state_id=record.final_state_id)
            s.update(diagnostics.summarize(record, ctx["limits"]))
    timing = {
        "unit_id": unit["unit_id"],
        "seconds": seconds,
        "record_bytes": None if payload is None else len(payload),
        "identity_seconds": None
        if record is None
        else dict(record.metadata).get("identity_seconds"),
    }
    return s, record, payload, timing


def _check_record(
    task, unit, snapshot, planned_action, perturbation, record, technical, payload
) -> None:
    """The record is the planned execution, or the run stops (FATAL)."""
    problems = []
    if (record.snapshot_id, record.state_id, record.compatibility_id) != (
        snapshot.snapshot_id,
        snapshot.state_id,
        snapshot.compatibility_id,
    ):
        problems.append("decision ids")
    if record.action.action_id != planned_action["action_id"]:
        problems.append("action_id")
    expected = None if perturbation is None else perturbation.perturbation_id
    found = None if record.perturbation is None else record.perturbation.perturbation_id
    if expected != found:
        problems.append("perturbation binding")
    if record.identity.implementation_id != task["implementation_id"]:
        problems.append("implementation_id is not the run's")
    if task["mode"] == "scientific" and record.identity.status != "clean":
        problems.append(f"identity status {record.identity.status} in a scientific run")
    if technical is None and validate._bits(record.outcome.nominal_grasp_yaw) != validate._bits(
        planned_action["executed_heading"]
    ):
        problems.append("nominal grasp yaw is not the planned heading")
    if problems:
        raise _Fatal(
            f"{unit['unit_id']}: the record is not the planned execution: {problems}", payload
        )


# --- the run (main process) -------------------------------------------------------------------


def _write_once(path: Path, value) -> None:
    if path.exists():
        raise RunError(f"{path} exists")
    path.write_bytes(planning.canonical_json(value))


def _log(run_dir: Path, message: str) -> None:
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {message}"
    print(line, flush=True)
    with open(run_dir / "run.log", "a") as f:
        f.write(line + "\n")


def verify_any_plan(plan_dir: Path) -> tuple[dict, str]:
    """Verify a frozen plan of any kind: the stochastic master plan (plan.verify_plan), a
    development dataset's (devplan.verify_plan) or a formal evaluation's
    (formal.population.verify_plan)."""
    plan, _ = planning.load_plan(Path(plan_dir))
    if plan.get("plan_kind") == "formal_evaluation":
        from robot_uncertainty.formal import population

        return population.verify_plan(Path(plan_dir))
    if devplan.is_dev_plan(plan):
        return devplan.verify_plan(Path(plan_dir), log=lambda m: None)
    return planning.verify_plan(Path(plan_dir), log=lambda m: None)


@dataclass(frozen=True)
class VerifiedPlan:
    """A plan directory completely verified (verify_any_plan) earlier in this invocation:
    the resolved directory, the plan's sha256 and the sha256 of every file it held,
    fingerprinted before and after the verification. Passed explicitly from one step of an
    invocation to the next (create -> execute -> aggregate); never stored or shared."""

    plan_dir: str
    plan_sha256: str
    files: tuple


def plan_fingerprint(plan_dir: Path) -> tuple | None:
    """((relative path, sha256), ...) of every file of a real plan directory, or None when
    the directory is missing, a symlink, or holds a symlink or special file (never reused)."""
    plan_dir = Path(plan_dir)
    if os.path.islink(plan_dir) or not plan_dir.is_dir():
        return None
    files, problems = list_files(plan_dir)
    if problems:
        return None
    return tuple((f, planning.sha256_bytes((plan_dir / f).read_bytes())) for f in files)


def _verify(plan_dir: Path) -> tuple[dict, str, VerifiedPlan | None]:
    """Full verification, and a VerifiedPlan when the files did not change meanwhile."""
    plan_dir = Path(plan_dir).resolve()
    before = plan_fingerprint(plan_dir)
    plan, sha = verify_any_plan(plan_dir)
    after = plan_fingerprint(plan_dir)
    ok = before is not None and before == after
    return plan, sha, VerifiedPlan(str(plan_dir), sha, after) if ok else None


def verified_plan(
    plan_dir: Path, verified: VerifiedPlan | None
) -> tuple[dict, str, VerifiedPlan | None]:
    """(plan, plan_sha256, VerifiedPlan): the plan of a directory this invocation already
    verified completely, when every file is still byte for byte the verified one (the
    derivation checks are functions of those bytes and of this process's code); the plan
    is parsed again from its verified bytes. Otherwise (another directory, changed, added,
    removed or linked files, a changed plan.json) the complete verification runs again."""
    resolved = Path(plan_dir).resolve()
    if (
        verified is not None
        and verified.plan_dir == str(resolved)
        and plan_fingerprint(resolved) == verified.files
    ):
        plan, sha = planning.load_plan(resolved)
        if sha == verified.plan_sha256:
            return plan, sha, verified
    return _verify(resolved)


def create_run(
    plan_dir: Path,
    run_dir: Path,
    mode: str,
    workers: int,
    stage: str = "A",
    stage_a_run: Path | None = None,
    prerequisite: Path | None = None,
    formal_inputs: dict | None = None,
) -> dict:
    """create_run_verified without the VerifiedPlan."""
    return create_run_verified(
        plan_dir, run_dir, mode, workers, stage, stage_a_run, prerequisite, formal_inputs
    )[0]


def create_run_verified(
    plan_dir: Path,
    run_dir: Path,
    mode: str,
    workers: int,
    stage: str = "A",
    stage_a_run: Path | None = None,
    prerequisite: Path | None = None,
    formal_inputs: dict | None = None,
) -> tuple[dict, VerifiedPlan | None]:
    """(run, the VerifiedPlan execute may reuse in the same invocation). Verify the plan,
    check the implementation and create the run directory. Stage B also validates the
    Stage A run completely (shards, records, aggregate), checks the physical contract
    against its retained identities, and freezes the Stage B definition before any
    execution. The formal stages (C, R, K) follow formal.execution's order: prerequisite is
    the frozen calibration package for R and the complete Stage R run for K; formal_inputs
    holds the physical compatibility record and (R) the accepted calibration freeze digest."""
    if mode not in MODES:
        raise RunError(f"mode must be one of {MODES}")
    if stage not in STAGES or (stage == "B") != (stage_a_run is not None):
        raise RunError("stage must be A, D, or B with the validated Stage A run it extends")
    formal = stage in validate.FORMAL_STAGES
    if (prerequisite is not None or formal_inputs) and not formal:
        raise RunError("only a formal stage takes a prerequisite")
    plan_dir = Path(plan_dir).resolve()
    inputs = {"frozen plan": plan_dir}
    if stage_a_run is not None:
        inputs["Stage A run"] = Path(stage_a_run)
    if prerequisite is not None:
        inputs["prerequisite"] = Path(prerequisite)
    run_dir = validate.outside_inputs(run_dir, inputs)  # before anything is written
    if run_dir.exists() and any(run_dir.iterdir()):
        raise RunError(f"{run_dir} exists and is not empty: resume it instead")
    plan, plan_sha, verified = _verify(plan_dir)
    if devplan.is_dev_plan(plan) != (stage == "D"):
        raise RunError("a development plan executes as stage D, and stage D only one")
    if (plan.get("plan_kind") == "formal_evaluation") != formal:
        raise RunError("a formal plan executes as stages C, R and K, and they only one")
    compat = plan["roots"][0]["snapshot"]["compatibility_id"]
    identity = replay.execution_identity(compat)
    bound = {}
    if stage == "B":
        definition, bound = _bind_stage_a(Path(stage_a_run).resolve(), plan, plan_sha, identity)
        validate.outside_inputs(run_dir, {"Stage A run's plan": bound["stage_a_plan_dir"]})
        del bound["stage_a_plan_dir"]
        if mode == "scientific" and not bound["compatibility"]["compatible"]:
            raise RunError(
                f"a scientific Stage B is refused: the physical contract differs from Stage "
                f"A's: {bound['compatibility']['problems']}"
            )
        plan = validate.stage_view(plan, definition)
    if formal:
        from robot_uncertainty.formal import execution

        bound = execution.bind(
            stage, plan, plan_sha, prerequisite, mode, run_dir, identity, verified, formal_inputs
        )
        plan = validate.stage_view(plan, validate.derived_stage(plan, stage))
    idx = validate.stage_index(plan)
    units = schedule(plan, idx)
    threads = {k: os.environ.get(k) for k in replay.THREAD_VARIABLES}
    if mode == "scientific":
        problems = []
        if identity.status != "clean":
            problems.append(
                f"implementation identity is {identity.status}: {list(identity.problems)}"
            )
        if any(v != "1" for v in threads.values()):
            problems.append(f"thread variables must all be 1: {threads}")
        studies = {"A": planning.STUDY.study, "B": planning.STUDY.study}
        studies["D"] = devplan.M3_DEV.study
        if formal:
            from robot_uncertainty.formal import config

            studies[stage] = config.FORMAL.study
        if plan["spec"]["study"] != studies[stage]:
            problems.append("a scientific run executes the study plan only")
        if problems:
            raise RunError(f"a scientific run is refused: {problems}")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "shards").mkdir()
    if stage in FROZEN_STAGES:  # frozen before any execution; bound by hash in run.json
        _write_once(run_dir / STAGE_FILE, plan["stage"])
        os.chmod(run_dir / STAGE_FILE, 0o444)
        bound["stage_definition_sha256"] = planning.sha256_bytes(
            (run_dir / STAGE_FILE).read_bytes()
        )
    run = {
        "run_version": RUN_VERSION,
        "stage": stage,
        "mode": mode,
        "plan_dir": str(plan_dir),
        "plan_sha256": plan_sha,
        "study": plan["spec"]["study"],
        "schedule_sha256": digest(units),
        "units": len(units),
        "roots": [r["root_id"] for r in idx.roots],
        "implementation_id": identity.implementation_id,
        "identity_status_at_start": identity.status,
        "git_commit_at_start": identity.git_commit,
        "threads": threads,
        "python": sys.version.split()[0],
        "stop_conditions": {
            "technical_halt": validate.technical_halt(stage, len(units)),
            "min_free_bytes": MIN_FREE_BYTES,
        },
        "retention": {"anomalies": list(RETAINED_ANOMALIES), "cap": ANOMALY_CAP},
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        **bound,
    }
    if formal:  # the run's binding, reproduced on every reopening (execution.check_binding)
        run["binding_sha256"] = binding_digest(run)
        # One-second creation times do not separate two runs of one plan and stage, so a formal
        # run's id also takes a nonce: an approval or a Stage K names exactly one run.
        run["instance"] = os.urandom(16).hex()
    run["run_id"] = run_identity(run)
    _write_once(run_dir / "run.json", run)
    _log(
        run_dir,
        f"created run {run['run_id'][:12]} ({mode}): {len(units)} executions, "
        f"{len(run['roots'])} roots, plan {plan_sha[:12]}",
    )
    return run, verified


def load_run(run_dir: Path) -> tuple[dict, dict]:
    """The run and its plan, verified to belong together (the plan verified completely)."""
    run, plan, _ = load_run_verified(run_dir)
    return run, plan


def load_run_verified(
    run_dir: Path, verified: VerifiedPlan | None = None
) -> tuple[dict, dict, VerifiedPlan | None]:
    """load_run, reusing a VerifiedPlan of this invocation when the plan directory is
    still byte for byte the verified one (verified_plan); every other check runs."""
    run_dir = Path(run_dir).resolve()
    run = json.loads((run_dir / "run.json").read_bytes())
    if run.get("run_version") != RUN_VERSION:
        raise RunError(f"run_version {run.get('run_version')} is not {RUN_VERSION}")
    policy = validate.stop_policy_problems(run)
    if policy:
        raise RunError(f"the run's stop policy does not validate: {policy}")
    plan, plan_sha, verified = verified_plan(Path(run["plan_dir"]), verified)
    if plan_sha != run["plan_sha256"]:
        raise RunError(f"the plan {plan_sha[:12]} is not the run's {run['plan_sha256'][:12]}")
    if run.get("stage") in FROZEN_STAGES:
        data = (run_dir / STAGE_FILE).read_bytes()
        if planning.sha256_bytes(data) != run["stage_definition_sha256"]:
            raise RunError(f"stage.json is not the run's frozen Stage {run['stage']} definition")
        if json.loads(data) != validate.derived_stage(plan, run["stage"]):
            raise RunError(f"stage.json is not the plan's Stage {run['stage']}")
        plan = validate.stage_view(plan, json.loads(data))
    if validate.stage_definition(plan)["stage"] != run.get("stage"):
        raise RunError(f"the plan's stage is not the run's stage {run.get('stage')!r}")
    units = schedule(plan)
    if digest(units) != run["schedule_sha256"]:
        raise RunError("the schedule is not the run's")
    if run.get("stage") in validate.FORMAL_STAGES:
        from robot_uncertainty.formal import execution

        roots = [r["root_id"] for r in validate.stage_index(plan).roots]
        if run.get("units") != len(units) or run.get("roots") != roots:
            raise RunError("run.json does not describe the plan's stage")
        execution.check_binding(run, plan)
    return run, plan, verified


def run_identity(run: dict) -> str:
    """The run id, from the fields it is made of (reconstructed on every formal reopening). The
    instance nonce enters only when recorded: the earlier runs' ids are unchanged."""
    fields = ("plan_sha256", "schedule_sha256", "stage", "mode", "created")
    if "instance" in run:
        fields += ("instance",)
    return digest({k: run.get(k) for k in fields})


BINDING_FIELDS = (
    "stage", "mode", "plan_sha256", "study", "schedule_sha256", "units", "roots",
    "implementation_id", "identity_status_at_start", "stop_conditions", "formal",
    "stage_definition_sha256",
)  # fmt: skip


def binding_digest(run: dict) -> str:
    """The digest of everything a formal run is bound to (not its creation time or host)."""
    return digest({k: run.get(k) for k in BINDING_FIELDS})


def _bind_stage_a(a_dir: Path, plan: dict, plan_sha: str, identity) -> tuple[dict, dict]:
    """(the Stage B definition, run.json fields binding the validated Stage A run). Stage
    A is only read."""
    a_run, a_plan = load_run(a_dir)
    if a_run.get("stage") != "A" or a_run["plan_sha256"] != plan_sha:
        raise RunError(f"{a_dir} is not a Stage A run of this plan")
    va = validate.validate_aggregate(a_dir, a_run, a_plan)
    return validate.stage_b_definition(plan), {
        "stage_a_plan_dir": a_run["plan_dir"],
        "stage_a_run_dir": str(a_dir),
        "stage_a": validate.stage_a_binding(a_dir, a_run, va),
        "compatibility": validate.contract_compatibility(va["identities"], [identity]),
    }


def recover(run_dir: Path, run: dict, plan: dict, index: validate.StageIndex | None = None) -> dict:
    """Validate every root's committed evidence first; only then preserve interrupted
    attempts (moved to interrupted/ with a manifest) and decide what remains. Stop records,
    invalid evidence and unexplained files refuse the run."""
    run_dir = Path(run_dir)
    stops = validate.stop_records(run_dir)
    if stops:
        raise RunError(
            f"the run stopped ({[n for n, _ in stops]}); review before resuming: "
            f"{stops[0][1][:500]}"
        )
    known = set(run["roots"])
    for p in sorted((run_dir / "shards").iterdir()):
        if p.name not in known:
            raise RunError(f"unexpected shard evidence {p.name}")
    idx = validate._index(plan, index)
    found = {}
    for rid in run["roots"]:
        if validate.shard_dir(run_dir, rid).exists():
            found[rid] = validate.validate_root(run_dir, run, plan, rid, partial=True, index=idx)
    for rid, v in found.items():  # every committed attempt is valid; now classify the rest
        n = len(v["summaries"])
        inflight = v["inflight"]
        if inflight is not None and inflight.get("index", -1) > n:
            raise RunError(f"{rid}: in-flight marker {inflight} is beyond the committed attempts")
        expected = None if n >= len(v["units"]) else validate.replay_file(v["units"][n])
        stray = [f for f in v["unreferenced"] if f != expected or inflight is None]
        if stray:
            raise RunError(f"{rid}: unexplained replay evidence {stray}")
    complete, pending, committed, interrupted, technical = [], [], {}, [], []
    for rid in run["roots"]:
        v = found.get(rid)
        if v is None:
            pending.append(rid)
            committed[rid] = []
            continue
        technical += v["technical"]
        if v["inflight"] or v["temporary"] or v["unreferenced"]:
            interrupted.append(_preserve_interrupted(run_dir, rid, v))
        if v["complete"]:
            complete.append(rid)
        else:
            pending.append(rid)
            committed[rid] = v["summaries"]
    markers = run_dir / "technical"
    markers.mkdir(exist_ok=True)
    want = {technical_marker(run_dir, u).name for u in technical}
    have = {n for n in os.listdir(markers) if not n.startswith(".")}
    if have - want:
        raise RunError(
            f"technical markers without a committed technical attempt: {sorted(have - want)}"
        )
    for name in want - have:
        (markers / name).touch()
    return {
        "complete": complete,
        "pending": pending,
        "committed": committed,
        "interrupted": interrupted,
        "technical": len(technical),
        "technical_units": sorted(technical),
    }


def _preserve_interrupted(run_dir: Path, rid: str, v: dict) -> dict:
    d = validate.shard_dir(run_dir, rid)
    dest = run_dir / "interrupted" / rid / str(time.time_ns())
    dest.mkdir(parents=True)
    n = len(v["summaries"])
    inflight = v["inflight"]
    moved = []
    for rel in (["INFLIGHT.json"] if inflight else []) + v["unreferenced"] + v["temporary"]:
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(d / rel), target)
        moved.append(rel)
    if inflight is None:
        classification = "half-written files without an in-flight attempt"
    elif inflight["index"] == n:
        classification = (
            f"interrupted attempt {inflight['unit_id']}: no committed result; it is executed "
            "again from the same planned draw"
        )
    else:
        classification = f"stale marker: attempt {inflight['unit_id']} was already committed"
    manifest = {
        "root_id": rid,
        "committed_attempts": n,
        "inflight": inflight,
        "moved": moved,
        "classification": classification,
        "time": time.time(),
    }
    (dest / "MANIFEST.json").write_bytes(planning.canonical_json(manifest))
    validate.fsync_dir(dest)
    with open(run_dir / "interruptions.jsonl", "a") as f:
        f.write(json.dumps(manifest, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return manifest


def approve_technical(run_dir: Path, unit_ids: list[str], reference: str) -> dict:
    """Record the owner's explicit approval to continue a formal run halted by committed
    technical failures. unit_ids must be exactly the committed failures not yet approved, and
    reference says where the approval is recorded. The failures stay permanently missing
    measurements: nothing is executed again, relabelled or replaced. HALTED.json is moved into
    the approval's evidence; a FATAL run cannot be approved, and neither can a failure that
    leaves a required repeat comparison unavailable (protocol 31.3).

    Publication is the approval record, then removal of HALTED.json. If it was interrupted in
    between, the same decision (the same units and reference) completes it: the published
    record is kept and nothing else is written. A committed technical attempt whose marker was
    never published (an interruption while concurrent failures halted the run, so that ordinary
    recovery cannot run) has its marker reconciled from the validated attempt first, and the
    decision must name it too; a marker without a committed attempt refuses."""
    run_dir = Path(run_dir).resolve()
    if not reference.strip():
        raise RunError("an approval must reference the owner's decision")
    lock = _lock(run_dir)
    try:
        run, plan = load_run(run_dir)
        if run["stage"] not in validate.FORMAL_STAGES:
            raise RunError("only a formal stage's technical halt can be approved")
        stops = [n for n, _ in validate.stop_records(run_dir)]
        if stops != ["HALTED.json"]:
            raise RunError(f"not a technical halt: stop records {stops}")
        halted = json.loads((run_dir / "HALTED.json").read_bytes())
        if "technical failures" not in halted["reason"]:
            raise RunError(f"the run halted for another reason: {halted['reason']}")
        idx = validate.stage_index(plan)
        committed, required = [], []
        for rid in run["roots"]:
            if not validate.shard_dir(run_dir, rid).exists():
                continue
            v = validate.validate_root(run_dir, run, plan, rid, partial=True, index=idx)
            units = {u["unit_id"]: u for u in v["units"]}
            committed += v["technical"]
            required += [
                u for u in v["technical"] if validate.in_required_comparison(v["units"], units[u])
            ]
        markers = validate.technical_markers(run_dir)
        if markers - set(committed):
            raise RunError(
                "technical markers without a committed technical attempt: "
                f"{sorted(markers - set(committed))}"
            )
        for unit in sorted(set(committed) - markers):  # never re-executed: only marked
            marker = technical_marker(run_dir, unit)
            marker.parent.mkdir(exist_ok=True)
            _write_new(marker, b"")
            _log(run_dir, f"reconciled the technical marker of committed attempt {unit}")
        folder = run_dir / validate.APPROVALS
        done = validate.approved_technical(run_dir, run, validate.required_units(plan, idx))
        open_ = sorted(set(committed) - done)
        if not open_:  # an interrupted publication: complete the published decision
            for p in sorted(folder.glob("*.json")):
                record = json.loads(p.read_bytes())
                if record["halted"] == halted:
                    if record["unit_ids"] != sorted(unit_ids) or record["reference"] != reference:
                        raise RunError(f"the halt was approved by {p.name} with another decision")
                    os.unlink(run_dir / "HALTED.json")
                    validate.fsync_dir(run_dir)
                    _log(run_dir, f"completed the publication of approval {p.name}")
                    return record
        if required:
            raise RunError(
                f"{required} leave required repeat comparisons unavailable: collection is "
                "suspended (protocol 31.3) and an approval cannot waive it"
            )
        if sorted(unit_ids) != open_:
            raise RunError(f"the approval must name exactly the open failures {open_}")
        folder.mkdir(exist_ok=True)
        approval = {
            "approval_version": validate.APPROVAL_VERSION,
            "run_id": run["run_id"],
            "plan_sha256": run["plan_sha256"],
            "unit_ids": open_,
            "reference": reference,
            "halted": halted,
            "time": time.time(),
        }
        _write_new(folder / f"{time.time_ns()}.json", planning.canonical_json(approval))
        os.unlink(run_dir / "HALTED.json")
        validate.fsync_dir(run_dir)
        _log(run_dir, f"owner approved {len(open_)} technical failures as missing: {reference}")
        return approval
    finally:
        lock.close()


def _lock(run_dir: Path):
    f = open(run_dir / "LOCK", "a")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        f.close()
        raise RunError(f"{run_dir} is being executed by another process") from error
    return f


def _spawn_pool(workers: int):
    return cf.ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    )


def execute(
    run_dir: Path,
    workers: int,
    max_roots: int | None = None,
    pool_factory=_spawn_pool,
    verified: VerifiedPlan | None = None,
) -> dict:
    """Execute (or resume) the run: recover, then dispatch pending roots to `workers`
    spawned worker processes, at most `workers` outstanding, checking the stop records and
    free disk space before every dispatch. Aggregates only a complete, unstopped run.
    verified: the plan verification create_run_verified made in this invocation (reused
    only while the plan's files are unchanged); without it the plan is verified again."""
    if workers < 1:
        raise RunError("workers must be >= 1 (every execution runs in a worker process)")
    run_dir = Path(run_dir).resolve()
    lock = _lock(run_dir)
    try:
        return _execute(run_dir, workers, max_roots, pool_factory, verified)
    finally:
        lock.close()


def preflight(run: dict, plan: dict) -> dict:
    """Stage B, before any dispatch (initial execution and every resume): the Stage A
    evidence revalidated and still the bound evidence, and the implementation now still the
    run's (implementation_id) with the pinned physical contracts (sources, configuration,
    dependencies, runtime). A scientific run also needs clean identities. Executes nothing."""
    a_dir = Path(run["stage_a_run_dir"])
    a_run, a_plan = load_run(a_dir)
    va = validate.validate_aggregate(a_dir, a_run, a_plan)
    problems = []
    if validate.stage_a_binding(a_dir, a_run, va) != run["stage_a"]:
        problems.append("the Stage A evidence is not the evidence this run is bound to")
    identity = replay.execution_identity(plan["roots"][0]["snapshot"]["compatibility_id"])
    compat = validate.contract_compatibility(va["identities"], [identity])
    if compat["physical_contract_sha256"] != run["compatibility"]["physical_contract_sha256"]:
        problems.append(
            "the physical contract (sources, configuration, dependencies or runtime) is not "
            f"the pinned one: {compat['problems'] or compat['physical_contract_sha256']}"
        )
    if identity.implementation_id != run["implementation_id"]:
        problems.append(
            f"implementation {identity.implementation_id[:12]} is not the run's "
            f"{run['implementation_id'][:12]}"
        )
    if run["mode"] == "scientific" and not compat["compatible"]:
        problems += compat["problems"]
    if problems:
        raise RunError(f"Stage B preflight refused (nothing executed): {problems}")
    return compat


def development_preflight(run: dict, plan: dict) -> None:
    """Stage D, before any dispatch (initial execution and every resume): the
    implementation now is still the run's, clean in a scientific run, with every thread
    variable 1 in a scientific run. Executes nothing (an attempt under another
    implementation would otherwise only be refused, as FATAL, by its record check)."""
    identity = replay.execution_identity(plan["roots"][0]["snapshot"]["compatibility_id"])
    threads = {k: os.environ.get(k) for k in replay.THREAD_VARIABLES}
    problems = []
    if identity.implementation_id != run["implementation_id"]:
        problems.append(
            f"implementation {identity.implementation_id[:12]} is not the run's "
            f"{run['implementation_id'][:12]} (the sources, configuration, dependencies or "
            "runtime changed)"
        )
    if run["mode"] == "scientific":
        if identity.status != "clean":
            problems.append(f"implementation identity is {identity.status}")
        if any(v != "1" for v in threads.values()):
            problems.append(f"thread variables must all be 1: {threads}")
    if problems:
        raise RunError(f"development preflight refused (nothing executed): {problems}")


def _execute(run_dir, workers, max_roots, pool_factory, verified=None) -> dict:
    run, plan, verified = load_run_verified(run_dir, verified)
    if run["stage"] == "B":
        preflight(run, plan)
    elif run["stage"] == "D":
        development_preflight(run, plan)
    elif run["stage"] in validate.FORMAL_STAGES:
        from robot_uncertainty.formal import execution

        development_preflight(run, plan)
        execution.preflight(run_dir, run, plan, verified)
    invocation = f"{os.getpid()}-{time.time_ns()}"
    take_ownership(run_dir, invocation)
    idx = validate.stage_index(plan)  # once per invocation: every per-root lookup uses it
    state = recover(run_dir, run, plan, idx)
    # the owner's approvals, validated once per invocation (never cached across invocations)
    # and reused by the threshold and every task; workers still count markers as they commit
    technical_approved = approved(run_dir, run, plan, idx)
    # the technical threshold, from validated committed attempts, before any dispatch
    _technical_halt(
        run_dir,
        len(set(state["technical_units"]) - set(technical_approved)),
        None,
        technical_limit(run_dir, run),
    )
    _log(
        run_dir,
        f"recovery: {len(state['complete'])} complete, {len(state['pending'])} pending, "
        f"{len(state['interrupted'])} interrupted attempts preserved, "
        f"{state['technical']} technical so far; workers {workers}",
    )
    pending = state["pending"][:max_roots] if max_roots is not None else state["pending"]
    tasks = deque(
        make_task(
            run_dir,
            run,
            plan,
            rid,
            state["committed"][rid],
            invocation,
            idx,
            technical_approved=technical_approved,
        )
        for rid in pending
    )
    started = time.time()
    results, stopped, outstanding, peak = [], None, {}, 0
    with pool_factory(workers) as pool:
        while tasks or outstanding:
            while tasks and len(outstanding) < workers and not stopped:
                stopped = stop_reason(run_dir)
                if stopped:
                    break
                t = tasks.popleft()
                outstanding[pool.submit(execute_shard, t)] = t["root_id"]
                peak = max(peak, len(outstanding))
            if not outstanding:
                break
            done, _ = cf.wait(outstanding, return_when=cf.FIRST_COMPLETED)
            for future in done:
                rid = outstanding.pop(future)
                try:
                    res = future.result()
                except Exception as error:  # a worker process died
                    res = {
                        "status": "fatal",
                        "root_id": rid,
                        "error": f"worker failed: {type(error).__name__}: {error}",
                    }
                results.append(res)
                with open(run_dir / "progress.jsonl", "a") as f:
                    f.write(json.dumps(res, sort_keys=True) + "\n")
                if res["status"] in ("fatal", "stale"):
                    _create_once(
                        run_dir / "FATAL.json", {k: v for k, v in res.items() if k != "worker"}
                    )
                elif res["status"] == "complete":
                    try:
                        validate.validate_root(run_dir, run, plan, rid, index=idx)
                    except RunError as error:
                        res = {"status": "fatal", "root_id": rid, "error": str(error)}
                        _create_once(run_dir / "FATAL.json", res)
                stopped = stopped or stop_reason(run_dir)
                _log(
                    run_dir,
                    f"{rid} {res['status']}"
                    + (
                        f" ({res.get('reason') or res.get('error')})"
                        if res["status"] != "complete"
                        else ""
                    ),
                )
    stopped = stopped or stop_reason(run_dir)
    summary = {
        "wall_seconds": time.time() - started,
        "dispatched": len(results),
        "not_dispatched": len(tasks),
        "max_outstanding": peak,
        "results": results,
        "stopped": stopped,
        "complete": False,
    }
    complete = all(
        (validate.shard_dir(run_dir, r) / "COMPLETE.json").is_file() for r in run["roots"]
    )
    if not stopped and complete:
        summary["aggregate"] = aggregate(run_dir, verified)
        summary["complete"] = True
    else:
        _log(
            run_dir,
            f"NOT a complete experiment: stopped={stopped}, all roots complete="
            f"{complete}; resume after review",
        )
    return summary


def aggregate(run_dir: Path, verified: VerifiedPlan | None = None) -> dict:
    """executions.jsonl (schedule order), timing.jsonl and aggregate.json, written only from
    a fully validated, unstopped run, then validated again as written. verified: as for
    execute (the plan is verified again unless its files are the verified ones)."""
    run_dir = Path(run_dir)
    run, plan, _ = load_run_verified(run_dir, verified)
    idx = validate.stage_index(plan)
    v = validate.validate_run(run_dir, run, plan, index=idx)
    (run_dir / "executions.jsonl").write_bytes(validate.executions_bytes(v["executions"]))
    (run_dir / "timing.jsonl").write_bytes(validate.timing_bytes(v["timing"]))
    out = validate.aggregate_content(run, plan, v)
    (run_dir / "aggregate.json").write_bytes(planning.canonical_json(out))
    validate.validate_aggregate(run_dir, run, plan, records=False, index=idx)
    return out
