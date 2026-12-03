"""Bounded acceptance verification of the Stage A runner (diagnostic only).

Executes nothing of the study plan: the study plan is verified, its quotas, schedule and
common random numbers counted and its snapshots rebuilt, but no study action is executed.
Physical checks run on the ACCEPTANCE plan (its own roots and its own seed domain,
stoch_pilot_v1_acceptance) and on manual HELD_RADIUS offsets. Every check is recorded in
acceptance.json with its evidence; nothing here is Stage A evidence.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import shutil
import signal
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from robot_uncertainty.stochastic import analyse, validate
from robot_uncertainty.stochastic import plan as planning
from robot_uncertainty.stochastic import run as running

SUMMARY_KEYS = {
    "unit_id", "root_id", "count", "component", "kind", "slot", "is_baseline", "rollout",
    "seed_key", "perturbation", "action_id", "snapshot_id", "status", "y", "record_id",
    "has_record", "retained",
}  # fmt: skip
COMPLETE_KEYS = SUMMARY_KEYS | {
    "identity_id", "implementation_id", "identity_status", "trace_counters", "trace_errors",
    "outcome_id", "final_state_id", "failure_stage", "flags", "abort", "dropped", "timeouts",
    "phases", "grasp", "held", "contacts", "wrist", "scene", "anomalies",
}  # fmt: skip


class _Checks:
    def __init__(self, out: Path):
        self.out, self.checks = out, {}

    def __call__(self, name: str, passed: bool, **detail) -> bool:
        self.checks[name] = {"passed": bool(passed), **detail}
        print(f"[{'PASS' if passed else 'FAIL'}] {name}", flush=True)
        (self.out / "acceptance.partial.json").write_bytes(
            planning.canonical_json(_jsonable(self.checks))
        )
        return bool(passed)


def _jsonable(v):
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        return v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return str(v)
    return v


# --- geometry -------------------------------------------------------------------------------


def geometry_port(check, probe_path: Path) -> None:
    """The ported sampler against the accepted probe, on the probe's own seeds."""
    spec = importlib.util.spec_from_file_location("clutter_geometry_probe_v3", probe_path)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    mismatches, compared = [], 0
    for count in range(0, 9):
        for component in ("broad", "focused_grasp"):
            for index in range(120):
                a = probe.propose(count, component, index)
                b = planning.propose(count, component, index, probe.ENTROPY)
                compared += 1
                if json.dumps(a, sort_keys=True) != json.dumps(b, sort_keys=True):
                    mismatches.append((count, component, index))
    v3 = [json.loads(x) for x in (probe_path.parent / "plan.jsonl").read_text().splitlines()]
    replanned = []
    for r in v3:
        if r["component"] in planning.COMPONENT_CODES:
            p = planning.propose(r["count"], r["component"], r["index"], probe.ENTROPY)
            replanned.append(p["reason"] == "accepted" and p["layout"] == r["layout"])
    pairs = [(v3[i], v3[j]) for i in range(len(v3)) for j in range(i + 1, min(len(v3), i + 4))]
    dup = sum(probe.near_duplicate(a, b) != planning.near_duplicate(a, b) for a, b in pairs)
    check(
        "geometry sampler is the accepted probe's",
        not mismatches and all(replanned) and dup == 0,
        proposals_compared=compared,
        mismatches=mismatches[:10],
        v3_roots_reproduced=f"{sum(replanned)}/{len(replanned)}",
        near_duplicate_pairs_compared=len(pairs),
        near_duplicate_disagreements=dup,
        geometry_constants={
            k: getattr(planning, k) for k in ("GOAL_EXCLUSION_RADIUS", "MIN_SEPARATION")
        }
        | {
            "target_region": [
                list(planning.TARGET_REGION.x_range),
                list(planning.TARGET_REGION.y_range),
            ],
            "distractor_region": [
                list(planning.DISTRACTOR_REGION.x_range),
                list(planning.DISTRACTOR_REGION.y_range),
            ],
            "goal_centre": [float(v) for v in planning.GOAL_CENTRE],
            "target_size": list(planning.TARGET_SPEC.size),
            "distractor_size": list(planning.DISTRACTOR_SPEC.size),
            "carry_clearance": planning.PLACE_PARAMS.carry_clearance,
            "default_carry_clearance": planning.PlaceParams().carry_clearance,
        },
    )


def layout_constraints(root: dict) -> list[str]:
    """Configuration B constraints, checked independently on the planned layout."""
    from robot_uncertainty.sim.scene import (
        Placement,
        footprint_circle_distance,
        footprint_corners,
        footprint_distance,
    )

    problems = []
    specs = {
        n: planning.TARGET_SPEC if n == "target" else planning.DISTRACTOR_SPEC
        for n in root["layout"]
    }
    corners = {n: footprint_corners(specs[n], Placement(*v)) for n, v in root["layout"].items()}
    if not planning.inside(planning.TARGET_REGION, corners["target"]):
        problems.append("target outside W")
    for n, c in corners.items():
        if n == "target":
            continue
        if not planning.inside(planning.DISTRACTOR_REGION, c):
            problems.append(f"{n} outside R'")
        if footprint_circle_distance(c, planning.GOAL_CENTRE, planning.GOAL_EXCLUSION_RADIUS) <= 0:
            problems.append(f"{n} meets the goal exclusion")
    names = list(corners)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if footprint_distance(corners[names[i]], corners[names[j]]) < planning.MIN_SEPARATION:
                problems.append(f"{names[i]}-{names[j]} closer than 5 mm")
    if len(root["layout"]) != root["count"] + 1:
        problems.append("block count")
    return problems


def study_plan(check, plan_dir: Path) -> dict:
    """The frozen study plan: verified, rebuilt (one root per count) and counted. No study
    action is executed and no outcome exists."""
    from robot_uncertainty.sim import decision

    t0 = time.perf_counter()
    plan, sha = planning.verify_plan(plan_dir, rebuild=1, log=lambda m: print(m, flush=True))
    check(
        "study plan verifies (checksums, generator, snapshots, draws, selections) and "
        "one root per count rebuilds byte-identically",
        True,
        plan_sha256=sha,
        seconds=time.perf_counter() - t0,
    )
    roots = plan["roots"]
    cells = Counter((r["count"], r["component"]) for r in roots)
    stage = [r for r in roots if r["stage_a"]]
    expected = {(0, "broad"): 8} | {
        (d, c): q for d in range(1, 9) for c, q in (("broad", 12), ("focused_grasp", 4))
    }
    check(
        "master-plan quotas and unique identities",
        dict(cells) == expected
        and len(roots) == 136
        and len({r["root_id"] for r in roots}) == 136
        and len({r["snapshot"]["snapshot_id"] for r in roots}) == 136
        and len({a["action_id"] for r in roots for a in r["actions"]}) == 272,
        roots=len(roots),
        broad=sum(r["component"] == "broad" for r in roots),
        focused_grasp=sum(r["component"] == "focused_grasp" for r in roots),
        nominal_pairs=sum(len(r["actions"]) for r in roots),
    )
    stage_cells = Counter((r["count"], r["component"]) for r in stage)
    prefix_ok = all(
        r["stage_a"] == (r["position"] < (4 if r["component"] == "broad" else 2)) for r in roots
    )
    check(
        "Stage A is the predetermined prefix",
        prefix_ok
        and dict(stage_cells)
        == {(0, "broad"): 4}
        | {(d, c): q for d in range(1, 9) for c, q in (("broad", 4), ("focused_grasp", 2))}
        and len(stage) == 52,
        stage_a_roots=len(stage),
        broad=sum(r["component"] == "broad" for r in stage),
        focused_grasp=sum(r["component"] == "focused_grasp" for r in stage),
        nominal_pairs=2 * len(stage),
    )
    units = running.schedule(plan)
    kinds = Counter(u["kind"] for u in units)
    repeats = plan["stage_a"]["repeats"]
    check(
        "Stage A schedule: 2,080 stochastic, 104 references, 18 repeats",
        len(units) == 2202
        and kinds == {"stochastic": 2080, "reference": 104, "repeat": 18}
        and sorted(r["count"] for r in repeats) == list(range(9))
        and len({u["unit_id"] for u in units}) == 2202,
        kinds=dict(kinds),
        repeats=repeats,
        audit_units=sum("audit" in u["retain"] for u in units),
    )
    # Common random numbers: both actions of a root share each draw; draws are distinct.
    shared = all(
        len(
            {
                u["perturbation_id"]
                for u in units
                if u["root_id"] == r["root_id"] and u["rollout"] == k and u["kind"] == "stochastic"
            }
        )
        == 1
        for r in stage
        for k in range(plan["stage_a"]["draws"])
    )
    pids = [p["perturbation_id"] for r in roots for p in r["perturbations"]]
    keys = {
        tuple(planning.seed_key(planning.STUDY, r["root_id"], p["rollout"]))
        for r in roots
        for p in r["perturbations"]
    }
    dx = np.array([p["dx"] for r in roots for p in r["perturbations"]])
    dy = np.array([p["dy"] for r in roots for p in r["perturbations"]])
    dyaw = np.array([p["dyaw"] for r in roots for p in r["perturbations"]])
    s = planning.STUDY
    check(
        "common random numbers and planned draws",
        shared
        and len(set(pids)) == len(pids) == 136 * 50
        and len(keys) == len(pids)
        and float(np.hypot(dx, dy).max()) <= 3 * s.sigma_xy
        and float(np.abs(dyaw).max()) <= 3 * s.sigma_yaw,
        pairs_share_each_draw=shared,
        planned_draws=len(pids),
        distinct_ids=len(set(pids)),
        distinct_seed_keys=len(keys),
        sd_dx_mm=1000 * float(dx.std()),
        sd_dy_mm=1000 * float(dy.std()),
        sd_dyaw_deg=math.degrees(float(dyaw.std())),
        max_planar_mm=1000 * float(np.hypot(dx, dy).max()),
        max_abs_dyaw_deg=math.degrees(float(np.abs(dyaw).max())),
        seed_key_example=list(planning.seed_key(s, roots[0]["root_id"], 0)),
    )
    problems = {r["root_id"]: layout_constraints(r) for r in roots}
    problems = {k: v for k, v in problems.items() if v}
    dense = [r for r in roots if r["count"] == 8]
    snap = decision.decode_snapshot((plan_dir / dense[0]["snapshot"]["file"]).read_bytes())
    names = [n for n, _ in snap.constructor_poses]
    check(
        "Configuration B geometry on every planned root; dense D = 8 snapshots",
        not problems
        and names == ["target"] + [f"distractor_{i}" for i in range(8)]
        and all(a["action_id"] for r in dense for a in r["actions"])
        and plan["place_params"]["carry_clearance"] == 0.13,
        layout_problems=problems,
        d8_roots=len(dense),
        d8_snapshot_objects=names,
        accounting=plan["accounting"],
        inadmissible=plan["inadmissible"],
    )
    return plan


# --- physical acceptance on the acceptance plan -----------------------------------------------


def _run(plan_dir: Path, run_dir: Path, workers: int) -> dict:
    running.create_run(plan_dir, run_dir, "diagnostic", workers)
    t0 = time.perf_counter()
    out = running.execute(run_dir, workers)
    out["wall_seconds_measured"] = time.perf_counter() - t0
    return out


def _executions(run_dir: Path) -> list[dict]:
    return [json.loads(x) for x in (run_dir / "executions.jsonl").read_text().splitlines()]


def _refused(fn) -> dict:
    try:
        fn()
    except Exception as error:
        return {"refused": True, "error": f"{type(error).__name__}: {str(error)[:400]}"}
    return {"refused": False}


def _shard_hashes(d: Path, names: list[str]) -> dict:
    return {n: planning.sha256_bytes((d / n).read_bytes()) for n in names}


_FAULT_SCRIPT = """
import json, os, signal, sys
from pathlib import Path
from robot_uncertainty.sim import primitives
from robot_uncertainty.stochastic import run as running

run_dir, root_id, fault, kill = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
run, plan = running.load_run(run_dir)
invocation = f"fault-injection-{os.getpid()}"
running.take_ownership(run_dir, invocation)
task = running.make_task(run_dir, run, plan, root_id, [], invocation)
armed = {"on": False, "calls": 0}
real_move, real_attempt = primitives.OSCArm.move_to, running._attempt

def move_to(self, *a, **k):
    if armed["on"]:
        armed["calls"] += 1
        if armed["calls"] == 3:
            raise RuntimeError("injected fault (acceptance)")
    return real_move(self, *a, **k)

def attempt(task, ctx, unit):
    if unit["unit_id"] == kill:  # its INFLIGHT marker is written: interrupt it mid-root
        print(json.dumps({"killing_at": unit["unit_id"]}), flush=True)
        os.kill(os.getpid(), signal.SIGKILL)
    armed["on"], armed["calls"] = unit["unit_id"] == fault, 0
    try:
        return real_attempt(task, ctx, unit)
    finally:
        armed["on"] = False

primitives.OSCArm.move_to, running._attempt = move_to, attempt
print(json.dumps(running.execute_shard(task)), flush=True)
"""


def fault_and_interruption(check, plan_dir: Path, out: Path, workers: int) -> Path:
    """A controlled ExecutionFailed inside R4 on one attempt, then the worker process killed
    (SIGKILL) at a later attempt of the same root, before the root completes; then an
    ordinary resume. The technical attempt must survive unexecuted, with its cause and
    partial record, and every planned attempt must have exactly one result."""
    run_dir = out / "run-fault-interrupt"
    running.create_run(plan_dir, run_dir, "diagnostic", workers)
    run, plan = running.load_run(run_dir)
    root = next(r for r in plan["roots"] if r["count"] == 0)
    units = running.root_units(plan, root)
    fault, kill = units[2], units[5]  # r00/a0 (technical), r01/a1 (interrupted)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            _FAULT_SCRIPT,
            str(run_dir),
            root["root_id"],
            fault["unit_id"],
            kill["unit_id"],
        ],
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=1200,
    )
    (out / "fault-interrupt-subprocess.log").write_text(proc.stdout + proc.stderr)
    d = validate.shard_dir(run_dir, root["root_id"])
    before_attempts = sorted(p.name for p in (d / "attempts").iterdir())
    before_inflight = json.loads((d / "INFLIGHT.json").read_bytes())
    committed_files = [f"attempts/{n}" for n in before_attempts]
    first = [json.loads((d / f).read_bytes()) for f in committed_files]
    committed_files += [a["replay"]["file"] for a in first if a["replay"]]
    before = _shard_hashes(d, committed_files)
    technical = json.loads((d / f"attempts/{fault['index']:03d}.json").read_bytes())
    resumed = running.execute(run_dir, workers)
    after = _shard_hashes(d, committed_files)
    v = validate.validate_aggregate(run_dir, run, plan)
    attempts = [json.loads(p.read_bytes()) for p in sorted((d / "attempts").iterdir())]
    invocations = [a["executed"]["invocation"] for a in attempts]
    manifests = [
        json.loads(p.read_bytes()) for p in (run_dir / "interrupted").rglob("MANIFEST.json")
    ]
    all_attempts = sum(1 for _ in (run_dir / "shards").glob("*/attempts/*.json"))
    tsum = technical["summary"]
    record = validate.decode((d / technical["replay"]["file"]).read_bytes())
    planned = [u["unit_id"] for u in running.schedule(plan)]
    ids = [e["unit_id"] for e in v["executions"]]
    cands = analyse.candidates(plan, v["executions"])
    c0 = next(c for c in cands if c["root_id"] == root["root_id"] and c["slot"] == 0)
    m = plan["stage_a"]["draws"]
    check(
        "durable recovery: technical failure, then interruption before root completion",
        proc.returncode == -signal.SIGKILL
        and before_attempts == [f"{i:03d}.json" for i in range(kill["index"])]
        and before_inflight["unit_id"] == kill["unit_id"]
        and before == after  # committed attempts, technical one included, untouched
        and all(x.startswith("fault-injection-") for x in invocations[: kill["index"]])
        and all(not x.startswith("fault-injection-") for x in invocations[kill["index"] :])
        and len(set(invocations[kill["index"] :])) == 1
        and tsum["status"] == "technical"
        and tsum["technical_cause"] == "ExecutionFailed"
        and "injected fault" in tsum["error"]
        and tsum["has_record"]
        and "technical" in tsum["retained"]["reasons"]
        and record.status == "incomplete"
        and record.record_id == tsum["record_id"]
        and len(manifests) == 1
        and manifests[0]["inflight"]["unit_id"] == kill["unit_id"]
        and manifests[0]["committed_attempts"] == kill["index"]
        and resumed["complete"]
        and ids == planned
        and all_attempts == len(planned)
        and v["aggregate"]["status_counts"].get("technical") == 1
        and v["repeats"]["approved"] == v["repeats"]["planned"]
        and c0["technical"] == 1
        and c0["missing_outcome_bounds"] == [c0["successes"] / m, (c0["successes"] + 1) / m],
        subprocess_returncode=proc.returncode,
        committed_before_resume=before_attempts,
        inflight_at_kill=before_inflight,
        committed_evidence_unchanged=before == after,
        invocations=invocations,
        technical_attempt={
            k: tsum.get(k)
            for k in (
                "unit_id",
                "status",
                "y",
                "technical_cause",
                "error",
                "has_record",
                "record_id",
                "retained",
            )
        },
        technical_record_status=record.status,
        interrupted_manifests=manifests,
        resume={k: resumed[k] for k in ("dispatched", "complete", "stopped", "max_outstanding")},
        planned_attempts=len(planned),
        attempt_files=all_attempts,
        results=len(ids),
        repeats={k: v["repeats"][k] for k in ("planned", "approved", "unresolved", "disagree")},
        candidate=c0,
    )
    return run_dir


def sigkill_cli_and_resume(check, plan_dir: Path, out: Path, reference: Path, workers: int) -> Path:
    """A three-worker CLI run killed (SIGKILL to the whole process group) while attempts are
    in flight; then a resume. Interrupted attempts are preserved and re-executed once; the
    result equals the reference run wherever both were executed by ordinary workers."""
    run_dir = out / "run-sigkill"
    log = open(out / "sigkill-run.log", "w")
    cmd = [
        sys.executable,
        "-m",
        "robot_uncertainty.stochastic",
        "run",
        "--plan",
        str(plan_dir),
        "--run",
        str(run_dir),
        "--workers",
        str(workers),
        "--diagnostic",
    ]
    proc = subprocess.Popen(
        cmd, start_new_session=True, stdout=log, stderr=subprocess.STDOUT, env=os.environ.copy()
    )
    deadline, seen = time.time() + 900, {}
    while time.time() < deadline and proc.poll() is None:
        shards = run_dir / "shards"
        committed = list(shards.glob("*/attempts/*.json")) if shards.exists() else []
        inflight = list(shards.glob("*/INFLIGHT.json")) if shards.exists() else []
        if len(committed) >= 6 and len(inflight) >= 2:
            seen = {
                "committed": len(committed),
                "inflight": sorted(p.parent.name for p in inflight),
            }
            break
        time.sleep(0.2)
    os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()
    log.close()
    at_kill = {
        "committed": len(list((run_dir / "shards").glob("*/attempts/*.json"))),
        "inflight": sorted(
            json.loads(p.read_bytes())["unit_id"]
            for p in (run_dir / "shards").glob("*/INFLIGHT.json")
        ),
    }
    resumed = running.execute(run_dir, workers)
    run, plan = running.load_run(run_dir)
    v = validate.validate_aggregate(run_dir, run, plan)
    manifests = [
        json.loads(p.read_bytes()) for p in (run_dir / "interrupted").rglob("MANIFEST.json")
    ]
    ref = {e["unit_id"]: e for e in _executions(reference)}
    fault_root = next(r for r in plan["roots"] if r["count"] == 0)["root_id"]
    comparable = [
        e
        for e in v["executions"]
        if not (
            e["root_id"] == fault_root
            and e["unit_id"]
            in {
                u["unit_id"]
                for u in running.root_units(
                    plan, next(r for r in plan["roots"] if r["root_id"] == fault_root)
                )[:5]
            }
        )
    ]
    differing = [e["unit_id"] for e in comparable if e != ref[e["unit_id"]]]
    ids = [e["unit_id"] for e in v["executions"]]
    check(
        "SIGKILL of a three-worker run mid-attempt: interrupted attempts preserved, resumed, "
        "one result per planned attempt, equal to the reference",
        bool(seen)
        and sorted(m["inflight"]["unit_id"] for m in manifests) == at_kill["inflight"]
        and all(m["classification"].startswith("interrupted attempt") for m in manifests)
        and resumed["complete"]
        and ids == [u["unit_id"] for u in running.schedule(plan)]
        and not differing,
        at_kill=at_kill,
        interrupted_manifests=manifests,
        resume={k: resumed[k] for k in ("dispatched", "complete", "stopped", "max_outstanding")},
        compared_with_reference=len(comparable),
        differing=differing,
    )
    return run_dir


def _reseal(run_dir: Path, executions: list[dict] | None = None) -> None:
    """Recompute every hash binding (COMPLETE.json, aggregate files) from the evidence as it
    now is, as someone rewriting the evidence would: what remains is semantic validation."""
    run, plan = running.load_run(run_dir)
    idx = validate.stage_index(plan)
    summaries = []
    for root in (r for r in plan["roots"] if r["stage_a"]):
        d = validate.shard_dir(run_dir, root["root_id"])
        units = running.root_units(plan, root, idx)
        attempts = validate.read_attempts(d, units)
        (d / "COMPLETE.json").write_bytes(
            planning.canonical_json(
                validate.complete_content(run, root["root_id"], units, attempts)
            )
        )
        summaries += [a["summary"] for a in attempts]
    ex = summaries if executions is None else executions
    timing = [json.loads(x) for x in (run_dir / "timing.jsonl").read_text().splitlines()]
    v = {
        "executions": ex,
        "timing": timing,
        "replay_bytes": sum(p.stat().st_size for p in (run_dir / "shards").glob("*/replays/*")),
        "repeats": validate.repeat_accounting(plan, ex),
    }
    (run_dir / "executions.jsonl").write_bytes(validate.executions_bytes(ex))
    (run_dir / "aggregate.json").write_bytes(
        planning.canonical_json(validate.aggregate_content(run, plan, v))
    )


def _edit_attempt(run_dir: Path, unit_id: str, fn) -> dict:
    root_id = unit_id.split("/", 1)[0]
    d = validate.shard_dir(run_dir, root_id)
    for p in sorted((d / "attempts").iterdir()):
        a = json.loads(p.read_bytes())
        if a["unit_id"] == unit_id:
            fn(d, a)
            p.write_bytes(planning.canonical_json(a))
            return a
    raise KeyError(unit_id)


def semantic_refusals(check, run_dir: Path, out: Path) -> None:
    """Altered evidence with every hash recomputed must fail validation for its semantic
    reason; so must a stopped run and an incomplete aggregate. Copies are removed after."""
    run, plan = running.load_run(run_dir)
    ex = _executions(run_dir)
    audit = [
        e
        for e in ex
        if e["retained"] and "audit" in e["retained"]["reasons"] and e["status"] == "success"
    ]
    a0 = audit[0]
    a1 = next(
        e
        for e in ex
        if e["root_id"] == a0["root_id"]
        and e["rollout"] == a0["rollout"]
        and e["kind"] == "stochastic"
        and e["slot"] != a0["slot"]
    )
    plain = next(
        e
        for e in ex
        if e["kind"] == "stochastic" and not e["retained"] and e["rollout"] != a0["rollout"]
    )
    other = next(
        e
        for e in ex
        if e["root_id"] == plain["root_id"]
        and e["kind"] == "stochastic"
        and e["rollout"] != plain["rollout"]
    )
    tech = next(e for e in ex if e["status"] == "technical")

    def swap_perturbation(d, a):
        a["summary"]["perturbation"] = other["perturbation"]

    def flip_baseline(d, a):
        a["summary"]["is_baseline"] = not a["summary"]["is_baseline"]

    def contradict(d, a):
        a["summary"].update(status="failure", y=0)

    def drop_replay(d, a):
        (d / a["replay"]["file"]).unlink()
        a["summary"]["retained"], a["replay"] = None, None

    def substitute(d, a):
        payload = (d / a1["retained"]["file"]).read_bytes()
        (d / a["replay"]["file"]).write_bytes(payload)
        a["replay"]["sha256"] = planning.sha256_bytes(payload)

    def relabel_technical(d, a):
        a["summary"].update(status="failure", y=0, outcome_id="0" * 64)

    cases = {
        "summary perturbation swapped (rehashed)": (
            plain["unit_id"],
            swap_perturbation,
            "perturbation",
        ),
        "baseline designation flipped (rehashed)": (plain["unit_id"], flip_baseline, "is_baseline"),
        "retained outcome contradicted (rehashed)": (
            a0["unit_id"],
            contradict,
            "contradicts its record",
        ),
        "mandatory replay removed (rehashed)": (a0["unit_id"], drop_replay, "is not the required"),
        "record substituted by the paired action's (rehashed)": (
            a0["unit_id"],
            substitute,
            "record action",
        ),
        "technical attempt relabelled (rehashed)": (
            tech["unit_id"],
            relabel_technical,
            "incomplete record",
        ),
    }
    results = {}
    for name, (uid, fn, reason) in cases.items():
        copy = out / "tamper-copy"
        shutil.copytree(run_dir, copy)
        try:
            _edit_attempt(copy, uid, fn)
            _reseal(copy)
            r = _refused(lambda c=copy: validate.validate_aggregate(c, *running.load_run(c)))
            r["semantic_reason_found"] = reason in r.get("error", "")
            r["unit_id"] = uid
            results[name] = r
        finally:
            shutil.rmtree(copy)
    copy = out / "tamper-copy"
    shutil.copytree(run_dir, copy)
    try:
        _reseal(copy, executions=ex[:-1])
        r = _refused(lambda: validate.validate_aggregate(copy, *running.load_run(copy)))
        r["semantic_reason_found"] = "aggregate" in r.get("error", "")
        results["aggregate missing its last execution (rehashed)"] = r
        r = _refused(lambda: analyse.analyse(copy))
        r["semantic_reason_found"] = "aggregate" in r.get("error", "")
        results["analysis of that aggregate"] = r
        _reseal(copy)
        (copy / "HALTED.json").write_text('{"reason": "acceptance"}')
        r = _refused(lambda: analyse.analyse(copy))
        r["semantic_reason_found"] = "stopped" in r.get("error", "")
        results["analysis of a stopped run"] = r
    finally:
        shutil.rmtree(copy)
    check(
        "rehashed altered evidence, incomplete aggregates and stopped runs fail for semantic "
        "reasons",
        all(r["refused"] and r["semantic_reason_found"] for r in results.values()),
        cases=results,
    )


def plan_refusals(check, plan_dir: Path, run_dir: Path, out: Path, study_plan_dir: Path) -> None:
    """A run whose plan was changed and resealed, or replaced by another valid plan."""
    results = {}
    bad = out / "tampered-plan"
    shutil.copytree(plan_dir, bad)
    for p in bad.rglob("*"):
        os.chmod(p, 0o755 if p.is_dir() else 0o644)
    plan = json.loads((bad / "plan.json").read_bytes())
    plan["roots"][0]["perturbations"][0]["dx"] += 1e-9
    (bad / "plan.json").write_bytes(planning.canonical_json(plan))
    files = [line.split("  ", 1)[1] for line in (bad / "SHA256SUMS").read_text().splitlines()]
    (bad / "SHA256SUMS").write_text(
        "".join(f"{planning.sha256_bytes((bad / f).read_bytes())}  {f}\n" for f in files)
    )
    run = json.loads((run_dir / "run.json").read_bytes())
    original = (run_dir / "run.json").read_bytes()
    try:
        for name, target in (
            ("resealed changed plan", bad),
            ("another valid plan", study_plan_dir),
        ):
            (run_dir / "run.json").write_bytes(
                planning.canonical_json(dict(run, plan_dir=str(target)))
            )
            results[name] = _refused(lambda: running.load_run(run_dir))
    finally:
        (run_dir / "run.json").write_bytes(original)
    shutil.rmtree(bad)
    check(
        "mismatched plans are refused", all(r["refused"] for r in results.values()), cases=results
    )


def recovery_acceptance(out: Path, study_plan_dir: Path, workers: int) -> dict:
    """The bounded physical acceptance of durable recovery (diagnostic plan and seeds)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    check = _Checks(out)
    started = time.time()
    plan_dir = out / "acceptance-plan"
    planning.write_plan(plan_dir, planning.ACCEPTANCE)
    plan, sha = planning.verify_plan(plan_dir, log=lambda m: None)
    check(
        "acceptance plan written and verified",
        True,
        plan_sha256=sha,
        seed_domain=planning.ACCEPTANCE.study,
    )
    reference = fault_and_interruption(check, plan_dir, out, workers)
    sigkill_cli_and_resume(check, plan_dir, out, reference, workers)
    semantic_refusals(check, reference, out)
    plan_refusals(check, plan_dir, reference, out, Path(study_plan_dir))
    report_dir = analyse.write_report(reference)
    r = json.loads((report_dir / "analysis.json").read_bytes())
    p = r["paired"]
    check(
        "analysis of the recovered run: technical failure as a missing outcome, both paired "
        "contrasts with denominators, repeats accounted",
        r["accounting"]["executions"] == r["accounting"]["planned_executions"]
        and r["reproducibility"]["approved"] == r["reproducibility"]["planned"]
        and any(x["incomplete_pairs"] == 1 for x in p["roots"])
        and all("crn_contrast" in x and "marginal_difference" in x for x in p["roots"]),
        report=str(report_dir),
        paired_roots=p["roots"],
        reproducibility={
            k: r["reproducibility"][k] for k in ("planned", "approved", "unresolved", "disagree")
        },
        review_criteria=r["review_criteria"],
    )
    result = {
        "checks": check.checks,
        "passed": all(c["passed"] for c in check.checks.values()),
        "seconds": time.time() - started,
    }
    (out / "acceptance.json").write_bytes(planning.canonical_json(_jsonable(result)))
    (out / "acceptance.partial.json").unlink(missing_ok=True)
    return _jsonable(result)


def _held_offsets(check, plan_dir: Path, out: Path) -> None:
    """Manual planar offsets across the closing axis (dyaw 0), and one combined offset, on
    the acceptance D = 0 root: the reconstruction must be exact for every one, and the
    distances are reported against the 20 mm criterion. Diagnostic manual perturbations,
    not planned draws."""
    from robot_uncertainty.sim import decision, replay
    from robot_uncertainty.sim.actions import GraspAction
    from robot_uncertainty.sim.perturbation import manual_perturbation
    from robot_uncertainty.stochastic import diagnostics

    plan, _ = planning.load_plan(plan_dir)
    root = next(r for r in plan["roots"] if r["count"] == 0)
    a = next(x for x in root["actions"] if x["is_baseline"])
    h = a["executed_heading"]
    across = np.array([-math.sin(h), math.cos(h)])
    along = np.array([math.cos(h), math.sin(h)])
    cases = {
        f"across_{int(1000 * m)}mm": (*(m * across), 0.0) for m in (0.0, 0.012, 0.017, 0.020, 0.023)
    }
    cases["combined_10mm_across_5mm_along_3deg"] = (
        *(0.010 * across + 0.005 * along),
        math.radians(3.0),
    )
    env = planning.make_env(0, root["layout"])
    rows = {}
    try:
        limits = running.env_limits(env)
        snap = decision.decode_snapshot((plan_dir / root["snapshot"]["file"]).read_bytes())
        spec = replay.make_action_spec(
            target="target",
            grasp=GraspAction("target", a["closing_heading"]),
            params=planning.PLACE_PARAMS,
        )
        for name, (dx, dy, dyaw) in cases.items():
            p = None if (dx, dy, dyaw) == (0.0, 0.0, 0.0) else manual_perturbation(dx, dy, dyaw)
            record = replay.execute_from_snapshot(env, snap, spec, perturbation=p)
            s = diagnostics.summarize(record, limits)
            held = s["held"]
            rows[name] = {
                "status": s["status"],
                "y": s["y"],
                "grasp_success": s["grasp"]["success"],
                "dropped": s["dropped"],
                "failure_stage": s["failure_stage"],
                "reconstruction": held["reconstruction"],
                "at_close": held.get("at_close"),
                "grasp_check": held.get("grasp_check"),
                "carried_max": held.get("carried", {}).get("max"),
                "crossings": held.get("carried", {}).get("crossings"),
                "anomalies": s["anomalies"],
            }
    finally:
        env.close()
    check(
        "held-criterion reconstruction exact, manual offsets up to 23 mm (reported, not judged)",
        all(r["reconstruction"]["exact"] for r in rows.values()),
        cases=rows,
    )


def run_acceptance(out: Path, study_plan_dir: Path, probe: Path | None, workers: int) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    check = _Checks(out)
    started = time.time()
    if probe:
        geometry_port(check, Path(probe))
    study_plan(check, Path(study_plan_dir))
    plan_dir = out / "acceptance-plan"
    if not (plan_dir / "plan.json").exists():
        planning.write_plan(plan_dir, planning.ACCEPTANCE)
    replan = out / "acceptance-replan"
    planning.write_plan(replan, planning.ACCEPTANCE)
    same = (plan_dir / "plan.json").read_bytes() == (replan / "plan.json").read_bytes()
    plan, sha = planning.verify_plan(plan_dir, rebuild=1, log=lambda m: None)
    check(
        "acceptance plan: independent re-plan byte-identical; verifies and rebuilds",
        same,
        plan_sha256=sha,
        roots=[r["root_id"] for r in plan["roots"]],
        seed_domain=planning.ACCEPTANCE.study,
    )
    serial, parallel = out / "run-serial", out / "run-parallel"
    s_out = _run(plan_dir, serial, 1)
    p_out = _run(plan_dir, parallel, workers)
    s_sha = planning.sha256_bytes((serial / "executions.jsonl").read_bytes())
    p_sha = planning.sha256_bytes((parallel / "executions.jsonl").read_bytes())
    executions = _executions(serial)
    retained_s = {(e["unit_id"], e["retained"]["file"]) for e in executions if e["retained"]}

    def retained_records(run_dir):
        return sorted(str(p.relative_to(run_dir)) for p in (run_dir / "shards").rglob("*.replay"))

    # Encoded records carry wall-clock metadata (execution_seconds, identity_seconds), which
    # is outside record_id, so retained records are compared by R4, not byte for byte.
    from robot_uncertainty.sim import replay

    names = retained_records(serial)
    verdicts = Counter()
    for name in names if names == retained_records(parallel) else []:
        a = replay.decode_replay((serial / name).read_bytes())
        b = replay.decode_replay((parallel / name).read_bytes())
        verdicts[(replay.compare_replays(a, b).verdict, a.record_id == b.record_id)] += 1
    check(
        "serial and parallel runs agree exactly (every summary; every retained record "
        "R4-identical with the same record_id)",
        s_sha == p_sha
        and names == retained_records(parallel)
        and verdicts == Counter({("identical", True): len(names)})
        and not s_out["stopped"]
        and not p_out["stopped"],
        serial_executions_sha256=s_sha,
        parallel_executions_sha256=p_sha,
        retained_record_verdicts={
            f"{v}/same_record_id={same}": n for (v, same), n in verdicts.items()
        },
        retained=len(retained_s),
        workers=workers,
    )
    pairs = {}
    for e in executions:
        if e["kind"] == "stochastic":
            pairs.setdefault((e["root_id"], e["rollout"]), []).append(e)
    crn = all(
        len(v) == 2
        and v[0]["perturbation"] == v[1]["perturbation"]
        and v[0]["action_id"] != v[1]["action_id"]
        and v[0]["record_id"] != v[1]["record_id"]
        for v in pairs.values()
    )
    combined = all(
        e["perturbation"]["dx"] != 0
        and e["perturbation"]["dy"] != 0
        and e["perturbation"]["dyaw"] != 0
        for e in executions
        if e["kind"] == "stochastic"
    )
    refs = [e for e in executions if e["kind"] == "reference"]
    check(
        "common random numbers, combined planar+yaw draws, deterministic references",
        crn
        and combined
        and all(e["perturbation"] is None and e["seed_key"] is None for e in refs)
        and len(refs) == 2 * len(plan["stage_a"]["roots"]),
        pairs=len(pairs),
        references=[(e["unit_id"], e["status"]) for e in refs],
    )
    repeats = [e for e in executions if e["kind"] == "repeat"]
    check(
        "exact replay reproduction (repeats in reversed order at the shard's end)",
        repeats
        and all(
            e["repeat"]["resolution"] == "approved"
            and e["repeat"]["verdict"] == "identical"
            and e["repeat"]["same_record_id"]
            for e in repeats
        ),
        repeats=[{"unit_id": e["unit_id"], **e["repeat"]} for e in repeats],
    )
    missing = sorted(
        {
            k
            for e in executions
            for k in (COMPLETE_KEYS if e["status"] != "technical" else SUMMARY_KEYS)
            if k not in e
        }
    )
    predetermined = {u["unit_id"] for u in running.schedule(plan) if u["retain"]}
    retained_units = {e["unit_id"] for e in executions if e["retained"]}
    check(
        "compact summaries complete; selective retention (predetermined units kept, the "
        "rest only by anomaly)",
        not missing
        and predetermined <= retained_units
        and all(
            "anomaly:" in " ".join(e["retained"]["reasons"])
            for e in executions
            if e["retained"] and e["unit_id"] not in predetermined
        ),
        missing_keys=missing,
        predetermined=len(predetermined),
        retained=len(retained_units),
        retained_by_anomaly=sorted(retained_units - predetermined),
        executions=len(executions),
    )
    held = [e["held"]["reconstruction"] for e in executions if "held" in e]
    check(
        "held-criterion reconstruction exact on every acceptance execution",
        held and all(r["exact"] for r in held),
        evaluated=len(held),
    )
    recovery = fault_and_interruption(check, plan_dir, out, workers)
    sigkill_cli_and_resume(check, plan_dir, out, recovery, workers)
    semantic_refusals(check, recovery, out)
    plan_refusals(check, plan_dir, serial, out, Path(study_plan_dir))
    _held_offsets(check, plan_dir, out)
    report_dir = analyse.write_report(serial)
    r = json.loads((report_dir / "analysis.json").read_bytes())
    check(
        "analysis runs on a complete run and accounts for every execution",
        r["accounting"]["executions"] == len(executions)
        and r["reproducibility"]["approved"] == r["reproducibility"]["planned"],
        report=str(report_dir),
        review_criteria=r["review_criteria"],
    )
    resources = benchmarks(serial, parallel, s_out, p_out, workers)
    resources["projection"] = projection(serial, resources)
    check("benchmarks recorded", True, **resources)
    result = {
        "checks": check.checks,
        "passed": all(c["passed"] for c in check.checks.values()),
        "seconds": time.time() - started,
    }
    (out / "acceptance.json").write_bytes(planning.canonical_json(_jsonable(result)))
    (out / "acceptance.partial.json").unlink(missing_ok=True)
    return _jsonable(result)


def benchmarks(serial: Path, parallel: Path, s_out: dict, p_out: dict, workers: int) -> dict:
    def summarise(run_dir: Path, out: dict, n_workers: int) -> dict:
        timing = [json.loads(x) for x in (run_dir / "timing.jsonl").read_text().splitlines()]
        res = [r for r in out["results"] if r["status"] == "complete"]
        first = {}
        for r in res:
            w = r["worker"]
            first.setdefault(w["pid"], w)
        startup = [w["shard_started"] - w["process_started"] for w in first.values()]
        return {
            "workers": n_workers,
            "executions": len(timing),
            "wall_seconds": out["wall_seconds_measured"],
            "executions_per_hour": 3600 * len(timing) / out["wall_seconds_measured"],
            "execution_seconds_median": statistics.median(t["seconds"] for t in timing),
            "execution_seconds_by_count": _by_count(run_dir, timing),
            "env_build_seconds": [r["env_build_seconds"] for r in res],
            "worker_import_to_first_shard_seconds": startup,
            "worker_max_rss_mb": sorted(
                {r["worker"]["pid"]: r["worker"]["max_rss_kb"] / 1024 for r in res}.values()
            ),
            "record_bytes_median": statistics.median(
                t["record_bytes"] for t in timing if t["record_bytes"]
            ),
            "run_dir_bytes": sum(p.stat().st_size for p in run_dir.rglob("*") if p.is_file()),
        }

    return {
        "serial": summarise(serial, s_out, 1),
        "parallel": summarise(parallel, p_out, workers),
        "machine": {
            "cpus": os.cpu_count(),
            "mem_total_mb": _meminfo("MemTotal"),
            "mem_available_mb": _meminfo("MemAvailable"),
            "swap_total_mb": _meminfo("SwapTotal"),
        },
    }


def _meminfo(key: str) -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith(key + ":"):
                return int(line.split()[1]) / 1024
    except OSError:
        return None
    return None


def _by_count(run_dir: Path, timing: list[dict]) -> dict:
    count = {e["unit_id"]: e["count"] for e in _executions(run_dir)}
    out = {}
    for t in timing:
        out.setdefault(count[t["unit_id"]], []).append(t)
    return {
        d: {
            "median_seconds": statistics.median(x["seconds"] for x in ts),
            "median_record_bytes": statistics.median(
                x["record_bytes"] for x in ts if x["record_bytes"]
            ),
        }
        for d, ts in sorted(out.items())
    }


def projection(serial: Path, resources: dict) -> dict:
    """Stage A time and storage from the measured per-count execution time and record size
    (D = 0, 4, 8 measured; other counts linearly interpolated)."""
    by = resources["serial"]["execution_seconds_by_count"]
    xs = sorted(by)
    secs = {d: float(np.interp(d, xs, [by[x]["median_seconds"] for x in xs])) for d in range(9)}
    size = {
        d: float(np.interp(d, xs, [by[x]["median_record_bytes"] for x in xs])) for d in range(9)
    }
    # Stage A executions per count: roots x (2 references + 40 stochastic) + 2 repeats.
    per_count = {0: 4 * 42 + 2} | {d: 6 * 42 + 2 for d in range(1, 9)}
    serial_seconds = sum(per_count[d] * secs[d] for d in range(9))
    speedup = resources["serial"]["wall_seconds"] / resources["parallel"]["wall_seconds"]
    retained = {d: (4 if d == 0 else 6) * 2 + 4 for d in range(9)}  # audit pairs + repeat pairs
    retained_bytes = sum(retained[d] * size[d] for d in range(9))
    return {
        "executions": sum(per_count.values()),
        "serial_execution_hours": serial_seconds / 3600,
        "measured_parallel_speedup": speedup,
        "parallel_wall_hours_estimate": serial_seconds / speedup / 3600,
        "predetermined_retained_records": sum(retained.values()),
        "predetermined_retained_gb": retained_bytes / 1e9,
        "note": "excludes anomaly-retained records (at most 2 per root, action and anomaly "
        "code) and environment builds; per-count time interpolated from D = 0, 4, 8",
    }


# --- Stage B worker path (diagnostic) ------------------------------------------------------------

# Its own seed domain and geometry generator (never the study's or the other acceptance
# plan's): one count, two roots, the first a Stage A root. Its Stage B therefore executes an
# existing-prefix root's new draw (r01) and a newly introduced root's references and draws.
# The spec is registered at run time in this process and in each worker (pool initializer);
# plan.py is unchanged.
STAGE_B_ACCEPTANCE = planning.StudySpec(
    study="stoch_pilot_v1_stage_b_acceptance",
    noise_label="s1_5mm_3deg",
    entropy_label="robot_uncertainty/stochastic pilot v1/stage B acceptance (diagnostic)",
    root_prefix="acb",
    quotas=((1, (("broad", 2),)),),
    stage_a_prefix=(("broad", 1),),
    master_draws=2,
    stage_a_draws=1,
    sigma_xy=0.005,
    sigma_yaw=math.radians(3.0),
)


def register_stage_b_spec() -> None:
    planning.SPECS.setdefault(STAGE_B_ACCEPTANCE.study, STAGE_B_ACCEPTANCE)


def _stage_b_pool(workers: int):
    import concurrent.futures as cf
    import multiprocessing

    return cf.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=register_stage_b_spec,
    )


def _tree(path: Path) -> dict:
    return {
        str(p.relative_to(path)): planning.sha256_bytes(p.read_bytes())
        for p in sorted(path.rglob("*"))
        if p.is_file()
    }


def stage_b_acceptance(out: Path, workers: int) -> dict:
    """One bounded physical check of the Stage B worker path: a diagnostic Stage A run, then
    a Stage B run created from it and executed by spawned workers (stage.json loaded and
    checked in each), its real R4 records validated from the persisted evidence."""
    from robot_uncertainty.sim import replay
    from robot_uncertainty.stochastic import combined

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    check = _Checks(out)
    started = time.time()
    register_stage_b_spec()
    plan_dir, a_dir, b_dir = out / "plan", out / "stage-a", out / "stage-b"
    planning.write_plan(plan_dir, STAGE_B_ACCEPTANCE, log=lambda m: print(m, flush=True))
    plan, sha = planning.verify_plan(plan_dir, log=lambda m: None)
    first, new = plan["roots"]
    check(
        "diagnostic plan: own seed domain, one Stage A root and one new root",
        [r["stage_a"] for r in plan["roots"]] == [True, False]
        and plan["spec"]["study"] not in (planning.STUDY.study, planning.ACCEPTANCE.study),
        plan_sha256=sha,
        seed_domain=plan["spec"]["study"],
        roots=[r["root_id"] for r in plan["roots"]],
    )
    running.create_run(plan_dir, a_dir, "diagnostic", workers)
    a_out = running.execute(a_dir, workers, pool_factory=_stage_b_pool)
    a_run, a_plan = running.load_run(a_dir)
    va = validate.validate_aggregate(a_dir, a_run, a_plan)
    check("Stage A (diagnostic) complete and valid", a_out["complete"], units=a_run["units"])
    a_tree = _tree(a_dir)
    refusal = _refused(
        lambda: running.create_run(
            plan_dir, a_dir / "shards" / "new-report", "diagnostic", workers, "B", a_dir
        )
    )
    check(
        "a Stage B destination beneath Stage A is refused before any write",
        "refused" in refusal.get("error", "")
        and not (a_dir / "shards" / "new-report").exists()
        and _tree(a_dir) == a_tree,
        refusal=refusal,
    )
    b_run = running.create_run(plan_dir, b_dir, "diagnostic", workers, "B", a_dir)
    compat = b_run["compatibility"]
    check(
        "Stage B created: frozen definition, Stage A binding, policy, physical contract",
        b_run["units"] == 10
        and b_run["stage_a"] == validate.stage_a_binding(a_dir, a_run, va)
        and b_run["stop_conditions"]["technical_halt"] == running.TECHNICAL_HALT["B"]
        and len(set(compat["physical_contract_sha256"].values())) == 1,
        units=b_run["units"],
        schedule_sha256=b_run["schedule_sha256"],
        stage_definition_sha256=b_run["stage_definition_sha256"],
        compatibility=compat,
    )
    b_out = running.execute(b_dir, workers, pool_factory=_stage_b_pool)
    b_run, b_plan = running.load_run(b_dir)
    vb = validate.validate_aggregate(b_dir, b_run, b_plan)  # every retained record decoded
    ex = {e["unit_id"]: e for e in vb["executions"]}
    fid, nid = first["root_id"], new["root_id"]
    wanted = (
        [f"{fid}/r01/a{s}" for s in (0, 1)]
        + [f"{nid}/ref/a{s}" for s in (0, 1)]
        + [f"{nid}/r{k:02d}/a{s}" for k in (0, 1) for s in (0, 1)]
    )
    labelled = all(ex[u]["status"] != "technical" and ex[u]["has_record"] for u in wanted)
    crn = all(
        ex[f"{r}/r{k:02d}/a0"]["perturbation"]
        == ex[f"{r}/r{k:02d}/a1"]["perturbation"]
        == {x: p[x] for x in ("perturbation_id", "dx", "dy", "dyaw")}
        for r, root in ((fid, first), (nid, new))
        for k, p in enumerate(root["perturbations"])
        if f"{r}/r{k:02d}/a0" in ex
    )
    refs = all(ex[f"{nid}/ref/a{s}"]["perturbation"] is None for s in (0, 1))
    decoded = {}
    for e in vb["executions"]:
        if e["retained"]:
            payload = (validate.shard_dir(b_dir, e["root_id"]) / e["retained"]["file"]).read_bytes()
            rec = replay.decode_replay(payload)
            decoded[e["unit_id"]] = {
                "record_id": rec.record_id == e["record_id"],
                "status": rec.status,
                "perturbation_id": None
                if rec.perturbation is None
                else rec.perturbation.perturbation_id,
                "implementation_id": rec.identity.implementation_id,
            }
    check(
        "Stage B through the worker path: an existing root's new draw and a new root's "
        "references and draws, both actions, real R4 records, persisted evidence valid",
        b_out["complete"]
        and set(ex) == {u["unit_id"] for u in validate.schedule(b_plan)}
        and labelled
        and crn
        and refs
        and vb["repeats"]["approved"] == vb["repeats"]["planned"] == 2
        and any(u.startswith(fid) for u in decoded)
        and any(u.startswith(nid) for u in decoded)
        and all(d["record_id"] for d in decoded.values()),
        executions={u: {k: ex[u][k] for k in ("status", "y", "record_id")} for u in ex},
        retained_records=decoded,
        repeats=vb["repeats"],
        worker_results=b_out["results"],
    )
    union = combined.combine(
        plan, [(a_run, a_plan, va["executions"]), (b_run, b_plan, vb["executions"])]
    )
    check(
        "the two runs combine into exactly the design; Stage A untouched",
        Counter(e["kind"] for e in union) == {"stochastic": 8, "reference": 4, "repeat": 4}
        and _tree(a_dir) == a_tree,
        kinds=dict(Counter(e["kind"] for e in union)),
        sources=dict(Counter(e["source"]["stage"] for e in union)),
    )
    result = {
        "checks": check.checks,
        "passed": all(c["passed"] for c in check.checks.values()),
        "seconds": time.time() - started,
    }
    (out / "acceptance.json").write_bytes(planning.canonical_json(_jsonable(result)))
    (out / "acceptance.partial.json").unlink(missing_ok=True)
    return _jsonable(result)
