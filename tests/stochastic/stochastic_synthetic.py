"""Synthetic Stage A runs for simulator-free tests: a plan-shaped dict, a run directory, and
scripted attempts whose records are small JSON stand-ins decoded by a substituted
validate.decode. The runner's own commit, recovery, stop, validation and aggregation code
runs unchanged; only _prepare, _attempt, load_run, decode and compare are substituted."""

import dataclasses
import hashlib
import json
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS

from robot_uncertainty.stochastic import plan as planning
from robot_uncertainty.stochastic import run as running
from robot_uncertainty.stochastic import validate

IMPL = "i" * 64
PLAN_SHA = "p" * 64
# A synthetic execution identity: the fields the physical-contract check reads.
IDENTITY = {
    "implementation_id": IMPL,
    "identity_id": "d" * 64,
    "status": "modified",
    "version": 1,
    "semantic_versions": [["record", 3], ["outcome", 2]],
    "sources": [
        ["src/robot_uncertainty/sim/replay.py", "1" * 64],
        ["src/robot_uncertainty/stochastic/diagnostics.py", "2" * 64],
        ["src/robot_uncertainty/stochastic/plan.py", "3" * 64],
        ["src/robot_uncertainty/stochastic/run.py", "4" * 64],
    ],
    "configuration": [["pyproject.toml", "5" * 64]],
    "versions": [["python", "3.12.3"], ["mujoco", "3.3.0"]],
    "dependencies": [["mujoco", "3.3.0", "verified"]],
    "runtime": [["system", "Linux"], ["OMP_NUM_THREADS", "1"]],
    "git_commit": "c" * 40,
}


def identity(**changes):
    """IDENTITY with changes; sources as {path: sha} overrides merge into the manifest."""
    out = {**IDENTITY, **{k: v for k, v in changes.items() if k != "sources"}}
    if "sources" in changes:
        out["sources"] = sorted({**dict(IDENTITY["sources"]), **changes["sources"]}.items())
        out["sources"] = [list(x) for x in out["sources"]]
    return out


def as_identity(d: dict):
    return NS(**{k: tuple(map(tuple, v)) if isinstance(v, list) else v for k, v in d.items()})


def h(*parts) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()


def synthetic_plan(spec=planning.STUDY, draws=20, per_count=None, stage_a_prefix=None):
    """A plan-shaped dict as far as the schedule and validator need. Every root is a Stage
    A root unless stage_a_prefix ({component: n}) makes only the first n of each cell so."""
    per_count = per_count or {0: {"broad": 4}} | {
        d: {"broad": 4, "focused_grasp": 2} for d in range(1, 9)
    }
    roots = []
    for count, cells in per_count.items():
        for component, n in cells.items():
            for k in range(n):
                rid = f"x-d{count}-{component}-{k}"
                roots.append(
                    {
                        "root_id": rid,
                        "count": count,
                        "component": component,
                        "position": k,
                        "stage_a": stage_a_prefix is None or k < stage_a_prefix.get(component, 0),
                        "snapshot": {
                            "snapshot_id": h("snapshot", rid),
                            "compatibility_id": h("environment", count),
                        },
                        "perturbations": [
                            {
                                "rollout": r,
                                "perturbation_id": h(rid, r),
                                "dx": 0.001 * r,
                                "dy": -0.0005 * r,
                                "dyaw": 0.01 * r,
                            }
                            for r in range(spec.master_draws)
                        ],
                        "actions": [
                            {
                                "slot": 0,
                                "is_baseline": True,
                                "action_id": h(rid, 0),
                                "c_grasp_mm": None,
                            },
                            {
                                "slot": 1,
                                "is_baseline": False,
                                "action_id": h(rid, 1),
                                "c_grasp_mm": None,
                            },
                        ],
                    }
                )
    stage = dataclasses.replace(spec, stage_a_draws=draws)
    audit, repeats = planning.stage_a_selections(stage, roots)
    for r in roots:
        r["audit_rollout"] = audit.get(r["root_id"])
    return {
        "spec": {"study": spec.study},
        "roots": roots,
        "stage_a": {
            "draws": draws,
            "repeats": repeats,
            "roots": [r["root_id"] for r in roots if r["stage_a"]],
        },
    }


def make_run(tmp_path, plan, mode="diagnostic", name="run", impl=IMPL):
    """A Stage A run directory, or a Stage B one when plan is a Stage B view, with the
    stage's stop policy (validate.TECHNICAL_HALT, MIN_FREE_BYTES) as create_run persists it."""
    stage = validate.stage_definition(plan)["stage"]
    run_dir = tmp_path / name
    (run_dir / "shards").mkdir(parents=True)
    units = validate.schedule(plan)
    run = {
        "run_version": validate.RUN_VERSION,
        "stage": stage,
        "mode": mode,
        "study": plan["spec"]["study"],
        "plan_dir": str(tmp_path / "plan"),
        "plan_sha256": PLAN_SHA,
        "run_id": validate.digest([name, plan["spec"]["study"]]),
        "roots": [r["root_id"] for r in validate.stage_roots(plan)],
        "units": len(units),
        "schedule_sha256": validate.digest(units),
        "implementation_id": impl,
        "stop_conditions": {
            "technical_halt": validate.TECHNICAL_HALT[stage],
            "min_free_bytes": validate.MIN_FREE_BYTES,
        },
    }
    if run["stage"] == "B":  # frozen as create_run freezes it
        (run_dir / running.STAGE_FILE).write_bytes(planning.canonical_json(plan["stage"]))
        run["stage_definition_sha256"] = planning.sha256_bytes(
            (run_dir / running.STAGE_FILE).read_bytes()
        )
    (run_dir / "run.json").write_bytes(planning.canonical_json(run))
    return run_dir, run


# --- synthetic records ------------------------------------------------------------------------


def record_dict(unit, status, salt="", ident=None):
    """A stand-in record. Its id depends on the root, action, draw and status (not on the
    unit kind), so a repeat of the same outcome has the original's record_id."""
    rid = h(unit["root_id"], unit["slot"], unit["rollout"], status, salt)
    complete = status in ("success", "failure", "abort")
    return {
        "record_id": rid,
        "status": status if complete else "incomplete",
        "snapshot_id": unit["snapshot_id"],
        "action_id": unit["action_id"],
        "perturbation": unit["perturbation"],
        "identity": ident or IDENTITY,
        "outcome": None
        if not complete
        else {
            "y": int(status == "success"),
            "failure_stage": "" if status == "success" else "grasp",
            "abort": "timeout" if status == "abort" else "",
            "dropped": False,
            "flags": [],
            "outcome_id": h("outcome", rid),
        },
        "final_state_id": h("final", rid) if complete else None,
    }


def to_record(d):
    o = d["outcome"]
    return NS(
        record_id=d["record_id"],
        status=d["status"],
        snapshot_id=d["snapshot_id"],
        action=NS(action_id=d["action_id"]),
        perturbation=None if d["perturbation"] is None else NS(**d["perturbation"]),
        identity=as_identity(d["identity"]),
        outcome=None
        if o is None
        else NS(**{**o, "flags": tuple((k, tuple(v)) for k, v in o["flags"])}),
        final_state_id=d["final_state_id"],
    )


def decode(payload: bytes):
    return to_record(json.loads(payload))


def compare(a, b):
    verdict = "identical" if a.record_id == b.record_id else "outcome_mismatch"
    return NS(verdict=verdict, approved=verdict == "identical")


class Script:
    """Scripted attempts: outcomes by unit_id ("success", "failure", "abort", "technical"
    without a record, "partial" technical with an incomplete record), optional per-unit
    hooks run before the outcome, and a thread-safe count of executions per unit."""

    def __init__(self, outcomes=None, hooks=None, salts=None, ident=None):
        self.ident = ident or IDENTITY
        self.outcomes = outcomes or {}
        self.hooks = hooks or {}
        self.salts = salts or {}
        self.calls = Counter()
        self.lock = threading.Lock()
        self.free = 10**15

    def attempt(self, task, ctx, unit):
        with self.lock:
            self.calls[unit["unit_id"]] += 1
        hook = self.hooks.get(unit["unit_id"]) or self.hooks.get("*")
        if hook:
            hook(unit)
        status = self.outcomes.get(unit["unit_id"], "success")
        s = running._base_summary(unit)
        if status == "technical":
            s.update(
                status="technical",
                y=None,
                technical_cause="ExecutionFailed",
                error="synthetic fault",
                record_id=None,
                has_record=False,
            )
            return s, None, None, _timing(unit, None)
        d = record_dict(
            unit,
            "incomplete" if status == "partial" else status,
            self.salts.get(unit["unit_id"], ""),
            self.ident,
        )
        payload = json.dumps(d, sort_keys=True).encode()
        s.update(
            record_id=d["record_id"],
            identity_id=self.ident["identity_id"],
            implementation_id=self.ident["implementation_id"],
            identity_status=self.ident["status"],
            has_record=True,
        )
        if status == "partial":
            s.update(
                status="technical",
                y=None,
                technical_cause="IncompleteTrace",
                error="synthetic incomplete trace",
                anomalies=["technical"],
            )
        else:
            rec = to_record(d)
            s.update(validate.outcome_view(rec))
            s["anomalies"] = []
            s.update(  # the diagnostic fields the reports read (diagnostics.summarize's)
                grasp={"success": status != "failure"},
                timeouts=[],
                wrist={
                    "min_joint_margin_rad": 0.5,
                    "min_margin_joint": "joint7",
                    "joint7_min_margin_rad": 0.5,
                    "joint_limit_proximity": False,
                    "command_clipped_steps": 0,
                    "actuator_saturated_steps": 0,
                },
            )
        return s, to_record(d), payload, _timing(unit, payload)


def _timing(unit, payload):
    return {
        "unit_id": unit["unit_id"],
        "seconds": 0.0,
        "record_bytes": None if payload is None else len(payload),
        "identity_seconds": None,
    }


def _substitutions(plan, run, script):
    roots = {r["root_id"]: r for r in plan["roots"]}
    return [
        (validate, "decode", decode),
        (validate, "compare", compare),
        (running, "load_run", lambda run_dir: (run, plan)),
        # the seam execute and aggregate use (load_run plus the in-invocation verification)
        (running, "load_run_verified", lambda run_dir, verified=None: (run, plan, None)),
        (
            running,
            "_prepare",
            lambda task: {
                "units": validate.root_units(plan, roots[task["root_id"]]),
                "env_build_seconds": 0.0,
            },
        ),
        (running, "_attempt", script.attempt),
        (running, "free_bytes", lambda path: script.free),
    ]


def install(monkeypatch, plan, run, script):
    for obj, name, value in _substitutions(plan, run, script):
        monkeypatch.setattr(obj, name, value)


def install_stages(monkeypatch, plan, script):
    """Substitutions for runs of either stage with the runner's own load_run and worker
    plan loading: only the plan files (verify_plan, load_plan), R4 and attempts are
    synthetic. plan is the plan itself (never a stage view)."""
    by_id = {r["root_id"]: r for r in plan["roots"]}
    for obj, name, value in _substitutions(plan, None, script):
        if name not in ("load_run", "load_run_verified", "_prepare"):
            monkeypatch.setattr(obj, name, value)
    monkeypatch.setattr(planning, "verify_plan", lambda plan_dir, **kw: (plan, PLAN_SHA))
    monkeypatch.setattr(planning, "load_plan", lambda plan_dir: (plan, PLAN_SHA))
    monkeypatch.setitem(running._W, "plan", None)
    monkeypatch.setattr(running.replay, "execution_identity", lambda c: as_identity(script.ident))
    monkeypatch.setattr(
        running,
        "_prepare",
        lambda task: {
            "units": validate.root_units(running._plan(task), by_id[task["root_id"]]),
            "env_build_seconds": 0.0,
        },
    )


def threads(workers):
    return ThreadPoolExecutor(max_workers=workers)


def execute(run_dir, workers=1, **kw):
    return running.execute(run_dir, workers, pool_factory=threads, **kw)


def task_for(run_dir, run, plan, root_id, invocation="test"):
    v = (
        validate.validate_root(run_dir, run, plan, root_id, partial=True)
        if validate.shard_dir(run_dir, root_id).exists()
        else {"summaries": []}
    )
    running.take_ownership(run_dir, invocation)
    return running.make_task(run_dir, run, plan, root_id, v["summaries"], invocation)


def wait_for(predicate, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    raise TimeoutError("condition not reached")


# --- spawned processes (ownership regression) ---------------------------------------------------


def install_plain(plan, run, script):
    """install() without pytest's monkeypatch, for a separate process."""
    for obj, name, value in _substitutions(plan, run, script):
        setattr(obj, name, value)


def worker_init(plan, run, gate_dir):
    """Spawned-worker initializer: synthetic attempts; the first attempt records the worker's
    pid and waits until gate_dir/release exists."""
    from pathlib import Path

    gate_dir = Path(gate_dir)
    state = {"first": True}

    def gate(unit):
        if state["first"]:
            state["first"] = False
            (gate_dir / "worker.pid").write_text(str(__import__("os").getpid()))
            while not (gate_dir / "release").exists():
                time.sleep(0.01)

    install_plain(plan, run, Script(hooks={"*": gate}))


COORDINATOR = """
import json, multiprocessing, sys
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, sys.argv[1])
import stochastic_synthetic as S
from robot_uncertainty.stochastic import run as running

plan, run = json.loads(open(sys.argv[2]).read()), json.loads(open(sys.argv[3]).read())
run_dir, gate_dir = sys.argv[4], sys.argv[5]
S.install_plain(plan, run, S.Script())

def pool(workers):
    return ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                               initializer=S.worker_init, initargs=(plan, run, gate_dir))

running.execute(run_dir, 1, pool_factory=pool)
"""
