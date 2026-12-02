"""The schedule, the evidence layout and the one semantic validator of Stage A evidence.

Recovery, aggregation and analysis all validate through this module: a summary is accepted
only if it is the planned execution (root, action slot, kind, rollout, baseline designation,
action, snapshot and perturbation identities), obeys the status/label rules, carries exactly
the retention the rules require, and agrees with its retained record (decoded, its
associations and outcome checked). Hashes only detect accidental change; the semantic checks
are what make rehashed but altered evidence fail.

Layout of a root's shard (shards/<root_id>/):
  attempts/NNN.json   one committed attempt (summary, replay reference, timing, executor),
                      written once (link), after its replay
  replays/*.replay    retained R4 records (local, canonical names), written before the attempt
  INFLIGHT.json       the attempt being executed (written before it starts, removed after
                      its commit); found on recovery it marks an interrupted attempt
  COMPLETE.json       written once after the last attempt: binds the attempts and replays
  FATAL.json          fatal evidence (with fatal-evidence/): the run cannot be resumed
"""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

from robot_uncertainty.sim import replay
from robot_uncertainty.stochastic import plan as planning

RUN_VERSION = 2
# Full-replay retention beyond the predetermined audit and repeat units: technical failures
# with a partial record, and these anomalies, the first ANOMALY_CAP per (root, slot, code).
RETAINED_ANOMALIES = (
    "held_criterion_grasp",
    "held_criterion_drop",
    "placement_proxy_despite_grasp_or_drop",
    "held_reconstruction_mismatch",
    "held_near_threshold",
    "success_scene_diagnostic",
)
ANOMALY_CAP = 2
LABELS = {"success": 1, "failure": 0, "abort": 0, "technical": None}
TECHNICAL_CAUSES = ("ExecutionFailed", "IncompleteTrace")
UNIT_FIELDS = (
    "unit_id", "root_id", "count", "component", "kind", "slot", "is_baseline", "rollout",
    "seed_key", "perturbation", "action_id", "snapshot_id",
)  # fmt: skip
SHARD_ENTRIES = {"attempts", "replays", "INFLIGHT.json", "COMPLETE.json"}


class RunError(RuntimeError):
    """The run cannot proceed (refused before or between attempts)."""


class EvidenceError(RunError):
    """Evidence that is not the planned, rule-conforming evidence of this run."""


def digest(value) -> str:
    return planning.sha256_bytes(planning.canonical_json(value))


# --- the schedule -----------------------------------------------------------------------------


def root_units(plan: dict, root: dict) -> list[dict]:
    """The planned executions of one Stage A root, in execution order, with every identity
    a summary must carry."""
    rid = root["root_id"]
    spec = planning.SPECS[plan["spec"]["study"]]
    draws = plan["stage_a"]["draws"]
    repeat = next((r for r in plan["stage_a"]["repeats"] if r["root_id"] == rid), None)
    by_rollout = {p["rollout"]: p for p in root["perturbations"]}
    actions = {a["slot"]: a for a in root["actions"]}
    units = []

    def unit(kind, slot, rollout, uid, retain):
        p = None if rollout is None else by_rollout[rollout]
        units.append(
            {
                "index": len(units),
                "unit_id": uid,
                "root_id": rid,
                "count": root["count"],
                "component": root["component"],
                "kind": kind,
                "slot": slot,
                "is_baseline": actions[slot]["is_baseline"],
                "rollout": rollout,
                "seed_key": None if p is None else list(planning.seed_key(spec, rid, rollout)),
                "perturbation": None
                if p is None
                else {k: p[k] for k in ("perturbation_id", "dx", "dy", "dyaw")},
                "perturbation_id": None if p is None else p["perturbation_id"],
                "action_id": actions[slot]["action_id"],
                "snapshot_id": root["snapshot"]["snapshot_id"],
                "retain": retain,
            }
        )

    for s in (0, 1):
        unit("reference", s, None, f"{rid}/ref/a{s}", [])
    for r in range(draws):
        for s in (0, 1):
            retain = []
            if r == root["audit_rollout"]:
                retain.append("audit")
            if repeat and r == repeat["rollout"]:
                retain.append("repeat_original")
            unit("stochastic", s, r, f"{rid}/r{r:02d}/a{s}", retain)
    if repeat:
        r = repeat["rollout"]
        for s in repeat["order"]:
            unit("repeat", s, r, f"{rid}/rep{r:02d}/a{s}", ["repeat"])
    return units


def schedule(plan: dict) -> list[dict]:
    return [u for r in plan["roots"] if r["stage_a"] for u in root_units(plan, r)]


def original_index(units: list[dict], unit: dict) -> int:
    """The stochastic unit a repeat reproduces."""
    return next(
        u["index"]
        for u in units
        if u["kind"] == "stochastic"
        and u["rollout"] == unit["rollout"]
        and u["slot"] == unit["slot"]
    )


# --- layout -----------------------------------------------------------------------------------


def shard_dir(run_dir: Path, root_id: str) -> Path:
    return Path(run_dir) / "shards" / root_id


def attempt_path(d: Path, index: int) -> Path:
    return d / "attempts" / f"{index:03d}.json"


def replay_file(unit: dict) -> str:
    return "replays/" + unit["unit_id"].split("/", 1)[1].replace("/", ".") + ".replay"


def stop_records(run_dir: Path) -> list[tuple[str, str]]:
    """Run-level FATAL.json/HALTED.json and every shard's FATAL.json."""
    run_dir = Path(run_dir)
    out = [
        (name, (run_dir / name).read_text()[:2000])
        for name in ("FATAL.json", "HALTED.json")
        if (run_dir / name).exists()
    ]
    shards = run_dir / "shards"
    if shards.is_dir():
        for p in sorted(shards.glob("*/FATAL.json")):
            out.append((str(p.relative_to(run_dir)), p.read_text()[:2000]))
    return out


# --- R4 access (module level so tests can substitute synthetic records) -----------------------


def decode(payload: bytes):
    return replay.decode_replay(payload)


def compare(left, right):
    return replay.compare_replays(left, right)


def _bits(x) -> bytes:
    return np.float64(x).tobytes()


def outcome_view(record) -> dict:
    """The outcome fields a summary copies from a complete record."""
    o = record.outcome
    return {
        "status": record.status,
        "y": o.y,
        "failure_stage": o.failure_stage,
        "abort": o.abort,
        "dropped": o.dropped,
        "flags": {name: list(items) for name, items in o.flags},
        "outcome_id": o.outcome_id,
        "final_state_id": record.final_state_id,
    }


def complete_record(record) -> bool:
    return record is not None and record.status in ("success", "failure", "abort")


# --- summary rules ------------------------------------------------------------------------------


def summary_problems(unit: dict, s: dict, run: dict) -> list[str]:
    """The summary is the planned unit's and follows the status/label rules."""
    p = [
        f"{k}: {s.get(k)!r} is not the planned {unit[k]!r}"
        for k in UNIT_FIELDS
        if s.get(k) != unit[k]
    ]
    status = s.get("status")
    if status not in LABELS:
        return p + [f"status {status!r}"]
    if s.get("y") != LABELS[status]:
        p.append(f"label y={s.get('y')!r} contradicts status {status}")
    has = s.get("has_record")
    if status == "technical":
        if s.get("technical_cause") not in TECHNICAL_CAUSES:
            p.append(f"technical cause {s.get('technical_cause')!r}")
        if not isinstance(s.get("error"), str) or not s["error"]:
            p.append("technical error message missing")
        if "outcome_id" in s:
            p.append("a technical attempt carries an outcome")
        if has is not True and (has is not False or s.get("record_id") is not None):
            p.append("has_record/record_id inconsistent")
    elif has is not True or not s.get("record_id") or not s.get("outcome_id"):
        p.append("a labelled attempt without its complete record")
    if has:
        if s.get("implementation_id") != run["implementation_id"]:
            p.append("implementation_id is not the run's")
        if run["mode"] == "scientific" and s.get("identity_status") != "clean":
            p.append("identity not clean in a scientific run")
    if (unit["kind"] == "repeat") != ("repeat" in s):
        p.append("repeat evidence present/absent contrary to the unit kind")
    return p


def expected_reasons(unit: dict, s: dict, anomaly_counts: Counter) -> list[str]:
    """Retention reasons the rules require (updates the per-root anomaly counts): the
    predetermined ones, a technical partial record, then capped anomalies. Without a record
    nothing can be retained and the list is empty."""
    if not s.get("has_record"):
        return []
    reasons = list(unit["retain"])
    if s["status"] == "technical":
        reasons.append("technical")
    for code in s.get("anomalies", []):
        key = (unit["slot"], code)
        if code in RETAINED_ANOMALIES and anomaly_counts[key] < ANOMALY_CAP:
            anomaly_counts[key] += 1
            reasons.append(f"anomaly:{code}")
    return reasons


def record_problems(unit: dict, s: dict, record, run: dict) -> list[str]:
    """The retained record is the summary's, of the planned execution."""
    p = []
    if record.record_id != s.get("record_id"):
        p.append("record_id is not the summary's")
    if record.snapshot_id != unit["snapshot_id"]:
        p.append("record snapshot is not the planned decision")
    if record.action.action_id != unit["action_id"]:
        p.append("record action is not the planned action")
    want, got = unit["perturbation"], record.perturbation
    if (want is None) != (got is None):
        p.append("record perturbation presence is not the plan's")
    elif want is not None and (
        got.perturbation_id != want["perturbation_id"]
        or any(_bits(getattr(got, k)) != _bits(want[k]) for k in ("dx", "dy", "dyaw"))
    ):
        p.append("record perturbation is not the planned draw")
    if record.identity.implementation_id != run["implementation_id"]:
        p.append("record implementation_id is not the run's")
    if record.identity.identity_id != s.get("identity_id"):
        p.append("record identity_id is not the summary's")
    if record.identity.status != s.get("identity_status"):
        p.append("summary identity_status contradicts its record")
    if run["mode"] == "scientific" and record.identity.status != "clean":
        p.append("record identity not clean in a scientific run")
    if s.get("status") == "technical":
        if complete_record(record):
            p.append("a technical attempt retains a complete record")
    elif not complete_record(record):
        p.append("a labelled attempt retains an incomplete record")
    else:
        view = outcome_view(record)
        p += [f"summary {k} contradicts its record" for k, v in view.items() if s.get(k) != v]
    return p


# --- reproducibility -----------------------------------------------------------------------------


def repeat_resolution(original: tuple | None, repeat: tuple | None) -> dict:
    """Resolve one predetermined repeat from (summary, record) pairs; either may be absent.
    approved only through R4: both records complete, compare_replays identical and approved,
    the same record_id and the same decision, action, perturbation and implementation.
    Technical attempts, absent rows and absent or partial records stay unresolved; two
    complete records that differ are a disagreement."""
    out = {
        "of": None if original is None else original[0]["unit_id"],
        "original_record_id": None if original is None else original[0].get("record_id"),
    }
    reasons = []
    for name, pair in (("original", original), ("repeat", repeat)):
        if pair is None:
            reasons.append(f"{name} row absent")
            continue
        s, record = pair
        if s["status"] == "technical":
            reasons.append(f"{name} technical ({s.get('technical_cause')})")
        elif record is None:
            reasons.append(f"{name} record unavailable")
        elif not complete_record(record):
            reasons.append(f"{name} record incomplete")
    if reasons:
        out.update(
            resolution="unresolved",
            reasons=reasons,
            verdict=None,
            approved=False,
            same_record_id=None,
        )
        return out
    a, b = original[1], repeat[1]
    cmp = compare(a, b)
    same = a.record_id == b.record_id
    ids = (
        a.snapshot_id == b.snapshot_id
        and a.action.action_id == b.action.action_id
        and (a.perturbation is None) == (b.perturbation is None)
        and (
            a.perturbation is None
            or a.perturbation.perturbation_id == b.perturbation.perturbation_id
        )
        and a.identity.implementation_id == b.identity.implementation_id
    )
    approved = cmp.verdict == "identical" and bool(cmp.approved) and same and ids
    out.update(
        resolution="approved" if approved else "disagree",
        reasons=[]
        if approved
        else [
            f"verdict {cmp.verdict}, approved {cmp.approved}, "
            f"same record_id {same}, identities {ids}"
        ],
        verdict=cmp.verdict,
        approved=bool(cmp.approved),
        same_record_id=same,
    )
    return out


def repeat_accounting(plan: dict, executions: list[dict]) -> dict:
    """Every predetermined repeat row: approved, unresolved (with reasons) or absent."""
    rows = {e["unit_id"]: e for e in executions if e["kind"] == "repeat"}
    planned, out = [], Counter()
    for rep in plan["stage_a"]["repeats"]:
        for slot in rep["order"]:
            uid = f"{rep['root_id']}/rep{rep['rollout']:02d}/a{slot}"
            e = rows.get(uid)
            if e is None:
                item = {
                    "unit_id": uid,
                    "resolution": "unresolved",
                    "reasons": ["repeat row absent"],
                }
            else:
                item = {"unit_id": uid, **e["repeat"]}
            out[item["resolution"]] += 1
            planned.append(item)
    return {
        "planned": len(planned),
        "approved": out["approved"],
        "unresolved": out["unresolved"],
        "disagree": out["disagree"],
        "rows": planned,
    }


# --- shards ---------------------------------------------------------------------------------------


def read_attempts(d: Path, units: list[dict]) -> list[dict]:
    """The committed attempts: contiguous from 000, each the unit at its position."""
    folder = d / "attempts"
    if not folder.is_dir():
        return []
    names = sorted(p.name for p in folder.iterdir() if not p.name.startswith("."))
    if names != [f"{i:03d}.json" for i in range(len(names))]:
        raise EvidenceError(f"{d.name}: attempt files are not contiguous: {names[:5]}...")
    if len(names) > len(units):
        raise EvidenceError(f"{d.name}: more attempts than planned units")
    attempts = []
    for i, name in enumerate(names):
        a = json.loads((folder / name).read_bytes())
        if a.get("index") != i or a.get("unit_id") != units[i]["unit_id"]:
            raise EvidenceError(f"{d.name}/{name}: not the planned unit {units[i]['unit_id']}")
        attempts.append(a)
    return attempts


def complete_content(run: dict, root_id: str, units: list[dict], attempts: list[dict]) -> dict:
    summaries = [a["summary"] for a in attempts]
    return {
        "run_version": RUN_VERSION,
        "root_id": root_id,
        "plan_sha256": run["plan_sha256"],
        "run_id": run["run_id"],
        "units_sha256": digest(units),
        "units": len(units),
        "attempts_sha256": digest(summaries),
        "status_counts": dict(sorted(Counter(s["status"] for s in summaries).items())),
        "replays": {a["replay"]["file"]: a["replay"]["sha256"] for a in attempts if a["replay"]},
    }


def validate_root(
    run_dir: Path,
    run: dict,
    plan: dict,
    root_id: str,
    *,
    partial: bool = False,
    records: bool = True,
) -> dict:
    """Validate a root's committed evidence (a prefix of its units when partial). Raises
    EvidenceError listing every problem. Returns the summaries, timing, completion and the
    files outside committed evidence (in-flight marker, temporary and unreferenced files) for
    recovery to classify; a strict (not partial) validation refuses any of those."""
    root = next((r for r in plan["roots"] if r["root_id"] == root_id and r["stage_a"]), None)
    if root is None:
        raise EvidenceError(f"{root_id} is not a Stage A root of the plan")
    d = shard_dir(run_dir, root_id)
    units = root_units(plan, root)
    problems = []
    # the local inventory: no symlinked directory on the way to the evidence, and no
    # symlinked attempt or replay file (either could point outside the shard)
    linked = [
        str(x.relative_to(run_dir))
        for x in (Path(run_dir) / "shards", d, d / "attempts", d / "replays")
        if x.is_symlink()
    ]
    for folder in ("attempts", "replays"):
        if (d / folder).is_dir():
            linked += [f"{folder}/{x.name}" for x in (d / folder).iterdir() if x.is_symlink()]
    if linked:
        raise EvidenceError(f"shard {root_id}: symlinks escape the local inventory: {linked}")
    unknown = sorted(
        p.name for p in d.iterdir() if p.name not in SHARD_ENTRIES and not p.name.startswith(".")
    )
    if unknown:
        problems.append(f"unexpected shard entries {unknown}")
    attempts = read_attempts(d, units)
    complete = (d / "COMPLETE.json").exists()
    counts: Counter = Counter()
    decoded: dict[int, object] = {}
    needed = {original_index(units, u) for u in units if u["kind"] == "repeat"}
    needed |= {u["index"] for u in units if u["kind"] == "repeat"}
    referenced = set()
    for a, u in zip(attempts, units, strict=False):
        s = a["summary"]
        tag = u["unit_id"]
        problems += [f"{tag}: {x}" for x in summary_problems(u, s, run)]
        want = expected_reasons(u, s, counts)
        ret = s.get("retained")
        if want:
            want_ref = {"file": replay_file(u), "reasons": want}
            if ret != want_ref:
                problems.append(f"{tag}: retention {ret} is not the required {want_ref}")
        elif ret is not None:
            problems.append(f"{tag}: retains a record no rule requires")
        if ret is None:
            if a.get("replay") is not None:
                problems.append(f"{tag}: replay reference without retention")
            continue
        if a.get("replay") is None or a["replay"].get("file") != ret["file"]:
            problems.append(f"{tag}: replay reference is not the retained file")
            continue
        path = d / ret["file"]
        referenced.add(ret["file"])
        if path.parent != d / "replays" or not path.is_file():
            problems.append(f"{tag}: mandatory replay {ret['file']} missing")
            continue
        payload = path.read_bytes()
        if planning.sha256_bytes(payload) != a["replay"]["sha256"]:
            problems.append(f"{tag}: replay bytes are not the committed ones")
            continue
        if records:
            try:
                record = decode(payload)
            except Exception as error:
                problems.append(f"{tag}: retained record does not decode: {error}")
                continue
            problems += [f"{tag}: {x}" for x in record_problems(u, s, record, run)]
            if u["index"] in needed:
                decoded[u["index"]] = record
    # reproducibility: recompute every committed repeat's resolution from its records
    for a, u in zip(attempts, units, strict=False):
        if u["kind"] != "repeat":
            continue
        i = original_index(units, u)
        s = a["summary"]
        if not records:
            continue
        orig = (attempts[i]["summary"], decoded.get(i)) if i < len(attempts) else None
        again = repeat_resolution(orig, (s, decoded.get(u["index"])))
        if s.get("repeat") != again:
            problems.append(f"{u['unit_id']}: repeat evidence is not the R4 resolution {again}")
        if again["resolution"] == "disagree":
            problems.append(f"{u['unit_id']}: a committed repeat disagrees with its original")
    replays = d / "replays"
    present = (
        {f"replays/{p.name}" for p in replays.iterdir() if not p.name.startswith(".")}
        if replays.is_dir()
        else set()
    )
    unreferenced = sorted(present - referenced)
    temporary = sorted(str(p.relative_to(d)) for p in d.rglob(".*") if p.is_file())
    inflight = (
        json.loads((d / "INFLIGHT.json").read_bytes()) if (d / "INFLIGHT.json").exists() else None
    )
    if complete:
        c = json.loads((d / "COMPLETE.json").read_bytes())
        if len(attempts) != len(units):
            problems.append("COMPLETE.json present but attempts are missing")
        elif c != complete_content(run, root_id, units, attempts):
            want = complete_content(run, root_id, units, attempts)
            problems.append(
                f"COMPLETE.json differs in {sorted(k for k in want if c.get(k) != want[k])}"
            )
    if (complete or not partial) and (unreferenced or temporary or inflight):
        problems.append(
            f"files outside committed evidence: inflight={inflight is not None}, "
            f"temporary={temporary}, unreferenced={unreferenced}"
        )
    if not partial and not complete:
        problems.append("the root is not complete")
    if problems:
        raise EvidenceError(f"shard {root_id} does not validate: {problems[:20]}")
    return {
        "root_id": root_id,
        "units": units,
        "summaries": [a["summary"] for a in attempts],
        "timing": [a["timing"] for a in attempts],
        "complete": complete,
        "technical": [a["unit_id"] for a in attempts if a["summary"]["status"] == "technical"],
        "inflight": inflight,
        "temporary": temporary,
        "unreferenced": unreferenced,
        "replay_bytes": sum((d / f).stat().st_size for f in referenced),
    }


# --- whole runs ---------------------------------------------------------------------------------


def validate_run(run_dir: Path, run: dict, plan: dict, *, records: bool = True) -> dict:
    """A complete, unstopped run: every root strictly valid, exactly one result per planned
    unit in schedule order, and nothing else in shards/."""
    run_dir = Path(run_dir)
    stops = stop_records(run_dir)
    if stops:
        raise EvidenceError(
            f"the run stopped and is not a complete experiment: {[n for n, _ in stops]}"
        )
    expected = schedule(plan)
    roots = [r["root_id"] for r in plan["roots"] if r["stage_a"]]
    if run["roots"] != roots or run["units"] != len(expected):
        raise EvidenceError("run.json does not describe the plan's Stage A")
    present = sorted(p.name for p in (run_dir / "shards").iterdir())
    if present != sorted(roots):
        raise EvidenceError(
            f"shards/ holds {sorted(set(present) ^ set(roots))[:10]} beyond or short of the plan"
        )
    executions, timing, replay_bytes = [], [], 0
    for rid in roots:
        v = validate_root(run_dir, run, plan, rid, records=records)
        executions += v["summaries"]
        timing += v["timing"]
        replay_bytes += v["replay_bytes"]
    ids = [e["unit_id"] for e in executions]
    if ids != [u["unit_id"] for u in expected] or len(set(ids)) != len(ids):
        raise EvidenceError("the executions are not exactly one result per planned unit")
    return {
        "executions": executions,
        "timing": timing,
        "replay_bytes": replay_bytes,
        "repeats": repeat_accounting(plan, executions),
    }


def executions_bytes(executions: list[dict]) -> bytes:
    return "".join(json.dumps(s, sort_keys=True) + "\n" for s in executions).encode()


def timing_bytes(timing: list[dict]) -> bytes:
    return "".join(json.dumps(t, sort_keys=True) + "\n" for t in timing).encode()


def aggregate_content(run: dict, plan: dict, v: dict) -> dict:
    ex = v["executions"]
    rep = v["repeats"]
    return {
        "complete": True,
        "run_id": run["run_id"],
        "plan_sha256": run["plan_sha256"],
        "planned_executions": run["units"],
        "executions": len(ex),
        "executions_sha256": planning.sha256_bytes(executions_bytes(ex)),
        "timing_sha256": planning.sha256_bytes(timing_bytes(v["timing"])),
        "kind_counts": dict(sorted(Counter(e["kind"] for e in ex).items())),
        "status_counts": dict(sorted(Counter(e["status"] for e in ex).items())),
        "retained_replays": sum(e["retained"] is not None for e in ex),
        "retained_replay_bytes": v["replay_bytes"],
        "repeats": {k: rep[k] for k in ("planned", "approved", "unresolved", "disagree")},
    }


def validate_aggregate(run_dir: Path, run: dict, plan: dict, *, records: bool = True) -> dict:
    """The aggregate files are exactly the content of the validated shards."""
    run_dir = Path(run_dir)
    v = validate_run(run_dir, run, plan, records=records)
    problems = []
    for name, want in (
        ("executions.jsonl", executions_bytes(v["executions"])),
        ("timing.jsonl", timing_bytes(v["timing"])),
    ):
        if not (run_dir / name).is_file() or (run_dir / name).read_bytes() != want:
            problems.append(f"{name} is not the validated shards' content")
    path = run_dir / "aggregate.json"
    want = aggregate_content(run, plan, v)
    got = json.loads(path.read_bytes()) if path.is_file() else None
    if got != want:
        diff = sorted(k for k in want if (got or {}).get(k) != want[k])
        problems.append(f"aggregate.json differs from the validated shards in {diff}")
    if problems:
        raise EvidenceError(f"the aggregate does not validate: {problems}")
    v["aggregate"] = want
    return v


def fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
