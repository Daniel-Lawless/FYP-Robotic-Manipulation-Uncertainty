"""The schedule, the evidence layout and the one semantic validator of a stage's evidence.

A stage is defined by its roots (per root: the planned rollouts executed, whether the two
deterministic references are, and the audit rollout) and its predetermined repeats. Stage A's
definition is derived from the plan's stage_a section exactly as before; Stage B's is
derived from the plan alone (outcome-blind, see stage_b_definition), frozen in the Stage B
run directory and bound to it by hash. Stage D is a development dataset's single stage
(devplan.py): its definition is part of the frozen development plan itself (one draw of
both actions per root, no references, audit roots and repeats), and its technical halt is
bound to its own schedule (technical_halt). Every unit keeps the plan's root, action, draw,
perturbation and seed-key identities, so the stages' unit ids are disjoint and their union
is the full design.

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
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from robot_uncertainty.sim import replay
from robot_uncertainty.stochastic import plan as planning

RUN_VERSION = 2
# The pre-declared stop policy, persisted in run.json and validated strictly against these:
# the technical halt is 1% of the stage's executions, rounded down (2,202; 11,706). A
# development stage (D) has no fixed size: its threshold is 1% of its own schedule's
# executions, rounded down (technical_halt; 300 of m3_dev_v1's 30,060).
TECHNICAL_HALT = {"A": 22, "B": 117}
# The stages of a formal evaluation plan (robot_uncertainty.formal.schedule). They halt on the
# first committed technical failure: more than 0, plus those the owner has since approved as
# permanently missing measurements (approved_technical).
FORMAL_STAGES = ("C", "R", "K")
STAGES = ("A", "B", "D", *FORMAL_STAGES)
MIN_FREE_BYTES = 5 * 2**30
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
# Additional identity of a formal execution: its scientific (or repeat) identity, the family
# whose draws it shares, and its analysis block.
FORMAL_UNIT_FIELDS = ("execution_id", "parent_root_id", "block")
SHARD_ENTRIES = {"attempts", "replays", "INFLIGHT.json", "COMPLETE.json"}


class RunError(RuntimeError):
    """The run cannot proceed (refused before or between attempts)."""


class EvidenceError(RunError):
    """Evidence that is not the planned, rule-conforming evidence of this run."""


RECORD_FIELDS = ("record_id", "identity_id", "implementation_id", "identity_status")


def is_hex_id(value) -> bool:
    """A sha256 hex digest (record and identity ids are)."""
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def record_presence_problems(s: dict) -> list[str]:
    """has_record is a boolean; with a record, a valid record_id and identity_id and the
    implementation and identity status (technical partial records included); without one,
    none of those fields."""
    has = s.get("has_record")
    if has is True:
        if not is_hex_id(s.get("record_id")) or not is_hex_id(s.get("identity_id")):
            return ["a record without a valid record_id or identity_id"]
        if any(type(s.get(k)) is not str or not s.get(k) for k in RECORD_FIELDS[2:]):
            return ["a record without its implementation or identity status"]
        return []
    if has is False:
        present = [k for k in RECORD_FIELDS if s.get(k) is not None]
        return [f"record fields {present} without a record"] if present else []
    return [f"has_record {has!r} is not a boolean"]


def unit_fields(unit: dict) -> tuple[str, ...]:
    """The identity fields a summary copies from its planned unit."""
    return UNIT_FIELDS + (FORMAL_UNIT_FIELDS if "execution_id" in unit else ())


def digest(value) -> str:
    return planning.sha256_bytes(planning.canonical_json(value))


def technical_halt(stage: str, units: int) -> int:
    """The stage's technical-failure threshold (more committed technical attempts halt)."""
    if stage == "D":
        return units // 100
    if stage in FORMAL_STAGES:
        return 0
    return TECHNICAL_HALT[stage]


APPROVALS = "technical-approvals"


APPROVAL_VERSION = 2
APPROVAL_KEYS = {"unit_ids", "reference", "halted", "time"}  # the first (M3.4c) records
APPROVAL_BINDING = {"approval_version", "run_id", "plan_sha256"}


def historical_diagnostic(run: dict) -> bool:
    """An M3.4c diagnostic run: diagnostic, and created before formal runs recorded their
    binding digest. Only its approvals may lack the run and plan binding."""
    return run.get("mode") == "diagnostic" and "binding_sha256" not in run


def technical_markers(run_dir: Path) -> set[str]:
    """The committed technical failures by unit (their markers; temporary files excluded)."""
    folder = Path(run_dir) / "technical"
    if not folder.is_dir():
        return set()
    return {n.replace("__", "/") for n in os.listdir(folder) if not n.startswith(".")}


def approved_technical(run_dir: Path, run: dict, required=frozenset()) -> set[str]:
    """Units of a formal run whose committed technical failure the owner has approved as a
    permanently missing measurement (run.approve_technical). They are never executed again.

    Coverage is by identity: every record is well formed, carries the current version and names
    this exact run and plan (only the M3.4c diagnostic runs' records, historical_diagnostic,
    are bound by their units alone), refers to its halt, and names only committed technical
    failures of this run, each in one record only, none of them in a required repeat
    comparison (required: required_units; protocol 31.3, never waivable). Anything else
    refuses the run rather than granting an allowance."""
    folder = Path(run_dir) / APPROVALS
    if not folder.is_dir():
        return set()
    if run.get("stage") not in FORMAL_STAGES:
        raise EvidenceError("technical approvals exist only in a formal stage")
    committed = technical_markers(run_dir)
    out: set[str] = set()
    for name in sorted(os.listdir(folder)):
        if name.startswith("."):  # an unpublished temporary file
            continue
        try:
            record = json.loads((folder / name).read_bytes()) if name.endswith(".json") else None
        except ValueError:
            record = None
        problems = approval_problems(record, run, name)
        units = record.get("unit_ids", []) if isinstance(record, dict) else []
        if not problems:
            problems += [f"{u} is approved twice" for u in units if u in out]
            problems += [
                f"{u} is not a committed technical failure" for u in units if u not in committed
            ]
            problems += [
                f"{u} leaves a required repeat comparison unavailable: never waivable"
                for u in units
                if u in required
            ]
        if problems:
            raise EvidenceError(f"technical approval {name} does not validate: {problems}")
        out |= set(units)
    return out


def approval_problems(record, run: dict, name: str) -> list[str]:
    if not name.removesuffix(".json").isdigit() or not isinstance(record, dict):
        return ["not an approval record"]
    keys = set(record)
    allowed = [APPROVAL_KEYS | APPROVAL_BINDING]
    if historical_diagnostic(run):
        allowed.append(APPROVAL_KEYS)
    if keys not in allowed:
        return [f"fields {sorted(keys)}: an approval names its version, run and plan"]
    out = []
    units, halted = record["unit_ids"], record["halted"]
    if (
        not isinstance(units, list)
        or not units
        or not all(isinstance(u, str) for u in units)
        or units != sorted(set(units))
    ):
        out.append("unit_ids must be a nonempty sorted list of distinct units")
    if not isinstance(record["reference"], str) or not record["reference"].strip():
        out.append("no owner decision referenced")
    if (
        not isinstance(halted, dict)
        or "technical failures" not in str(halted.get("reason"))
        or (halted.get("unit_id") is not None and halted.get("unit_id") not in units)
    ):
        out.append("not the record of a technical halt of these units")
    if not isinstance(record["time"], (int, float)):
        out.append("time")
    if APPROVAL_BINDING <= keys and (
        record["approval_version"] != APPROVAL_VERSION
        or record["run_id"] != run.get("run_id")
        or record["plan_sha256"] != run.get("plan_sha256")
    ):
        out.append("an approval of another run or plan")
    return out


def required_units(plan: dict, index: StageIndex | None = None) -> set[str]:
    """Every unit of the plan's stage in a required original-repeat comparison."""
    idx = _index(plan, index)
    out = set()
    for root in idx.roots:
        units = root_units(plan, root, idx)
        out |= {u["unit_id"] for u in units if in_required_comparison(units, u)}
    return out


def technical_accounting(run_dir: Path, run: dict, plan: dict, executions, index=None) -> set:
    """A completed formal stage: its committed technical failures (from the validated shards),
    their markers and the owner's validated approvals are exactly the same units."""
    committed = {e["unit_id"] for e in executions if e["status"] == "technical"}
    markers = technical_markers(run_dir)
    approved = approved_technical(run_dir, run, required_units(plan, index))
    if not committed == markers == approved:
        raise EvidenceError(
            "the technical failures, their markers and the owner's approvals differ: "
            f"unmarked {sorted(committed - markers)}, unexplained markers "
            f"{sorted(markers - committed)}, unapproved {sorted(committed - approved)}"
        )
    return committed


def in_required_comparison(units: list[dict], unit: dict) -> bool:
    """unit is a predetermined repeat or the original one reproduces (protocol 31.3)."""
    if unit["kind"] == "repeat":
        return True
    return unit["kind"] == "stochastic" and any(
        u["kind"] == "repeat" and u["rollout"] == unit["rollout"] and u["slot"] == unit["slot"]
        for u in units
    )


def stop_policy_problems(run: dict) -> list[str]:
    """run.json's stop_conditions are exactly its stage's policy (integers, no other keys)."""
    stage = run.get("stage")
    if stage not in STAGES:
        return [f"unknown stage {stage!r}"]
    units = run.get("units")
    if stage == "D" and (type(units) is not int or units < 1):
        return [f"a development run without a schedule size ({units!r})"]
    want = {"technical_halt": technical_halt(stage, units), "min_free_bytes": MIN_FREE_BYTES}
    got = run.get("stop_conditions")
    if (
        not isinstance(got, dict)
        or set(got) != set(want)
        or any(type(got[k]) is not int or got[k] != v for k, v in want.items())
    ):
        return [f"stop_conditions {got!r} are not Stage {stage}'s policy {want}"]
    return []


def outside_inputs(dest: Path, inputs: dict[str, Path]) -> Path:
    """dest resolved (symlinks followed, missing descendants allowed), refused if it is any
    input or lies beneath one; checked before anything is written."""
    out = Path(dest).resolve()
    for name, path in inputs.items():
        path = Path(path).resolve()
        if out == path or path in out.parents:
            raise RunError(f"{dest} resolves to {out}, inside the {name} {path}: refused")
    return out


# --- the schedule -----------------------------------------------------------------------------


def stage_a_definition(plan: dict) -> dict:
    return {
        "stage": "A",
        "roots": [
            {
                "root_id": r["root_id"],
                "rollouts": [0, plan["stage_a"]["draws"]],
                "references": True,
                "audit_rollout": r["audit_rollout"],
            }
            for r in plan["roots"]
            if r["stage_a"]
        ],
        "repeats": plan["stage_a"]["repeats"],
    }


def stage_b_definition(plan: dict) -> dict:
    """Stage B from the frozen plan alone (no outcome is read): draws stage_a_draws..M-1 of
    every Stage A root; draws 0..M-1 and both references of every other root; one audit
    rollout per root among its Stage B draws; and one repeat root per distractor count (any
    of the count's roots) at a rollout >= stage_a_draws, so every repeat's original is a new
    Stage B execution. Selections are sha256 choices (plan.selection_hash) with their own
    purposes, never Stage A's."""
    spec = planning.SPECS[plan["spec"]["study"]]
    first, m = plan["stage_a"]["draws"], spec.master_draws
    roots, repeats = [], []
    for r in plan["roots"]:
        lo = first if r["stage_a"] else 0
        roots.append(
            {
                "root_id": r["root_id"],
                "rollouts": [lo, m],
                "references": not r["stage_a"],
                "audit_rollout": lo
                + planning.selection_hash(spec, "stage-b-audit", r["root_id"]) % (m - lo),
            }
        )
    for count in spec.counts():
        here = [r for r in plan["roots"] if r["count"] == count]
        if not here:
            continue
        root = here[planning.selection_hash(spec, "stage-b-repeat-root", str(count)) % len(here)]
        rollout = first + planning.selection_hash(spec, "stage-b-repeat-rollout", str(count)) % (
            m - first
        )
        repeats.append(
            {"count": count, "root_id": root["root_id"], "rollout": rollout, "order": [1, 0]}
        )
    return {"stage": "B", "roots": roots, "repeats": repeats}


def study_spec(plan: dict):
    """The plan's study specification: the stochastic pilot's (plan.SPECS), a development
    dataset's (devplan.SPECS) or a formal evaluation's (formal.config.SPECS). The first two
    give the seed key's study and noise label and the Option C scales; seed_source gives a
    formal scene's."""
    from robot_uncertainty.stochastic import devplan

    study = plan["spec"]["study"]
    if plan.get("plan_kind") == "formal_evaluation":
        from robot_uncertainty.formal import config

        if study not in config.SPECS:
            raise RunError(f"unknown formal study {study!r}")
        return config.SPECS[study]
    spec = devplan.SPECS.get(study) if devplan.is_dev_plan(plan) else planning.SPECS.get(study)
    if spec is None:
        raise RunError(f"unknown study {study!r}")
    return spec


def seed_source(spec, root: dict) -> tuple:
    """(namespace, root id) of a root's perturbation key. A formal scene draws from its parent
    family's key in the family's study, whatever the scene; every other root from its own."""
    if "seed_root_id" in root:
        return spec.namespace(root["seed_study"]), root["seed_root_id"]
    return spec, root["root_id"]


def derived_stage(plan: dict, stage: str) -> dict:
    """The definition a run of a separately frozen stage (B, C, R, K) must have."""
    return plan["stages"][stage] if stage in FORMAL_STAGES else stage_b_definition(plan)


def stage_view(plan: dict, definition: dict) -> dict:
    """The plan as seen by a run of another stage (the plan itself is never changed)."""
    return {**plan, "stage": definition}


def stage_definition(plan: dict) -> dict:
    return plan.get("stage") or stage_a_definition(plan)


@dataclass(frozen=True)
class StageIndex:
    """One plan view's stage, indexed once so that per-root lookups take constant time. The
    plan is only read (never changed); the index is bound to the plan object it was built
    from, and functions given both refuse an index of another plan (or stage view).
    Lookups keep the linear scans' semantics they replace: plan roots by id as before
    (the last of a repeated id, as the former dict), a root's stage entry and repeat the
    first with its id (as next() did)."""

    plan: dict
    spec: object
    stage: dict
    roots: tuple  # the stage's plan roots, in stage order
    by_id: dict  # root_id -> plan root (every root of the plan)
    planned: dict  # root_id -> the root's stage entry
    repeats: dict  # root_id -> the root's repeat entry

    def root(self, root_id: str) -> dict | None:
        """The stage's plan root with this id, or None when it is not a stage root."""
        return self.by_id[root_id] if root_id in self.planned else None


def stage_index(plan: dict) -> StageIndex:
    """Index the plan's stage (O(roots)); build once per plan view and pass it on."""
    stage = stage_definition(plan)
    by_id = {r["root_id"]: r for r in plan["roots"]}
    planned: dict = {}
    for x in stage["roots"]:
        planned.setdefault(x["root_id"], x)
    repeats: dict = {}
    for x in stage["repeats"]:
        repeats.setdefault(x["root_id"], x)
    return StageIndex(
        plan=plan,
        spec=study_spec(plan),
        stage=stage,
        roots=tuple(by_id[x["root_id"]] for x in stage["roots"]),
        by_id=by_id,
        planned=planned,
        repeats=repeats,
    )


def _index(plan: dict, index: StageIndex | None) -> StageIndex:
    if index is None:
        return stage_index(plan)
    if index.plan is not plan:
        raise RunError("the stage index was built for another plan (or stage view)")
    return index


def stage_roots(plan: dict, index: StageIndex | None = None) -> list[dict]:
    return list(_index(plan, index).roots)


def root_units(plan: dict, root: dict, index: StageIndex | None = None) -> list[dict]:
    """The planned executions of one root of the plan's stage, in execution order, with
    every identity a summary must carry. Without an index the stage is indexed for this
    call (O(roots)); callers iterating over roots pass one index built once."""
    rid = root["root_id"]
    idx = _index(plan, index)
    spec = idx.spec
    planned = idx.planned.get(rid)
    if planned is None:
        raise RunError(f"{rid} is not a root of the plan's stage")
    repeat = idx.repeats.get(rid)
    by_rollout = {p["rollout"]: p for p in root["perturbations"]}
    actions = {a["slot"]: a for a in root["actions"]}
    units = []
    key_spec, key_root = seed_source(spec, root)
    formal = "block" in planned  # a formal stage names its slots, audits and block

    def identity(kind, slot, rollout):
        if not formal:
            return {}
        from robot_uncertainty.formal.schedule import execution_id

        return {
            "execution_id": execution_id(
                plan, root, actions[slot], rollout, repeat=kind == "repeat"
            ),
            "parent_root_id": root["parent_root_id"],
            "block": planned["block"],
        }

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
                "seed_key": None
                if p is None
                else list(planning.seed_key(key_spec, key_root, rollout)),
                "perturbation": None
                if p is None
                else {k: p[k] for k in ("perturbation_id", "dx", "dy", "dyaw")},
                "perturbation_id": None if p is None else p["perturbation_id"],
                "action_id": actions[slot]["action_id"],
                "snapshot_id": root["snapshot"]["snapshot_id"],
                "retain": retain,
                **identity(kind, slot, rollout),
            }
        )

    if planned["references"]:
        for s in (0, 1):
            unit("reference", s, None, f"{rid}/ref/a{s}", [])
    audited = planned["audit_rollouts"] if formal else [planned["audit_rollout"]]
    for r in range(*planned["rollouts"]):
        for s in planned["slots"] if formal else (0, 1):
            retain = []
            if r in audited:
                retain.append("audit")
            if repeat and r == repeat["rollout"]:
                retain.append("repeat_original")
            unit("stochastic", s, r, f"{rid}/r{r:02d}/a{s}", retain)
    if repeat:
        r = repeat["rollout"]
        for s in repeat["order"]:
            unit("repeat", s, r, f"{rid}/rep{r:02d}/a{s}", ["repeat"])
    return units


def schedule(plan: dict, index: StageIndex | None = None) -> list[dict]:
    idx = _index(plan, index)
    return [u for r in idx.roots for u in root_units(plan, r, idx)]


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
        for k in unit_fields(unit)
        if s.get(k) != unit[k]
    ]
    status = s.get("status")
    if status not in LABELS:
        return p + [f"status {status!r}"]
    if s.get("y") != LABELS[status]:
        p.append(f"label y={s.get('y')!r} contradicts status {status}")
    has = s.get("has_record")
    p += record_presence_problems(s)
    if status == "technical":
        if s.get("technical_cause") not in TECHNICAL_CAUSES:
            p.append(f"technical cause {s.get('technical_cause')!r}")
        if not isinstance(s.get("error"), str) or not s["error"]:
            p.append("technical error message missing")
        if "outcome_id" in s:
            p.append("a technical attempt carries an outcome")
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


def repeat_accounting(plan: dict, executions: list[dict], index: StageIndex | None = None) -> dict:
    """Every predetermined repeat row: approved, unresolved (with reasons) or absent."""
    rows = {e["unit_id"]: e for e in executions if e["kind"] == "repeat"}
    planned, out = [], Counter()
    stage = stage_definition(plan) if index is None else _index(plan, index).stage
    for rep in stage["repeats"]:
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
    index: StageIndex | None = None,
) -> dict:
    """Validate a root's committed evidence (a prefix of its units when partial). Raises
    EvidenceError listing every problem. Returns the summaries, timing, completion and the
    files outside committed evidence (in-flight marker, temporary and unreferenced files) for
    recovery to classify; a strict (not partial) validation refuses any of those."""
    idx = _index(plan, index)
    root = idx.root(root_id)
    if root is None:
        raise EvidenceError(f"{root_id} is not a root of the run's stage")
    d = shard_dir(run_dir, root_id)
    units = root_units(plan, root, idx)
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
    identities: dict[str, object] = {}  # the retained records' execution identities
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
            identities[record.identity.identity_id] = record.identity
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
        "identities": identities,
    }


# --- whole runs ---------------------------------------------------------------------------------


def validate_run(
    run_dir: Path,
    run: dict,
    plan: dict,
    *,
    records: bool = True,
    index: StageIndex | None = None,
) -> dict:
    """A complete, unstopped run: every root strictly valid, exactly one result per planned
    unit in schedule order, and nothing else in shards/. The stage is indexed once."""
    run_dir = Path(run_dir)
    policy = stop_policy_problems(run)
    if policy:
        raise EvidenceError(f"the run's stop policy does not validate: {policy}")
    stops = stop_records(run_dir)
    if stops:
        raise EvidenceError(
            f"the run stopped and is not a complete experiment: {[n for n, _ in stops]}"
        )
    idx = _index(plan, index)
    expected = schedule(plan, idx)
    roots = [r["root_id"] for r in idx.roots]
    if run["roots"] != roots or run["units"] != len(expected):
        raise EvidenceError("run.json does not describe the plan's stage")
    present = sorted(p.name for p in (run_dir / "shards").iterdir())
    if present != sorted(roots):
        raise EvidenceError(
            f"shards/ holds {sorted(set(present) ^ set(roots))[:10]} beyond or short of the plan"
        )
    executions, timing, replay_bytes, identities = [], [], 0, {}
    for rid in roots:
        v = validate_root(run_dir, run, plan, rid, records=records, index=idx)
        executions += v["summaries"]
        timing += v["timing"]
        replay_bytes += v["replay_bytes"]
        identities.update(v["identities"])
    ids = [e["unit_id"] for e in executions]
    if ids != [u["unit_id"] for u in expected] or len(set(ids)) != len(ids):
        raise EvidenceError("the executions are not exactly one result per planned unit")
    if run.get("stage") in FORMAL_STAGES:
        technical_accounting(run_dir, run, plan, executions, idx)
    return {
        "executions": executions,
        "timing": timing,
        "replay_bytes": replay_bytes,
        "repeats": repeat_accounting(plan, executions, idx),
        "identities": [identities[k] for k in sorted(identities)],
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


def validate_aggregate(
    run_dir: Path,
    run: dict,
    plan: dict,
    *,
    records: bool = True,
    index: StageIndex | None = None,
) -> dict:
    """The aggregate files are exactly the content of the validated shards."""
    run_dir = Path(run_dir)
    v = validate_run(run_dir, run, plan, records=records, index=index)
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


# --- Stage B: binding to Stage A and the physical contract ----------------------------------


def stage_a_binding(run_dir: Path, run: dict, v: dict) -> dict:
    """What a Stage B run binds of its validated Stage A run (v: validate_aggregate)."""
    return {
        "run_id": run["run_id"],
        "mode": run["mode"],
        "plan_sha256": run["plan_sha256"],
        "schedule_sha256": run["schedule_sha256"],
        "units": run["units"],
        "implementation_id": run["implementation_id"],
        "aggregate_sha256": planning.sha256_bytes((Path(run_dir) / "aggregate.json").read_bytes()),
        "executions_sha256": v["aggregate"]["executions_sha256"],
        "identity_ids": sorted(i.identity_id for i in v["identities"]),
    }


# Runner sources schedule, persist, validate and analyse executions and may differ between
# the stages' implementations: every input they pass to R4 (snapshot bytes, action_id,
# perturbation bits, evaluation_id) is checked against the frozen plan at every attempt, and
# R4 itself executes, traces and labels. Everything else in an identity's implementation is
# the physical contract and must be identical: the semantic versions, every other source
# (the simulator, primitives, outcome rules, R3/R4, plan.py, which builds the environment and
# the actions, and diagnostics.py, which defines summaries and retention), configuration,
# library versions, verified dependencies and the runtime (platform and thread settings).
# devplan.py and devset.py plan, assemble and load development datasets: the decision
# states, observations, actions and draws devplan freezes are checked against the plan at
# every attempt like any plan's, and the environment, actions and PlaceParams the runner
# executes with remain plan.py's.
RUNNER_SOURCES = frozenset(
    f"src/robot_uncertainty/stochastic/{n}.py"
    for n in (
        "__init__", "__main__", "acceptance", "analyse", "combined", "run", "validate",
        "devplan", "devset",
    )
)  # fmt: skip


def physical_contract(identity) -> dict:
    return {
        "identity_version": identity.version,
        "semantic_versions": [list(x) for x in identity.semantic_versions],
        "sources": sorted([p, h] for p, h in identity.sources if p not in RUNNER_SOURCES),
        "configuration": [list(x) for x in identity.configuration],
        "versions": [list(x) for x in identity.versions],
        "dependencies": [list(x) for x in identity.dependencies],
        "runtime": [list(x) for x in identity.runtime],
    }


def contract_compatibility(stage_a: list, stage_b: list) -> dict:
    """Stage B's execution identities against Stage A's retained ones: every identity clean,
    one physical contract per stage, and the same contract in both. Implementation ids may
    then differ only through runner sources (listed)."""
    problems, contracts = [], {}
    for name, ids in (("stage_a", stage_a), ("stage_b", stage_b)):
        if not ids:
            problems.append(f"{name}: no execution identity")
            continue
        problems += [
            f"{name}: identity {i.identity_id[:12]} is {i.status}"
            for i in ids
            if i.status != "clean"
        ]
        if len({digest(physical_contract(i)) for i in ids}) > 1:
            problems.append(f"{name}: its identities have different physical contracts")
        contracts[name] = physical_contract(ids[0])
    runner = []
    if len(contracts) == 2:
        a, b = contracts["stage_a"], contracts["stage_b"]
        for k in sorted(k for k in a if a[k] != b[k]):
            if k == "sources":
                x, y = dict(map(tuple, a[k])), dict(map(tuple, b[k]))
                k += f" {sorted(f for f in x.keys() | y.keys() if x.get(f) != y.get(f))}"
            problems.append(f"physical contract differs: {k}")
        ra, rb = (
            {f: h for f, h in ids[0].sources if f in RUNNER_SOURCES} for ids in (stage_a, stage_b)
        )
        runner = sorted(f for f in ra.keys() | rb.keys() if ra.get(f) != rb.get(f))
    return {
        "compatible": not problems,
        "problems": problems,
        "physical_contract_sha256": {k: digest(c) for k, c in contracts.items()},
        "implementation_ids": {
            k: sorted({i.implementation_id for i in ids})
            for k, ids in (("stage_a", stage_a), ("stage_b", stage_b))
        },
        "runner_sources_changed": runner,
        "runner_sources": sorted(RUNNER_SOURCES),
    }


def fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
