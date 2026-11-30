from __future__ import annotations

import argparse
import dataclasses
import datetime
import sys
from pathlib import Path

from robot_uncertainty.analysis.outputs import prepare_output_dir, tree_digest
from robot_uncertainty.dataset.files import (
    DatasetError,
    create_new,
    dumps,
    load_npz,
    loads,
    loads_lines,
    read_bytes,
)
from robot_uncertainty.dataset.planning import audit_selected
from robot_uncertainty.sim import replay

# Execution-regeneration evidence for a finalised dataset (spec 11.2, the approved
# proportionate procedure): every action the existing pre-declared 5% hash rule selected
# (planning.audit_selected, the same rule that decided which records were retained) is
# executed again from its stored canonical snapshot, with the stored action and evaluation,
# and compared with the original record through R4's own comparator.
#
# What it establishes: reproducibility of the audited sample, never of unaudited actions.
# What it cannot establish: that an independent process produced the files. A copied
# dataset or copied records compare identical; the report records when and with which
# implementation identity the runner ran, which is information, not proof.

# Operational requirements for genuine (clean) acceptance, which no file here can check:
# - both the original generation and this runner run from committed, unmodified sources,
#   so every original and regenerated identity is "clean" (use no --diagnostic option);
# - every generation attempt, including interrupted and resumed ones, keeps its own log,
#   written failure-preservingly (set -o pipefail; ... 2>&1 | tee <log>), and all of those
#   logs are reviewed and listed in the audit's history evidence.

VERIFICATION_VERSION = 1
RESULTS = (
    "approved",  # complete, R4-identical and approved, same full identity and record_id
    "approved_provenance_only",  # complete, R4-identical; identities differ in provenance only
    "matched_incomplete",  # both technical, partial traces agree: reproduced, never approved
    "mismatch",  # any execution, identity, observation, feature, action or evaluation difference
    "unresolved",  # the evidence cannot establish equivalence either way
    "missing_evidence",  # a record the rule requires is absent
)
# ExecutionIdentity fields that describe provenance (repository state, loaded modules,
# runtime settings) and not the implementation; implementation_id covers the rest.
PROVENANCE_ONLY_FIELDS = frozenset(
    {"git_commit", "git_changes", "problems", "status", "loaded_modules", "runtime", "identity_id"}
)
STATEMENT = (
    "Verification files cannot prove that an independent process executed them; a copied "
    "dataset or copied records are not independent execution evidence. The result covers "
    "only the audit-selected actions."
)


def identity_differences(a: replay.ExecutionIdentity, b: replay.ExecutionIdentity) -> list[str]:
    return [f.name for f in dataclasses.fields(a) if getattr(a, f.name) != getattr(b, f.name)]


def compare_execution(
    original_status: str,
    original,
    regenerated,
    *,
    original_cause: str = "",
    regenerated_cause: str | None = "",
) -> dict:
    """Classify one audit-selected action from its original and regenerated records
    (ReplayRecord or None). A complete pair is approved only through R4's compare_replays;
    matching outcome summaries never suffice."""
    labelled = original_status in ("success", "failure", "abort")
    if labelled and original is None:
        return {"result": "missing_evidence", "detail": "the retained original record is absent"}
    if labelled:
        if regenerated is None or regenerated.status == "incomplete":
            return {"result": "mismatch", "detail": "the regeneration did not complete"}
        cmp = replay.compare_replays(original, regenerated)
        if cmp.verdict != "identical":
            return {
                "result": "mismatch",
                "detail": f"R4 verdict {cmp.verdict}: "
                f"{cmp.category} {cmp.field} {list(cmp.differences)[:3]}",
            }
        if not cmp.approved:
            return {"result": "unresolved", "detail": "R4-identical but provenance is unverifiable"}
        diffs = identity_differences(original.identity, regenerated.identity)
        if not diffs:
            if original.record_id != regenerated.record_id:
                return {"result": "mismatch", "detail": "same identity, different record_id"}
            return {"result": "approved", "detail": "identical record and identity"}
        if set(diffs) <= PROVENANCE_ONLY_FIELDS:
            return {
                "result": "approved_provenance_only",
                "identity_differences": diffs,
                "detail": "R4-identical execution; identities differ only in provenance",
            }
        return {
            "result": "unresolved",
            "identity_differences": diffs,
            "detail": "identities differ beyond provenance with the same implementation",
        }
    # The original was a technical execution: reproduced at best, never approved. Its
    # structured cause must recur (incidental message text is not compared).
    if not original_cause or regenerated_cause is None:
        return {"result": "unresolved", "detail": "technical cause evidence is missing"}
    if regenerated_cause != original_cause:
        return {
            "result": "mismatch",
            "detail": f"technical cause {original_cause!r} became {regenerated_cause!r}",
        }
    if original is None:
        if regenerated is None:
            return {
                "result": "unresolved",
                "detail": "neither execution kept a record; no trace to compare",
            }
        return {"result": "mismatch", "detail": "the original kept no record, the regeneration did"}
    if regenerated is None:
        return {"result": "mismatch", "detail": "the original kept a record, the regeneration none"}
    if regenerated is None or regenerated.status != "incomplete":
        return {
            "result": "mismatch",
            "detail": "the original was incomplete, the regeneration "
            + ("kept no record" if regenerated is None else "completed"),
        }
    cmp = replay.compare_replays(original, regenerated)
    if cmp.prerequisites or cmp.category:
        return {
            "result": "mismatch",
            "detail": f"incomplete traces differ: {cmp.prerequisites} {cmp.category} {cmp.field}",
        }
    return {
        "result": "matched_incomplete",
        "detail": "both incomplete with agreeing partial traces",
    }


def selected_examples(config: dict, examples: list[dict]) -> list[str]:
    """The pre-declared hash rule, recomputed from the planned examples alone."""
    return sorted(e["example_id"] for e in examples if audit_selected(config, e["example_id"]))


def _replay_name(example_id: str) -> str:
    return example_id.replace("/", "__") + ".replay"


def _counts(items: list[dict]) -> dict:
    counts = {r: sum(i["result"] == r for i in items) for r in RESULTS}
    counts["selected"] = len(items)
    counts["executed"] = sum(i["regenerated_status"] != "not_run" for i in items)
    counts["comparable"] = sum(
        i["original_record_id"] is not None and i["regenerated_record_id"] is not None
        for i in items
    )
    return counts


# --- the runner (simulator) ------------------------------------------------------------------


def verify_dataset(
    dataset: Path,
    out_dir: Path,
    *,
    predecessor_paths: dict | None = None,
    allow_diagnostic: bool = False,
) -> dict:
    """Regenerate the plan, re-execute every audit-selected action from its stored
    snapshot and compare it with the original; writes the regenerated records and
    verification.json to out_dir and never changes the dataset."""
    from robot_uncertainty.dataset.config import check_runtime, load_config
    from robot_uncertainty.dataset.execution import (
        FATAL_RUNNER_ERRORS,
        TECHNICAL,
        Session,
        pre_action,
        spec_for,
    )
    from robot_uncertainty.dataset.observations import (
        differences,
        flat42,
        from_arrays,
        from_observation,
    )
    from robot_uncertainty.dataset.planning import build_plan, load_predecessors
    from robot_uncertainty.dataset.validate import open_for_analysis
    from robot_uncertainty.sim import decision

    dataset = Path(dataset)
    predecessor_paths = predecessor_paths or {}
    out = prepare_output_dir(out_dir, [dataset, *predecessor_paths.values()])
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    before = tree_digest(dataset)
    dataset_dir = open_for_analysis(
        dataset, predecessor_paths=predecessor_paths, allow_diagnostic=allow_diagnostic
    )
    config = load_config(read_bytes(dataset / "config.json"))
    check_runtime(config)
    plan = build_plan(config, load_predecessors(config, predecessor_paths))
    (out / "plan").mkdir()
    plan_files = {}
    for name, data in (
        ("proposals.jsonl", plan.proposals),
        ("roots_planned.jsonl", plan.roots_planned),
        ("plan.json", plan.plan),
    ):
        create_new(out / "plan" / name, data)
        plan_files[name] = read_bytes(dataset / "plan" / name) == data
    examples = loads_lines(read_bytes(dataset_dir / "examples.jsonl"))
    outcomes = {o["example_id"]: o for o in loads_lines(read_bytes(dataset_dir / "outcomes.jsonl"))}
    by_id = {e["example_id"]: e for e in examples}
    selected = selected_examples(config, examples)
    session = Session(config, diagnostic=True)  # its env and evaluation; nothing is persisted
    (out / "replays").mkdir()
    items = []
    try:
        for example_id in selected:
            row, outcome = by_id[example_id], outcomes[example_id]
            root_dir = dataset / "roots" / row["root_id"]
            snapshot = decision.decode_snapshot(read_bytes(root_dir / "snapshot.r3"))
            stored = from_arrays(load_npz(read_bytes(root_dir / "observation.npz")))
            stored_flat = load_npz(read_bytes(root_dir / "flat42.npz"))["x"][row["slot"]]
            spec = spec_for(row)
            item = {
                "example_id": example_id,
                "root_id": row["root_id"],
                "slot": row["slot"],
                "original_status": outcome["status"],
                "original_record_id": outcome["record_id"],
                "action_id_match": spec.action_id == row["action_id"],
                "evaluation_id_match": (
                    session.evaluation.evaluation_id == config["evaluation"]["evaluation_id"]
                ),
            }
            restore_error = None
            try:
                restored = decision.restore_decision(session.env, snapshot)
            except (decision.DecisionMismatch, decision.InadmissibleDecision) as caught:
                restore_error = f"{type(caught).__name__}: {caught}"
            if restore_error is None:
                again = from_observation(restored, *session._base_pose(), config["task"])
                item["observation_differences"] = differences(stored, again)
                item["flat42_match"] = (
                    flat42(again, pre_action(row)).tobytes() == stored_flat.tobytes()
                )
            else:  # the decision itself did not reproduce: a mismatch, never a crash
                item["observation_differences"] = [f"restoration failed: {restore_error}"]
                item["flat42_match"] = False
            error, cause = None, ""
            try:
                regenerated = replay.execute_from_snapshot(
                    session.env, snapshot, spec, session.evaluation
                )
            except TECHNICAL as caught:
                regenerated, error = caught.record, f"{type(caught).__name__}: {caught}"
                cause = technical_cause(caught)
            except FATAL_RUNNER_ERRORS as caught:  # the R3 decision contract broke
                regenerated, error = None, f"{type(caught).__name__}: {caught}"
                cause = f"fatal:{type(caught).__name__}"
            original = None
            if outcome["audit"] is not None and (root_dir / outcome["audit"]).is_file():
                original = replay.decode_replay(read_bytes(root_dir / outcome["audit"]))
            item["regenerated_cause"] = cause
            item.update(_classify(item, outcome, original, regenerated))
            item["regenerated_status"] = "no_record" if regenerated is None else regenerated.status
            item["regenerated_record_id"] = None if regenerated is None else regenerated.record_id
            item["regenerated_error"] = error
            item["replay_file"] = None
            if regenerated is not None:
                item["replay_file"] = f"replays/{_replay_name(example_id)}"
                create_new(out / item["replay_file"], replay.encode_replay(regenerated))
            items.append(item)
    finally:
        session.close()
    manifest = loads(read_bytes(dataset_dir / "MANIFEST.json"))
    report = {
        "verification_version": VERIFICATION_VERSION,
        "dataset_id": config["dataset_id"],
        "config_id": config["config_id"],
        "dataset_path": str(dataset.resolve()),
        "dataset_tree_sha256": before,
        "manifest_deterministic_sha256": manifest["deterministic_sha256"],
        "original_unchanged": tree_digest(dataset) == before,
        "plan": {
            "files_byte_equal": plan_files,
            "regenerated_byte_equal": all(plan_files.values()),
        },
        "selection": {
            "rule": "planning.audit_selected over every planned example",
            "planned_examples": len(examples),
            "selected": selected,
        },
        "items": items,
        "counts": _counts(items),
        "started_at": started,
        "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "statement": STATEMENT,
    }
    create_new(out / "verification.json", dumps(report))
    return report


def technical_cause(error) -> str:
    """The dataset's structured technical cause of an R4 execution error."""
    return "execution_failed" if isinstance(error, replay.ExecutionFailed) else "incomplete_trace"


def _classify(item: dict, outcome: dict, original, regenerated) -> dict:
    found = compare_execution(
        outcome["status"],
        original,
        regenerated,
        original_cause=outcome["technical_cause"],
        regenerated_cause=item.get("regenerated_cause"),
    )
    extra = []
    if item["observation_differences"]:
        extra.append(f"restored observation differs in {item['observation_differences']}")
    if not item["flat42_match"]:
        extra.append("flat42 does not recompute from the restored observation")
    if not item["action_id_match"] or not item["evaluation_id_match"]:
        extra.append("the stored action or evaluation does not reproduce its identity")
    if extra:
        return {**found, "result": "mismatch", "detail": "; ".join([found["detail"], *extra])}
    return found


# --- the audit's check of a verification report (simulator-free) --------------------------


PLAN_FILES = ("proposals.jsonl", "roots_planned.jsonl", "plan.json")
REGENERATED_STATUSES = ("success", "failure", "abort", "incomplete", "no_record")
ITEM_TYPES = {
    "example_id": (str,),
    "root_id": (str,),
    "slot": (int,),
    "original_status": (str,),
    "original_record_id": (str, type(None)),
    "regenerated_status": (str,),
    "regenerated_record_id": (str, type(None)),
    "regenerated_cause": (str, type(None)),  # None or absent: no cause evidence
    "regenerated_error": (str, type(None)),
    "observation_differences": (list,),
    "flat42_match": (bool,),
    "action_id_match": (bool,),
    "evaluation_id_match": (bool,),
    "result": (str,),
    "detail": (str,),
    "replay_file": (str, type(None)),
}
REPORT_TYPES = {
    "verification_version": (int,),
    "dataset_id": (str,),
    "config_id": (str,),
    "dataset_tree_sha256": (str,),
    "original_unchanged": (bool,),
    "plan": (dict,),
    "selection": (dict,),
    "items": (list,),
    "counts": (dict,),
    "statement": (str,),
}


def _typed(record, types: dict) -> list[str]:
    if type(record) is not dict:
        return ["not an object"]
    return [
        f"{k} has the wrong type"
        for k, allowed in types.items()
        if type(record.get(k)) not in allowed or (k not in record)
    ]


def _inside(vdir: Path, relative: str) -> Path | None:
    """vdir/relative if it is a regular file inside vdir that no symlink leads out of."""
    if relative.startswith("/") or ".." in Path(relative).parts:
        return None
    path = vdir / relative
    if path.is_symlink() or not path.is_file():
        return None
    return path if path.resolve().is_relative_to(vdir.resolve()) else None


def _cause_consistent(item: dict) -> bool:
    status, cause = item["regenerated_status"], item["regenerated_cause"]
    if cause is None:  # missing evidence: technical originals stay unresolved
        return True
    if status in ("success", "failure", "abort"):
        return cause == ""
    if status == "incomplete":
        return cause in ("execution_failed", "incomplete_trace")
    return cause in ("execution_failed", "incomplete_trace") or cause.startswith("fatal:")


def check_verification(
    path: Path, dataset: Path, config: dict, examples: list[dict], outcomes: list[dict]
) -> dict:
    """Read a verification report and check it against the dataset itself: the same files
    (tree digest), the saved regenerated plan against the frozen plan, the same recomputed
    selection with exactly one well-typed item per selected action, every association with
    the authoritative examples and outcomes, every regenerated record file (confined to the
    verification directory) and every classification and count re-derived through R4.
    Observation and feature agreement need the simulator and are taken from the runner
    (a stated trust assumption); no file can show that an independent process ran."""
    vdir, dataset = Path(path), Path(dataset)
    resolved, data = vdir.resolve(), dataset.resolve()
    if resolved == data or resolved.is_relative_to(data) or data.is_relative_to(resolved):
        raise DatasetError("the verification input is (an alias of) the dataset or contains it")
    problems = []
    try:
        report = loads(read_bytes(vdir / "verification.json"))
    except (OSError, ValueError) as error:
        report = None
        problems.append(f"verification.json is unreadable: {error}")
    structural = _typed(report, REPORT_TYPES) if report is not None else []
    if structural:
        problems += [f"report: {p}" for p in structural]
        report = report if type(report) is dict else {}
    report = report or {}
    if report.get("verification_version") != VERIFICATION_VERSION:
        problems.append("unsupported verification version")
    if (report.get("dataset_id"), report.get("config_id")) != (
        config["dataset_id"],
        config["config_id"],
    ):
        problems.append("the report is for another dataset or configuration")
    if report.get("dataset_tree_sha256") != tree_digest(dataset):
        problems.append("the report was made from other dataset files")
    if report.get("original_unchanged") is not True:
        problems.append("the runner does not report the dataset unchanged")
    # The regenerated plan, read from the saved files, never from a reported boolean.
    plan_equal = {}
    for name in PLAN_FILES:
        saved = _inside(vdir, f"plan/{name}")
        plan_equal[name] = saved is not None and read_bytes(saved) == read_bytes(
            dataset / "plan" / name
        )
    plan_regenerated = all(plan_equal.values())
    if not plan_regenerated:
        problems.append(f"the saved regenerated plan differs or is missing: {plan_equal}")
    if report.get("plan", {}).get("regenerated_byte_equal") is not plan_regenerated:
        problems.append("the report's plan claim disagrees with the saved plan files")
    selected = selected_examples(config, examples)
    if report.get("selection", {}).get("selected") != selected:
        problems.append("the report's selection is not the pre-declared rule's")
    raw = report.get("items", []) if type(report.get("items")) is list else []
    ids = [i.get("example_id") if type(i) is dict else None for i in raw]
    duplicated = sorted({i for i in ids if ids.count(i) > 1 and i is not None})
    if duplicated:
        problems.append(f"duplicate items for {duplicated}")
    if sorted(set(ids) - set(selected), key=str):
        problems.append(f"unexpected items {sorted(set(ids) - set(selected), key=str)}")
    if sorted(set(selected) - set(ids)):
        problems.append(f"missing items for {sorted(set(selected) - set(ids))}")
    example_of = {e["example_id"]: e for e in examples}
    outcome_of = {o["example_id"]: o for o in outcomes}
    rederived = []
    for item in raw:
        if type(item) is not dict or item.get("example_id") not in example_of:
            continue
        example_id = item["example_id"]
        item = {**item, "regenerated_cause": item.get("regenerated_cause")}
        typing = _typed(item, ITEM_TYPES)
        if typing:
            problems.append(f"{example_id}: {typing}")
            continue
        row, outcome = example_of[example_id], outcome_of[example_id]
        if (item["root_id"], item["slot"]) != (row["root_id"], row["slot"]):
            problems.append(f"{example_id}: root or slot is not the example's")
        if (item["original_status"], item["original_record_id"]) != (
            outcome["status"],
            outcome["record_id"],
        ):
            problems.append(f"{example_id}: original status or record id is not the dataset's")
        if item["regenerated_status"] not in REGENERATED_STATUSES or not _cause_consistent(item):
            problems.append(f"{example_id}: regenerated status and cause are inconsistent")
        if item["result"] not in RESULTS:
            problems.append(f"{example_id}: unknown result {item['result']!r}")
        root_dir = dataset / "roots" / row["root_id"]
        original = None
        if outcome["audit"] is not None and (root_dir / outcome["audit"]).is_file():
            original = replay.decode_replay(read_bytes(root_dir / outcome["audit"]))
        expected_file = (
            None
            if item["regenerated_status"] == "no_record"
            else f"replays/{_replay_name(example_id)}"
        )
        regenerated, missing = None, False
        if item["replay_file"] != expected_file:
            problems.append(
                f"{example_id}: replay path {item['replay_file']!r} is not "
                f"the expected {expected_file!r}"
            )
        elif expected_file is not None:
            file = _inside(vdir, expected_file)
            if file is None:
                missing = True  # absent, or a symlink/alias that may leave the directory
            else:
                regenerated = replay.decode_replay(read_bytes(file))
                if (regenerated.record_id, regenerated.status) != (
                    item["regenerated_record_id"],
                    item["regenerated_status"],
                ):
                    problems.append(f"{example_id}: the regenerated record is not the reported")
        elif item["regenerated_record_id"] is not None:
            problems.append(f"{example_id}: a record id without a regenerated record")
        if missing:
            found = {
                "result": "missing_evidence",
                "detail": "the regenerated record is absent or not a file inside the "
                "verification directory",
            }
            if Path(vdir / expected_file).is_symlink():
                problems.append(f"{example_id}: the regenerated record path is a symlink")
        else:
            found = _classify(item, outcome, original, regenerated)
            if found["result"] != item["result"]:
                problems.append(
                    f"{example_id}: reported {item['result']}, evidence gives {found['result']}"
                )
        rederived.append({**item, **found})
    counts = _counts(rederived)
    # Declared counts must be the report's own items' counts; each item's result was checked
    # against the evidence above, so missing evidence stays missing (not a contradiction).
    declared = [
        i
        for i in raw
        if type(i) is dict
        and not _typed({**i, "regenerated_cause": i.get("regenerated_cause")}, ITEM_TYPES)
    ]
    if report.get("counts") != _counts(declared):
        problems.append("the report's counts disagree with its own items")
    return {
        "report": report,
        "items": rederived,
        "counts": counts,
        "problems": problems,
        "plan_regenerated": plan_regenerated,
        "path": str(vdir),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="verify_m2_regeneration",
        description="Re-execute the audit-selected actions of a finalised M2 dataset.",
    )
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--predecessor", action="append", default=[], metavar="ID=PATH")
    parser.add_argument("--allow-diagnostic", action="store_true")
    args = parser.parse_args(argv)
    try:
        from robot_uncertainty.dataset.cli import _predecessors

        report = verify_dataset(
            args.dataset,
            args.out_dir,
            predecessor_paths=_predecessors(args.predecessor),
            allow_diagnostic=args.allow_diagnostic,
        )
    except (DatasetError, OSError, ValueError) as error:
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print(dumps(report["counts"]).decode())
    print(
        f"plan regenerated byte-equal: {report['plan']['regenerated_byte_equal']}; "
        f"dataset unchanged: {report['original_unchanged']}"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
