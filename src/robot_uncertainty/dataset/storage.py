from __future__ import annotations

import datetime
import os
import platform
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from robot_uncertainty.dataset.checks import check_root, check_root_consistency, load_identity
from robot_uncertainty.dataset.config import COMPONENTS, QUOTA_BANDS, check_runtime, load_config
from robot_uncertainty.dataset.execution import RootResult, identity_json, pre_action
from robot_uncertainty.dataset.files import (
    DatasetError,
    IntegrityError,
    atomic_write,
    create_new,
    dumps,
    dumps_lines,
    fsync_dir,
    is_hex64,
    list_files,
    load_npz,
    loads,
    loads_lines,
    npz_bytes,
    read_bytes,
    require_real_dir,
    safe_child,
    sha256,
)
from robot_uncertainty.dataset.observations import (
    flat42,
    flat42_arrays,
    from_arrays,
    to_arrays,
)
from robot_uncertainty.dataset.planning import (
    Plan,
    build_plan,
    load_predecessors,
    read_plan,
)

MARKER = "COMPLETE.json"
MARKER_VERSION = 1
MARKER_KEYS = (
    "marker_version",
    "dataset_id",
    "root_id",
    "config_id",
    "plan_sha256",
    "implementation_id",
    "admitted",
    "files",
    "deterministic_sha256",
)
DETERMINISTIC_ROOT_FILES = ("root.json", "snapshot.r3", "observation.npz", "flat42.npz")
ALWAYS_FILES = ("root.json", "timing.json")
ADMITTED_FILES = ("snapshot.r3", "observation.npz", "flat42.npz")
AUDIT_PATH = re.compile(r"audit/a[0-9]+\.replay")
ABANDON_LIMIT = 2
ID_DTYPE = "<U96"
NONDETERMINISTIC_DATASET_FILES = ("timing.jsonl",)


class RecurringCrash(DatasetError):
    """A root reached the abandoned-attempt limit; it stays unresolved (schema 7.3)."""

    def __init__(self, root_id: str, attempts: list[dict]) -> None:
        self.root_id, self.attempts = root_id, attempts
        listing = "; ".join(f"{a['path']}: {a['files'] or 'empty'}" for a in attempts)
        super().__init__(
            f"{root_id} has {len(attempts)} abandoned attempts and needs investigation "
            f"(nothing is synthesised): {listing}"
        )


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


# --- directories ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Dataset:
    out: Path

    @property
    def roots(self) -> Path:
        return self.out / "roots"

    @property
    def abandoned(self) -> Path:
        return self.out / "abandoned"

    @property
    def identities(self) -> Path:
        return self.out / "identities"

    def root_dir(self, root_id: str) -> Path:
        return safe_child(self.roots, root_id)

    def ensure_dirs(self) -> None:
        require_real_dir(self.out, "the dataset directory")
        for d in (self.roots, self.abandoned, self.identities):
            if not os.path.lexists(d):
                d.mkdir()
                fsync_dir(self.out)
            require_real_dir(d, d.name)

    def abandoned_attempts(self, root_id: str) -> list[Path]:
        if not self.abandoned.is_dir():
            return []
        pattern = re.compile(re.escape(root_id) + r"\.([1-9][0-9]*)")
        return sorted(
            (p for p in self.abandoned.iterdir() if pattern.fullmatch(p.name)),
            key=lambda p: int(p.name.rsplit(".", 1)[1]),
        )


def _attempt_report(paths: list[Path]) -> list[dict]:
    report = []
    for p in paths:
        files, problems = list_files(p) if p.is_dir() else ([], ["not a directory"])
        report.append({"path": str(p), "files": files + problems})
    return report


# --- identities -----------------------------------------------------------------------------


def store_identity(ds: Dataset, identity) -> None:
    """identities/<identity_id>.json, content-addressed and immutable."""
    data = dumps(identity_json(identity))
    path = safe_child(ds.identities, f"{identity.identity_id}.json")
    if os.path.lexists(path):
        if os.path.islink(path) or read_bytes(path) != data:
            raise IntegrityError(f"{path} exists with other content")
        return
    atomic_write(path, data)


# --- one root -------------------------------------------------------------------------------


def write_root(
    ds: Dataset, result: RootResult, *, config: dict, plan_sha256: str, implementation_id: str
) -> None:
    """schema 5.1: all artifacts atomically, then COMPLETE.json last."""
    root = result.root
    root_dir = ds.root_dir(root["root_id"])
    if os.path.lexists(root_dir):
        raise DatasetError(f"{root_dir} already exists")
    for identity in result.identities.values():
        store_identity(ds, identity)
    root_dir.mkdir()
    fsync_dir(ds.roots)
    files: dict[str, bytes] = {}
    if root["admitted"]:
        files["snapshot.r3"] = result.snapshot
        files["observation.npz"] = npz_bytes(to_arrays(result.pre))
        files["flat42.npz"] = npz_bytes(flat42_arrays(result.flat))
    files["root.json"] = dumps(root)
    if result.audit:
        (root_dir / "audit").mkdir()
        fsync_dir(root_dir)
        for slot, payload in sorted(result.audit.items()):
            files[f"audit/a{slot}.replay"] = payload
    files["timing.json"] = dumps({**result.timing, "committed_at": now()})
    for name, data in files.items():
        atomic_write(root_dir / name, data)
    if root["admitted"]:  # schema 5.5: the projection recomputes from the persisted bytes
        pre = from_arrays(load_npz(read_bytes(root_dir / "observation.npz")))
        again = npz_bytes(flat42_arrays([flat42(pre, pre_action(r)) for r in root["actions"]]))
        if again != read_bytes(root_dir / "flat42.npz"):
            raise IntegrityError(f"{root['root_id']}: flat42 does not recompute from storage")
    hashes = {name: sha256(data) for name, data in files.items()}
    marker = {
        "marker_version": MARKER_VERSION,
        "dataset_id": config["dataset_id"],
        "root_id": root["root_id"],
        "config_id": config["config_id"],
        "plan_sha256": plan_sha256,
        "implementation_id": implementation_id,
        "admitted": root["admitted"],
        "files": hashes,
        "deterministic_sha256": deterministic_sha256(hashes),
    }
    atomic_write(root_dir / MARKER, dumps(marker))


def deterministic_sha256(hashes: dict[str, str]) -> str:
    pairs = sorted((p, h) for p, h in hashes.items() if p in DETERMINISTIC_ROOT_FILES)
    return sha256(dumps(pairs))


def _check(number: int, name: str, root_id: str, ok: bool, detail: str = "") -> None:
    if not ok:
        raise IntegrityError(f"{root_id}: COMPLETE.json check {number} ({name}) failed: {detail}")


def validate_marker(
    ds: Dataset,
    planned: dict,
    *,
    config: dict,
    plan_sha256: str,
    implementation_id: str | None,
    quota_slot: str | None,
) -> dict:
    """schema 7.2 step 4, in order. Any failure raises IntegrityError and nothing is touched.
    implementation_id None (assembly) accepts any digest; callers then require one id."""
    rid = planned["root_id"]
    root_dir = ds.root_dir(rid)
    require_real_dir(root_dir, "the root directory")
    try:
        marker = loads(read_bytes(root_dir / MARKER))
        parsed = True
    except (OSError, ValueError) as error:
        parsed, detail = False, str(error)
    _check(1, "strict JSON parse", rid, parsed, "" if parsed else detail)
    types_ok = (
        type(marker) is dict
        and set(marker) == set(MARKER_KEYS)
        and type(marker["marker_version"]) is int
        and all(type(marker[k]) is str for k in ("dataset_id", "root_id"))
        and all(
            is_hex64(marker[k])
            for k in ("config_id", "plan_sha256", "implementation_id", "deterministic_sha256")
        )
        and type(marker["admitted"]) is bool
        and type(marker["files"]) is dict
        and bool(marker["files"])
        and all(type(k) is str and is_hex64(v) for k, v in marker["files"].items())
    )
    _check(2, "fields and types", rid, types_ok, f"got {marker!r}"[:300])
    identities = (
        marker["marker_version"] == MARKER_VERSION
        and marker["dataset_id"] == config["dataset_id"]
        and marker["root_id"] == rid == root_dir.name
        and marker["config_id"] == config["config_id"]
        and marker["plan_sha256"] == plan_sha256
        and (implementation_id is None or marker["implementation_id"] == implementation_id)
    )
    _check(3, "identities", rid, identities, "the marker belongs to another run or root")
    paths = set(marker["files"])
    required = set(ALWAYS_FILES) | (set(ADMITTED_FILES) if marker["admitted"] else set())
    allowed = (
        all(p in required or (marker["admitted"] and AUDIT_PATH.fullmatch(p)) for p in paths)
        and required <= paths
        and not any(
            p.startswith("/") or ".." in p.split("/") or p.endswith(".tmp") or p == MARKER
            for p in paths
        )
    )
    _check(4, "artifact paths", rid, allowed, f"files {sorted(paths)}")
    present, problems = list_files(root_dir)
    _check(
        5,
        "inventory",
        rid,
        not problems and set(present) == paths | {MARKER},
        f"present {present}, problems {problems}",
    )
    actual = {p: sha256(read_bytes(root_dir / p)) for p in sorted(paths)}
    _check(
        6,
        "hashes",
        rid,
        actual == marker["files"]
        and deterministic_sha256(actual) == marker["deterministic_sha256"],
        "content changed",
    )
    try:
        root = loads(read_bytes(root_dir / "root.json"))
        check_root_consistency(root, planned, config, marker["admitted"], quota_slot)
        consistent, detail = True, ""
    except (ValueError, IntegrityError) as error:
        consistent, detail = False, str(error)
    _check(7, "root.json consistency", rid, consistent, detail)
    return {"marker": marker, "root": root}


# --- the walk over quota slots (execute, assemble, validate) --------------------------------


@dataclass
class Walk:
    attempts: list[dict] = field(default_factory=list)  # in processing order
    accounting: dict = field(default_factory=dict)


def _cells(config: dict, planned: list[dict]):
    for component in COMPONENTS:
        for band in QUOTA_BANDS:
            roots = [r for r in planned if (r["component"], r["band"]) == (component, band)]
            quota = config["quotas"][component][band]
            if [r["slot_role"] for r in roots] != ["quota"] * min(quota, len(roots)) + [
                "reserve"
            ] * (len(roots) - min(quota, len(roots))):
                raise IntegrityError(f"{component}/{band}: planned slot roles are inconsistent")
            yield component, band, roots[:quota], roots[quota:], quota


def walk(config: dict, planned: list[dict], resolve) -> Walk:
    """spec 7.2 / schema 7.4: each quota slot, then same-split reserves in plan order while
    attempts are inadmissible. resolve(planned_root, quota_slot) -> admitted."""
    w = Walk()
    for component, band, slots, reserves, quota in _cells(config, planned):
        used: set[str] = set()
        cell = {
            "slots": quota,
            "fulfilled": 0,
            "short": 0,
            "attempts": 0,
            "admitted": 0,
            "inadmissible": 0,
            "reserves_planned": len(reserves),
            "reserves_attempted": 0,
            "short_slots": [],
            "unused_reserves": [],
        }
        if len(slots) < quota:
            raise IntegrityError(f"{component}/{band}: the plan has fewer roots than the quota")
        for slot in slots:
            candidate = slot
            while True:
                admitted = resolve(candidate, slot["root_id"])
                w.attempts.append(
                    {
                        "root_id": candidate["root_id"],
                        "quota_slot": slot["root_id"],
                        "admitted": admitted,
                        "planned": candidate,
                    }
                )
                cell["attempts"] += 1
                cell["reserves_attempted"] += candidate["slot_role"] == "reserve"
                cell["admitted" if admitted else "inadmissible"] += 1
                if admitted:
                    cell["fulfilled"] += 1
                    break
                nxt = next(
                    (
                        r
                        for r in reserves
                        if r["root_id"] not in used and r["split"] == slot["split"]
                    ),
                    None,
                )
                if nxt is None:
                    cell["short"] += 1
                    cell["short_slots"].append(slot["root_id"])
                    break
                used.add(nxt["root_id"])
                candidate = nxt
        cell["unused_reserves"] = [r["root_id"] for r in reserves if r["root_id"] not in used]
        if not (
            cell["slots"] == cell["fulfilled"] + cell["short"]
            and cell["attempts"] == cell["admitted"] + cell["inadmissible"]
            and cell["reserves_planned"]
            == cell["reserves_attempted"] + len(cell["unused_reserves"])
        ):
            raise IntegrityError(f"{component}/{band}: quota accounting does not close: {cell}")
        w.accounting[f"{component}/{band}"] = cell
    return w


# --- execute --------------------------------------------------------------------------------


def _load(out: Path, predecessor_paths: dict) -> tuple[dict, list[dict], str]:
    config = load_config(read_bytes(Path(out) / "config.json"))
    load_predecessors(config, predecessor_paths)  # schema 2, before anything is used
    _, planned, plan_sha = read_plan(out, config)
    return config, planned, plan_sha


def execute(out: Path, processor, *, predecessor_paths: dict | None = None) -> Walk:
    """schema 7.1-7.4. processor provides bootstrap(planned) -> identity, implementation_id and
    process(planned, quota_slot) -> RootResult (a Session, or a test double)."""
    ds = Dataset(Path(out))
    if (ds.out / "FINALISED").exists():
        raise DatasetError("the dataset is finalised; execute does nothing")
    config, planned, plan_sha = _load(ds.out, predecessor_paths or {})
    check_runtime(config)
    ds.ensure_dirs()
    processor.bootstrap(planned)
    implementation_id = processor.implementation_id

    def resolve(candidate: dict, quota_slot: str) -> bool:
        rid = candidate["root_id"]
        root_dir = ds.root_dir(rid)
        attempts = ds.abandoned_attempts(rid)
        if len(attempts) >= ABANDON_LIMIT:  # step 1
            raise RecurringCrash(rid, _attempt_report(attempts))
        if os.path.lexists(root_dir):
            if os.path.islink(root_dir) or not root_dir.is_dir():
                raise IntegrityError(f"{root_dir} is not a real directory")
            if os.path.lexists(root_dir / MARKER):  # step 4 then 5
                checked = validate_marker(
                    ds,
                    candidate,
                    config=config,
                    plan_sha256=plan_sha,
                    implementation_id=implementation_id,
                    quota_slot=quota_slot,
                )
                return checked["marker"]["admitted"]
            # step 3: an uncommitted attempt, moved aside whole
            target = safe_child(ds.abandoned, f"{rid}.{len(attempts) + 1}")
            if os.path.lexists(target):  # never replace preserved evidence
                raise IntegrityError(f"{target} already exists")
            os.rename(root_dir, target)
            fsync_dir(ds.roots)
            fsync_dir(ds.abandoned)
            attempts = ds.abandoned_attempts(rid)
            if len(attempts) >= ABANDON_LIMIT:
                raise RecurringCrash(rid, _attempt_report(attempts))
        result = processor.process(candidate, quota_slot)  # step 2 (or 3, from scratch)
        write_root(
            ds, result, config=config, plan_sha256=plan_sha, implementation_id=implementation_id
        )
        return bool(result.root["admitted"])

    return walk(config, planned, resolve)


# --- plan -----------------------------------------------------------------------------------


def write_plan(out: Path, config: dict, predecessor_paths: dict | None = None) -> Plan:
    """config.json first, then plan/ (refuses a directory that already has config.json)."""
    out = Path(out)
    if os.path.lexists(out / "config.json"):
        raise DatasetError(f"{out} already has a config.json; plan never overwrites")
    predecessors = load_predecessors(config, predecessor_paths or {})
    plan = build_plan(config, predecessors)
    out.mkdir(parents=True, exist_ok=True)
    require_real_dir(out, "the dataset directory")
    create_new(out / "config.json", dumps(config))
    (out / "plan").mkdir(exist_ok=False)
    create_new(out / "plan" / "proposals.jsonl", plan.proposals)
    create_new(out / "plan" / "roots_planned.jsonl", plan.roots_planned)
    create_new(out / "plan" / "plan.json", plan.plan)
    return plan


# --- assembly -------------------------------------------------------------------------------


@dataclass
class Assembled:
    files: dict[str, bytes]
    walk: Walk
    roots: list[dict]
    identities: dict
    implementation_ids: set[str]
    statuses: set[str]
    timing: list[dict]


def collect(out: Path, predecessor_paths: dict | None = None) -> Assembled:
    """Validate every required root (marker, then semantic checks) and build the assembled
    files in memory. Raises if any required root is unresolved or inconsistent."""
    ds = Dataset(Path(out))
    config, planned, plan_sha = _load(ds.out, predecessor_paths or {})
    check_runtime(config)
    for d in (ds.roots, ds.identities, ds.abandoned):
        if os.path.lexists(d):  # an absent roots/ just leaves every required root unresolved
            require_real_dir(d, d.name)
    checked: dict[str, dict] = {}

    def resolve(candidate: dict, quota_slot: str) -> bool:
        rid = candidate["root_id"]
        root_dir = ds.root_dir(rid)
        if not os.path.lexists(root_dir) or not os.path.lexists(root_dir / MARKER):
            state = "missing" if not os.path.lexists(root_dir) else "an uncommitted attempt"
            if len(ds.abandoned_attempts(rid)) >= ABANDON_LIMIT:
                state = "stopped by the recurring-crash rule"
            raise IntegrityError(f"required root {rid} is unresolved ({state})")
        result = validate_marker(
            ds,
            candidate,
            config=config,
            plan_sha256=plan_sha,
            implementation_id=None,
            quota_slot=quota_slot,
        )
        checked[rid] = result
        return result["marker"]["admitted"]

    w = walk(config, planned, resolve)
    attempted = {a["root_id"] for a in w.attempts}
    present = {p.name for p in ds.roots.iterdir()} if ds.roots.is_dir() else set()
    if present - attempted:
        raise IntegrityError(
            f"roots/ holds directories that are not attempts: {sorted(present - attempted)}"
        )
    implementation_ids = {c["marker"]["implementation_id"] for c in checked.values()}
    if len(implementation_ids) != 1:
        raise IntegrityError(
            f"roots were produced by several implementations: {sorted(implementation_ids)}"
        )
    implementation_id = next(iter(implementation_ids))
    order = sorted(
        w.attempts,
        key=lambda a: (COMPONENTS.index(a["planned"]["component"]), a["planned"]["index"]),
    )
    roots_rows, examples, outcomes, timing = [], [], [], []
    obs_parts, flat_rows, flat_ids, identity_ids = [], [], [], set()
    for a in order:
        rid = a["root_id"]
        root = checked[rid]["root"]
        root_dir = ds.root_dir(rid)
        artifacts = check_root(ds.out, config, root_dir, root, implementation_id)
        timing.append({"root_id": rid, **loads(read_bytes(root_dir / "timing.json"))})
        row = {k: v for k, v in root.items() if k not in ("actions", "outcomes")}
        row["observation_row"] = len(obs_parts) if root["admitted"] else None
        row["snapshot_file"] = f"roots/{rid}/snapshot.r3" if root["admitted"] else None
        roots_rows.append(row)
        if not root["admitted"]:
            continue
        obs_parts.append((rid, to_arrays(artifacts["pre"])))
        for action, outcome, x in zip(
            root["actions"], root["outcomes"], artifacts["flat"], strict=True
        ):
            examples.append({"root_id": rid, "projection_row": len(flat_rows), **action})
            outcomes.append({"root_id": rid, **outcome})
            flat_rows.append(np.array(x, dtype="<f8"))
            flat_ids.append(action["example_id"])
            identity_ids.add(outcome["identity_id"])
    identities = {i: load_identity(ds.out, i) for i in sorted(identity_ids)}
    _check_unique(roots_rows, examples, outcomes, predecessor_paths or {}, config)
    files = {
        "roots.jsonl": dumps_lines(roots_rows),
        "examples.jsonl": dumps_lines(examples),
        "outcomes.jsonl": dumps_lines(outcomes),
        "observations.npz": npz_bytes(_ragged(obs_parts)),
        "flat42.npz": npz_bytes({**flat42_arrays(flat_rows), "example_id": _ids(flat_ids)}),
        "identities.jsonl": dumps_lines(identity_json(v) for v in identities.values()),
        "accounting.json": dumps(_accounting(w, roots_rows, examples, outcomes)),
        "timing.jsonl": dumps_lines(timing),
    }
    return Assembled(
        files,
        w,
        roots_rows,
        identities,
        implementation_ids,
        {v.status for v in identities.values()},
        timing,
    )


def _ids(values: list[str]) -> np.ndarray:
    if any(len(v) > int(ID_DTYPE[2:]) for v in values):
        raise DatasetError("an identifier is too long for the assembled arrays")
    return np.array(values, dtype=ID_DTYPE).reshape(len(values))


def _ragged(parts: list[tuple[str, dict]]) -> dict[str, np.ndarray]:
    if not parts:
        raise DatasetError("no admitted roots to assemble")
    counts = [len(p["object_name"]) for _, p in parts]
    out = {
        "root_id": _ids([rid for rid, _ in parts]),
        "object_offset": np.concatenate([[0], np.cumsum(counts)]).astype("<i8"),
    }
    for name in parts[0][1]:
        stacked = [p[name] for _, p in parts]
        out[name] = np.concatenate(stacked) if name.startswith("object_") else np.stack(stacked)
    return out


def _accounting(w: Walk, roots: list[dict], examples: list[dict], outcomes: list[dict]) -> dict:
    """schema 7.4 per cell, pair completeness, and missingness by action role, component,
    band and split (spec 6.2)."""
    root_of = {r["root_id"]: r for r in roots}
    role_of = {
        e["example_id"]: ("baseline" if e["is_baseline"] else "alternative") for e in examples
    }
    labelled_by_root: dict[str, list[bool]] = {}
    missing: dict[str, int] = {}
    for o in outcomes:
        labelled_by_root.setdefault(o["root_id"], []).append(o["y"] is not None)
        if o["y"] is None:
            r = root_of[o["root_id"]]
            key = "|".join(
                [
                    role_of[o["example_id"]],
                    r["component"],
                    r["band"],
                    r["split"],
                    o["technical_cause"],
                ]
            )
            missing[key] = missing.get(key, 0) + 1
    inadmissible: dict[str, int] = {}
    for r in roots:
        if not r["admitted"]:
            key = "|".join([r["component"], r["band"], r["split"]])
            inadmissible[key] = inadmissible.get(key, 0) + 1
    complete = sum(all(v) for v in labelled_by_root.values())
    return {
        "cells": w.accounting,
        "pairs": {
            "admitted": len(labelled_by_root),
            "complete": complete,
            "incomplete": len(labelled_by_root) - complete,
        },
        "technical_by_role_component_band_split_cause": dict(sorted(missing.items())),
        "inadmissible_by_component_band_split": dict(sorted(inadmissible.items())),
        "attempts": [{k: a[k] for k in ("root_id", "quota_slot", "admitted")} for a in w.attempts],
    }


def _check_unique(roots, examples, outcomes, predecessor_paths, config) -> None:
    for name, values in (
        ("root_id", [r["root_id"] for r in roots]),
        ("constructor_digest", [r["constructor_digest"] for r in roots]),
        ("example_id", [e["example_id"] for e in examples]),
        ("snapshot_id", [r["snapshot_id"] for r in roots if r["snapshot_id"]]),
        ("record_id", [o["record_id"] for o in outcomes if o["record_id"]]),
    ):
        if len(set(values)) != len(values):
            raise IntegrityError(f"{name} values are not unique")
    for p in load_predecessors(config, predecessor_paths):
        ids = {r["root_id"] for r in p.roots}
        digests = {r["constructor_digest"] for r in p.roots}
        if ids & {r["root_id"] for r in roots} or digests & {
            r["constructor_digest"] for r in roots
        }:
            raise IntegrityError(f"roots repeat predecessor {p.dataset_id}'s plan")


def predecessor_execution_check(roots, outcomes, predecessor_paths, config) -> list[dict]:
    """Execution-id uniqueness against predecessors with verifiable finalised manifests;
    otherwise skipped and reported (schema 8)."""
    report = []
    snapshots = {r["snapshot_id"] for r in roots if r["snapshot_id"]}
    records = {o["record_id"] for o in outcomes if o["record_id"]}
    for p in load_predecessors(config, predecessor_paths):
        try:
            manifest = verify_finalised(p.directory)
        except (DatasetError, OSError, ValueError) as error:
            report.append({"dataset_id": p.dataset_id, "execution_ids": f"skipped: {error}"})
            continue
        del manifest
        d = p.directory / "dataset"
        other_s = {
            r["snapshot_id"] for r in loads_lines(read_bytes(d / "roots.jsonl")) if r["snapshot_id"]
        }
        other_r = {
            o["record_id"] for o in loads_lines(read_bytes(d / "outcomes.jsonl")) if o["record_id"]
        }
        if snapshots & other_s or records & other_r:
            raise IntegrityError(f"execution ids repeat predecessor {p.dataset_id}'s")
        report.append({"dataset_id": p.dataset_id, "execution_ids": "checked"})
    return report


def manifest_for(files: dict[str, bytes]) -> dict:
    hashes = {name: sha256(data) for name, data in files.items()}
    deterministic = sorted(
        (n, h) for n, h in hashes.items() if n not in NONDETERMINISTIC_DATASET_FILES
    )
    return {"files": hashes, "deterministic_sha256": sha256(dumps(deterministic))}


def verify_finalised(out: Path) -> dict:
    """FINALISED, provenance and dataset/MANIFEST.json agree, and every listed file hashes to
    its entry. Checksums detect changed bytes; they do not authenticate a rewriter."""
    out = Path(out)
    require_real_dir(out / "dataset", "dataset/")
    finalised = loads(read_bytes(out / "FINALISED"))
    provenance = read_bytes(out / "provenance.json")
    manifest_bytes = read_bytes(out / "dataset" / "MANIFEST.json")
    if finalised != {
        "provenance_sha256": sha256(provenance),
        "manifest_sha256": sha256(manifest_bytes),
    }:
        raise IntegrityError("FINALISED does not match provenance.json and MANIFEST.json")
    manifest = loads(manifest_bytes)
    _verify_manifest(out / "dataset", manifest)
    return manifest


def _verify_manifest(directory: Path, manifest: dict) -> None:
    present, problems = list_files(directory)
    listed = set(manifest["files"]) | {"MANIFEST.json"}
    if problems or set(present) != listed:
        raise IntegrityError(f"{directory} holds {present}, the manifest lists {sorted(listed)}")
    files = {n: read_bytes(directory / n) for n in manifest["files"]}
    if manifest_for(files) != manifest:
        raise IntegrityError(f"{directory} does not match its MANIFEST.json")


def _git(*args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            capture_output=True,
            text=True,
            timeout=30,
            cwd=Path(__file__).resolve().parents[3],
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout if result.returncode == 0 else None


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def _provenance(
    ds: Dataset, config: dict, assembled: Assembled, manifest: dict, execution_report: list[dict]
) -> dict:
    import mujoco
    import robosuite

    times = [t["committed_at"] for t in assembled.timing]
    dirty = {
        p: (_git("status", "--porcelain=v1", "--untracked-files=all", "--", p) or "").splitlines()
        for p in ("src", "scripts", "pyproject.toml", "data/validation/requirements-lock.txt")
    }
    abandoned = {}
    if ds.abandoned.is_dir():
        for p in sorted(ds.abandoned.iterdir()):
            abandoned.setdefault(p.name.rsplit(".", 1)[0], []).append(p.name)
    outcomes = loads_lines(assembled.files["outcomes.jsonl"])
    roots = {r["root_id"]: r for r in assembled.roots}
    role = {
        e["example_id"]: ("baseline" if e["is_baseline"] else "alternative")
        for e in loads_lines(assembled.files["examples.jsonl"])
    }
    counts: dict = {}
    for o in outcomes:
        r = roots[o["root_id"]]
        key = "|".join(
            [
                r["component"],
                r["band"],
                r["split"],
                role[o["example_id"]],
                o["status"],
                o["technical_cause"],
            ]
        )
        counts[key] = counts.get(key, 0) + 1
    diagnostic = assembled.statuses != {"clean"}
    return {
        "dataset_id": config["dataset_id"],
        "config_id": config["config_id"],
        "diagnostic": diagnostic,
        "git_commit": (_git("rev-parse", "HEAD") or "").strip() or None,
        "git_dirty": dirty,
        "implementation_ids": sorted(assembled.implementation_ids),
        "identities": {i: v.status for i, v in assembled.identities.items()},
        "versions": {
            "python": platform.python_version(),
            "mujoco": mujoco.__version__,
            "robosuite": robosuite.__version__,
            "numpy": np.__version__,
        },
        "platform": {
            "machine": platform.machine(),
            "cpu": _cpu_model(),
            "threads": {
                v: os.environ.get(v, "")
                for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
            },
        },
        "first_commit": min(times) if times else None,
        "last_commit": max(times) if times else None,
        "assembled_at": now(),
        "outcome_counts": counts,
        "accounting": loads(assembled.files["accounting.json"]),
        "abandoned_attempts": abandoned,
        "predecessors": config["predecessors"],
        "predecessor_execution_ids": execution_report,
        "manifest_deterministic_sha256": manifest["deterministic_sha256"],
    }


def assemble(
    out: Path, *, predecessor_paths: dict | None = None, allow_diagnostic: bool = False
) -> dict:
    """schema 6 and 7.5: validate, stage, rename, provenance, FINALISED."""
    ds = Dataset(Path(out))
    if os.path.lexists(ds.out / "FINALISED"):
        raise DatasetError("the dataset is already finalised; assemble refuses")
    config = load_config(read_bytes(ds.out / "config.json"))
    assembled = collect(ds.out, predecessor_paths)
    if assembled.statuses != {"clean"} and not allow_diagnostic:
        raise DatasetError(
            f"identity statuses {sorted(assembled.statuses)}: this would be a "
            "diagnostic dataset; pass --diagnostic to assemble it as one"
        )
    execution_report = predecessor_execution_check(
        assembled.roots,
        loads_lines(assembled.files["outcomes.jsonl"]),
        predecessor_paths or {},
        config,
    )
    manifest = manifest_for(assembled.files)
    final_dir, staging = ds.out / "dataset", ds.out / "dataset.partial"
    if os.path.lexists(final_dir):  # 7.5: an earlier assembly got as far as the rename
        require_real_dir(final_dir, "dataset/")
        on_disk = loads(read_bytes(final_dir / "MANIFEST.json"))
        _verify_manifest(final_dir, on_disk)
        if on_disk != manifest:
            raise IntegrityError("dataset/ does not match the roots it was assembled from")
        manifest = on_disk
    else:
        if os.path.lexists(staging):
            require_real_dir(staging, "dataset.partial/")
            shutil.rmtree(staging)
        staging.mkdir()
        for name, data in assembled.files.items():
            atomic_write(staging / name, data)
        atomic_write(staging / "MANIFEST.json", dumps(manifest))
        os.rename(staging, final_dir)
        fsync_dir(ds.out)
    provenance = dumps(_provenance(ds, config, assembled, manifest, execution_report))
    atomic_write(ds.out / "provenance.json", provenance)
    finalised = {
        "provenance_sha256": sha256(provenance),
        "manifest_sha256": sha256(read_bytes(final_dir / "MANIFEST.json")),
    }
    atomic_write(ds.out / "FINALISED", dumps(finalised))
    return loads(provenance)
