from __future__ import annotations

from pathlib import Path

from robot_uncertainty.dataset.config import load_config, scene_config
from robot_uncertainty.dataset.files import (
    DatasetError,
    IntegrityError,
    load_npz,
    loads,
    read_bytes,
)
from robot_uncertainty.dataset.planning import (
    assign_split,
    build_plan,
    classify_band,
    constructor_digest,
    constructor_poses,
    inside,
    layout_placements,
    load_predecessors,
    read_plan,
    region_of,
)
from robot_uncertainty.dataset.storage import collect, verify_finalised
from robot_uncertainty.sim.scene import footprint_corners, footprint_distance


def _check_geometry(config: dict, planned: list[dict]) -> None:
    scene = scene_config(config["scene"])
    blocks = {b.name: b for b in scene.blocks}
    w, r = region_of(config["regions"]["target"]), region_of(config["regions"]["distractor"])
    for root in planned:
        rid = root["root_id"]
        placements = layout_placements(root["layout"])
        t, d = placements["target"], placements["distractor"]
        separation = float(
            footprint_distance(
                footprint_corners(blocks["target"], t), footprint_corners(blocks["distractor"], d)
            )
        )
        poses = constructor_poses(scene, root["layout"])
        problems = [
            name
            for name, ok in (
                ("target region", inside(w, blocks["target"], t)),
                ("distractor region", inside(r, blocks["distractor"], d)),
                ("separation", separation == root["separation"]),
                ("band", classify_band(separation, config["bands"]) == root["band"]),
                ("constructor poses", poses == root["constructor_poses"]),
                (
                    "constructor digest",
                    constructor_digest(scene, poses) == root["constructor_digest"],
                ),
                ("split", assign_split(config, root["band"], root["family_id"]) == root["split"]),
                ("family", root["family_id"] == rid),
            )
            if not ok
        ]
        if problems:
            raise IntegrityError(f"{rid}: planned geometry fails {problems}")


def validate_dataset(out: Path, predecessor_paths: dict | None = None) -> dict:
    """Every check of the M2.2 contract on a finalised dataset; raises on the first failure
    and returns the checks performed. Checksums detect changed bytes and the semantic checks
    detect internally inconsistent records; neither authenticates against a party that
    rewrites every record and hash consistently."""
    out = Path(out)
    if not (out / "FINALISED").is_file():
        raise DatasetError(f"{out} is not finalised; only finalised datasets validate")
    performed = []
    config = load_config(read_bytes(out / "config.json"))
    performed.append("configuration (strict, canonical, config_id)")
    predecessors = load_predecessors(config, predecessor_paths or {})
    performed.append(f"predecessors ({len(predecessors)}): configuration, plan, planned roots")
    plan, planned, _ = read_plan(out, config)
    regenerated = build_plan(config, predecessors)
    for name, data in (
        ("proposals.jsonl", regenerated.proposals),
        ("roots_planned.jsonl", regenerated.roots_planned),
        ("plan.json", regenerated.plan),
    ):
        if read_bytes(out / "plan" / name) != data:
            raise IntegrityError(f"plan/{name} does not regenerate byte-equal")
    performed.append("plan regenerates byte-equal")
    _check_geometry(config, planned)
    performed.append("planned geometry, bands, poses, digests, splits")
    manifest = verify_finalised(out)
    performed.append("FINALISED, provenance hash, dataset manifest and file hashes")
    assembled = collect(out, predecessor_paths)
    performed.append(
        "every root: marker, root.json, snapshot, observation, actions, flat42, "
        "labels, identities, retained records; quota and reserve accounting"
    )
    for name, data in assembled.files.items():
        if read_bytes(out / "dataset" / name) != data:
            raise IntegrityError(f"dataset/{name} is not the assembly of the roots")
    performed.append("assembled files re-derive byte-equal from the roots (offsets, rows, ids)")
    provenance = loads(read_bytes(out / "provenance.json"))
    diagnostic = assembled.statuses != {"clean"}
    if (
        provenance.get("diagnostic") is not diagnostic
        or provenance.get("config_id") != (config["config_id"])
        or provenance.get("manifest_deterministic_sha256") != manifest["deterministic_sha256"]
    ):
        raise IntegrityError("provenance.json disagrees with the dataset")
    if sorted(assembled.implementation_ids) != provenance.get("implementation_ids"):
        raise IntegrityError("provenance implementation ids disagree")
    performed.append("provenance identities and diagnostic status")
    return {
        "dataset_id": config["dataset_id"],
        "config_id": config["config_id"],
        "diagnostic": diagnostic,
        "checks": performed,
        "roots": len(assembled.roots),
        "examples": assembled.files["examples.jsonl"].count(b"\n"),
    }


def open_for_analysis(
    out: Path, *, predecessor_paths: dict | None = None, allow_diagnostic: bool = False
) -> Path:
    """The one analysis-facing gate: the dataset/ directory of a dataset that passes full
    validation (validate_dataset, so finalisation, every hash, the semantic checks and the
    provenance's agreement with the execution identities). Diagnostic data is refused unless
    allow_diagnostic is given; that opt-in never excuses a failed check. A dataset with
    predecessors needs their directories, as validation does."""
    report = validate_dataset(out, predecessor_paths)
    if report["diagnostic"] and not allow_diagnostic:
        raise DatasetError(f"{out} is a diagnostic dataset; analysis refuses it")
    return Path(out) / "dataset"


def load_flat42(
    out: Path, *, predecessor_paths: dict | None = None, allow_diagnostic: bool = False
) -> dict:
    """flat42.npz of a dataset that passes open_for_analysis."""
    directory = open_for_analysis(
        out, predecessor_paths=predecessor_paths, allow_diagnostic=allow_diagnostic
    )
    return load_npz(read_bytes(directory / "flat42.npz"))


def load_observations(
    out: Path, *, predecessor_paths: dict | None = None, allow_diagnostic: bool = False
) -> dict:
    """observations.npz (the authoritative structured observations) through the same gate."""
    directory = open_for_analysis(
        out, predecessor_paths=predecessor_paths, allow_diagnostic=allow_diagnostic
    )
    return load_npz(read_bytes(directory / "observations.npz"))
