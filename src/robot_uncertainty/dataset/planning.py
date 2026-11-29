from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from robot_uncertainty.dataset.config import (
    COMPONENTS,
    QUOTA_BANDS,
    load_config,
    scene_config,
)
from robot_uncertainty.dataset.files import (
    DatasetError,
    IntegrityError,
    dumps,
    dumps_lines,
    loads,
    loads_lines,
    read_bytes,
    sha256,
)
from robot_uncertainty.sim.actions import QUARTER, wrap_angle
from robot_uncertainty.sim.decision import layout_object_poses
from robot_uncertainty.sim.scene import (
    Placement,
    Region,
    cross_section_symmetry,
    footprint_corners,
    footprint_distance,
    place_beside,
)

CELL_BANDS = QUOTA_BANDS  # cells are (component, band) for band in ("id", "ood")


def component_code(component: str) -> int:
    return COMPONENTS.index(component)


def root_id_for(dataset_id: str, component: str, index: int) -> str:
    return f"{dataset_id}-{component}-{index:06d}"


def example_id_for(root_id: str, slot: int) -> str:
    return f"{root_id}/a{slot}"


def _unit_hash(salt: str, key: str) -> float:
    return int.from_bytes(hashlib.sha256(f"{salt}:{key}".encode()).digest()[:8], "big") / 2**64


def assign_split(config: dict, band: str, family_id: str) -> str:
    """spec 7.2: hash thresholds for development ID roots only; development OOD is always
    dev_shift; final roots split by band. Depends on nothing but the family's own id."""
    if config["role"] == "final":
        return "id_test" if band == "id" else "ood_test"
    if band == "ood":
        return "dev_shift"
    u = _unit_hash(config["splits"]["salt"], family_id)
    first, second = config["splits"]["thresholds"]
    return "train" if u < first else ("validation" if u < second else "calibration")


def audit_selected(config: dict, example_id: str) -> bool:
    """schema 5.6: decided by the example id alone, before execution."""
    digest = int(hashlib.sha256(f"{config['audit']['salt']}:{example_id}".encode()).hexdigest(), 16)
    return digest < config["audit"]["rate"] * 2**256


def classify_band(separation: float, bands: dict) -> str:
    """spec 4.2, with its boundary inclusions: ood is [below_support_max, ood_max]."""
    if separation < 0.0:
        return "overlap"
    if separation < bands["below_support_max"]:
        return "below_support"
    if separation <= bands["ood_max"]:
        return "ood"
    if separation < bands["id_min"]:
        return "guard"
    return "id"


def region_of(spec: dict) -> Region:
    return Region(tuple(spec["x"]), tuple(spec["y"]))


def inside(region: Region, block, placement: Placement) -> bool:
    return all(region.contains(c) for c in footprint_corners(block, placement))


def constructor_digest(scene, poses: dict[str, np.ndarray]) -> str:
    data = np.concatenate([np.asarray(poses[b.name], dtype="<f8") for b in scene.blocks])
    return sha256(data.tobytes())


@dataclass
class _Draw:
    """One proposal's draws and geometry (before duplicate and quota decisions)."""

    component: str
    index: int
    target_tries: int
    draws: dict
    layout: dict | None
    separation: float | None
    band: str | None
    reason: str


def propose(config: dict, scene, component: str, index: int) -> _Draw:
    """spec 4.3: the fixed draw order from the proposal's own generator, then spec 4.4's
    first geometric rejection. Nothing is repaired."""
    seq = np.random.SeedSequence(
        config["entropy"], spawn_key=(config["pool_code"], component_code(component), index)
    )
    rng = np.random.default_rng(seq)
    blocks = {b.name: b for b in scene.blocks}
    target_spec, distractor_spec = blocks["target"], blocks["distractor"]
    w = region_of(config["regions"]["target"])
    r = region_of(config["regions"]["distractor"])
    target, tries = None, 0
    while tries < config["max_target_tries"]:
        tries += 1
        candidate = Placement(
            float(rng.uniform(*w.x_range)),
            float(rng.uniform(*w.y_range)),
            float(rng.uniform(-math.pi, math.pi)),
        )
        if inside(w, target_spec, candidate):
            target = candidate
            break
    if target is None:
        return _Draw(
            component,
            index,
            config["max_target_tries"],
            {},
            None,
            None,
            None,
            "target_tries_exhausted",
        )
    draws: dict
    if component == "broad":
        x, y = float(rng.uniform(*r.x_range)), float(rng.uniform(*r.y_range))
        yaw = float(rng.uniform(-math.pi, math.pi))
        draws = {"x": x, "y": y, "yaw": yaw}
        distractor = Placement(x, y, yaw)
    elif component == "grasp":
        p = config["components"]["grasp"]
        k = int(rng.integers(2))
        side = int(rng.integers(2))
        gap = float(rng.uniform(*p["gap"]))
        lateral = float(rng.uniform(*p["lateral"]))
        jitter = float(rng.uniform(*p["yaw_jitter"]))
        axis = wrap_angle(target.yaw, QUARTER) + k * QUARTER
        theta = axis + side * math.pi
        yaw = wrap_angle(target.yaw + jitter)
        base = place_beside(target, target_spec, distractor_spec, gap, theta, yaw)
        x, y = base.xy + lateral * np.array([-math.sin(theta), math.cos(theta)])
        distractor = Placement(float(x), float(y), yaw)
        draws = {"axis_slot": k, "side": side, "gap": gap, "lateral": lateral, "yaw_jitter": jitter}
    else:
        p = config["components"]["transport"]
        fraction = float(rng.uniform(*p["fraction"]))
        lateral = float(rng.uniform(*p["lateral"]))
        yaw = float(rng.uniform(-math.pi, math.pi))
        path = np.asarray(scene.goal.center, dtype=float) - target.xy
        length = float(np.hypot(*path))
        u = path / length
        n = np.array([-u[1], u[0]])
        x, y = target.xy + fraction * length * u + lateral * n
        distractor = Placement(float(x), float(y), yaw)
        draws = {"fraction": fraction, "lateral": lateral, "yaw": yaw}
    layout = {
        "target": [target.x, target.y, target.yaw],
        "distractor": [distractor.x, distractor.y, distractor.yaw],
    }
    if not inside(r, distractor_spec, distractor):
        return _Draw(
            component, index, tries, draws, layout, None, None, "distractor_outside_region"
        )
    separation = float(
        footprint_distance(
            footprint_corners(target_spec, target), footprint_corners(distractor_spec, distractor)
        )
    )
    band = classify_band(separation, config["bands"])
    reason = band if band in ("overlap", "below_support", "guard") else ""
    return _Draw(component, index, tries, draws, layout, separation, band, reason)


def layout_placements(layout: dict) -> dict[str, Placement]:
    return {name: Placement(*values) for name, values in layout.items()}


def constructor_poses(scene, layout: dict) -> dict[str, list[float]]:
    poses = layout_object_poses(scene, layout_placements(layout))
    return {b.name: [float(v) for v in poses[b.name]] for b in scene.blocks}


class _Neighbours:
    """Accepted (and predecessor) roots for the exact and near-duplicate checks."""

    def __init__(self, scene, tolerance: dict) -> None:
        self.names = [b.name for b in scene.blocks]
        self.symmetry = [cross_section_symmetry(b.size) for b in scene.blocks]
        self.position = tolerance["position"]
        self.yaw = math.radians(tolerance["yaw_degrees"])
        self.rows: list[list[float]] = []  # per root: x, y, yaw for every block
        self.ids: list[str] = []
        self.digests: dict[str, str] = {}
        self._array: np.ndarray | None = None

    def add(self, root_id: str, layout: dict, digest: str) -> None:
        self.rows.append([v for name in self.names for v in layout[name]])
        self.ids.append(root_id)
        self.digests.setdefault(digest, root_id)
        self._array = None

    def duplicate_of(self, layout: dict, digest: str) -> str | None:
        if digest in self.digests:
            return self.digests[digest]
        if not self.rows:
            return None
        if self._array is None:
            self._array = np.asarray(self.rows)
        rows = self._array
        new = np.array([v for name in self.names for v in layout[name]])
        near = np.ones(len(rows), dtype=bool)
        for i, sym in enumerate(self.symmetry):
            dxy = np.hypot(rows[:, 3 * i] - new[3 * i], rows[:, 3 * i + 1] - new[3 * i + 1])
            dyaw = np.abs((rows[:, 3 * i + 2] - new[3 * i + 2] + sym / 2) % sym - sym / 2)
            near &= (dxy <= self.position) & (dyaw <= self.yaw)
        hits = np.flatnonzero(near)
        return self.ids[int(hits[0])] if len(hits) else None


def _reserves_needed(slots: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for s in slots:
        counts[s["split"]] = counts.get(s["split"], 0) + 1
    return {split: math.ceil(0.1 * n) + 2 for split, n in counts.items()}


def _accepts(quota: int, cell: list[dict], split: str) -> bool:
    """A quota slot is open, or this split still needs reserves (spec 7.2); a reserve of a
    split that is already covered, or absent from the slots, is not needed."""
    if len(cell) < quota:
        return True
    needed = _reserves_needed(cell[:quota]).get(split, 0)
    return sum(1 for r in cell[quota:] if r["split"] == split) < needed


def _cell_complete(quota: int, cell: list[dict]) -> bool:
    if len(cell) < quota:
        return False
    needed = _reserves_needed(cell[:quota])
    have: dict[str, int] = {}
    for r in cell[quota:]:
        have[r["split"]] = have.get(r["split"], 0) + 1
    return all(have.get(split, 0) >= n for split, n in needed.items())


@dataclass(frozen=True)
class Predecessor:
    dataset_id: str
    config_id: str
    plan_sha256: str
    roots_planned_sha256: str
    roots: tuple[dict, ...]
    directory: Path


def load_predecessor(directory: Path, declared: dict) -> Predecessor:
    """schema 2: configuration, then plan, then planned roots; aborts on the first mismatch."""
    directory = Path(directory)
    try:
        config = load_config(read_bytes(directory / "config.json"))
    except (OSError, DatasetError) as error:
        raise IntegrityError(f"predecessor {declared['dataset_id']}: {error}") from error
    if (config["dataset_id"], config["config_id"]) != (
        declared["dataset_id"],
        declared["config_id"],
    ):
        raise IntegrityError(
            f"predecessor {declared['dataset_id']}: its configuration is "
            f"{config['dataset_id']}/{config['config_id']}, not the declared one"
        )
    plan_bytes = read_bytes(directory / "plan" / "plan.json")
    if sha256(plan_bytes) != declared["plan_sha256"]:
        raise IntegrityError(f"predecessor {declared['dataset_id']}: plan.json hash mismatch")
    plan = loads(plan_bytes)
    if (plan.get("dataset_id"), plan.get("config_id")) != (
        config["dataset_id"],
        config["config_id"],
    ):
        raise IntegrityError(f"predecessor {declared['dataset_id']}: plan.json identity mismatch")
    roots_bytes = read_bytes(directory / "plan" / "roots_planned.jsonl")
    if sha256(roots_bytes) != plan["roots_planned_sha256"]:
        raise IntegrityError(
            f"predecessor {declared['dataset_id']}: roots_planned.jsonl hash mismatch"
        )
    return Predecessor(
        config["dataset_id"],
        config["config_id"],
        declared["plan_sha256"],
        plan["roots_planned_sha256"],
        tuple(loads_lines(roots_bytes)),
        directory,
    )


def load_predecessors(config: dict, paths: dict[str, Path]) -> list[Predecessor]:
    declared = {p["dataset_id"]: p for p in config["predecessors"]}
    if set(paths) != set(declared):
        raise DatasetError(
            f"predecessor directories {sorted(paths)} do not match the declared {sorted(declared)}"
        )
    return [load_predecessor(paths[d], declared[d]) for d in sorted(declared)]


@dataclass(frozen=True)
class Plan:
    proposals: bytes
    roots_planned: bytes
    plan: bytes

    @property
    def plan_sha256(self) -> str:
        return sha256(self.plan)


def build_plan(config: dict, predecessors: list[Predecessor]) -> Plan:
    """The plan files, byte-reproducible from config and predecessors (spec 4, schema 4).
    Never constructs or steps a simulator and never reads an outcome."""
    scene = scene_config(config["scene"])
    neighbours = _Neighbours(scene, config["near_duplicate"])
    known_ids: set[str] = set()
    for p in predecessors:
        for r in p.roots:
            neighbours.add(r["root_id"], r["layout"], r["constructor_digest"])
            known_ids.add(r["root_id"])
    proposals, planned = [], []
    counts: dict = {c: {} for c in COMPONENTS}
    reserves: dict = {c: {b: {} for b in CELL_BANDS} for c in COMPONENTS}
    for component in COMPONENTS:
        quotas = config["quotas"][component]
        cells: dict[str, list[dict]] = {b: [] for b in CELL_BANDS}
        index = 0

        def complete() -> bool:
            return all(_cell_complete(quotas[b], cells[b]) for b in CELL_BANDS)  # noqa: B023

        while not complete():
            if index >= config["max_proposals_per_component"]:
                raise DatasetError(f"{component}: no complete plan within the proposal limit")
            draw = propose(config, scene, component, index)
            row = {
                "component": component,
                "index": index,
                "spawn_key": [config["pool_code"], component_code(component), index],
                "target_tries": draw.target_tries,
                "draws": draw.draws,
                "layout": draw.layout,
                "separation": draw.separation,
                "band": draw.band,
                "reason": draw.reason,
                "duplicate_of": None,
                "root_id": None,
            }
            if not draw.reason:
                root_id = root_id_for(config["dataset_id"], component, index)
                if root_id in known_ids:
                    raise IntegrityError(f"root id {root_id} already exists in a predecessor")
                poses = constructor_poses(scene, draw.layout)
                digest = constructor_digest(scene, poses)
                duplicate = neighbours.duplicate_of(draw.layout, digest)
                cell = cells[draw.band]
                split = assign_split(config, draw.band, root_id)
                if duplicate is not None:
                    row["reason"], row["duplicate_of"] = "near_duplicate", duplicate
                elif not _accepts(quotas[draw.band], cell, split):
                    row["reason"] = "quota_full"
                else:
                    cell.append(
                        {
                            "root_id": root_id,
                            "family_id": root_id,
                            "component": component,
                            "band": draw.band,
                            "index": index,
                            "slot_role": "quota" if len(cell) < quotas[draw.band] else "reserve",
                            "split": split,
                            "layout": draw.layout,
                            "constructor_poses": poses,
                            "constructor_digest": digest,
                            "separation": draw.separation,
                        }
                    )
                    neighbours.add(root_id, draw.layout, digest)
                    row["reason"], row["root_id"] = "accepted", root_id
            counts[component][row["reason"]] = counts[component].get(row["reason"], 0) + 1
            proposals.append(row)
            index += 1
        for band in CELL_BANDS:
            planned.extend(cells[band])
            for r in cells[band][quotas[band] :]:
                reserves[component][band][r["split"]] = (
                    reserves[component][band].get(r["split"], 0) + 1
                )
    proposals_bytes = dumps_lines(proposals)
    roots_bytes = dumps_lines(planned)
    plan = {
        "dataset_id": config["dataset_id"],
        "config_id": config["config_id"],
        "counts": counts,
        "quotas": config["quotas"],
        "reserves": reserves,
        "proposals_sha256": sha256(proposals_bytes),
        "roots_planned_sha256": sha256(roots_bytes),
        "predecessors": [
            {
                "dataset_id": p.dataset_id,
                "config_id": p.config_id,
                "plan_sha256": p.plan_sha256,
                "roots_planned_sha256": p.roots_planned_sha256,
                "roots": len(p.roots),
            }
            for p in predecessors
        ],
    }
    return Plan(proposals_bytes, roots_bytes, dumps(plan))


def read_plan(directory: Path, config: dict) -> tuple[dict, list[dict], str]:
    """(plan.json, planned roots, plan_sha256) of a dataset directory, with its own hash links
    and identity checked."""
    plan_bytes = read_bytes(Path(directory) / "plan" / "plan.json")
    plan = loads(plan_bytes)
    if (plan.get("dataset_id"), plan.get("config_id")) != (
        config["dataset_id"],
        config["config_id"],
    ):
        raise IntegrityError("plan.json belongs to another configuration")
    proposals = read_bytes(Path(directory) / "plan" / "proposals.jsonl")
    roots = read_bytes(Path(directory) / "plan" / "roots_planned.jsonl")
    if (
        sha256(proposals) != plan["proposals_sha256"]
        or sha256(roots) != plan["roots_planned_sha256"]
    ):
        raise IntegrityError("plan files do not match the hashes in plan.json")
    return plan, loads_lines(roots), sha256(plan_bytes)
