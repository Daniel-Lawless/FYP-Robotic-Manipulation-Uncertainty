"""Removal masks, removal orders, reduced layouts and the cross-family geometry index
(protocol sections 10.4, 11.1, 11.2, 11.6). Pure geometry: no simulator, model or outcome."""

from __future__ import annotations

import hashlib
import math

import numpy as np

from robot_uncertainty.dataset.files import IntegrityError
from robot_uncertainty.formal import config
from robot_uncertainty.sim.actions import QUARTER, wrap_angle
from robot_uncertainty.stochastic import devplan
from robot_uncertainty.stochastic import plan as planning

TARGET = planning.TARGET


# --- the mask -----------------------------------------------------------------------------------


def removal_mask(observation, heading: float) -> dict:
    """The mask of one parent and nominal action: every distractor's planar grasp-frame
    position, its distance to the target-to-goal segment, its two margins (positive: beyond the
    boundary) and whether it is geometrically removable. All boundaries are strict.

    observation is the parent's stored float64 pre-action observation and heading its nominal
    resolved execution heading. The returned value is authoritative: later stages read it.
    """
    target = observation.object(TARGET)
    tx, ty = float(target.position[0]), float(target.position[1])
    gx, gy = (float(v) for v in observation.goal_position[:2])
    c, s = math.cos(heading), math.sin(heading)
    sx, sy = gx - tx, gy - ty
    rows = []
    for o in observation.objects:
        if o.name == TARGET:
            continue
        dx, dy = float(o.position[0]) - tx, float(o.position[1]) - ty
        x, y = c * dx + s * dy, -s * dx + c * dy
        along = min(1.0, max(0.0, (dx * sx + dy * sy) / (sx * sx + sy * sy)))
        path = math.hypot(dx - along * sx, dy - along * sy)
        outside = abs(x) > config.REMOVAL_BOX[0] or abs(y) > config.REMOVAL_BOX[1]
        rows.append(
            {
                "name": o.name,
                "x": x,
                "y": y,
                "path_distance": path,
                "box_margin": max(abs(x) - config.REMOVAL_BOX[0], abs(y) - config.REMOVAL_BOX[1]),
                "path_margin": path - config.REMOVAL_CORRIDOR,
                "removable": bool(outside and path > config.REMOVAL_CORRIDOR),
            }
        )
    return {"heading": float(heading), "distractors": rows}


def mask_digest(parent_root_id: str, slot: int, mask: dict) -> str:
    return planning.sha256_bytes(
        planning.canonical_json({"parent_root_id": parent_root_id, "slot": slot, "mask": mask})
    )


def removal_order(study: str, parent_root_id: str, names) -> list[str]:
    """Ascending hexadecimal SHA-256 of <study>|removal|<parent>|<name>; ties by name."""

    def key(name):
        text = config.joined(study, "removal", parent_root_id, name)
        return hashlib.sha256(text.encode("utf-8")).hexdigest(), name

    return sorted(names, key=key)


# --- reduced scenes -----------------------------------------------------------------------------


def distractors(layout: dict) -> list[str]:
    """Original distractor names in construction order (distractor_0, distractor_1, ...)."""
    names = [n for n in layout if n != TARGET]
    if set(names) != {planning.distractor_name(i) for i in range(len(names))}:
        raise IntegrityError(f"unexpected object names {sorted(layout)}")
    return [planning.distractor_name(i) for i in range(len(names))]


def reduced_layout(layout: dict, removed) -> tuple[dict, dict]:
    """(layout under simulator names, {original name: simulator name}) with removed taken
    out. The target and every retained pose are the parent's planned values, bit for bit."""
    names, removed = distractors(layout), list(removed)
    if len(set(removed)) != len(removed) or not set(removed) <= set(names):
        raise IntegrityError(f"cannot remove {removed} from {names}")
    kept = [n for n in names if n not in removed]
    mapping = {n: planning.distractor_name(i) for i, n in enumerate(kept)}
    return {TARGET: layout[TARGET], **{mapping[n]: layout[n] for n in kept}}, mapping


def scene_id(parent_root_id: str, layout: dict, removed) -> str:
    """The parent itself, or <parent>-keep<indices of the retained original distractors>.
    Both actions' reductions to the same objects are one scene of the family."""
    if not removed:
        return parent_root_id
    kept = [n.rsplit("_", 1)[1] for n in distractors(layout) if n not in removed]
    return f"{parent_root_id}-keep{''.join(kept) or 'none'}"


def geometry_sha256(layout: dict) -> str:
    """Exact geometry identity: independent of object names and storage order, with block yaw
    taken modulo the quarter turn that leaves a square block unchanged."""

    def row(v):
        return [float(v[0]).hex(), float(v[1]).hex(), float(wrap_angle(v[2], QUARTER)).hex()]

    rest = sorted(row(v) for n, v in layout.items() if n != TARGET)
    return planning.sha256_bytes(
        planning.canonical_json({"target": row(layout[TARGET]), "d": rest})
    )


# --- cross-family exclusion ---------------------------------------------------------------------


class FamilyIndex:
    """devplan.GeometryIndex (the accepted near-duplicate predicate and prefilter) with a family
    on every entry, so that a scene is compared with every family but its own."""

    def __init__(self) -> None:
        self._index: dict[tuple[int, int, int], list[tuple[int, str, str | None, dict]]] = {}
        self._n = 0

    def add(self, key: str, layout: dict, family: str | None = None) -> None:
        """family None is a historical predecessor: it conflicts with everything."""
        cell = devplan.GeometryIndex.cell(layout)
        self._index.setdefault(cell, []).append((self._n, key, family, layout))
        self._n += 1

    def __len__(self) -> int:
        return self._n

    def find(self, layout: dict, family: str | None = None) -> str | None:
        """The first inserted near duplicate of another family, or None."""
        n, cx, cy = devplan.GeometryIndex.cell(layout)
        near = sorted(
            (
                e
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
                for e in self._index.get((n, cx + dx, cy + dy), ())
            ),
            key=lambda e: e[0],
        )
        for _, key, owner, other in near:
            if family is not None and owner == family:
                continue
            if planning.near_duplicate({"layout": layout}, {"layout": other}):
                return key
        return None


def angles_agree(a: float, b: float, tolerance: float = 1e-6) -> bool:
    return abs(float(np.remainder(a - b + math.pi, 2 * math.pi)) - math.pi) <= tolerance
