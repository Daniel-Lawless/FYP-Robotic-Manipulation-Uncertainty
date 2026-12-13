"""The complete geometry-only predecessor inventory (protocol sections 10.5, 10.6).

Every input is named in INPUTS with its purpose; build() opens those files and nothing else.
The development plan and the diagnostic scene files hold planned or pre-action geometry: no
input carries a physical outcome. Historical diagnostic variants and the 4,500 investigated
proposals are reconstructed from the retained parents and the accepted proposal generator and
must reconcile with the retained counts.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from robot_uncertainty.dataset.files import IntegrityError, read_bytes
from robot_uncertainty.formal import config, geometry
from robot_uncertainty.formal.config import Namespace
from robot_uncertainty.stochastic import devplan
from robot_uncertainty.stochastic import plan as planning

INVENTORY_VERSION = 1
DIAGNOSTIC_STUDY = "m34b_ultrareview_ood_diag_v1"  # historical reconstruction only

# The explicit allowlist: name -> (format, sha256). Formats are devplan's planned-geometry
# formats, plus "development_plan", "frozen_predecessors" and the two diagnostic files.
INPUTS = {
    "m3_dev_v1": ("development_plan", config.DEVELOPMENT["plan_sha256"]),
    "m3_dev_v1_predecessors": (
        "frozen_predecessors",
        config.DEVELOPMENT["predecessor_geometry_sha256"],
    ),
    "diagnostic_scenes": (
        "diagnostic_scenes",
        "90dee3392b9d8f6c6b05e972e288b8a891cc6a146079ae6537548bc318f3ea40",
    ),
    "ood_diagnostic_geometry": (
        "diagnostic_geometry",
        "0e0aafac11f5b3b56eb642cb5e866210085996f2b37b6a302f610a6a89936e22",
    ),
    # Section 10.5 item 6: retained canonical geometry of the accepted verification runs.
    "m2_acceptance": (
        "m2_roots_planned",
        "ce5586fe88bad19e912b5c8543285873c7c9ed269f0bd4029292b8e34c05c9bd",
    ),
    "m3_dev_v1_acceptance": (
        "development_plan",
        "8499d1e849d73ca00ce8867942de3d60b0eaeda82a3dc59150c256b3c1e4002a",
    ),
    "stoch_pilot_v1_acceptance": (
        "stochastic_plan",
        "09eb1f58242ca39df9f9c64756ed097821a90be6302e81f8b8860dc04b2275d6",
    ),
    "stoch_pilot_v1_stage_b_acceptance": (
        "stochastic_plan",
        "637e5777ef8bbeec00930660fd38056dbe17bb3becb1572cbe7cefe5f141a303",
    ),
}
# Section 10.6 (removal_inventory.json, M3.4b corrective evidence).
TRANSFORMED = {
    "train": {0: 69, 1: 243, 2: 362, 3: 189},
    "ood": {0: 8, 1: 35, 2: 115, 3: 167, 4: 178, 5: 169, 6: 103, 7: 49},
}
PARENTS = {"train": 296, "ood": 120}
INVESTIGATED = {6: 19_110, 7: 47_157, 8: 138_040}  # proposals walked for 1,500 accepted each
INVESTIGATED_ACCEPTED = 1_500


def _rows(fmt: str, data: bytes) -> list[dict]:
    if fmt == "development_plan":
        return [
            {"id": r["root_id"], "count": r["count"], "layout": r["layout"]}
            for r in json.loads(data)["roots"]
        ]
    return devplan.predecessor_layouts(fmt, data)


def _checked_inputs(paths: dict[str, Path]) -> dict[str, bytes]:
    if set(paths) != set(INPUTS):
        raise IntegrityError(f"predecessor inputs {sorted(paths)} are not {sorted(INPUTS)}")
    out = {}
    for name, (_, want) in INPUTS.items():
        data = read_bytes(Path(paths[name]))
        if planning.sha256_bytes(data) != want:
            raise IntegrityError(f"predecessor input {name}: {paths[name]} is not sha256 {want}")
        out[name] = data
    return out


def historical_order(root_id: str, names) -> list[str]:
    """The diagnostic's removal order (no separator before the name): reconstruction only."""
    return sorted(
        names,
        key=lambda n: hashlib.sha256(f"{DIAGNOSTIC_STUDY}|{root_id}{n}".encode()).hexdigest(),
    )


class _Scene:
    """The fields geometry.removal_mask reads, from a retained diagnostic scene."""

    class _Object:
        def __init__(self, name, position):
            self.name, self.position = name, position

    def __init__(self, objects):
        self.objects = tuple(self._Object(o[0], o[1]) for o in objects)
        self.goal_position = [float(v) for v in planning.GOAL_CENTRE]

    def object(self, name):
        return next(o for o in self.objects if o.name == name)


def diagnostic_masks(scenes: list[dict]) -> list[dict]:
    """Every diagnostic (parent, action) with its removable set from the settled observation,
    by the production mask function, in the historical removal order."""
    out = []
    for s in scenes:
        observation = _Scene(s["objs"])
        for slot, _closing, heading in s["actions"]:
            mask = geometry.removal_mask(observation, heading)
            removable = [d["name"] for d in mask["distractors"] if d["removable"]]
            out.append(
                {
                    "family": s["family"],
                    "root_id": s["root_id"],
                    "count": s["count"],
                    "slot": slot,
                    "mask": mask,
                    "order": historical_order(s["root_id"], removable),
                }
            )
    return out


def transformed_scenes(scenes: list[dict], layouts: dict[str, dict]) -> list[dict]:
    """Every distinct scene of the complete inference-only removal chains: one per parent and
    retained object set, with the actions that reach it."""
    found: dict[tuple[str, str], dict] = {}
    for row in diagnostic_masks(scenes):
        rid, layout = row["root_id"], layouts[row["root_id"]]
        for depth in range(1, len(row["order"]) + 1):
            removed = row["order"][:depth]
            sid = geometry.scene_id(rid, layout, removed)
            entry = found.get((rid, sid))
            if entry is None:
                reduced, mapping = geometry.reduced_layout(layout, removed)
                entry = found[(rid, sid)] = {
                    "id": sid,
                    "count": row["count"] - depth,
                    "layout": reduced,
                    "family": row["family"],
                    "parent": rid,
                    "original_names": mapping,
                    "reached_by": [],
                }
            entry["reached_by"].append([row["slot"], depth])
    return list(found.values())


def investigated_proposals() -> tuple[list[dict], dict[int, int]]:
    """The first 1,500 geometrically accepted proposals at D6, D7 and D8 of the historical
    entropy namespace, and the proposals walked per count."""
    namespace = Namespace(
        DIAGNOSTIC_STUDY, "m34bur", f"robot_uncertainty/{DIAGNOSTIC_STUDY}/geometry"
    )
    seed = planning.entropy(namespace)
    out, walked = [], {}
    for count in INVESTIGATED:
        accepted = index = 0
        while accepted < INVESTIGATED_ACCEPTED:
            p = planning.propose(count, "broad", index, seed)
            index += 1
            if p["reason"] == "accepted":
                accepted += 1
                out.append(
                    {
                        "id": f"{namespace.root_prefix}-d{count}-{p['index']:07d}",
                        "count": count,
                        "layout": p["layout"],
                    }
                )
        walked[count] = index
    return out, walked


def build(paths: dict[str, Path], extra: dict[str, bytes] | None = None) -> dict:
    """The complete inventory. extra: formal plan.json files of earlier diagnostic (smoke) plans
    with their variants.json scenes, {name: canonical layouts JSON} (see plan_layouts)."""
    data = _checked_inputs(paths)
    sources: list[dict] = []

    def add(name, rows, **lineage):
        sources.append({"name": name, **lineage, "layouts": rows})

    add("m3_dev_v1", _rows("development_plan", data["m3_dev_v1"]), input="m3_dev_v1")
    frozen = json.loads(data["m3_dev_v1_predecessors"])
    for s in frozen["predecessors"]:
        add(
            s["name"],
            s["layouts"],
            input="m3_dev_v1_predecessors",
            original_sha256=s["sha256"],
        )
    for name in (
        "m2_acceptance",
        "m3_dev_v1_acceptance",
        "stoch_pilot_v1_acceptance",
        "stoch_pilot_v1_stage_b_acceptance",
    ):
        add(name, _rows(INPUTS[name][0], data[name]), input=name)

    scenes = json.loads(data["diagnostic_scenes"])
    ood = {r["root_id"]: r for r in json.loads(data["ood_diagnostic_geometry"])["roots"]}
    development = {r["id"]: r["layout"] for r in sources[0]["layouts"]}
    layouts = {}
    for s in scenes:
        rid = s["root_id"]
        layouts[rid] = development[rid] if s["family"] == "train" else ood[rid]["layout"]
    parents = Counter(s["family"] for s in scenes)
    if dict(parents) != PARENTS or set(ood) != {
        s["root_id"] for s in scenes if s["family"] == "ood"
    }:
        raise IntegrityError(f"diagnostic parents {dict(parents)} are not {PARENTS}")
    transformed = transformed_scenes(scenes, layouts)
    counts = {
        f: dict(sorted(Counter(t["count"] for t in transformed if t["family"] == f).items()))
        for f in TRANSFORMED
    }
    if counts != TRANSFORMED:
        raise IntegrityError(f"transformed scenes {counts} are not the retained {TRANSFORMED}")
    proposals, walked = investigated_proposals()
    if walked != INVESTIGATED:
        raise IntegrityError(f"investigated proposals {walked} are not {INVESTIGATED}")
    by_id = {p["id"]: p for p in proposals}
    absent = [rid for rid, r in ood.items() if by_id.get(rid, {}).get("layout") != r["layout"]]
    if absent:
        raise IntegrityError(f"diagnostic parents outside the investigated proposals: {absent[:3]}")
    rule = {"reconstruction": "historical removal order", "study": DIAGNOSTIC_STUDY}
    for family, name in (("train", "diagnostic_training"), ("ood", "diagnostic_ood")):
        add(
            f"{name}_parents",
            [
                {"id": s["root_id"], "count": s["count"], "layout": layouts[s["root_id"]]}
                for s in scenes
                if s["family"] == family
            ],
            input="diagnostic_scenes",
        )
        add(
            f"{name}_transformed",
            [
                {k: t[k] for k in ("id", "count", "layout", "parent", "reached_by")}
                for t in transformed
                if t["family"] == family
            ],
            input="diagnostic_scenes",
            **rule,
        )
    add("diagnostic_ood_investigated", proposals, walked={str(k): v for k, v in walked.items()})
    for name, raw in sorted((extra or {}).items()):
        add(name, json.loads(raw), input=name, input_sha256=planning.sha256_bytes(raw))
    return _finish(sources, {k: {"format": f, "sha256": s} for k, (f, s) in INPUTS.items()})


def _finish(sources: list[dict], inputs: dict) -> dict:
    """Exact geometry hashes, counts by cardinality and the explicit duplicate record. A
    duplicate stays in the inventory (exclusion is unaffected); it is listed once per pair."""
    first: dict[tuple[int, str], str] = {}
    duplicates = []
    for s in sources:
        for r in s["layouts"]:
            if len(r["layout"]) != r["count"] + 1:
                raise IntegrityError(f"{s['name']}:{r['id']}: count is not its layout's")
            key = (r["count"], geometry.geometry_sha256(r["layout"]))
            r["geometry_sha256"] = key[1]
            name = f"{s['name']}:{r['id']}"
            if key in first:
                duplicates.append([name, first[key]])
            else:
                first[key] = name
        s["by_count"] = {
            str(k): v for k, v in sorted(Counter(r["count"] for r in s["layouts"]).items())
        }
    return {
        "inventory_version": INVENTORY_VERSION,
        "inputs": inputs,
        "sources": sources,
        "entries": sum(len(s["layouts"]) for s in sources),
        "distinct": len(first),
        "duplicates": duplicates,
        "reconstruction_sources": {
            p: planning.sha256_bytes((Path(__file__).parent / p).read_bytes())
            for p in ("geometry.py", "predecessors.py")
        },
    }


HISTORICAL = (  # every source build() makes without extras, in order
    "m3_dev_v1", "stoch_pilot_v1", "m2_pilot_v1", "m2_dev1_v1", "m2_dev2_v1",
    "clutter_geometry_v3", "clutter_feasibility_v2", "m2_acceptance", "m3_dev_v1_acceptance",
    "stoch_pilot_v1_acceptance", "stoch_pilot_v1_stage_b_acceptance",
    "diagnostic_training_parents", "diagnostic_training_transformed", "diagnostic_ood_parents",
    "diagnostic_ood_transformed", "diagnostic_ood_investigated",
)  # fmt: skip
# sha256 of historical_digest() of the reconciled inventory (28,130 entries, 27,714 distinct).
HISTORICAL_SHA256 = "1c1ebe15b23e9fff19772610cdf2b198a7f9ac378950b730772932de8bd9397d"
# sha256 of plan_layouts() of the M3.4c physical smoke plan (38 geometries: its 13 executed scenes,
# 24 inference-only scenes and 1 refused proposal), which every scientific plan must exclude.
SMOKE_LAYOUTS_SHA256 = "25e5a495dfc0c4f3d16d935a7076ae73ec875a64949096b77812e4e71c95cd71"


def historical_digest(inventory: dict) -> str:
    return planning.sha256_bytes(planning.canonical_json(inventory["sources"][: len(HISTORICAL)]))


# sha256 of the canonical JSON of the final formal predecessor inventory (the retained
# m3.4c-implementation/predecessors_formal.json: 28,168 entries, 27,752 distinct, the 16 historical
# sources and the smoke plan's 38 geometries). A scientific plan accepts this inventory only.
FORMAL_INVENTORY_SHA256 = "cc7029d2d1040a727290b0d8fc2a73f71991142339c64afeb2c48077f4a92cf4"
ROW_KEYS = {"id", "count", "layout", "geometry_sha256"}
TRANSFORMED_KEYS = ROW_KEYS | {"parent", "reached_by"}


def layouts_sha256(rows: list[dict]) -> str:
    """The digest plan_layouts() gives the same rows: id, count and layout only."""
    return planning.sha256_bytes(
        planning.canonical_json([{k: r[k] for k in ("id", "count", "layout")} for r in rows])
    )


def check_rows(source: dict) -> None:
    """Every row of a source is well formed and carries its own geometry: a string id met once,
    an integer count equal to its layout's distractors, finite poses and the exact geometry hash
    of its layout; the per-count tally is the rows'."""
    name, rows = source.get("name"), source.get("layouts")
    if not isinstance(name, str) or not isinstance(rows, list):
        raise IntegrityError(f"malformed predecessor source {name!r}")
    seen = set()
    for r in rows:
        keys = set(r) if isinstance(r, dict) else set()
        if keys not in (ROW_KEYS, TRANSFORMED_KEYS):
            raise IntegrityError(f"{name}: malformed predecessor row {str(r)[:80]}")
        layout, count = r["layout"], r["count"]
        poses = list(layout.values()) if isinstance(layout, dict) else None
        if (
            not isinstance(r["id"], str)
            or r["id"] in seen
            or type(count) is not int
            or poses is None
            or len(poses) != count + 1
            or not all(
                isinstance(v, list)
                and len(v) == 3
                and all(type(x) is float and math.isfinite(x) for x in v)
                for v in poses
            )
        ):
            raise IntegrityError(f"{name}:{r['id']}: malformed predecessor row")
        if geometry.geometry_sha256(layout) != r["geometry_sha256"]:
            raise IntegrityError(f"{name}:{r['id']}: the geometry hash is not its layout's")
        seen.add(r["id"])
    tally = {str(k): v for k, v in sorted(Counter(r["count"] for r in rows).items())}
    if source.get("by_count") != tally:
        raise IntegrityError(f"{name}: the per-count tally is not its rows'")


def check_complete(inventory: dict, scientific: bool) -> None:
    """The historical part is the reconciled inventory, bit for bit, and every row of every
    source is well formed with its own geometry hash. A scientific plan also needs the smoke
    plan's geometries themselves (reproduced from the rows, never from declared metadata) and
    exactly the accepted final inventory."""
    sources = inventory.get("sources") if isinstance(inventory, dict) else None
    if not isinstance(sources, list) or not all(isinstance(s, dict) for s in sources):
        raise IntegrityError("malformed predecessor inventory")
    names = [s.get("name") for s in sources]
    if tuple(names[: len(HISTORICAL)]) != HISTORICAL:
        raise IntegrityError(f"the predecessor sources {names} are not complete")
    for source in sources:  # before any digest: a malformed value never reaches serialisation
        check_rows(source)
    if historical_digest(inventory) != HISTORICAL_SHA256:
        raise IntegrityError("the historical predecessor inventory is not the reconciled one")
    if inventory.get("entries") is not None and inventory["entries"] != sum(
        len(s["layouts"]) for s in sources
    ):
        raise IntegrityError("the predecessor entry count is not the rows'")
    if scientific:
        smoke = config.SMOKE.study
        rows = [s for s in sources if s["name"] == smoke]
        if (
            len(rows) != 1
            or layouts_sha256(rows[0]["layouts"]) != SMOKE_LAYOUTS_SHA256
            or rows[0].get("input_sha256") != SMOKE_LAYOUTS_SHA256
        ):
            raise IntegrityError(f"a scientific plan must exclude the {smoke} geometries")
        if planning.sha256_bytes(planning.canonical_json(inventory)) != FORMAL_INVENTORY_SHA256:
            raise IntegrityError("a scientific plan takes the accepted final predecessor inventory")


def plan_layouts(plan: dict, variants: dict) -> bytes:
    """Every scene an earlier formal diagnostic plan constructed or considered (parents,
    endpoints, intermediates, conflicts and refusals alike) as an extra predecessor source."""
    rows = [
        {"id": r["root_id"], "count": r["count"], "layout": r["layout"]}
        for r in [*plan["roots"], *variants["scenes"], *variants["unresolved_scenes"]]
    ]
    held = {r["id"] for r in rows}
    rows += [
        {"id": r["scene_id"], "count": r["count"], "layout": r["layout"]}
        for r in plan["refusals"]
        if r["scene_id"] not in held
    ]
    return planning.canonical_json(rows)


def index_rows(inventory: dict):
    for s in inventory["sources"]:
        for r in s["layouts"]:
            yield f"{s['name']}:{r['id']}", r["layout"]
