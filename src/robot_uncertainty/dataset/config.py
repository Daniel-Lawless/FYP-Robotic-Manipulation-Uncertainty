from __future__ import annotations

import dataclasses
import hashlib
import math
import re

import numpy as np

from robot_uncertainty.dataset.files import DatasetError, dumps, is_hex64, loads, sha256
from robot_uncertainty.sim import decision, replay
from robot_uncertainty.sim.scene import (
    DISTRACTOR_TALL,
    BlockSpec,
    GoalRegion,
    Region,
    TabletopConfig,
)

SCHEMA_VERSION = 2
GENERATOR_VERSION = 1
FLAT42_VERSION = 1
ENTROPY = int.from_bytes(hashlib.sha256(b"robot_uncertainty/M2 dataset/v1").digest()[:16], "big")
COMPONENTS = ("broad", "grasp", "transport")  # codes 0, 1, 2 (spec 4.8)
QUOTA_BANDS = ("id", "ood")
ROLES = ("design_pilot", "development", "final")
# spec 4.8: the fixed pool registry. Other dataset ids (tests, scratch runs) must use codes
# of at least 100 that are not registered; 9 was the M2.1 probes and is never a dataset.
POOL_REGISTRY = {
    "pilot": (1, "design_pilot"),
    "dev1": (2, "development"),
    "dev2": (3, "development"),
    "final": (4, "final"),
}
RESERVED_POOL_CODES = frozenset({9})
UNREGISTERED_MIN_POOL = 100
HAND_HALF_EXTENT = (0.10398971991233079, 0.031635917302881476)  # spec 1.2 (5)
DATASET_ID = re.compile(r"[a-z][a-z0-9_]{0,31}")
OBJECT_NAME_MAX, OBJECT_ROLE_MAX = 32, 16
OBJECT_ROLES = ("target", "distractor", "overhang")
# spec 4.5: quotas of the named datasets.
PILOT_QUOTAS = {
    "broad": {"id": 96, "ood": 32},
    "grasp": {"id": 64, "ood": 21},
    "transport": {"id": 32, "ood": 11},
}
DEV1_QUOTAS = {
    "broad": {"id": 1200, "ood": 128},
    "grasp": {"id": 800, "ood": 85},
    "transport": {"id": 400, "ood": 43},
}

KEYS = (
    "schema_version",
    "dataset_id",
    "pool_code",
    "role",
    "generator_version",
    "projections",
    "entropy",
    "quotas",
    "reserve_rule",
    "max_proposals_per_component",
    "max_target_tries",
    "components",
    "bands",
    "regions",
    "near_duplicate",
    "scene",
    "hand_half_extent",
    "observation_model",
    "action_template",
    "evaluation",
    "splits",
    "audit",
    "predecessors",
    "constructor",
    "replay",
    "task",
    "config_id",
)


def _pairs(pairs) -> list:
    return [[name, value] for name, value in pairs]


def _scene_json(scene: TabletopConfig) -> dict:
    return {
        "blocks": [
            {
                "name": b.name,
                "size": list(b.size),
                "role": b.role,
                "density": b.density,
                "friction": list(b.friction),
                "rgba": list(b.rgba),
            }
            for b in scene.blocks
        ],
        "table_size": list(scene.table_size),
        "table_height": scene.table_height,
        "table_friction": list(scene.table_friction),
        "workspace": {"x": list(scene.workspace.x_range), "y": list(scene.workspace.y_range)},
        "yaw_range": list(scene.yaw_range),
        "goal": {"center": list(scene.goal.center), "radius": scene.goal.radius},
        "clearance": scene.clearance,
        "max_placement_tries": scene.max_placement_tries,
    }


def default_scene() -> TabletopConfig:
    return TabletopConfig(blocks=(BlockSpec("target"), DISTRACTOR_TALL))


def _versions_json() -> tuple[dict, dict]:
    constructor = {
        "schema_version": decision.SCHEMA_VERSION,
        "constructor_version": decision.CONSTRUCTOR_VERSION,
        "witness_version": decision.WITNESS_VERSION,
        "settle_steps": decision.SETTLE_STEPS,
    }
    rep = {
        "semantic_versions": _pairs(replay.SEMANTIC_VERSIONS),
        "record_version": replay.RECORD_VERSION,
        "action_version": replay.ACTION_VERSION,
        "evaluation_version": replay.EVALUATION_VERSION,
    }
    return constructor, rep


def _action_template() -> dict:
    from robot_uncertainty.sim.pick_place import PlaceParams

    params = [[f.name, getattr(PlaceParams(), f.name)] for f in dataclasses.fields(PlaceParams)]
    return {
        "target": "target",
        "approach": "top",
        "grasp_mode": "explicit_heading",
        "placement_mode": "goal_centre",
        "params": params,
    }


def _evaluation_json() -> dict:
    evaluation = replay.make_evaluation()
    return {
        "evaluation_id": evaluation.evaluation_id,
        "tolerances": _pairs(evaluation.tolerances),
        "thresholds": _pairs(evaluation.thresholds),
    }


def _check_quota_keys(quotas) -> None:
    """Refuse unknown components or bands before missing cells are filled with zero, so a
    misspelt component cannot silently become an empty cell."""
    if type(quotas) is not dict:
        raise DatasetError("quotas must be a mapping {component: {band: count}}")
    for component, bands in quotas.items():
        if component not in COMPONENTS:
            raise DatasetError(f"unknown quota component {component!r}; expected {COMPONENTS}")
        if type(bands) is not dict:
            raise DatasetError(f"quotas for {component!r} must be a mapping {{band: count}}")
        unknown = set(bands) - set(QUOTA_BANDS)
        if unknown:
            raise DatasetError(f"unknown quota bands {sorted(unknown)} for {component!r}")


def config_id(config: dict) -> str:
    return sha256(dumps({k: v for k, v in config.items() if k != "config_id"}))


def make_config(
    dataset_id: str,
    *,
    quotas: dict | None = None,
    pool_code: int | None = None,
    role: str | None = None,
    predecessors: list[dict] | tuple = (),
) -> dict:
    """The complete spec configuration for a dataset; named datasets take the registry's
    pool code and role, and the spec quotas for the pilot and dev1. Validated."""
    if dataset_id in POOL_REGISTRY:
        registered_code, registered_role = POOL_REGISTRY[dataset_id]
        pool_code = registered_code if pool_code is None else pool_code
        role = registered_role if role is None else role
        if quotas is None:
            quotas = {"pilot": PILOT_QUOTAS, "dev1": DEV1_QUOTAS, "dev2": DEV1_QUOTAS}.get(
                dataset_id
            )
    if quotas is None or pool_code is None or role is None:
        raise DatasetError("quotas, pool_code and role are required for this dataset")
    _check_quota_keys(quotas)
    constructor, rep = _versions_json()
    config = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": dataset_id,
        "pool_code": pool_code,
        "role": role,
        "generator_version": GENERATOR_VERSION,
        "projections": {"flat42": FLAT42_VERSION},
        "entropy": ENTROPY,
        "quotas": {c: {b: quotas.get(c, {}).get(b, 0) for b in QUOTA_BANDS} for c in COMPONENTS},
        "reserve_rule": "per_split_ceil_0.1_plus_2",
        "max_proposals_per_component": 2_000_000,
        "max_target_tries": 1000,
        "components": {
            "broad": {},
            "grasp": {
                "gap": [0.0, 0.12],
                "lateral": [-0.02, 0.02],
                "yaw_jitter": [-math.pi / 12, math.pi / 12],
            },
            "transport": {"fraction": [0.0, 1.0], "lateral": [-0.09, 0.09]},
        },
        "bands": {"below_support_max": 0.005, "ood_max": 0.020, "id_min": 0.025},
        "regions": {
            "target": {"x": [-0.10, 0.10], "y": [-0.20, 0.06]},
            "distractor": {"x": [-0.15, 0.15], "y": [-0.25, 0.11]},
        },
        "near_duplicate": {"position": 0.002, "yaw_degrees": 2.0},
        "scene": _scene_json(default_scene()),
        "hand_half_extent": list(HAND_HALF_EXTENT),
        "observation_model": "exact",
        "action_template": _action_template(),
        "evaluation": _evaluation_json(),
        "splits": {
            "salt": "m2-split-v1",
            "thresholds": [0.6, 0.8],
            "applies_to": "development id roots",
        },
        "audit": {"salt": "m2-audit-v1", "rate": 0.05},
        "predecessors": [dict(p) for p in predecessors],
        "constructor": constructor,
        "replay": rep,
        "task": {"decision_index": 0, "targets_remaining": 1, "decisions_remaining": 1},
    }
    config["config_id"] = config_id(config)
    validate_config(config)
    return config


# --- validation ----------------------------------------------------------------------------


def _fail(message: str):
    raise DatasetError(f"invalid configuration: {message}")


def _int(value, where: str, minimum: int | None = None) -> int:
    if type(value) is not int:
        _fail(f"{where} must be an int, not {type(value).__name__}")
    if minimum is not None and value < minimum:
        _fail(f"{where} must be at least {minimum}")
    return value


def _float(value, where: str) -> float:
    if type(value) is not float or not math.isfinite(value):
        _fail(f"{where} must be a finite float, not {value!r}")
    return value


def _str(value, where: str) -> str:
    if type(value) is not str or not value:
        _fail(f"{where} must be a non-empty str")
    return value


def _keys(value, keys, where: str) -> dict:
    if type(value) is not dict:
        _fail(f"{where} must be an object")
    if set(value) != set(keys):
        _fail(f"{where} has keys {sorted(value)}, expected {sorted(keys)}")
    return value


def _floats(value, n: int, where: str) -> list[float]:
    if type(value) is not list or len(value) != n:
        _fail(f"{where} must be a list of {n} floats")
    return [_float(v, f"{where}[{i}]") for i, v in enumerate(value)]


def _range(value, where: str, strictly: bool = True) -> list[float]:
    lo, hi = _floats(value, 2, where)
    if (lo >= hi) if strictly else (lo > hi):
        _fail(f"{where} must be increasing")
    return [lo, hi]


def _region(value, where: str) -> Region:
    _keys(value, ("x", "y"), where)
    return Region(tuple(_range(value["x"], f"{where}.x")), tuple(_range(value["y"], f"{where}.y")))


def scene_config(scene: dict) -> TabletopConfig:
    """The TabletopConfig a validated scene object describes."""
    _keys(
        scene,
        (
            "blocks",
            "table_size",
            "table_height",
            "table_friction",
            "workspace",
            "yaw_range",
            "goal",
            "clearance",
            "max_placement_tries",
        ),
        "scene",
    )
    if type(scene["blocks"]) is not list or not scene["blocks"]:
        _fail("scene.blocks must be a non-empty list")
    blocks = []
    for i, b in enumerate(scene["blocks"]):
        where = f"scene.blocks[{i}]"
        _keys(b, ("name", "size", "role", "density", "friction", "rgba"), where)
        size = _floats(b["size"], 3, f"{where}.size")
        if min(size) <= 0:
            _fail(f"{where}.size must be positive")
        density = _float(b["density"], f"{where}.density")
        if density <= 0:
            _fail(f"{where}.density must be positive")
        blocks.append(
            BlockSpec(
                name=_str(b["name"], f"{where}.name"),
                size=tuple(size),
                role=_str(b["role"], f"{where}.role"),
                density=density,
                friction=tuple(_floats(b["friction"], 3, f"{where}.friction")),
                rgba=tuple(_floats(b["rgba"], 4, f"{where}.rgba")),
            )
        )
    _keys(scene["goal"], ("center", "radius"), "scene.goal")
    radius = _float(scene["goal"]["radius"], "scene.goal.radius")
    if radius <= 0:
        _fail("scene.goal.radius must be positive")
    try:
        return TabletopConfig(
            table_size=tuple(_floats(scene["table_size"], 3, "scene.table_size")),
            table_height=_float(scene["table_height"], "scene.table_height"),
            table_friction=tuple(_floats(scene["table_friction"], 3, "scene.table_friction")),
            workspace=_region(scene["workspace"], "scene.workspace"),
            yaw_range=tuple(_range(scene["yaw_range"], "scene.yaw_range")),
            goal=GoalRegion(tuple(_floats(scene["goal"]["center"], 2, "goal.center")), radius),
            clearance=_float(scene["clearance"], "scene.clearance"),
            blocks=tuple(blocks),
            max_placement_tries=_int(scene["max_placement_tries"], "max_placement_tries", 1),
        )
    except ValueError as error:  # TabletopConfig's own consistency checks
        _fail(f"scene: {error}")


def validate_config(config: dict) -> dict:
    """Every key, type, range and cross-field rule; raises DatasetError. Returns config."""
    _keys(config, KEYS, "config")
    if config["schema_version"] != SCHEMA_VERSION or type(config["schema_version"]) is not int:
        _fail(f"unsupported schema_version {config['schema_version']!r}")
    if type(config["generator_version"]) is not int or config["generator_version"] != (
        GENERATOR_VERSION
    ):
        _fail(f"unsupported generator_version {config['generator_version']!r}")
    dataset_id = _str(config["dataset_id"], "dataset_id")
    if DATASET_ID.fullmatch(dataset_id) is None:
        _fail(f"dataset_id {dataset_id!r} must match {DATASET_ID.pattern}")
    pool = _int(config["pool_code"], "pool_code", 0)
    role = config["role"]
    if role not in ROLES:
        _fail(f"role must be one of {ROLES}")
    if dataset_id in POOL_REGISTRY:
        if (pool, role) != POOL_REGISTRY[dataset_id]:
            _fail(f"{dataset_id} must have pool code and role {POOL_REGISTRY[dataset_id]}")
    elif (
        pool in RESERVED_POOL_CODES
        or pool < UNREGISTERED_MIN_POOL
        or pool in {code for code, _ in POOL_REGISTRY.values()}
    ):
        _fail(f"unregistered dataset {dataset_id!r} needs an unregistered pool code >= 100")
    if config["projections"] != {"flat42": FLAT42_VERSION}:
        _fail("projections must be {'flat42': 1}")
    if type(config["entropy"]) is not int or config["entropy"] != ENTROPY:
        _fail("entropy must be the spec 4.8 value")
    _keys(config["quotas"], COMPONENTS, "quotas")
    for c in COMPONENTS:
        _keys(config["quotas"][c], QUOTA_BANDS, f"quotas.{c}")
        for b in QUOTA_BANDS:
            _int(config["quotas"][c][b], f"quotas.{c}.{b}", 0)
    if sum(config["quotas"][c][b] for c in COMPONENTS for b in QUOTA_BANDS) == 0:
        _fail("at least one quota must be positive")
    if config["reserve_rule"] != "per_split_ceil_0.1_plus_2":
        _fail("unsupported reserve_rule")
    _int(config["max_proposals_per_component"], "max_proposals_per_component", 1)
    _int(config["max_target_tries"], "max_target_tries", 1)
    comp = _keys(config["components"], COMPONENTS, "components")
    _keys(comp["broad"], (), "components.broad")
    _keys(comp["grasp"], ("gap", "lateral", "yaw_jitter"), "components.grasp")
    gap = _range(comp["grasp"]["gap"], "components.grasp.gap")
    if gap[0] < 0:
        _fail("components.grasp.gap must be non-negative")
    _range(comp["grasp"]["lateral"], "components.grasp.lateral")
    _range(comp["grasp"]["yaw_jitter"], "components.grasp.yaw_jitter")
    _keys(comp["transport"], ("fraction", "lateral"), "components.transport")
    fraction = _range(comp["transport"]["fraction"], "components.transport.fraction")
    if fraction[0] < 0 or fraction[1] > 1:
        _fail("components.transport.fraction must lie in [0, 1]")
    _range(comp["transport"]["lateral"], "components.transport.lateral")
    bands = _keys(config["bands"], ("below_support_max", "ood_max", "id_min"), "bands")
    lo, mid, hi = (
        _float(bands[k], f"bands.{k}") for k in ("below_support_max", "ood_max", "id_min")
    )
    if not 0.0 <= lo <= mid < hi:
        _fail("bands must satisfy 0 <= below_support_max <= ood_max < id_min")
    regions = _keys(config["regions"], ("target", "distractor"), "regions")
    target_region = _region(regions["target"], "regions.target")
    distractor_region = _region(regions["distractor"], "regions.distractor")
    nd = _keys(config["near_duplicate"], ("position", "yaw_degrees"), "near_duplicate")
    if (
        _float(nd["position"], "near_duplicate.position") < 0
        or _float(nd["yaw_degrees"], "near_duplicate.yaw_degrees") < 0
    ):
        _fail("near-duplicate tolerances must be non-negative")
    scene = scene_config(config["scene"])
    names = [(b.name, b.role) for b in scene.blocks]
    if names != [("target", "target"), ("distractor", "distractor")]:
        _fail(
            "the M2 generator supports exactly the blocks target (target), distractor "
            f"(distractor), in that order; got {names}"
        )
    if target_region != scene.workspace:
        _fail("regions.target must equal scene.workspace (spec 4.1)")
    half = np.asarray(scene.table_size[:2]) / 2
    for corner in [(x, y) for x in distractor_region.x_range for y in distractor_region.y_range]:
        if np.any(np.abs(corner) > half):
            _fail("regions.distractor extends beyond the table")
    he = _floats(config["hand_half_extent"], 2, "hand_half_extent")
    if min(he) <= 0:
        _fail("hand_half_extent must be positive")
    if config["observation_model"] != "exact":
        _fail("observation_model must be 'exact'")
    if config["action_template"] != _action_template():
        _fail("action_template must be the resolved PlaceParams() goal-centre top grasp")
    ev = _keys(config["evaluation"], ("evaluation_id", "tolerances", "thresholds"), "evaluation")
    if not is_hex64(ev["evaluation_id"]):
        _fail("evaluation.evaluation_id must be a digest")
    splits = _keys(config["splits"], ("salt", "thresholds", "applies_to"), "splits")
    _str(splits["salt"], "splits.salt")
    a, b = _floats(splits["thresholds"], 2, "splits.thresholds")
    if not 0.0 < a < b < 1.0:
        _fail("splits.thresholds must satisfy 0 < a < b < 1")
    if splits["applies_to"] != "development id roots":
        _fail("splits.applies_to must be 'development id roots'")
    audit = _keys(config["audit"], ("salt", "rate"), "audit")
    _str(audit["salt"], "audit.salt")
    rate = _float(audit["rate"], "audit.rate")
    if not 0.0 <= rate <= 1.0:
        _fail("audit.rate must lie in [0, 1]")
    if type(config["predecessors"]) is not list:
        _fail("predecessors must be a list")
    seen = set()
    for i, p in enumerate(config["predecessors"]):
        _keys(p, ("dataset_id", "config_id", "plan_sha256"), f"predecessors[{i}]")
        pid = _str(p["dataset_id"], f"predecessors[{i}].dataset_id")
        if DATASET_ID.fullmatch(pid) is None or pid == dataset_id or pid in seen:
            _fail(f"predecessors[{i}].dataset_id {pid!r} is invalid or repeated")
        seen.add(pid)
        if not (is_hex64(p["config_id"]) and is_hex64(p["plan_sha256"])):
            _fail(f"predecessors[{i}] needs digest config_id and plan_sha256")
    _keys(
        config["constructor"],
        ("schema_version", "constructor_version", "witness_version", "settle_steps"),
        "constructor",
    )
    for k, v in config["constructor"].items():
        _int(v, f"constructor.{k}", 0)
    _keys(
        config["replay"],
        ("semantic_versions", "record_version", "action_version", "evaluation_version"),
        "replay",
    )
    task = _keys(
        config["task"], ("decision_index", "targets_remaining", "decisions_remaining"), "task"
    )
    for k, v in task.items():
        _int(v, f"task.{k}", 0)
    if not is_hex64(config["config_id"]) or config["config_id"] != config_id(config):
        _fail("config_id does not match the configuration")
    return config


def check_runtime(config: dict) -> None:
    """The installed R3/R4 versions, evaluation and action template are the configured
    ones (execute and validate; plan does not depend on them)."""
    constructor, rep = _versions_json()
    if config["constructor"] != constructor or config["replay"] != rep:
        raise DatasetError("the installed R3/R4 versions differ from the configuration")
    if config["evaluation"] != _evaluation_json():
        raise DatasetError("make_evaluation() differs from the configured evaluation")


def load_config(data: bytes) -> dict:
    try:
        config = loads(data)
    except ValueError as error:
        raise DatasetError(f"config.json is not strict JSON: {error}") from error
    if dumps(config) != data:
        raise DatasetError("config.json is not in canonical form")
    return validate_config(config)


def evaluation_from_config(config: dict) -> replay.ReplayEvaluation:
    from robot_uncertainty.sim.outcome import OutcomeThresholds, PlacementTolerances

    ev = config["evaluation"]
    evaluation = replay.make_evaluation(
        PlacementTolerances(**dict(ev["tolerances"])), OutcomeThresholds(**dict(ev["thresholds"]))
    )
    if evaluation.evaluation_id != ev["evaluation_id"]:
        raise DatasetError("the configured evaluation does not reproduce its evaluation_id")
    return evaluation
