import copy
import math

import numpy as np
import pytest

from robot_uncertainty.dataset import planning
from robot_uncertainty.dataset.config import (
    ENTROPY,
    load_config,
    make_config,
    scene_config,
    validate_config,
)
from robot_uncertainty.dataset.files import (
    DatasetError,
    IntegrityError,
    dumps,
    loads,
    loads_lines,
    read_bytes,
    sha256,
)
from robot_uncertainty.dataset.planning import (
    assign_split,
    build_plan,
    classify_band,
    load_predecessor,
    propose,
)
from robot_uncertainty.dataset.storage import write_plan

SMALL = {"broad": {"id": 3, "ood": 1}, "grasp": {"id": 2, "ood": 1}, "transport": {"id": 1}}


def small(dataset_id="tiny", pool=101, role="development", predecessors=(), quotas=SMALL):
    return make_config(
        dataset_id, quotas=quotas, pool_code=pool, role=role, predecessors=list(predecessors)
    )


def resealed(config):
    config = copy.deepcopy(config)
    from robot_uncertainty.dataset.config import config_id

    try:
        config["config_id"] = config_id(config)
    except ValueError:  # a non-finite value cannot even be hashed; validation names it first
        pass
    return config


# --- configuration ------------------------------------------------------------------------


def test_named_configs_take_the_registry_and_spec_quotas():
    pilot = make_config("pilot")
    assert (pilot["pool_code"], pilot["role"]) == (1, "design_pilot")
    assert pilot["quotas"]["broad"] == {"id": 96, "ood": 32}
    assert sum(q for c in pilot["quotas"].values() for q in c.values()) == 256
    dev1 = make_config("dev1")
    assert sum(q for c in dev1["quotas"].values() for q in c.values()) == 2400 + 256
    assert pilot["entropy"] == ENTROPY and pilot["hand_half_extent"] == [
        0.10398971991233079,
        0.031635917302881476,
    ]
    assert load_config(dumps(pilot)) == pilot


@pytest.mark.parametrize(
    "path, value, match",
    [
        (("pool_code",), 2, "unregistered pool"),
        (("pool_code",), 9, "unregistered pool"),
        (("dataset_id",), "Bad-Id", "dataset_id"),
        (("quotas", "broad", "id"), True, "must be an int"),
        (("quotas", "broad", "id"), -1, "at least 0"),
        (("bands", "ood_max"), float("nan"), "finite float"),
        (("bands", "ood_max"), 0.03, "bands must satisfy"),
        (("components", "grasp", "gap"), [0.12, 0.0], "increasing"),
        (("components", "transport", "fraction"), [0.0, 1.5], r"\[0, 1\]"),
        (("regions", "distractor", "x"), [-0.5, 0.15], "beyond the table"),
        (("regions", "target", "x"), [-0.09, 0.10], "scene.workspace"),
        (("splits", "thresholds"), [0.8, 0.6], "0 < a < b < 1"),
        (("audit", "rate"), 1.5, r"\[0, 1\]"),
        (("hand_half_extent",), [0.1], "2 floats"),
        (("observation_model",), "noisy", "exact"),
        (("generator_version",), 2, "generator_version"),
        (("entropy",), 5, "entropy"),
    ],
)
def test_malformed_configuration_is_rejected(path, value, match):
    config = small()
    config = copy.deepcopy(config)
    target = config
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(DatasetError, match=match):
        validate_config(resealed(config))


def test_config_structure_identity_and_canonical_form_are_enforced():
    config = small()
    extra = copy.deepcopy(config)
    extra["extra"] = 1
    with pytest.raises(DatasetError, match="keys"):
        validate_config(resealed(extra))
    stale = copy.deepcopy(config)
    stale["quotas"]["broad"]["id"] = 4
    with pytest.raises(DatasetError, match="config_id"):
        validate_config(stale)
    with pytest.raises(DatasetError, match="canonical"):
        load_config(dumps(config) + b" ")
    with pytest.raises(DatasetError, match="strict JSON"):
        load_config(dumps(config)[:-1] + b',"dataset_id":"x"}')
    scene = copy.deepcopy(config)
    scene["scene"]["blocks"].reverse()
    with pytest.raises(DatasetError, match="exactly the blocks"):
        validate_config(resealed(scene))
    long_name = copy.deepcopy(config)
    long_name["dataset_id"] = "a" * 33
    with pytest.raises(DatasetError, match="dataset_id"):
        validate_config(resealed(long_name))


def test_strict_json_rejects_duplicates_nonfinite_and_trailing_data():
    for bad in (b'{"a":1,"a":2}', b'{"a":NaN}', b'{"a":Infinity}', b'{"a":1} x', b"\xff"):
        with pytest.raises(ValueError):
            loads(bad)
    with pytest.raises(ValueError):
        dumps({"a": float("inf")})
    with pytest.raises(ValueError):
        loads_lines(b'{"a":1}')  # no final newline


# --- proposals and bands ------------------------------------------------------------------


def test_band_boundaries_follow_the_spec_inclusions():
    bands = small()["bands"]
    assert classify_band(-1e-12, bands) == "overlap"
    assert classify_band(0.0, bands) == "below_support"
    assert classify_band(0.005, bands) == "ood"
    assert classify_band(0.020, bands) == "ood"
    assert classify_band(np.nextafter(0.020, 1.0), bands) == "guard"
    assert classify_band(np.nextafter(0.025, 0.0), bands) == "guard"
    assert classify_band(0.025, bands) == "id"


def test_each_proposal_has_its_own_reproducible_generator():
    config = small()
    scene = scene_config(config["scene"])
    for component in planning.COMPONENTS:
        a = propose(config, scene, component, 7)
        b = propose(config, scene, component, 7)
        assert dumps(a.layout) == dumps(b.layout) and a.reason == b.reason
    # Independent of every other proposal and of the order of calls.
    later = propose(config, scene, "grasp", 11)
    assert dumps(propose(config, scene, "grasp", 11).layout) == dumps(later.layout)
    # The draw order: three target draws first, from SeedSequence(entropy, (pool, code, i)).
    rng = np.random.default_rng(np.random.SeedSequence(ENTROPY, spawn_key=(101, 0, 3)))
    x, y = rng.uniform(-0.10, 0.10), rng.uniform(-0.20, 0.06)
    first = propose(config, scene, "broad", 3)
    if first.target_tries == 1:
        assert first.layout["target"][:2] == [x, y]
    # Another pool code gives other scenes.
    other = small(pool=102)
    assert dumps(propose(other, scene, "broad", 3).layout) != dumps(first.layout)


def test_grasp_proposals_place_the_distractor_along_the_drawn_axis():
    config = small()
    scene = scene_config(config["scene"])
    found = 0
    for i in range(200):
        d = propose(config, scene, "grasp", i)
        if d.layout is None:
            continue
        t = d.layout["target"]
        axis = planning.wrap_angle(t[2], math.pi / 2) + d.draws["axis_slot"] * math.pi / 2
        theta = axis + d.draws["side"] * math.pi
        offset = np.array(d.layout["distractor"][:2]) - np.array(t[:2])
        along = offset @ [math.cos(theta), math.sin(theta)]
        across = offset @ [-math.sin(theta), math.cos(theta)]
        assert along > 0 and abs(across - d.draws["lateral"]) < 1e-9
        found += 1
    assert found > 50


def test_rejection_order_and_no_repair():
    config = copy.deepcopy(small())
    config["max_target_tries"] = 1
    config = resealed(config)
    scene = scene_config(config["scene"])
    reasons = {propose(config, scene, "broad", i).reason for i in range(300)}
    assert "target_tries_exhausted" in reasons
    for i in range(300):
        d = propose(config, scene, "broad", i)
        if d.reason == "target_tries_exhausted":
            assert d.layout is None and d.separation is None
        elif d.reason == "distractor_outside_region":
            assert d.layout is not None and d.separation is None  # before any band
        else:
            assert d.band == classify_band(d.separation, config["bands"])


def test_plans_are_deterministic_and_every_proposal_keeps_its_disposition():
    config = small()
    a, b = build_plan(config, []), build_plan(config, [])
    assert (a.proposals, a.roots_planned, a.plan) == (b.proposals, b.roots_planned, b.plan)
    proposals = loads_lines(a.proposals)
    roots = loads_lines(a.roots_planned)
    assert {p["reason"] for p in proposals} <= {
        "accepted",
        "quota_full",
        "distractor_outside_region",
        "target_tries_exhausted",
        "overlap",
        "below_support",
        "guard",
        "near_duplicate",
    }
    accepted = [p for p in proposals if p["reason"] == "accepted"]
    assert [p["root_id"] for p in accepted] == [
        r["root_id"]
        for r in sorted(
            roots, key=lambda r: (planning.COMPONENTS.index(r["component"]), r["index"])
        )
    ]
    for p in proposals:
        assert p["spawn_key"] == [101, planning.component_code(p["component"]), p["index"]]
    for r in roots:
        assert r["family_id"] == r["root_id"] == f"tiny-{r['component']}-{r['index']:06d}"
        assert (r["band"] == "id") == (r["separation"] >= 0.025)
    plan = loads(a.plan)
    assert plan["proposals_sha256"] == sha256(a.proposals)


def test_reserves_cover_every_split_of_the_slots_and_nothing_else():
    config = small(quotas={"broad": {"id": 12}})
    roots = loads_lines(build_plan(config, []).roots_planned)
    slots = [r for r in roots if r["slot_role"] == "quota"]
    reserves = [r for r in roots if r["slot_role"] == "reserve"]
    assert len(slots) == 12
    for split in {s["split"] for s in slots}:
        n = sum(s["split"] == split for s in slots)
        assert sum(r["split"] == split for r in reserves) == math.ceil(0.1 * n) + 2
    assert {r["split"] for r in reserves} == {s["split"] for s in slots}


# --- splits -------------------------------------------------------------------------------


def test_splits_are_stable_hash_thresholds_for_development_id_only():
    dev, final = small(), small("tinyfinal", 103, "final")
    ids = [f"tiny-broad-{i:06d}" for i in range(400)]
    splits = [assign_split(dev, "id", i) for i in ids]
    assert {"train", "validation", "calibration"} == set(splits)
    assert 0.5 < splits.count("train") / len(ids) < 0.7
    # A family's split depends on its own id only: unchanged by other families or outcomes.
    assert [assign_split(dev, "id", i) for i in reversed(ids)] == splits[::-1]
    assert all(assign_split(dev, "ood", i) == "dev_shift" for i in ids)
    assert assign_split(final, "id", ids[0]) == "id_test"
    assert assign_split(final, "ood", ids[0]) == "ood_test"
    pilot = make_config("pilot")
    assert assign_split(pilot, "id", ids[0]) == splits[0]


def test_adding_quota_in_a_new_dataset_never_reassigns_existing_families():
    a = loads_lines(build_plan(small(), []).roots_planned)
    for r in a:
        assert r["split"] == assign_split(small(), r["band"], r["family_id"])


# --- predecessors and duplicates ------------------------------------------------------------


@pytest.fixture
def predecessor(tmp_path):
    out = tmp_path / "pre"
    config = small("pre", 104)
    write_plan(out, config)
    declared = {
        "dataset_id": "pre",
        "config_id": config["config_id"],
        "plan_sha256": sha256(read_bytes(out / "plan" / "plan.json")),
    }
    return out, declared


def test_predecessor_identity_plan_and_roots_are_verified_in_order(tmp_path, predecessor):
    out, declared = predecessor
    assert load_predecessor(out, declared).dataset_id == "pre"
    with pytest.raises(IntegrityError, match="not the declared"):
        load_predecessor(out, {**declared, "config_id": "0" * 64})
    with pytest.raises(IntegrityError, match="plan.json hash"):
        load_predecessor(out, {**declared, "plan_sha256": "0" * 64})
    roots = out / "plan" / "roots_planned.jsonl"
    roots.write_bytes(roots.read_bytes() + b"\n")
    with pytest.raises(IntegrityError, match="roots_planned.jsonl hash"):
        load_predecessor(out, declared)
    config = out / "config.json"
    config.write_bytes(config.read_bytes().replace(b'"role":"development"', b'"role":"final"'))
    with pytest.raises(IntegrityError, match="config"):
        load_predecessor(out, declared)


def test_near_and_exact_duplicates_of_predecessor_reserves_are_rejected(predecessor, monkeypatch):
    out, declared = predecessor
    pre = load_predecessor(out, declared)
    reserve = next(r for r in pre.roots if r["slot_role"] == "reserve")
    config = small("succ", 105, predecessors=[declared])
    real = planning.propose
    shifted = copy.deepcopy(reserve["layout"])
    shifted["target"][0] += 0.001  # 1 mm
    shifted["distractor"][2] += math.radians(1.0) + math.pi / 2  # 1 degree, modulo symmetry
    injected = {0: reserve["layout"], 1: shifted}

    def fake(config, scene, component, index):
        draw = real(config, scene, component, index)
        if component == "broad" and index in injected:
            draw.layout = copy.deepcopy(injected[index])
            draw.reason, draw.band, draw.separation = "", "id", 0.05
        return draw

    monkeypatch.setattr(planning, "propose", fake)
    plan = build_plan(config, [pre])
    proposals = loads_lines(plan.proposals)
    assert proposals[0]["reason"] == "near_duplicate"
    assert proposals[0]["duplicate_of"] == reserve["root_id"]
    assert proposals[1]["reason"] == "near_duplicate"
    assert all(
        r["root_id"] not in {x["root_id"] for x in pre.roots}
        for r in loads_lines(plan.roots_planned)
    )


def test_near_duplicate_tolerances_respect_block_symmetry():
    scene = scene_config(small()["scene"])
    n = planning._Neighbours(scene, {"position": 0.002, "yaw_degrees": 2.0})
    base = {"target": [0.0, 0.0, 0.1], "distractor": [0.05, 0.05, 0.2]}
    n.add("r0", base, "d0")
    assert n.duplicate_of(base, "d1") == "r0"
    assert n.duplicate_of(base, "d0") == "r0"  # exact digest
    turned = copy.deepcopy(base)
    turned["target"][2] += math.pi / 2  # a square block's symmetry
    assert n.duplicate_of(turned, "d2") == "r0"
    far = copy.deepcopy(base)
    far["distractor"][0] += 0.0021
    assert n.duplicate_of(far, "d3") is None
    rotated = copy.deepcopy(base)
    rotated["target"][2] += math.radians(2.1)
    assert n.duplicate_of(rotated, "d4") is None


def test_plan_refuses_an_existing_configuration(tmp_path):
    write_plan(tmp_path / "x", small())
    with pytest.raises(DatasetError, match="never overwrites"):
        write_plan(tmp_path / "x", small())


def test_planning_never_constructs_or_steps_a_simulator(monkeypatch):
    from robot_uncertainty.sim import decision, tabletop

    def forbidden(*args, **kwargs):
        raise AssertionError("planning constructed a simulator")

    monkeypatch.setattr(decision, "make_decision_env", forbidden)
    monkeypatch.setattr(tabletop, "make_tabletop_env", forbidden)
    monkeypatch.setattr(tabletop.TabletopEnv, "__init__", forbidden)
    assert build_plan(small(), []).roots_planned


@pytest.mark.parametrize(
    "quotas",
    [
        {"broda": {"id": 96}, "grasp": {"id": 1}},
        {"grasp": {"oo": 1}},
        {"grasp": {"id": True}},
        {"grasp": []},
    ],
    ids=["unknown_component", "unknown_band", "bool_count", "not_a_mapping"],
)
def test_unknown_or_malformed_quotas_are_rejected_before_normalisation(quotas):
    with pytest.raises(DatasetError, match="quota"):
        make_config("tiny", quotas=quotas, pool_code=101, role="development")
