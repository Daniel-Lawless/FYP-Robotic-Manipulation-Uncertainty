"""Simulator-free tests of the development dataset contract (devplan.py, devset.py and the
stage-D extension of run.py/validate.py): quotas and nested subsets, seed isolation and
common random numbers, exclusions and the exact-preserving index, the ragged observation
codec with D = 0 and masks, the information boundary, technical rows and incomplete pairs,
rejection of altered bundles and runs, recovery and repeats through the new schedule, and the
deterministic consumers' guards."""

import dataclasses
import json
import math
import os
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

import dev_synthetic as DS  # noqa: E402
import stochastic_synthetic as S  # noqa: E402

from robot_uncertainty.dataset import files as dfiles  # noqa: E402
from robot_uncertainty.dataset.files import DatasetError, IntegrityError  # noqa: E402
from robot_uncertainty.dataset.observations import differences  # noqa: E402
from robot_uncertainty.sim import perturbation, replay  # noqa: E402
from robot_uncertainty.stochastic import devplan, devset, validate  # noqa: E402
from robot_uncertainty.stochastic import plan as planning  # noqa: E402
from robot_uncertainty.stochastic import run as running  # noqa: E402


@pytest.fixture(autouse=True)
def _synthetic_spec(monkeypatch):
    """The synthetic development spec is known to the code for every test (never globally)."""
    monkeypatch.setitem(devplan.SPECS, DS.TEST.study, DS.TEST)


# --- configuration ----------------------------------------------------------------------------


def test_m3_dev_v1_is_the_approved_configuration():
    s = devplan.M3_DEV
    assert s.study == "m3_dev_v1" and s.component == "broad" and s.counts == (0, 1, 2, 3, 4)
    assert dict(s.splits) == {"training": 2100, "validation": 450, "calibration": 450}
    assert s.quota() == 3000 and s.training_subsets == (525, 1050, 2100)
    assert (s.audit_per_cell, s.repeat_per_cell) == (10, 2) and not s.diagnostic
    # Option C scales bit for bit the accepted pilot's: 5 mm, radians(3) (pi/60 to 1 ulp)
    assert s.sigma_xy == 0.005 and s.sigma_yaw == planning.STUDY.sigma_yaw
    assert abs(s.sigma_yaw - math.pi / 60) < 1e-16
    phys = devplan.physical_configuration(s)
    assert phys["place_params"]["carry_clearance"] == 0.13
    assert phys["geometry"]["goal_exclusion_radius"] == 0.14
    assert phys["geometry"]["min_separation"] == 0.005
    assert phys["noise"]["truncation_sigma"] == 3.0
    assert phys["outcome"]["outcome_rules_version"] == 3
    assert phys["outcome"]["held_criterion"]["held_slip"] == 0.010
    assert phys["observation"]["models"] == ["exact"]


def test_the_acceptance_configuration_has_its_own_namespaces_and_is_diagnostic():
    a, m = devplan.M3_ACCEPTANCE, devplan.M3_DEV
    assert a.diagnostic and not m.diagnostic
    assert {a.study, a.entropy_label, a.root_prefix}.isdisjoint(
        {m.study, m.entropy_label, m.root_prefix}
    )
    assert planning.entropy(a) != planning.entropy(m) != planning.entropy(planning.STUDY)


def test_the_full_schedule_has_the_expected_budget():
    roots = [
        {"root_id": devplan.root_id(devplan.M3_DEV, c, i), "family_id": f"f{c}-{i}", "count": c}
        for c in range(5)
        for i in range(3000)
    ]
    devplan.assign_selections(devplan.M3_DEV, roots)
    stage = devplan.stage_definition(roots)
    units = 2 * len(stage["roots"]) + 2 * len(stage["repeats"])
    assert (len(stage["roots"]), units) == (15_000, 30_060)
    assert sum(r["audit"] for r in roots) == 150 and len(stage["repeats"]) == 30
    assert validate.technical_halt("D", units) == 300


# --- quotas and nested subsets ----------------------------------------------------------------


def _roots(spec, n_per_count, salt=""):
    return [
        {
            "root_id": f"{spec.root_prefix}-d{c}-{i:07d}",
            "family_id": f"fam{salt}{c}-{i}",
            "count": c,
        }
        for c in spec.counts
        for i in range(n_per_count)
    ]


def test_exact_split_quotas_and_frozen_nested_training_subsets():
    spec = devplan.M3_DEV
    roots = _roots(spec, 3000)
    devplan.assign_selections(spec, roots)
    for c in spec.counts:
        here = [r for r in roots if r["count"] == c]
        assert Counter(r["split"] for r in here) == {
            "training": 2100,
            "validation": 450,
            "calibration": 450,
        }
        ranks = sorted(r["subset_rank"] for r in here if r["split"] == "training")
        assert ranks == list(range(2100))
        assert all(r["subset_rank"] is None for r in here if r["split"] != "training")
        nested = [
            {r["root_id"] for r in here if (r["subset_rank"] or 0) < n and r["split"] == "training"}
            for n in spec.training_subsets
        ]
        assert [len(x) for x in nested] == [525, 1050, 2100] and nested[0] < nested[1] < nested[2]
        for split, _ in spec.splits:
            cell = [r for r in here if r["split"] == split]
            assert sum(r["audit"] for r in cell) == 10 and sum(r["repeat"] for r in cell) == 2
            assert all(r["audit"] for r in cell if r["repeat"])


def test_selections_read_only_identifiers_and_never_move_a_family():
    spec = devplan.M3_DEV
    a = _roots(spec, 3000)
    b = [
        dict(r, layout={"target": [9, 9, 9]}, geometry={"x": 1}) for r in reversed(a)
    ]  # other data, order
    devplan.assign_selections(spec, a)
    devplan.assign_selections(spec, b)
    keys = ("split", "split_rank", "subset_rank", "audit", "repeat")
    by = {r["root_id"]: r for r in b}
    assert all({k: r[k] for k in keys} == {k: by[r["root_id"]][k] for k in keys} for r in a)
    other = dataclasses.replace(spec, study="another")
    c = _roots(spec, 3000)
    devplan.assign_selections(other, c)
    assert [r["split"] for r in c] != [r["split"] for r in a]  # salted by the study


def test_a_short_count_refuses_selection():
    roots = _roots(devplan.M3_DEV, 3000)[:-1]
    with pytest.raises(devplan.PlanningError, match="not the quota"):
        devplan.assign_selections(devplan.M3_DEV, roots)


# --- seeds ------------------------------------------------------------------------------------


def test_seed_key_has_no_action_slot_and_both_actions_share_the_draw():
    plan, _ = DS.build_plan()
    for r in plan["roots"]:
        p = r["perturbations"][0]
        assert p["seed_key"] == [DS.TEST.study, DS.TEST.noise_label, r["root_id"], "rollout=0"]
        want = perturbation.sample_perturbation(
            DS.TEST.sigma_xy, DS.TEST.sigma_yaw, tuple(p["seed_key"])
        )
        assert (p["perturbation_id"], p["dx"], p["dy"], p["dyaw"]) == (
            want.perturbation_id,
            want.dx,
            want.dy,
            want.dyaw,
        )
        units = validate.root_units(plan, r)
        draws = {(u["seed_key"] and tuple(u["seed_key"]), u["perturbation_id"]) for u in units}
        assert len(draws) == 1  # both actions and both repeats: one draw
        assert sorted(u["slot"] for u in units if u["kind"] == "stochastic") == [0, 1]
        assert all(u["kind"] != "reference" for u in units)


def test_seed_domains_are_isolated():
    rid = "m3d1-d2-0000017"
    draws = {
        s.study: planning.draw(s, rid, 0).perturbation_id
        for s in (devplan.M3_DEV, devplan.M3_ACCEPTANCE, planning.STUDY)
    }
    assert len(set(draws.values())) == 3
    assert (
        planning.draw(devplan.M3_DEV, rid, 0).perturbation_id
        != planning.draw(devplan.M3_DEV, rid, 1).perturbation_id
    )


# --- exclusions and the index -----------------------------------------------------------------


def _layout(rng, count):
    out = {
        "target": [rng.uniform(-0.1, 0.1), rng.uniform(-0.2, 0.06), rng.uniform(-math.pi, math.pi)]
    }
    for i in range(count):
        out[f"distractor_{i}"] = [
            rng.uniform(-0.15, 0.25),
            rng.uniform(-0.26, 0.25),
            rng.uniform(-math.pi, math.pi),
        ]
    return out


def _near(rng, layout, edge=False):
    """A near duplicate: distractors permuted and renamed, yaw shifted by quarter turns, and
    every pose moved within (or, with edge, exactly at) the tolerance."""
    pos, yaw = planning.NEAR_DUPLICATE
    items = list(layout.items())
    t = items[0][1]
    rest = [v for _, v in items[1:]]
    rng.shuffle(rest)

    def move(v):
        a = rng.uniform(0, 2 * math.pi)
        r = pos if edge else rng.uniform(0, pos)
        return [
            v[0] + r * math.cos(a),
            v[1] + r * math.sin(a),
            v[2] + rng.integers(-2, 3) * math.pi / 2 + rng.uniform(-yaw, yaw) * 0.99,
        ]

    out = {"target": move(t)}
    for i, v in enumerate(rest):
        out[f"other_{i}"] = move(v)
    return out


def test_near_duplicates_are_permutation_insensitive():
    rng = np.random.default_rng(1)
    for count in (0, 1, 3, 4):
        a = _layout(rng, count)
        b = _near(rng, a)
        assert planning.near_duplicate({"layout": a}, {"layout": b})
        c = dict(b)
        c["target"] = [b["target"][0] + 0.01, b["target"][1], b["target"][2]]
        assert not planning.near_duplicate({"layout": a}, {"layout": c})


def test_the_index_agrees_exactly_with_the_exhaustive_predicate():
    rng = np.random.default_rng(2)
    rows, index = [], devplan.GeometryIndex()
    for n in range(1500):
        count = int(rng.integers(0, 5))
        layout = _layout(rng, count)
        if rows and rng.random() < 0.3:  # near (and edge) duplicates of earlier rows
            layout = _near(rng, rows[int(rng.integers(len(rows)))][1], edge=rng.random() < 0.5)
        if rng.random() < 0.1:  # targets on the index's own cell boundaries
            k = rng.integers(-50, 50)
            layout["target"][0] = k * devplan.GeometryIndex.CELL + rng.choice([-1e-12, 0.0, 1e-12])
        assert index.find(layout) == devplan.exhaustive_find(rows, layout)
        rows.append((f"k{n}", layout))
        index.add(f"k{n}", layout)
    hits = sum(index.find(_near(rng, r[1])) is not None for r in rows[:200])
    assert hits == 200


def test_predecessor_and_within_dataset_duplicates_are_rejected_in_the_walk():
    spec = dataclasses.replace(
        devplan.M3_ACCEPTANCE, study="walk", entropy_label="walk", counts=(0, 1), max_proposals=200
    )
    seen = []

    def admit(count, p, rid):
        seen.append(rid)
        return True

    walk = list(devplan.geometry_walk(spec, {}, admit))
    first = next(p for c, p, r, _ in walk if c == 1 and r == "accepted")
    other_count = next(p for c, p, r, _ in walk if c == 0 and r == "accepted")
    pred = {1: [("m2_dev1_v1:x", first["layout"])], 2: [("y:z", other_count["layout"])]}
    again = list(devplan.geometry_walk(spec, pred, lambda c, p, r: True))
    row = next(x for x in again if x[0] == 1 and x[1]["index"] == first["index"])
    assert row[2] == "near_duplicate_predecessor" and row[3] == "m2_dev1_v1:x"
    # geometry of another count never excludes; refused proposals do not count
    assert all(r != "near_duplicate_predecessor" for c, _, r, _ in again if c == 0)
    refused = list(devplan.geometry_walk(spec, {}, lambda c, p, r: p["index"] != 0))
    assert [r for c, p, r, _ in refused if p["index"] == 0] == ["inadmissible", "inadmissible"]
    assert sum(r == "accepted" for c, _, r, _ in refused if c == 0) == spec.quota()


def test_the_walk_fails_explicitly_beyond_its_proposal_bound():
    spec = dataclasses.replace(devplan.M3_ACCEPTANCE, study="b", entropy_label="b", max_proposals=3)
    with pytest.raises(devplan.PlanningError, match="quota not met"):
        list(devplan.geometry_walk(spec, {}, lambda c, p, r: False))


def test_predecessor_files_are_checked_and_include_reserves(tmp_path):
    rows = [
        {
            "root_id": "a",
            "slot_role": "quota",
            "layout": {"target": [0, 0, 0], "distractor": [0.1, 0, 0]},
        },
        {
            "root_id": "b",
            "slot_role": "reserve",
            "layout": {"target": [0.05, 0, 0], "distractor": [0.1, 0.1, 0]},
        },
    ]
    data = b"".join(json.dumps(r).encode() + b"\n" for r in rows)
    out = devplan.predecessor_layouts("m2_roots_planned", data)
    assert [(x["id"], x["count"]) for x in out] == [("a", 1), ("b", 1)]
    probe = b"".join(
        json.dumps(
            {"root_id": k, "count": 0, "reason": why, "layout": {"target": [0, 0, 0]}}
        ).encode()
        + b"\n"
        for k, why in (("p", "accepted"), ("q", "overlap"))
    )
    assert [x["id"] for x in devplan.predecessor_layouts("probe_plan", probe)] == ["p"]
    f = tmp_path / "roots.jsonl"
    f.write_bytes(data)
    spec = dataclasses.replace(
        devplan.M3_DEV, predecessors=(("x", "m2_roots_planned", dfiles.sha256(data)),)
    )
    assert devplan.load_predecessors(spec, {"x": f})["predecessors"][0]["layouts"] == out
    with pytest.raises(devplan.PlanningError, match="not the declared"):
        devplan.load_predecessors(spec, {"y": f})
    f.write_bytes(data + b"\n")
    with pytest.raises(devplan.PlanningError, match="sha256"):
        devplan.load_predecessors(spec, {"x": f})


# --- observations -----------------------------------------------------------------------------


def test_ragged_observations_round_trip_exactly_with_d0():
    rng = np.random.default_rng(3)
    obs = [(f"r{i}", DS.observation(rng, c)) for i, c in enumerate([0, 4, 1, 0, 3])]
    back = devplan.ragged_observations(devplan.ragged_bytes(obs))
    assert [r for r, _ in back] == [r for r, _ in obs]
    assert all(differences(a, b) == [] for (_, a), (_, b) in zip(obs, back, strict=True))
    assert all(
        devplan.observation_digest(a) == devplan.observation_digest(b)
        for (_, a), (_, b) in zip(obs, back, strict=True)
    )
    assert len(back[0][1].objects) == 1


def test_altered_ragged_offsets_are_refused():
    rng = np.random.default_rng(4)
    data = devplan.ragged_bytes([("a", DS.observation(rng, 0)), ("b", DS.observation(rng, 2))])
    arrays = dfiles.load_npz(data)
    arrays["object_offset"] = np.array([0, 1, 5], dtype="<i8")
    with pytest.raises(devplan.PlanningError, match="partition"):
        devplan.ragged_observations(dfiles.npz_bytes(arrays))


# --- the bundle: assembly, loading, masks and the information boundary ------------------------


def test_a_synthetic_run_assembles_validates_and_loads(tmp_path, monkeypatch):
    plan, plan_dir, run_dir, bundle, _ = DS.run_to_bundle(tmp_path, monkeypatch)
    contents = devset.check_bundle(bundle)
    assert contents["bindings"]["diagnostic"] and contents["bindings"]["study"] == DS.TEST.study
    out = devset.validate_bundle(bundle, plan_dir, run_dir)
    assert out["examples"] == 2 * len(plan["roots"])
    ds = devset.load(bundle, purpose="diagnostic")
    assert ds.labels["labelled"].all() and len(ds.labels["y"]) == 30
    acc = json.loads((bundle / "accounting.json").read_bytes())
    assert acc["repeats"] == {"planned": 10, "approved": 10} and acc["executions"] == 40


def test_the_training_loader_refuses_a_diagnostic_bundle(tmp_path, monkeypatch):
    *_, bundle, _ = DS.run_to_bundle(tmp_path, monkeypatch)
    with pytest.raises(DatasetError, match="diagnostic bundle"):
        devset.load(bundle)  # purpose="training"


def test_inputs_hold_only_the_observation_and_the_nominal_action(tmp_path, monkeypatch):
    plan, _, _, bundle, _ = DS.run_to_bundle(tmp_path, monkeypatch)
    ds = devset.load(bundle, purpose="diagnostic")
    assert set(ds.inputs) == {
        "objects",
        "object_offset",
        "roots",
        "example_root",
        "action_closing_heading",
        "action_target_object",
    }
    assert set(ds.inputs["objects"]) == set(devset.INPUT_OBJECT_ARRAYS)
    assert (
        "object_name" not in ds.inputs["objects"] and "observation_model" not in ds.inputs["roots"]
    )
    assert set(ds.labels) == {"y", "labelled"}
    forbidden = (
        "perturb",
        "seed",
        "root_id",
        "example_id",
        "split",
        "population",
        "slot",
        "baseline",
        "subset",
        "record",
        "unit",
        "trace",
        "outcome",
        "status",
    )
    inputs, labels = devset.batch(ds, np.arange(len(ds.labels["y"])))

    def keys(d):
        for k, v in d.items():
            yield k
            if isinstance(v, dict):
                yield from keys(v)

    assert not [k for k in keys(inputs) if any(f in k for f in forbidden)]
    # every input value is the stored observation's or the planned closing heading
    for i, m in enumerate(ds.metadata["examples"]):
        r = next(x for x in plan["roots"] if x["root_id"] == m["root_id"])
        a = r["actions"][m["slot"]]
        assert inputs["action_closing_heading"][i] == a["closing_heading"]
        n = int(inputs["object_mask"][i].sum())
        assert n == r["count"] + 1
        t = inputs["action_target_object"][i]
        assert inputs["objects"]["object_role"][i, t] == "target"
    for a in (ds.inputs["action_closing_heading"], ds.inputs["object_offset"]):
        assert not a.flags.writeable


def test_batches_pad_objects_with_an_explicit_mask_including_d0(tmp_path, monkeypatch):
    *_, bundle, _ = DS.run_to_bundle(tmp_path, monkeypatch)
    ds = devset.load(bundle, purpose="diagnostic")
    counts = [m["count"] for m in ds.metadata["examples"]]
    i0, i4 = counts.index(0), counts.index(4)
    inputs, labels = devset.batch(ds, [i0, i4])
    assert inputs["object_mask"].shape == (2, 5)
    assert inputs["object_mask"][0].tolist() == [True, False, False, False, False]
    assert inputs["object_mask"][1].all()
    assert (inputs["objects"]["object_position"][0, 1:] == 0).all()
    alone, _ = devset.batch(ds, [i0])
    assert alone["object_mask"].shape == (1, 1)
    assert labels["labelled"].tolist() == [True, True]


def test_select_takes_splits_and_frozen_training_subsets(tmp_path, monkeypatch):
    *_, bundle, _ = DS.run_to_bundle(tmp_path, monkeypatch)
    ds = devset.load(bundle, purpose="diagnostic")
    tr = devset.select(ds, "training")
    assert len(tr) == 10 and {ds.metadata["examples"][i]["split"] for i in tr} == {"training"}
    assert len(devset.select(ds, "training", training_subset=1)) == 10
    with pytest.raises(DatasetError):
        devset.select(ds, "validation", training_subset=1)
    with pytest.raises(DatasetError):
        devset.select(ds, "training", training_subset=2)


# --- technical rows and incomplete pairs ------------------------------------------------------


def test_technical_rows_keep_null_labels_and_incomplete_pairs_keep_their_valid_example(
    tmp_path, monkeypatch
):
    # enough units that a few technical failures stay below the halt threshold
    big = dataclasses.replace(
        DS.TEST,
        study="m3_dev_v1_synthetic_big",
        splits=(("training", 20), ("validation", 20), ("calibration", 20)),
        training_subsets=(10, 20),
    )
    plan, data = DS.build_plan(spec=big)
    monkeypatch.setitem(devplan.SPECS, big.study, big)
    rid0 = plan["roots"][0]["root_id"]
    rid1 = plan["roots"][1]["root_id"]
    outcomes = {
        f"{rid0}/r00/a0": "technical",
        f"{rid1}/r00/a1": "partial",
        f"{rid1}/r00/a0": "failure",
    }
    p, plan_dir, run_dir, bundle, _ = DS.run_to_bundle(
        tmp_path, monkeypatch, outcomes, plan=(plan, data)
    )
    ds = devset.load(bundle, purpose="diagnostic")
    ex = [m["example_id"] for m in ds.metadata["examples"]]
    i = ex.index(f"{rid0}/a0")
    assert not ds.labels["labelled"][i] and math.isnan(ds.labels["y"][i])
    assert (
        ds.labels["labelled"][ex.index(f"{rid0}/a1")]
        and ds.labels["y"][ex.index(f"{rid0}/a1")] == 1.0
    )
    j = ex.index(f"{rid1}/a1")
    assert not ds.labels["labelled"][j]
    assert ds.labels["y"][ex.index(f"{rid1}/a0")] == 0.0
    o = ds.metadata["outcomes"]
    assert (
        o[i]["technical_cause"] == "ExecutionFailed"
        and o[j]["technical_cause"] == "IncompleteTrace"
    )
    assert ds.metadata["diagnostics"][j]["retained"] is not None  # partial record retained
    acc = json.loads((bundle / "accounting.json").read_bytes())
    assert acc["technical"] == 2 and acc["labelled"] == len(ex) - 2
    cell = acc["cells"][f"{plan['roots'][0]['split']}|d0"]
    assert cell["pairs:incomplete"] >= 1
    assert len(devset.select(ds, "training", labelled_only=True)) <= len(
        devset.select(ds, "training")
    )


# --- rejection cases --------------------------------------------------------------------------


def _rewrite(bundle: Path, name: str, data: bytes) -> None:
    """Change a file and re-seal the manifest and marker (a rehashed alteration)."""
    for p in bundle.iterdir():
        os.chmod(p, 0o644)
    (bundle / name).write_bytes(data)
    files = {n: dfiles.sha256((bundle / n).read_bytes()) for n in sorted(devset.FILES)}
    manifest = dfiles.dumps({"schema": devset.SCHEMA, "files": files})
    (bundle / devset.MANIFEST).write_bytes(manifest)
    (bundle / devset.MARKER).write_bytes(
        dfiles.dumps({"schema": devset.SCHEMA, "manifest_sha256": dfiles.sha256(manifest)})
    )


def _lines(bundle, name):
    return dfiles.loads_lines((bundle / name).read_bytes())


def _alter(bundle, name, change):
    rows = _lines(bundle, name)
    change(rows)
    _rewrite(bundle, name, dfiles.dumps_lines(rows))


def _bindings(bundle, change):
    b = json.loads((bundle / "bindings.json").read_bytes())
    change(b)
    _rewrite(bundle, "bindings.json", dfiles.dumps(b))


REJECTIONS = {
    "wrong schema": lambda b: _bindings(
        b, lambda x: x.update(schema="stochastic_relational_dataset/v0")
    ),
    "v2 labels": lambda b: _bindings(
        b,
        lambda x: x.update(
            semantic_versions=[
                [k, 2 if k == "outcome_rules" else v] for k, v in x["semantic_versions"]
            ]
        ),
    ),
    "physical configuration": lambda b: _bindings(
        b, lambda x: x["physical_configuration"]["place_params"].update(carry_clearance=0.12)
    ),
    "contract": lambda b: _bindings(b, lambda x: x.update(physical_contract_sha256="0" * 64)),
    "not diagnostic": lambda b: _bindings(b, lambda x: x.update(diagnostic=False)),
    "record collision": lambda b: _alter(
        b, "outcomes.jsonl", lambda r: r[1].update(record_id=r[0]["record_id"])
    ),
    "misaligned examples": lambda b: _alter(b, "examples.jsonl", lambda r: r.insert(0, r.pop(1))),
    "misaligned outcomes": lambda b: _alter(b, "outcomes.jsonl", lambda r: r.insert(0, r.pop(1))),
    "label contradicts status": lambda b: _alter(b, "outcomes.jsonl", lambda r: r[0].update(y=0)),
    "changed action": lambda b: _alter(
        b, "examples.jsonl", lambda r: r[0].update(closing_heading=r[0]["closing_heading"] + 1e-9)
    ),
    "changed observation digest": lambda b: _alter(
        b, "roots.jsonl", lambda r: r[0].update(observation_digest="0" * 64)
    ),
    "moved family": lambda b: _alter(
        b,
        "roots.jsonl",
        lambda r: r[0].update(split="validation" if r[0]["split"] != "validation" else "training"),
    ),
    "perturbation": lambda b: _alter(
        b, "diagnostics.jsonl", lambda r: r[0]["perturbation"].update(dx=0.0)
    ),
    "unsafe reference": lambda b: _alter(
        b,
        "diagnostics.jsonl",
        lambda r: r[0].update(
            retained={"file": "shards/../x/replays/a.replay", "sha256": "0" * 64}
        ),
    ),
    "misattributed reference": lambda b: _alter(
        b,
        "diagnostics.jsonl",
        lambda r: r[0].update(
            retained={
                "file": f"shards/{r[-1]['unit_id'].split('/')[0]}/replays/a.replay",
                "sha256": "0" * 64,
            }
        ),
    ),
    "repeat as label": lambda b: _alter(b, "repeats.jsonl", lambda r: r.pop()),
    "identity collision": lambda b: _alter(b, "identities.jsonl", lambda r: r.append(r[0])),
    "accounting": lambda b: _rewrite(b, "accounting.json", dfiles.dumps({"planning": {}})),
}


@pytest.mark.parametrize("what", sorted(REJECTIONS))
def test_rehashed_alterations_are_refused_semantically(tmp_path, monkeypatch, what):
    *_, bundle, _ = DS.run_to_bundle(tmp_path, monkeypatch)
    REJECTIONS[what](bundle)
    with pytest.raises((IntegrityError, DatasetError, ValueError)):
        devset.check_bundle(bundle)


def test_changed_bytes_missing_extra_and_linked_files_are_refused(tmp_path, monkeypatch):
    *_, bundle, _ = DS.run_to_bundle(tmp_path, monkeypatch)
    for p in bundle.iterdir():
        os.chmod(p, 0o644)
    original = (bundle / "roots.jsonl").read_bytes()
    (bundle / "roots.jsonl").write_bytes(original.replace(b'"count":0', b'"count":1', 1))
    with pytest.raises(IntegrityError, match="manifest"):
        devset.check_bundle(bundle)
    (bundle / "roots.jsonl").write_bytes(original)
    devset.check_bundle(bundle)
    (bundle / "extra.json").write_bytes(b"{}")
    with pytest.raises(IntegrityError, match="exactly"):
        devset.check_bundle(bundle)
    (bundle / "extra.json").unlink()
    moved = tmp_path / "elsewhere.jsonl"
    shutil.move(bundle / "repeats.jsonl", moved)
    with pytest.raises(IntegrityError):
        devset.check_bundle(bundle)
    (bundle / "repeats.jsonl").symlink_to(moved)
    with pytest.raises(IntegrityError):
        devset.check_bundle(bundle)


def test_loading_never_writes(tmp_path, monkeypatch):
    *_, bundle, _ = DS.run_to_bundle(tmp_path, monkeypatch)
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in bundle.iterdir()}
    assert all(not os.access(p, os.W_OK) or os.geteuid() == 0 for p in bundle.iterdir())
    devset.load(bundle, purpose="diagnostic")
    assert {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in bundle.iterdir()} == before


def test_assembly_requires_a_complete_unstopped_run_and_a_new_destination(tmp_path, monkeypatch):
    plan, data = DS.build_plan()
    plan_dir = DS.write_plan(tmp_path, plan, data)
    DS.install(monkeypatch, plan, plan_dir, DS.script())
    run_dir = tmp_path / "run"
    running.create_run(plan_dir, run_dir, "diagnostic", 1, stage="D")
    S.execute(run_dir, 1, max_roots=3)
    with pytest.raises(Exception, match="not complete|beyond or short"):
        devset.assemble(plan_dir, run_dir, tmp_path / "b", diagnostic=True)
    S.execute(run_dir, 1)
    with pytest.raises(DatasetError, match="diagnostic"):
        devset.assemble(plan_dir, run_dir, tmp_path / "b")  # diagnostic evidence, not acknowledged
    with pytest.raises(validate.RunError, match="inside"):
        devset.assemble(plan_dir, run_dir, run_dir / "bundle", diagnostic=True)
    devset.assemble(plan_dir, run_dir, tmp_path / "b", diagnostic=True)
    with pytest.raises(DatasetError, match="exists"):
        devset.assemble(plan_dir, run_dir, tmp_path / "b", diagnostic=True)


def test_full_validation_detects_a_bundle_that_is_not_its_runs(tmp_path, monkeypatch):
    plan, plan_dir, run_dir, bundle, _ = DS.run_to_bundle(tmp_path, monkeypatch)
    _alter(bundle, "diagnostics.jsonl", lambda r: r[0]["summary"].update(control_steps=12345))
    devset.check_bundle(bundle)  # self-consistent
    with pytest.raises(IntegrityError, match="re-derivation"):
        devset.validate_bundle(bundle, plan_dir, run_dir)


# --- the schedule, stop policy, recovery and repeats through stage D --------------------------


def test_stage_d_schedule_and_its_stop_policy(tmp_path, monkeypatch):
    plan, data = DS.build_plan()
    plan_dir = DS.write_plan(tmp_path, plan, data)
    DS.install(monkeypatch, plan, plan_dir, DS.script())
    run = running.create_run(plan_dir, tmp_path / "run", "diagnostic", 1, stage="D")
    units = validate.schedule(plan)
    assert run["units"] == len(units) == 40 and run["stage"] == "D"
    assert run["stop_conditions"]["technical_halt"] == 0  # 40 // 100
    assert run["schedule_sha256"] == validate.digest(units)
    kinds = Counter(u["kind"] for u in units)
    assert kinds == {"stochastic": 30, "repeat": 10}
    assert validate.stop_policy_problems(run) == []
    bad = dict(
        run, stop_conditions={"technical_halt": 1, "min_free_bytes": validate.MIN_FREE_BYTES}
    )
    assert validate.stop_policy_problems(bad)
    with pytest.raises(running.RunError, match="stage D"):
        running.create_run(plan_dir, tmp_path / "run-a", "diagnostic", 1, stage="A")
    with pytest.raises(running.RunError, match="scientific"):
        running.create_run(plan_dir, tmp_path / "run-s", "scientific", 1, stage="D")


def test_a_run_whose_schedule_changed_is_refused(tmp_path, monkeypatch):
    plan, data = DS.build_plan()
    plan_dir = DS.write_plan(tmp_path, plan, data)
    DS.install(monkeypatch, plan, plan_dir, DS.script())
    running.create_run(plan_dir, tmp_path / "run", "diagnostic", 1, stage="D")
    plan["stage"]["repeats"].pop()
    with pytest.raises(running.RunError, match="schedule"):
        running.load_run(tmp_path / "run")


def test_one_technical_failure_halts_a_run_of_fewer_than_200_units(tmp_path, monkeypatch):
    plan, data = DS.build_plan()
    plan_dir = DS.write_plan(tmp_path, plan, data)
    rid = plan["roots"][0]["root_id"]
    DS.install(monkeypatch, plan, plan_dir, DS.script({f"{rid}/r00/a0": "technical"}))
    running.create_run(plan_dir, tmp_path / "run", "diagnostic", 1, stage="D")
    out = S.execute(tmp_path / "run", 1)
    assert not out["complete"] and out["stopped"] == "HALTED.json"


def test_an_interrupted_attempt_is_recovered_and_executed_again(tmp_path, monkeypatch):
    plan, data = DS.build_plan()
    plan_dir = DS.write_plan(tmp_path, plan, data)
    rid = plan["roots"][2]["root_id"]
    state = {"crash": True}

    def crash(unit):
        if state["crash"]:
            state["crash"] = False
            raise KeyboardInterrupt  # the coordinator dies mid-attempt

    sc = DS.script(hooks={f"{rid}/r00/a1": crash})
    DS.install(monkeypatch, plan, plan_dir, sc)
    run_dir = tmp_path / "run"
    running.create_run(plan_dir, run_dir, "diagnostic", 1, stage="D")
    with pytest.raises(KeyboardInterrupt):
        S.execute(run_dir, 1)
    assert (validate.shard_dir(run_dir, rid) / "INFLIGHT.json").exists()
    out = S.execute(run_dir, 1)
    assert out["complete"]
    assert sc.calls[f"{rid}/r00/a1"] == 2 and sc.calls[f"{rid}/r00/a0"] == 1
    assert (run_dir / "interruptions.jsonl").read_text().count("\n") == 1
    devset.assemble(plan_dir, run_dir, tmp_path / "b", diagnostic=True)


def test_repeats_follow_their_originals_and_a_disagreement_is_fatal(tmp_path, monkeypatch):
    plan, data = DS.build_plan()
    plan_dir = DS.write_plan(tmp_path, plan, data)
    rep = plan["stage"]["repeats"][0]["root_id"]
    units = [
        u["unit_id"]
        for u in validate.root_units(plan, next(r for r in plan["roots"] if r["root_id"] == rep))
    ]
    assert units == [f"{rep}/r00/a0", f"{rep}/r00/a1", f"{rep}/rep00/a1", f"{rep}/rep00/a0"]
    sc = DS.script(salts={f"{rep}/rep00/a1": "different"})
    DS.install(monkeypatch, plan, plan_dir, sc)
    running.create_run(plan_dir, tmp_path / "run", "diagnostic", 1, stage="D")
    out = S.execute(tmp_path / "run", 1)
    assert not out["complete"] and out["stopped"] == "FATAL.json"
    assert "does not reproduce" in (tmp_path / "run" / "FATAL.json").read_text()


def test_a_changed_implementation_is_refused_before_any_dispatch(tmp_path, monkeypatch):
    plan, data = DS.build_plan()
    plan_dir = DS.write_plan(tmp_path, plan, data)
    sc = DS.script()
    DS.install(monkeypatch, plan, plan_dir, sc)
    running.create_run(plan_dir, tmp_path / "run", "diagnostic", 1, stage="D")
    fields = {
        f.name: getattr(DS.REAL, f.name)
        for f in dataclasses.fields(DS.REAL)
        if f.name not in ("status", "implementation_id", "identity_id")
    }
    fields["sources"] = (("src/robot_uncertainty/sim/replay.py", "2" * 64),)
    other = replay._new_identity(**fields)
    monkeypatch.setattr(running.replay, "execution_identity", lambda c: other)
    with pytest.raises(running.RunError, match="preflight"):
        S.execute(tmp_path / "run", 1)
    assert sum(sc.calls.values()) == 0


# --- deterministic consumers keep their guards ------------------------------------------------


def test_deterministic_dataset_guards_are_unchanged(tmp_path, monkeypatch):
    from robot_uncertainty.dataset import evidence, storage
    from robot_uncertainty.dataset import validate as dvalidate

    record = type("R", (), {"perturbation": object(), "record_id": "r"})()
    with pytest.raises(IntegrityError, match="stochastic executions are unsupported"):
        evidence.require_unperturbed(record)
    src = Path(evidence.__file__).parent
    assert not any("allow_stochastic" in p.read_text() for p in src.glob("*.py"))
    *_, bundle, _ = DS.run_to_bundle(tmp_path, monkeypatch)
    with pytest.raises((DatasetError, OSError, ValueError)):
        dvalidate.open_for_analysis(bundle, allow_diagnostic=True)
    with pytest.raises((DatasetError, OSError)):
        storage.verify_finalised(bundle)
    with pytest.raises(IntegrityError):
        devset.check_bundle(tmp_path / "plan")  # a non-bundle directory


def _reaccount(bundle: Path) -> None:
    """Recompute accounting.json from the rows, so only the row checks can refuse."""
    rows = {
        k: _lines(bundle, f"{k}.jsonl")
        for k in ("roots", "examples", "outcomes", "diagnostics", "repeats")
    }
    acc = json.loads((bundle / "accounting.json").read_bytes())
    new = {"planning": acc["planning"], **devset.accounting(DS.TEST, rows)}
    _rewrite(bundle, "accounting.json", dfiles.dumps(new))


SEMANTIC = {
    "a success hidden as technical": (
        "outcomes.jsonl",
        lambda r: r[0].update(status="technical", y=None, technical_cause="ExecutionFailed"),
        "technical row with an outcome",
    ),
    "a labelled row without its record": (
        "outcomes.jsonl",
        lambda r: r[0].update(outcome_id=None),
        "without its complete record",
    ),
    "an unapproved repeat": (
        "repeats.jsonl",
        lambda r: r[0].update(approved=False),
        "not an approved reproduction",
    ),
    "a repeat of another outcome": (
        "repeats.jsonl",
        lambda r: r[0].update(outcome_id="0" * 64),
        "not its original's",
    ),
}


@pytest.mark.parametrize("what", sorted(SEMANTIC))
def test_row_rules_refuse_alterations_with_consistent_accounting(tmp_path, monkeypatch, what):
    *_, bundle, _ = DS.run_to_bundle(tmp_path, monkeypatch)
    name, change, message = SEMANTIC[what]
    _alter(bundle, name, change)
    _reaccount(bundle)
    with pytest.raises(IntegrityError, match=message):
        devset.check_bundle(bundle)
