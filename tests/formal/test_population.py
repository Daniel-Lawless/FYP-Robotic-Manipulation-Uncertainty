import copy
import dataclasses

import formal_synthetic as F
import pytest

from robot_uncertainty.formal import config, geometry, population, schedule
from robot_uncertainty.stochastic import plan as planning
from robot_uncertainty.stochastic.plan import PlanError


@pytest.fixture(scope="module")
def derived():
    admitter = F.Admitter()
    return population.derive(F.TEST, F.empty_inventory(), admitter), admitter


def scenes(d):
    return {r["root_id"]: r for r in [*d["plan"]["roots"], *d["variants"]["scenes"]]}


def test_quota_order_and_determinism(derived):
    d, admitter = derived
    plan = d["plan"]
    by_role = {}
    for r in plan["roots"]:
        by_role.setdefault(r["role"], []).append(r)
    got = {}
    for r in by_role["representative"]:
        got[r["count"]] = got.get(r["count"], 0) + 1
    assert tuple(got.items()) == F.TEST.representative
    # Representative parents, calibration parents, every endpoint, then intermediates.
    required = {c["endpoint"]["scene_id"] for c in d["variants"]["candidates"] if c["endpoint"]}
    position = {s: i for i, s in enumerate(admitter.calls)}
    last = [
        max(position[r["root_id"]] for r in by_role[k]) for k in ("representative", "calibration")
    ]
    ends = [position[s] for s in required]
    optional = [position[s["root_id"]] for s in d["variants"]["scenes"]]
    assert last[0] < last[1] < min(ends) and max(ends) < min(optional)
    assert len(position) == len(admitter.calls)  # each scene is constructed once
    again = population.derive(F.TEST, F.empty_inventory(), F.Admitter())
    assert planning.canonical_json(again["plan"]) == planning.canonical_json(plan)
    assert planning.canonical_json(again["variants"]) == planning.canonical_json(d["variants"])


def test_endpoints_are_nested_prefixes_of_the_mask_order(derived):
    d, _ = derived
    every, eligible = scenes(d), 0
    for c in d["variants"]["candidates"]:
        parent = every[c["parent_root_id"]]
        names = {x["name"] for x in c["mask"]["distractors"] if x["removable"]}
        assert c["order"] == geometry.removal_order("syn_eval", parent["root_id"], names)
        assert c["mask_sha256"] == geometry.mask_digest(parent["root_id"], c["slot"], c["mask"])
        for step in c["chain"]:
            s = every[step["scene_id"]]
            assert s["removed"] == sorted(c["order"][: step["depth"]])
            for original, simulated in s["original_names"].items():
                assert s["layout"][simulated] == parent["layout"][original]
            assert s["layout"]["target"] == parent["layout"]["target"]
        if c["eligible"]:
            eligible += 1
            end = every[c["endpoint"]["scene_id"]]
            assert end["count"] == {4: 2}.get(parent["count"], 4)
            action = next(a for a in end["actions"] if a["slot"] == c["slot"])
            mine = next(a for a in parent["actions"] if a["slot"] == c["slot"])
            assert (action["action_id"], action["is_baseline"]) == (
                mine["action_id"],
                mine["is_baseline"],
            )
    assert eligible == len(d["plan"]["controlled"]) > 40


def test_endpoint_scenes_execute_exactly_their_eligible_actions(derived):
    """Each executed endpoint scene holds, by a direct scan of the candidates, the actions whose
    eligible endpoint it is; both actions may share one reduced scene."""
    d, _ = derived
    candidates = d["variants"]["candidates"]
    executed = [r for r in d["plan"]["roots"] if r["role"] == "endpoint"]
    for r in executed:
        eligible = [
            c["slot"]
            for c in candidates
            if c["eligible"] and c["endpoint"]["scene_id"] == r["root_id"]
        ]
        assert [a["slot"] for a in r["actions"]] == sorted(eligible)
    assert any(len(r["actions"]) == 2 for r in executed)
    ends = {c["endpoint"]["scene_id"] for c in candidates if c["eligible"]}
    assert ends == {r["root_id"] for r in executed}
    assert not ends & {s["root_id"] for s in d["variants"]["scenes"]}


def test_common_random_numbers(derived):
    """Both actions and every scene of a family share a draw; rollouts and families do not."""
    d, _ = derived
    roots = {r["root_id"]: r for r in d["plan"]["roots"]}
    seen = {}
    for r in roots.values():
        parent = roots[r["parent_root_id"]]
        assert r["perturbations"] == parent["perturbations"]
        for p in parent["perturbations"]:
            study = "syn_oodcal" if r["role"] == "calibration" else "syn_eval"
            assert p["seed_key"] == [
                study, "s1_5mm_3deg", parent["root_id"], f"rollout={p['rollout']}",
            ]  # fmt: skip
            owner = seen.setdefault(p["perturbation_id"], (parent["root_id"], p["rollout"]))
            assert owner == (parent["root_id"], p["rollout"])


def test_exact_inventory_and_repeats(derived):
    plan = derived[0]["plan"]
    c = plan["counts"]
    assert (
        c["scientific"] == c["fixed"] + 2 * c["controlled_candidates"] + 2 * c["placebo_candidates"]
    )
    plan = population.seal(plan)
    units = schedule.scientific_units(plan)
    assert len(units) == c["scientific"] == len({u["execution_id"] for u in units})
    by_block = {}
    for s in plan["stages"].values():
        for r in s["repeats"]:
            by_block[r["block"]] = by_block.get(r["block"], 0) + len(r["order"])
    # Three audited placebo roots instead of six, one D8 calibration root instead of two.
    assert by_block == {
        "representative": 36, "calibration": 10, "full-second": 12, "controlled": 12, "placebo": 6,
    }  # fmt: skip
    assert {(s["kind"], s["block"], s["count"]) for s in plan["shortfalls"]} >= {
        ("repeat", "placebo", 4),
        ("repeat", "calibration", 8),
    }


def test_complete_repeat_allocation_with_enough_roots(monkeypatch):
    """84 repeats in the protocol's allocation when ten roots are audited per block and count."""
    spec = dataclasses.replace(
        F.TEST,
        representative=tuple((d, 14) for d in range(9)),
        calibration_roots=((6, 10), (7, 10), (8, 10)),
        audits=10,
    )
    monkeypatch.setitem(config.SPECS, spec.study, spec)
    plan = population.derive(spec, F.empty_inventory(), F.Admitter())["plan"]
    assert not plan["shortfalls"] and plan["counts"]["repeats"] == 84
    k = plan["stages"]["K"]["repeats"]
    roots = {r["root_id"]: r for r in plan["roots"]}
    placebo = [r for r in k if r["block"] == "placebo"]
    kinds = {}
    for r in placebo:
        kind = (
            "full" if roots[r["root_id"]]["role"] == "representative" else "reduced",
            r["rollout"],
        )
        kinds[kind] = kinds.get(kind, 0) + len(r["order"])
    assert kinds == {("full", 1): 4, ("reduced", 0): 4, ("reduced", 1): 4}
    both = [tuple(r["order"]) for s in plan["stages"].values() for r in s["repeats"]]
    assert set(both) <= {(1, 0), (0,), (1,)}
    for a in plan["audits"]:
        study = "syn_oodcal" if a["block"] == "calibration" else "syn_eval"
        assert a["roots"] == config.ranked(a["roots"], study, f"audit-{a['block']}")


def test_predecessor_exclusion_changes_only_what_it_must(derived):
    """A conflicting endpoint loses its eligibility; a conflicting intermediate does not touch
    eligibility; a conflicting parent is replaced by the next proposal."""
    d, _ = derived
    every = scenes(d)
    c = next(c for c in d["variants"]["candidates"] if c["eligible"] and c["count"] == 6)
    sid = c["endpoint"]["scene_id"]
    hit = population.derive(F.TEST, F.empty_inventory([every[sid]["layout"]]), F.Admitter())
    c2 = next(
        x
        for x in hit["variants"]["candidates"]
        if (x["parent_root_id"], x["slot"]) == (c["parent_root_id"], c["slot"])
    )
    assert c2["status"] == "endpoint conflict" and not c2["eligible"]
    assert all(x["scene_id"] != sid for x in hit["plan"]["controlled"])
    assert {"scene_id": sid, "count": 4, "duplicate_of": "synthetic:p0", "kind": "endpoint"} in (
        hit["plan"]["exclusions"]
    )
    assert sid not in scenes(hit)
    parents = [r["root_id"] for r in d["plan"]["roots"] if r["role"] == "representative"]
    assert parents == [r["root_id"] for r in hit["plan"]["roots"] if r["role"] == "representative"]

    middle = d["variants"]["scenes"][0]
    same = population.derive(F.TEST, F.empty_inventory([middle["layout"]]), F.Admitter())
    assert same["plan"]["controlled"] == d["plan"]["controlled"]
    assert same["plan"]["counts"] == d["plan"]["counts"]
    assert middle["root_id"] in {s["root_id"] for s in same["variants"]["unresolved_scenes"]}

    first = d["plan"]["roots"][0]
    moved = population.derive(F.TEST, F.empty_inventory([first["layout"]]), F.Admitter())
    assert moved["plan"]["roots"][0]["index"] > first["index"]
    assert moved["plan"]["accounting"][0]["reasons"]["near_duplicate_predecessor"] >= 1


def test_refusals_and_action_binding(derived):
    d, _ = derived
    chosen = [c for c in d["variants"]["candidates"] if c["eligible"]]
    refused, turned = (
        chosen[0],
        next(c for c in chosen if c["parent_root_id"] != chosen[0]["parent_root_id"]),
    )
    admitter = F.Admitter(
        refuse=[refused["endpoint"]["scene_id"]],
        # The reduced scene's gripper yaw resolves the grasp to the opposite orientation.
        shift={turned["endpoint"]["scene_id"]: 3.0},
    )
    out = population.derive(F.TEST, F.empty_inventory(), admitter)
    status = {
        (c["parent_root_id"], c["slot"]): (c["status"], c["eligible"])
        for c in out["variants"]["candidates"]
    }
    key = lambda c: (c["parent_root_id"], c["slot"])  # noqa: E731
    assert status[key(refused)] == ("endpoint inadmissible", False)
    assert status[key(turned)] == ("endpoint action_binding", False)
    assert [r["scene_id"] for r in out["plan"]["refusals"]] == [refused["endpoint"]["scene_id"]]


def test_quota_failure_is_explicit():
    spec = dataclasses.replace(F.TEST, max_proposals=3)
    with pytest.raises(population.PlanningError, match="quota not met"):
        population.derive(spec, F.empty_inventory(), F.Admitter())


@pytest.fixture(scope="module")
def frozen(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    F.install_plan(mp)
    yield F.write_plan(tmp_path_factory.mktemp("formal") / "plan")
    mp.undo()


def test_frozen_plan_verifies_and_tampering_does_not(frozen, tmp_path):
    plan, sha = population.verify_plan(frozen)
    assert sha == planning.sha256_bytes((frozen / "plan.json").read_bytes())
    assert all(p.stat().st_mode & 0o777 == 0o444 for p in frozen.rglob("*") if p.is_file())

    def eligible(v):
        next(c for c in v["candidates"] if c["eligible"])["eligible"] = False

    def margin(v):
        v["candidates"][-1]["mask"]["distractors"][0]["x"] += 1e-9

    def predecessor(v):
        v["sources"][0]["layouts"].append(
            {"id": "late", "count": plan["roots"][0]["count"], "layout": plan["roots"][0]["layout"]}
        )

    def perturbation(v):
        v["roots"][-1]["perturbations"] = copy.deepcopy(v["roots"][0]["perturbations"] * 2)

    def stage(v):
        v["stages"]["K"]["roots"].pop()

    def ceiling(v):
        v["counts"]["scientific"] -= 2

    cases = [
        ("variants.json", eligible), ("variants.json", margin), ("predecessors.json", predecessor),
        ("plan.json", perturbation), ("plan.json", stage), ("plan.json", ceiling),
    ]  # fmt: skip
    for i, (name, change) in enumerate(cases):
        bad = F.resealed_plan(frozen, tmp_path / str(i), name, change)
        population.check_files(bad)  # every checksum agrees: only the re-derivation can refuse
        with pytest.raises(PlanError):
            population.verify_plan(bad)
            pytest.fail(f"{change.__name__} was accepted")


def test_plan_directory_is_exact(frozen, tmp_path):
    import shutil

    d = tmp_path / "p"
    shutil.copytree(frozen, d)
    (d / "extra").write_text("x")
    with pytest.raises(PlanError, match="inventory"):
        population.verify_plan(d)
    with pytest.raises(population.PlanningError, match="not empty"):
        F.write_plan(d)
