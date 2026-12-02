"""Simulator-free checks of the Stage A runner: plan definition, prefix nesting, seeds and
common random numbers, the schedule, leaf decoding and the analysis arithmetic (evidence,
recovery and stops: test_stochastic_evidence.py; physical behaviour: the acceptance
command)."""

import dataclasses
import json
import math

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("scipy")

from stochastic_synthetic import synthetic_plan  # noqa: E402

from robot_uncertainty.sim import decision  # noqa: E402
from robot_uncertainty.sim.perturbation import sample_perturbation  # noqa: E402
from robot_uncertainty.stochastic import analyse, diagnostics  # noqa: E402
from robot_uncertainty.stochastic import plan as planning  # noqa: E402
from robot_uncertainty.stochastic import run as running  # noqa: E402
from robot_uncertainty.stochastic.acceptance import layout_constraints  # noqa: E402

# --- the study definition ----------------------------------------------------------------------


def test_the_study_quotas_and_stage_a_prefix():
    s = planning.STUDY
    quotas = {c: dict(q) for c, q in s.quotas}
    assert quotas[0] == {"broad": 8}
    assert all(quotas[d] == {"broad": 12, "focused_grasp": 4} for d in range(1, 9))
    assert sum(sum(q.values()) for q in quotas.values()) == 136
    assert dict(s.stage_a_prefix) == {"broad": 4, "focused_grasp": 2}
    assert (s.master_draws, s.stage_a_draws) == (50, 20)
    assert (s.sigma_xy, s.sigma_yaw) == (0.005, math.radians(3.0))
    assert "focused_transport" not in planning.COMPONENT_CODES
    assert planning.PLACE_PARAMS.carry_clearance == 0.13
    assert planning.PlaceParams().carry_clearance != 0.13  # defaults untouched


def test_the_acceptance_study_has_its_own_seed_and_geometry_domains():
    a, s = planning.ACCEPTANCE, planning.STUDY
    assert a.study != s.study and a.entropy_label != s.entropy_label
    assert planning.entropy(a) != planning.entropy(s)
    assert a.root_prefix != s.root_prefix


def test_the_seed_key_is_the_agreed_one_without_an_action_slot():
    key = planning.seed_key(planning.STUDY, "sp1-d3-broad-0000012", 7)
    assert key == ("stoch_pilot_v1", "s1_5mm_3deg", "sp1-d3-broad-0000012", "rollout=7")
    p = planning.draw(planning.STUDY, "sp1-d3-broad-0000012", 7)
    q = sample_perturbation(0.005, math.radians(3.0), key)
    assert p.perturbation_id == q.perturbation_id and (p.dx, p.dy, p.dyaw) == (q.dx, q.dy, q.dyaw)
    ids = {
        planning.draw(planning.STUDY, f"r{i}", k).perturbation_id
        for i in range(5)
        for k in range(5)
    }
    assert len(ids) == 25  # distinct roots and rollouts, distinct draws
    other = planning.draw(planning.ACCEPTANCE, "sp1-d3-broad-0000012", 7)
    assert other.perturbation_id != p.perturbation_id  # another seed domain


# --- geometry and prefix nesting -------------------------------------------------------------


def test_proposals_are_deterministic_and_accepted_ones_satisfy_configuration_b():
    e = planning.entropy(planning.STUDY)
    found = 0
    for index in range(60):
        a = planning.propose(3, "broad", index, e)
        assert json.dumps(a, sort_keys=True) == json.dumps(
            planning.propose(3, "broad", index, e), sort_keys=True
        )
        if a["reason"] == "accepted":
            found += 1
            root = {"layout": a["layout"], "count": 3}
            assert layout_constraints(root) == []
    assert found > 0


def test_a_focused_grasp_root_places_its_first_distractor_by_the_grasp_rule():
    e = planning.entropy(planning.STUDY)
    p = next(
        q
        for i in range(400)
        if (q := planning.propose(2, "focused_grasp", i, e))["reason"] == "accepted"
    )
    assert p["draws"][0]["rule"] == "grasp" and p["draws"][1]["rule"] == "broad"


def test_a_smaller_quota_plans_a_prefix_of_a_larger_one():
    small = dataclasses.replace(planning.STUDY, quotas=((2, (("broad", 2), ("focused_grasp", 1))),))
    large = dataclasses.replace(planning.STUDY, quotas=((2, (("broad", 4), ("focused_grasp", 2))),))

    def accepted(spec):
        return [
            (c, p["index"])
            for c, p, reason in planning.geometry_cells(spec)
            if reason == "accepted"
        ]

    a, b = accepted(small), accepted(large)
    for cell in ((2, "broad"), (2, "focused_grasp")):
        sa = [x for x in a if x[0] == cell]
        sb = [x for x in b if x[0] == cell]
        assert sb[: len(sa)] == sa


def test_an_inadmissible_root_is_skipped_and_the_next_proposal_taken():
    spec = dataclasses.replace(planning.STUDY, quotas=((1, (("broad", 2),)),))
    first = [p["index"] for _, p, r in planning.geometry_cells(spec) if r == "accepted"]
    refused = {(1, "broad"): {first[0]}}
    again = [p["index"] for _, p, r in planning.geometry_cells(spec, refused) if r == "accepted"]
    assert again[0] == first[1] and first[0] not in again and len(again) == 2


# --- the schedule -----------------------------------------------------------------------------


def test_the_stage_a_schedule_has_the_agreed_budget():
    plan = synthetic_plan()
    units = running.schedule(plan)
    kinds = {k: sum(u["kind"] == k for u in units) for k in ("stochastic", "reference", "repeat")}
    assert kinds == {"stochastic": 2080, "reference": 104, "repeat": 18}
    assert len(units) == 2202 and len({u["unit_id"] for u in units}) == 2202
    assert sorted(r["count"] for r in plan["stage_a"]["repeats"]) == list(range(9))


def test_a_roots_units_are_in_order_with_shared_draws_and_reversed_repeats():
    plan = synthetic_plan()
    root = next(
        r for r in plan["roots"] if r["root_id"] == plan["stage_a"]["repeats"][3]["root_id"]
    )
    units = running.root_units(plan, root)
    assert [u["unit_id"].split("/", 1)[1] for u in units[:4]] == [
        "ref/a0",
        "ref/a1",
        "r00/a0",
        "r00/a1",
    ]
    assert all(u["perturbation_id"] is None for u in units[:2])
    for r in range(20):
        pair = [u for u in units if u["kind"] == "stochastic" and u["rollout"] == r]
        assert [u["slot"] for u in pair] == [0, 1]
        assert pair[0]["perturbation_id"] == pair[1]["perturbation_id"]  # CRN
    rep = [u for u in units if u["kind"] == "repeat"]
    assert [u["slot"] for u in rep] == [1, 0] and units[-2:] == rep
    original = [u for u in units if "repeat_original" in u["retain"]]
    assert {u["rollout"] for u in original} == {rep[0]["rollout"]}
    assert sum("audit" in u["retain"] for u in units) == 2


def test_selections_are_outcome_blind_functions_of_the_plan():
    a = synthetic_plan()
    b = synthetic_plan()
    assert a["stage_a"]["repeats"] == b["stage_a"]["repeats"]
    assert [r["audit_rollout"] for r in a["roots"]] == [r["audit_rollout"] for r in b["roots"]]
    assert all(0 <= r["audit_rollout"] < 20 for r in a["roots"])


# --- shards: commit, verification, recovery ---------------------------------------------------


# --- leaves -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [
        None,
        True,
        False,
        0,
        -7,
        2**40,
        0.1,
        -0.0,
        "phase",
        b"raw",
        np.array([[1.5, -0.0], [2.0, 3.0]]),
        np.array([1, 2], dtype=np.int64),
        [1, [2.0, "x"]],
    ],
)
def test_leaf_decoding_inverts_the_r3_encoding_exactly(value):
    raw = decision._encode(value)
    decoded, end = diagnostics._decode(raw)
    assert end == len(raw) and decision._encode(decoded) == raw


# --- analysis ---------------------------------------------------------------------------------


def execution(root, slot, rollout, status, kind="stochastic"):
    y = {"success": 1, "failure": 0, "abort": 0}.get(status)
    return {
        "root_id": root,
        "slot": slot,
        "rollout": rollout,
        "status": status,
        "y": y,
        "kind": kind,
    }


def test_candidate_estimates_and_missing_outcome_bounds():
    plan = synthetic_plan(per_count={0: {"broad": 1}}, draws=4)
    rid = plan["roots"][0]["root_id"]
    for r in plan["roots"]:
        r["actions"][0]["c_grasp_mm"] = r["actions"][1]["c_grasp_mm"] = None
    ex = [
        execution(rid, 0, k, s) for k, s in enumerate(["success", "success", "abort", "technical"])
    ]
    ex += [execution(rid, 1, k, "success") for k in range(4)]
    ex += [execution(rid, 0, None, "success", "reference")]
    c0, c1 = analyse.candidates(plan, ex)
    assert (c0["successes"], c0["failures"], c0["technical"], c0["valid"]) == (2, 1, 1, 3)
    assert c0["q_hat"] == 2 / 3 and c0["missing_outcome_bounds"] == [0.5, 0.75]
    assert c0["reference_y"] == 1 and c1["reference_y"] is None
    assert c1["q_hat"] == 1.0 and c1["jeffreys_95"][1] == 1.0


def test_jeffreys_interval_matches_its_beta_quantiles():
    from scipy.stats import beta

    lo, hi = analyse.jeffreys(5, 20)
    assert lo == pytest.approx(beta.ppf(0.025, 5.5, 15.5))
    assert hi == pytest.approx(beta.ppf(0.975, 5.5, 15.5))
    assert analyse.jeffreys(0, 20)[0] == 0.0 and analyse.jeffreys(20, 20)[1] == 1.0
    assert analyse.jeffreys(0, 0) is None


def test_equal_count_standardisation_weighs_every_count_alike():
    by = {1: [0.0, 0.0, 0.0, 1.0], 2: [1.0]}
    assert analyse._equal_count(by) == pytest.approx((0.25 + 1.0) / 2)


def test_paired_joint_counts_follow_the_baseline_action():
    plan = synthetic_plan(per_count={0: {"broad": 1}}, draws=4)
    rid = plan["roots"][0]["root_id"]
    plan["roots"][0]["actions"][0]["is_baseline"] = False
    plan["roots"][0]["actions"][1]["is_baseline"] = True  # slot 1 is the baseline
    for a in plan["roots"][0]["actions"]:
        a["c_grasp_mm"] = None
    ys = {
        0: ["success", "abort", "abort", "technical"],
        1: ["success", "success", "abort", "abort"],
    }
    ex = [execution(rid, s, k, v) for s, vs in ys.items() for k, v in enumerate(vs)]
    out = analyse.paired(plan, ex, analyse.candidates(plan, ex))
    row = out["roots"][0]
    assert row["joint"] == {"11": 1, "10": 1, "01": 0, "00": 1}  # (baseline y, alternative y)
    assert (row["complete_pairs"], row["incomplete_pairs"]) == (3, 1)
    assert row["crn_contrast"] == pytest.approx(-1 / 3)  # complete pairs only
    assert row["marginal_difference"] == pytest.approx(1 / 3 - 2 / 4)  # valid-only marginals
    assert (row["valid_alternative"], row["valid_baseline"]) == (3, 4)
    (opportunity,) = out["broad"]["intervention_opportunities"]
    assert opportunity["root_id"] == rid and opportunity["crn_contrast"] < -0.1
