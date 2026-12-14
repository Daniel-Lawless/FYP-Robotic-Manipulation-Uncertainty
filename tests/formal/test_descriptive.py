"""Descriptive analyses against independent calculations."""

import math

import numpy as np
import pytest
from formal_synthetic import STUDY, mini
from scipy.stats import rankdata

from robot_uncertainty.formal import analysis, config, descriptive


def test_risk_cells_are_symmetric_and_isolate_certainty():
    p = np.array([0.0, 1e-9, 0.5, 1 - 1e-9, 1.0])
    cells = descriptive.risk_cell(p)
    assert len(set(cells.tolist())) == 5
    assert (
        descriptive.cell_name(int(cells[0])) == "0" and descriptive.cell_name(int(cells[-1])) == "1"
    )


def test_scores_match_their_definitions():
    rng = np.random.default_rng(0)
    f = np.round(rng.uniform(0.05, 0.95, 40), 1)  # with ties
    y = (rng.random(40) < f).astype(float)  # failures
    ties = rng.permutation(40)
    m = descriptive.metrics(f, y, ties)
    assert m["nll"] == pytest.approx(
        -np.mean([math.log(a if b else 1 - a) for a, b in zip(f, y, strict=True)])
    )
    assert m["brier"] == pytest.approx(np.mean((f - y) ** 2))
    pos, neg = f[y == 1], f[y == 0]
    auroc = np.mean([(a > b) + 0.5 * (a == b) for a in pos for b in neg])
    assert m["failure_auroc"] == pytest.approx(auroc)
    order = sorted(range(40), key=lambda i: (-f[i], ties[i]))  # rejected first
    for row in m["selective"]["budgets"]:
        rejected = order[: row["rejected"]]
        kept = order[row["rejected"] :]
        assert row["failure_capture"] == pytest.approx(y[rejected].sum() / y.sum())
        assert row["retained_risk"] == pytest.approx(y[kept].mean())
    risks = [y[order[40 - n :]].mean() for n in range(1, 41)]
    assert m["selective"]["aurc"] == pytest.approx(np.mean(risks))
    assert m["selective"]["curve"][-1] == [1.0, pytest.approx(y.mean())]


def test_reliability_bins_count_every_candidate_once_and_keep_ties_together():
    f = np.array([0.1, 0.3, 0.3, 0.3, 0.999, 1.0, 0.0999])
    y = np.array([0, 1, 0, 1, 1, 1, 0.0])
    r = descriptive.reliability(f, y)
    assert [b["count"] for b in r["fixed"]] == [1, 1, 0, 3, 0, 0, 0, 0, 0, 2]
    assert sum(b["count"] for b in r["equal_frequency"]) == 7
    assert 3 in [b["count"] for b in r["equal_frequency"]]
    assert r["fixed"][3]["empirical"] == pytest.approx(2 / 3)


def test_nested_mean_weights_repetitions_actions_roots_then_counts():
    values = np.array([[1.0, np.nan], [3.0, 5.0], [10.0, 10.0], [np.nan, np.nan], [2.0, 2.0]])
    parents = ["a", "a", "b", "c", "d"]
    out = descriptive.nested_mean(values, parents, [6, 6, 6, 6, 7])
    assert out["strata"][0]["mean"] == pytest.approx(((1 + 4) / 2 + 10) / 2)
    assert out["strata"][0]["roots"] == 2 and out["rows"] == 7
    assert out["equal_count_mean"] == pytest.approx((6.25 + 2) / 2)


def test_weighted_rank_slope_equals_the_slope_on_the_duplicated_sample():
    rng = np.random.default_rng(1)
    u, e = np.round(rng.random(30), 1), rng.normal(size=30)
    w = rng.integers(0, 4, 30)
    group = rng.integers(0, 3, 30)
    expanded = np.repeat(np.arange(30), w)
    rank = (rankdata(u[expanded]) - 0.5) / len(expanded)
    slope = np.polyfit(rank, e[expanded], 1)[0]
    assert descriptive.weighted_rank_slopes(u, e, w)[0] == pytest.approx(slope)
    g = group[expanded]
    design = np.column_stack([rank, *(g == k for k in range(3))]).astype(float)
    adjusted = np.linalg.lstsq(design, e[expanded], rcond=None)[0][0]
    assert descriptive.weighted_rank_slopes(u, e, w, group)[0] == pytest.approx(adjusted)
    assert np.isnan(descriptive.weighted_rank_slopes(np.ones(30), e, w)[0])


def test_policies_match_explicit_switching():
    inputs = mini(per_count=(20, 10, 10), seed=2, missing=("d6-004/1/0",))
    r = inputs.representative((6, 7, 8))
    out = descriptive.intervention(inputs, r)
    y = inputs.labels(r.first)
    known = ~np.isnan(y).any(axis=1)
    rank = analysis.tie_ranks(STUDY, r.roots)
    fraction = np.array(analysis.tie_hashes(STUDY, r.roots)) / 2**64
    found = {
        (p["group"], p["comparator"], p["mode"], p["budget"]): p["repetitions"]
        for p in out["policies"]
    }
    s = inputs.scores("ood", "augmented", r.rows)
    for e in range(5):
        order = sorted(range(40), key=lambda i: (-s[i, e], rank[i]))
        online = [s[i, e] > 0.2 or (s[i, e] == 0.2 and fraction[i] < 0.5) for i in range(40)]
        for mode, switched in (
            ("exact", set(order[:4])),
            ("at most", {i for i in order[:4] if s[i, e] > 0}),
            ("online", {i for i in range(40) if online[i]}),
        ):
            got = found["OOD", "augmented (OOD-calibrated)", mode, 0.1][e]
            outcome = [y[i, 1 if i in switched else 0] for i in range(40) if known[i]]
            assert got["success"] == pytest.approx(np.mean(outcome))
            assert got["switches"] == len(switched) and got["complete_roots"] == 39
    always = next(x for x in out["references"] if x["policy"] == "always" and x["group"] == "OOD")
    assert always["success"] == pytest.approx(y[known, 1].mean())


def test_the_decomposition_is_exact_and_excludes_only_undefined_rows():
    inputs = mini(seed=3)
    c = inputs.controlled(config.OOD_COUNTS)
    d = descriptive.decomposition(inputs, c)
    assert d["identity_error"] < 1e-12 and d["rows"] == 5 * len(c.parents)
    total, a, v = (x["equal_count_mean"] for x in d["log_change"].values())
    assert total == pytest.approx(a + v)
    arrays = dict(inputs.predictions.arrays)
    arrays["u_epi"] = arrays["u_epi"].copy()
    arrays["u_epi"][c.full[0], 2] = 0.0
    object.__setattr__(inputs.predictions, "arrays", arrays)
    d = descriptive.decomposition(inputs, c)
    assert d["excluded_zero_disagreement"] == 1
    assert d["log_change"]["log JS disagreement"]["rows"] == 5 * len(c.parents) - 1
    assert d["native_change"]["JS disagreement"]["rows"] == 5 * len(c.parents)


def test_range_specific_excess_compares_steps_of_the_same_candidate():
    inputs = mini(seed=4)
    u = inputs.predictions.arrays["u_epi"]
    chains = [
        {"parent": "a", "slot": 0, "count": 6, "rows": {0: 0, 1: 1, 2: 2, 3: 3}},
        {"parent": "b", "slot": 0, "count": 6, "rows": {0: 4, 2: 5, 3: 6}},  # a step is missing
    ]
    out = descriptive.dose_response(inputs, chains)
    by = {(s["original_count"], s["from"]): s for s in out["steps"]}
    assert set(by) == {(6, 6), (6, 5), (6, 4)} and by[6, 5]["range"] == "outside-to-lower"
    assert by[6, 4]["changes"]["JS disagreement"]["roots"] == 2
    want = np.mean((u[0] - u[2]) / 2 - (u[2] - u[3]))
    assert out["excess_candidates"] == 1
    assert out["excess"]["JS disagreement"]["equal_count_mean"] == pytest.approx(want)


def test_descriptive_contrasts_carry_no_p_value():
    inputs = mini(per_count=(20, 10, 10), seed=5)
    out = descriptive.secondary_contrasts(inputs, inputs.representative(config.OOD_COUNTS))
    rows = [*out["log_loss_reduction"], *out["policy_improvement"]]
    assert rows and not any(k.startswith("p") for row in rows for k in row)
    names = {(r["endpoint"], r["budget"]) for r in out["policy_improvement"]}
    assert ("augmented vs risk-only (OOD-calibrated)", 0.1) not in names  # that is H4


def test_h2b_is_undefined_without_variation_and_above_the_cap():
    inputs = mini(per_count=(30, 10, 10), seed=6)
    r = inputs.representative(config.OOD_COUNTS)
    out = descriptive.h2b(inputs, r)
    assert out["defined"] and out["interval"][0] < out["slope"][0] <= out["slope"][1]
    arrays = dict(inputs.predictions.arrays)
    arrays["logit_variance"] = np.zeros_like(arrays["logit_variance"])
    object.__setattr__(inputs.predictions, "arrays", arrays)
    assert not descriptive.h2b(inputs, r)["defined"]
    lost = mini(per_count=(30, 10, 10), seed=6, missing=("d6-000/0/0", "d6-001/0/1"))
    out = descriptive.h2b(lost, lost.representative(config.OOD_COUNTS))
    assert out["reason"] == "missingness cap exceeded"  # 2 of 200


# --- saturation, undefined values and descriptive intervals ---------------------------------------


class Stored:
    """Inputs reduced to stored per-candidate predictions."""

    def __init__(self, **arrays):
        self.arrays = {k: np.asarray(v, dtype=float) for k, v in arrays.items()}

    def prediction(self, name, rows):
        return self.arrays[name][rows]


def test_normalised_disagreement_is_undefined_at_exact_mean_saturation():
    """The domain is 0 < p_bar < 1 on the mean success probability itself: a stored p_bar of
    exactly 1 is saturated even though the separately stable failure probability is positive."""
    s = Stored(
        u_epi=[0.01, 0.01, 0.0, 0.02],
        p_bar=[1.0, 0.0, 0.5, 0.8],
        p_fail=[1e-17, 1.0, 0.5, 0.2],
        logit_variance=[0.1, 0.1, 0.0, 0.2],
    )
    c = descriptive.components(s, np.arange(4))
    assert np.isnan(c["normalised disagreement"][:2]).all()
    assert c["predicted ambiguity"][0] == 0 and c["predicted ambiguity"][1] == 0
    assert c["normalised disagreement"][2] == 0
    assert math.isclose(c["normalised disagreement"][3], 2 * 0.02 / (0.8 * 0.2))


def test_a_policy_without_complete_roots_has_undefined_success_not_zero():
    gain = np.array([np.nan, np.nan])
    s = descriptive.policy_summary(np.array([True, False]), None, gain, np.array([1.0, 0.0]))
    assert s["complete_roots"] == 0 and s["success"] is None and s["improvement"] is None
    assert s["frequency"] == 0.5
    empty = descriptive.policy_summary(np.zeros(0, bool), None, np.zeros(0), np.zeros(0))
    assert empty["frequency"] is None and empty["success"] is None


def test_the_complete_risk_coverage_curve_has_every_retained_prefix():
    f = np.array([0.9, 0.1, 0.5, 0.5])
    failure = np.array([1.0, 0.0, 0.0, 1.0])
    curve = descriptive.complete_curve(f, failure, np.array([0, 1, 2, 3]))
    # Rejected first: 0 (0.9), then the tied 2 and 3 by rank, then 1; candidates are retained in
    # the reverse order 1, 3, 2, 0. The opposite tie order would give [0, 0, 1/3, 1/2].
    assert curve.tolist() == pytest.approx([0, 1 / 2, 1 / 3, 1 / 2])  # coverage 1/4 ... 1
    assert math.isclose(curve.mean(), descriptive.selective(f, failure, np.arange(4))["aurc"])


def test_a_descriptive_interval_is_withheld_beyond_one_percent_undefined():
    """Section 25.6's limit applies to the descriptive percentile intervals too."""
    rng = np.random.default_rng(3)
    replicates = rng.normal(0.0, 1.0, 1000)
    replicates[:10] = np.nan  # exactly 1 %: still reported
    out = descriptive.descriptive_interval(replicates)
    assert out["interval"] is not None and out["undefined_replicates"] == 10
    assert out["interval_withheld"] is None
    replicates[10] = np.nan
    out = descriptive.descriptive_interval(replicates)
    assert out["interval"] is None and out["interval_withheld"] == "11 of 1000 replicates undefined"
    assert descriptive.descriptive_interval(replicates[11:], defined=False)["interval"] is None
