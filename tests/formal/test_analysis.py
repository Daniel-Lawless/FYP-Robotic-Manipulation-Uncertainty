"""Evidence association and the assembly of the confirmatory endpoints, against independent
loops. The accepted mathematics itself is tested in tests/analysis."""

import itertools
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest
from formal_synthetic import STUDY, Package, mini
from scipy.stats import t as student

from robot_uncertainty.analysis import formal_inference as fi
from robot_uncertainty.dataset.files import IntegrityError
from robot_uncertainty.formal import analysis, config, instruments, outcomes


def weighted(inputs, value):
    """The standardised mean of value(candidate) by explicit nested averaging."""
    counts = {}
    for c in inputs.plan["controlled"]:
        counts.setdefault(c["parent_count"], {}).setdefault(c["parent_root_id"], []).append(
            value(c)
        )
    means = {d: [np.mean(v) for v in roots.values()] for d, roots in counts.items()}
    estimate = np.mean([np.mean(v) for v in means.values()])
    se = math.sqrt(sum(np.var(v, ddof=1) / len(v) for v in means.values())) / len(means)
    return estimate, se, min(map(len, means.values())) - 1


def column(inputs, name, scene, slot):
    return inputs.predictions.arrays[name][inputs.predictions.index[scene, slot]]


# --- the controlled endpoints -------------------------------------------------------------------


def test_h1c_matches_explicit_averaging_on_its_original_scale():
    inputs = mini()

    def superiority(c):
        d = column(inputs, "u_epi", c["parent_root_id"], c["slot"]) - column(
            inputs, "u_epi", c["scene_id"], c["slot"]
        )
        return np.mean([1.0 if x > 1e-3 else 0.5 if x >= -1e-3 else 0.0 for x in d])

    estimate, se, df = weighted(inputs, superiority)
    e = analysis.h1c(inputs, inputs.controlled((6, 7, 8)))
    assert e.estimate == pytest.approx((estimate, estimate))
    assert 0 <= e.estimate[0] <= 1  # P(dU > 0), not a distance from 0.5
    assert e.p == pytest.approx(2 * student.sf(abs(estimate - 0.5) / se, df))
    half = student.ppf(0.975, df) * se
    assert e.limits[0.05] == pytest.approx((estimate - half, estimate + half))


def product(inputs, labels):
    def value(c):
        out = 0.0
        for scene, sign in ((c["parent_root_id"], 1), (c["scene_id"], -1)):
            p = column(inputs, "p_bar", scene, c["slot"])
            y = [labels[f"{scene}/{c['slot']}/{j}"] for j in (0, 1)]
            out += sign * np.mean((p - y[0]) * (p - y[1]))
        return out

    return weighted(inputs, value)[0]


def test_h2ac_is_the_two_draw_product_contrast():
    inputs = mini(seed=3)
    want = product(inputs, inputs.evidence.labels)
    e = analysis.h2ac(inputs, inputs.controlled((6, 7, 8)))
    assert e.estimate == pytest.approx((want, want)) and not e.reasons


def test_missing_controlled_labels_give_the_range_of_every_completion():
    holes = ("d6-001/0/0", "d6-001-keep0/0/1", "d7-002/1/1", "d8-001-keep1/1/0")
    inputs = mini(seed=4, missing=holes)
    values = [
        product(inputs, inputs.evidence.labels | dict(zip(holes, v, strict=True)))
        for v in itertools.product((0, 1), repeat=len(holes))
    ]
    e = analysis.h2ac(inputs, inputs.controlled((6, 7, 8)))
    assert e.estimate == pytest.approx((min(values), max(values)))
    assert e.reasons and e.p == 1  # 4 missing of this small population exceeds 0.5 %
    assert analysis.h1c(inputs, inputs.controlled((6, 7, 8))).p < 1  # needs no label


def test_each_parent_execution_is_shared_by_its_own_action_only():
    inputs = mini()
    c = inputs.controlled((6, 7, 8))
    names = np.array(inputs.table.ids)[c.positions]
    for pair, row in zip(inputs.plan["controlled"], names, strict=True):
        s, full, reduced = pair["slot"], pair["parent_root_id"], pair["scene_id"]
        assert row.tolist() == [f"{full}/{s}/0", f"{full}/{s}/1", f"{reduced}/{s}/0",
                                f"{reduced}/{s}/1"]  # fmt: skip


def test_plan_order_does_not_change_the_controlled_endpoints():
    a, b = mini(), mini()
    b.plan["controlled"].reverse()
    for f in (analysis.h1c, analysis.h2ac):
        x, y = (f(i, i.controlled((6, 7, 8))) for i in (a, b))
        assert x.p == pytest.approx(y.p) and x.estimate == pytest.approx(y.estimate)


def test_an_empty_stratum_is_unsupported_and_keeps_its_position():
    inputs = mini()
    inputs.plan["controlled"] = [c for c in inputs.plan["controlled"] if c["parent_count"] != 8]
    c = inputs.controlled((6, 7, 8))
    e = analysis.h1c(inputs, c)
    assert e.reasons == ("too few eligible roots",) and e.p == 1
    assert not analysis.certificate(inputs, c).certified
    rows = analysis.family_results([e, endpoint("H2a-c", 0.006, 0.02), endpoint("H3", 0.5),
                                    endpoint("H4", 0.5)])  # fmt: skip
    by = {r["endpoint"]: r for r in rows}
    assert by["H1c"]["holm"] == "inconclusive" and by["H1c"]["p_adjusted"] == 1
    assert by["H2a-c"]["holm"] == "not rejected"  # 0.006 > 0.01 / 2: H1c still counts


def test_a_failed_certificate_is_separate_from_supported_effects():
    inputs = mini(per_count=(40, 40, 40), seed=1)
    c = inputs.controlled((6, 7, 8))
    cert = analysis.certificate(inputs, c)
    assert not cert.certified and not analysis.h2ac(inputs, c).reasons


# --- H3 and H4 ----------------------------------------------------------------------------------


def losses(inputs, comparator):
    out = {}
    shift = inputs.package.shift if comparator == "augmented" else 0
    for r in inputs.plan["roots"]:
        for a in (0, 1):
            f = np.exp(column(inputs, "log_failure", r["root_id"], a))
            f = np.clip(f, 0.02, 0.98)
            if comparator == "augmented":
                f = np.clip(f + shift * column(inputs, "u_epi", r["root_id"], a), 0.01, 0.99)
            out[r["root_id"], a] = f
    return out


def test_h3_is_the_mean_paired_loss_reduction_of_first_draws():
    inputs = mini(seed=5)
    risk, augmented = losses(inputs, "risk_only"), losses(inputs, "augmented")
    total = []
    for r in inputs.plan["roots"]:
        for a in (0, 1):
            y = inputs.evidence.labels[f"{r['root_id']}/{a}/0"]
            k = r["root_id"], a
            for e in range(5):
                total.append(
                    (math.log(1 - augmented[k][e]) - math.log(1 - risk[k][e]))
                    if y
                    else (math.log(augmented[k][e]) - math.log(risk[k][e]))
                )
    r = inputs.representative((6, 7, 8))
    e = analysis.h3(inputs, r, analysis.multiplicities(r.counts, 199))
    assert e.estimate == pytest.approx((np.mean(total),) * 2)


def switched(inputs, values, k):
    """Exactly k switched roots per repetition, by explicit sorting."""
    ids = [r["root_id"] for r in inputs.plan["roots"]]
    rank = dict(zip(ids, analysis.tie_hashes(STUDY, ids), strict=True))
    return [
        set(sorted(ids, key=lambda n: (-(values[n, 0][e] - values[n, 1][e]), rank[n]))[:k])
        for e in range(5)
    ]


def test_h4_switches_exactly_k_and_compares_the_same_outcomes():
    inputs = mini(per_count=(30, 20, 14), seed=6)
    r = inputs.representative((6, 7, 8))
    e, support = analysis.h4(inputs, r, analysis.multiplicities(r.counts, 199))
    k = 6  # 10 % of 64 roots
    assert support["k"] == k and support["roots"] == 64
    risk, augmented = (switched(inputs, losses(inputs, s), k) for s in ("risk_only", "augmented"))
    y = inputs.evidence.labels
    gain = {r["root_id"]: y[f"{r['root_id']}/1/0"] - y[f"{r['root_id']}/0/0"]
            for r in inputs.plan["roots"]}  # fmt: skip
    want = np.mean(
        [(sum(gain[n] for n in a) - sum(gain[n] for n in b)) / 64
         for a, b in zip(augmented, risk, strict=True)]
    )  # fmt: skip
    assert e.estimate == pytest.approx((want, want))
    weight = {n: sum((n in a) - (n in b) for a, b in zip(augmented, risk, strict=True))
              for n in gain}  # fmt: skip
    assert support["informative_roots"] == sum(bool(weight[n] * gain[n]) for n in gain)


@pytest.mark.parametrize("informative, supported", [(19, False), (20, True)])
def test_h4_needs_twenty_informative_roots(monkeypatch, informative, supported):
    inputs = mini(per_count=(30, 20, 14), seed=6)
    r = inputs.representative((6, 7, 8))
    monkeypatch.setattr(analysis, "informative_roots", lambda *a: informative)
    e, _ = analysis.h4(inputs, r, analysis.multiplicities(r.counts, 199))
    assert (not e.reasons) is supported
    if not supported:
        assert e.p == 1 and "19 informative roots" in e.reasons[-1]
        assert e.estimate[0] == e.estimate[1]  # the estimate is still reported


def test_informative_roots_exclude_missing_and_cancelled_contributions():
    table = fi.OutcomeTable.build([f"{g}{a}" for g in range(5) for a in "ab"], {
        "0a": 0, "0b": 1, "1a": 1, "1b": 0, "2a": 0, "2b": 0, "3a": 0, "3b": None,
        "4a": 0, "4b": 1,
    })  # fmt: skip
    first = table.positions([f"{g}{a}" for g in range(5) for a in "ab"]).reshape(5, 2)
    weight = np.array([2, -1, 3, 5, 0])  # root 4: opposite switches cancel
    assert analysis.informative_roots(weight, first, table) == 2


def test_tied_scores_use_one_outcome_blind_order():
    names = [f"d6-{i:03d}" for i in range(50)]
    ranks = analysis.tie_ranks(STUDY, names)
    assert sorted(ranks) == list(range(50))
    shuffled = names[::-1]
    assert analysis.tie_ranks(STUDY, shuffled).tolist() == ranks[::-1].tolist()
    order = np.argsort([config.select_hash(config.SEEDS["ties"], "policy-tie", STUDY, n)
                        for n in names])  # fmt: skip
    assert np.array_equal(np.argsort(ranks), order)


def test_h3_and_h4_share_one_set_of_multiplicities():
    counts = np.repeat([6, 7, 8], [30, 20, 14])
    a, b = analysis.multiplicities(counts, 50), analysis.multiplicities(counts, 50)
    assert np.array_equal(a, b)
    for d in (6, 7, 8):
        assert (a[:, counts == d].sum(axis=1) == (counts == d).sum()).all()


# --- decisions ----------------------------------------------------------------------------------


def endpoint(name, p, estimate=0.0, limits=None, reasons=()):
    level = analysis.alphas(name)[0]
    null = config.ANALYSIS["endpoints"][name][1]
    low, high = limits or (-1.0, 1.0)
    return fi.Endpoint(name, (null + estimate,) * 2, p, 1.0, {
        level: (null + low, null + high), 0.05: (null + low, null + high),
    }, reasons)  # fmt: skip


def test_adjusted_values_stay_within_their_family():
    rows = analysis.family_results(
        [endpoint("H1c", 0.004), endpoint("H2a-c", 0.009), endpoint("H3", 0.015),
         endpoint("H4", 0.021)]
    )  # fmt: skip
    by = {r["endpoint"]: r for r in rows}
    assert [by[n]["p_adjusted"] for n in ("H1c", "H2a-c", "H3", "H4")] == pytest.approx(
        [0.008, 0.009, 0.03, 0.03]
    )
    assert [by[n]["p_adjusted_common_scale"] for n in ("H1c", "H3")] == pytest.approx(
        [0.008 / 0.2, 0.03 / 0.8]
    )
    assert all(by[n]["holm"] == "favourable" for n in by)
    # Common-scale values at most 0.05 are exactly the Holm rejections.
    assert all(r["p_adjusted_common_scale"] <= 0.05 for r in rows)


def test_family_results_need_all_four_endpoints():
    with pytest.raises(IntegrityError):
        analysis.family_results([endpoint("H1c", 0.5)])


H3_CASES = [  # (estimate, limits, Holm decision) -> findings; meaningful 0.005
    (0.008, (0.006, 0.010), "favourable", {"statistically supported favourable effect",
     "practically meaningful point estimate",
     "benefit established above the meaningful threshold"}),
    (0.002, (0.001, 0.003), "favourable", {"statistically supported favourable effect",
     "meaningful benefit excluded", "practical equivalence supported"}),
    (0.008, (-0.002, 0.018), "not rejected", {"no demonstrated effect",
     "practically meaningful point estimate"}),
    (-0.008, (-0.011, -0.006), "reverse", {"statistically supported reverse effect",
     "practically meaningful reverse point estimate", "meaningful benefit excluded",
     "material reverse effect established"}),
]  # fmt: skip


@pytest.mark.parametrize("estimate, limits, holm, want", H3_CASES)
def test_significance_and_practical_size_are_separate_statements(estimate, limits, holm, want):
    assert set(analysis.decide(endpoint("H3", 0.01, estimate, limits), holm)) == want


def test_an_unsupported_endpoint_is_only_inconclusive():
    e = endpoint("H4", 0.001, 0.5, (0.4, 0.6), ("19 informative roots, fewer than 20",))
    assert analysis.decide(e, "inconclusive") == ["inconclusive"]
    assert analysis.endpoint_json(e)["p"] == 1


# --- bindings -----------------------------------------------------------------------------------


def test_bindings_must_agree():
    i = mini()
    loaded = NS(plan=i.plan)

    def bind(predictions=i.predictions, package=i.package, evidence=i.evidence):
        return analysis.Inputs.bind(loaded, predictions, package, evidence)

    def package(**change):
        p = Package(0)
        p.content = {"bindings": Package.content["bindings"] | change}
        return p

    bind()
    other = instruments.Predictions(
        i.predictions.meta | {"bindings": {"plan_identity": "x"}}, i.predictions.arrays, "", {}
    )
    with pytest.raises(IntegrityError, match="predictions are of another plan"):
        bind(predictions=other)
    with pytest.raises(IntegrityError, match="package is of another plan"):
        bind(package=package(plan_identity="x"))
    with pytest.raises(IntegrityError, match="different predictors"):
        bind(package=package(model={"m": 2}))
    changed = package()
    changed.sha256 = "refitted"
    with pytest.raises(IntegrityError, match="another calibration package"):
        bind(package=changed)


def test_an_unplanned_execution_or_prediction_is_an_integrity_failure():
    inputs = mini()
    with pytest.raises(IntegrityError, match="outside the plan"):
        inputs.positions([("d6-000", 0, 5)])
    empty = inputs.positions([])
    assert empty.shape == (0,) and empty.dtype == np.int64
    keys = list(inputs.execution)[:3]
    ids = [inputs.execution[k] for k in keys]
    assert inputs.positions(keys).tolist() == [inputs.table.ids.index(i) for i in ids]
    del inputs.predictions.index[inputs.plan["controlled"][0]["scene_id"],
                                 inputs.plan["controlled"][0]["slot"]]  # fmt: skip
    with pytest.raises(IntegrityError, match="predictions are missing"):
        inputs.controlled((6, 7, 8))


# --- outcomes -----------------------------------------------------------------------------------


@pytest.fixture
def committed():
    plan = {
        "roots": [
            {
                "root_id": "p",
                "count": 6,
                "snapshot": {"snapshot_id": "s"},
                "actions": [{"slot": 0, "action_id": "a0"}, {"slot": 1, "action_id": "a1"}],
                "perturbations": [{"perturbation_id": "d0"}],
            }
        ]
    }
    units = [
        {"execution_id": f"e{s}", "scene_id": "p", "parent_root_id": "p", "slot": s,
         "rollout": 0, "block": "representative"}
        for s in (0, 1)
    ]  # fmt: skip
    rows = [
        {"kind": "rollout", "unit_id": f"u{s}", "execution_id": f"e{s}", "root_id": "p",
         "parent_root_id": "p", "slot": s, "rollout": 0, "block": "representative",
         "action_id": f"a{s}", "snapshot_id": "s", "count": 6, "status": status,
         "y": outcomes.LABEL[status], "perturbation": {"perturbation_id": "d0"}}
        for s, status in ((0, "abort"), (1, "technical"))
    ]  # fmt: skip
    return plan, units, rows


def test_technical_failures_are_unresolved_never_failures(committed):
    plan, units, rows = committed
    repeat = {**rows[0], "kind": "repeat", "status": "success", "y": 1}
    assert outcomes.join(units, [*rows, repeat], plan) == {"e0": 0, "e1": None}


@pytest.mark.parametrize(
    "change",
    [{"root_id": "q"}, {"parent_root_id": "q"}, {"slot": 1}, {"rollout": 1}, {"action_id": "a1"},
     {"snapshot_id": "x"}, {"count": 7}, {"block": "controlled_full"},
     {"perturbation": {"perturbation_id": "d1"}}, {"y": 1}, {"y": None}, {"status": "lost"}],
)  # fmt: skip
def test_evidence_of_another_execution_is_refused(committed, change):
    plan, units, rows = committed
    with pytest.raises(IntegrityError, match="another execution"):
        outcomes.join(units, [{**rows[0], **change}, rows[1]], plan)


def test_duplicate_unplanned_and_absent_executions_are_refused(committed):
    plan, units, rows = committed
    with pytest.raises(IntegrityError, match="committed twice"):
        outcomes.join(units, [*rows, rows[0]], plan)
    with pytest.raises(IntegrityError, match="outside the plan"):
        outcomes.join(units, [*rows, {**rows[0], "execution_id": "e9"}], plan)
    with pytest.raises(IntegrityError, match="no final status"):
        outcomes.join(units, rows[:1], plan)


def test_h4_is_supported_when_enough_outcomes_change():
    """No threshold is relaxed: a larger population with strongly differing policies meets the
    twenty-root rule by itself."""
    inputs = mini(per_count=(300, 120, 80), seed=7, shift=4.0)
    r = inputs.representative((6, 7, 8))
    e, support = analysis.h4(inputs, r, analysis.multiplicities(r.counts, 499))
    assert support["informative_roots"] >= 20 and not e.reasons


# --- declared boundaries and the resampling record ------------------------------------------------


def h1c(estimate, limits):
    a = analysis.alphas("H1c")[0]
    return fi.Endpoint("H1c", estimate, 0.001, 1.0, {a: limits, 0.05: limits})


def test_h1c_compares_with_the_exact_declared_boundaries():
    """0.56 - 0.5 is 0.06000000000000005 in floating point: subtracting the null first made a
    limit of exactly 0.56 "exceed" 0.56."""
    at = analysis.decide(h1c((0.56, 0.60), (0.56, 0.62)), "favourable")
    assert "benefit established above the meaningful threshold" not in at
    above = np.nextafter(0.56, 1)
    assert "benefit established above the meaningful threshold" in analysis.decide(
        h1c((0.57, 0.60), (above, 0.62)), "favourable"
    )
    assert "practically meaningful point estimate" in at  # 0.56 >= 0.56
    below = np.nextafter(0.56, 0)
    assert "practically meaningful point estimate" not in analysis.decide(
        h1c((below, 0.60), (0.5, 0.62)), "favourable"
    )
    edge = analysis.decide(h1c((0.5, 0.5), (0.44, np.nextafter(0.56, 0))), "not rejected")
    assert "practical equivalence supported" not in edge  # 0.44 is not inside (0.44, 0.56)
    inside = analysis.decide(
        h1c((0.5, 0.5), (np.nextafter(0.44, 1), np.nextafter(0.56, 0))), "not rejected"
    )
    assert "practical equivalence supported" in inside


def test_the_practical_boundaries_are_the_declared_ones():
    for name, (_, null, m) in config.ANALYSIS["endpoints"].items():
        low, high = analysis.PRACTICAL_BOUNDS[name]
        assert math.isclose(low, null - m) and math.isclose(high, null + m)
    assert analysis.PRACTICAL_BOUNDS["H1c"] == (0.44, 0.56)


def test_the_resampling_record_keeps_undefined_and_degenerate_replicates():
    rng = np.random.default_rng(0)
    low = rng.normal(0.02, 0.01, 999)
    high = low + rng.uniform(0.005, 0.02, 999)
    low[:5] = np.nan
    e = fi.bootstrap_endpoint("H3", (0.02, 0.03), low, high, analysis.alphas("H3"))
    r = analysis.resampling(e, low, high)
    assert (r["replicates"], r["valid"], r["undefined"]) == (999, 994, 5)
    assert r["smallest_attainable_p"] == 2 / 995
    assert r["degenerate"] == {"lower": False, "upper": False}
    flat = np.full(999, 0.01)
    high = flat + rng.uniform(0.005, 0.02, 999)
    e = fi.bootstrap_endpoint("H3", (0.01, 0.03), flat, high, analysis.alphas("H3"))
    r = analysis.resampling(e, flat, high)
    assert r["degenerate"] == {"lower": True, "upper": False} and e.reasons
    nan = np.full(999, np.nan)
    e = fi.bootstrap_endpoint("H3", (0.01, 0.03), nan, nan, analysis.alphas("H3"))
    r = analysis.resampling(e, nan, nan)
    assert r["valid"] == 0 and r["smallest_attainable_p"] is None


def test_a_finite_resampling_boundary_difference_is_flagged():
    a = analysis.alphas("H3")[0]
    e = fi.Endpoint("H3", (0.01, 0.02), 0.2, 1.0, {a: (0.001, 0.03), 0.05: (-0.01, 0.03)})
    r = analysis.resampling(e, np.zeros(9) + 0.01, np.zeros(9) + 0.02)
    assert [b["alpha"] for b in r["boundary_differences"]] == [a]


def test_an_unsupported_endpoints_p_of_one_is_not_a_boundary_difference():
    """p = 1 is the unsupported convention, not a resampling p-value; nothing is
    compared, and the reasons are recorded instead."""
    a = analysis.alphas("H3")[0]
    limits = {a: (0.001, 0.03), 0.05: (0.002, 0.03)}  # both exclude the null
    e = fi.Endpoint("H4", (0.01, 0.02), 0.0001, 0.0001, limits, ("missingness cap exceeded",))
    assert e.p == 1.0
    r = analysis.resampling(e, np.zeros(9) + 0.01, np.zeros(9) + 0.02)
    assert r["boundary_differences"] == [] and r["unsupported"] == ["missingness cap exceeded"]
    supported = analysis.resampling(
        fi.Endpoint("H4", (0.01, 0.02), 0.0001, 0.0001, limits), np.zeros(9), np.zeros(9)
    )
    assert supported["unsupported"] == [] and supported["boundary_differences"] == []
