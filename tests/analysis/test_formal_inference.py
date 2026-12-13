"""Weighting, certificate and conservative limits of the M3.4b formal analyses."""

import itertools

import numpy as np
import pytest

pytest.importorskip("scipy")

from scipy import stats

from robot_uncertainty.analysis import formal_inference as fi
from robot_uncertainty.analysis import missing_outcomes as mo
from robot_uncertainty.dataset.files import IntegrityError

M = mo.MISSING
FULL = mo.Missingness(1000, 0)


def table(labels):
    ids = [f"x{i}" for i in range(len(labels))]
    observed = {n: (None if v == M else int(v)) for n, v in zip(ids, labels, strict=True)}
    return mo.OutcomeTable.build(ids, observed)


def population(actions_per_root, strata=(6, 7, 8)):
    """actions_per_root: one tuple of eligible-action counts per stratum."""
    roots, counts = [], []
    for d, sizes in zip(strata, actions_per_root, strict=True):
        for g, size in enumerate(sizes):
            roots += [f"d{d}-{g:04d}"] * size
            counts += [d] * size
    return fi.PairPopulation.build(roots, counts, strata)


def certify(pop, labels, **kwargs):
    labels = np.asarray(labels)
    t = table(labels.ravel())
    positions = np.arange(labels.size).reshape(labels.shape)
    return fi.discordance_certificate(pop, positions, t, mo.missingness(t, positions), **kwargs)


# --- weighting -------------------------------------------------------------------------------


def test_weights_are_equal_over_counts_then_roots_then_actions():
    pop = population([(1, 2), (2,), (1, 1, 1)])
    assert pop.eligible_roots.tolist() == [2, 1, 3]
    value = np.array([6.0, 1.0, 3.0, 10.0, 20.0, 0.0, 0.0, 3.0])
    assert pop.standardise(pop.root_means(value)) == pytest.approx(((6 + 2) / 2 + 15 + 1) / 3)
    assert value.mean() != pytest.approx(20 / 3)  # pooling candidates is another estimand


def test_certificate_bounds_the_same_weighting_as_the_effect():
    # The certified quantity is at most the standardised root indicator for any labels.
    rng = np.random.default_rng(0)
    pop = population([rng.integers(1, 3, 30), rng.integers(1, 3, 25), rng.integers(1, 3, 20)])
    labels = rng.integers(0, 2, (len(pop.root), 4))
    # The mean of two indicators: adding the booleans directly would be a logical or.
    discordance = (labels[:, :2] != labels[:, 2:]).astype(float).mean(axis=1)
    assert set(discordance) == {0.0, 0.5, 1.0}
    c = certify(pop, labels)
    indicator = np.mean(np.array(c.discordant_roots) / c.eligible_roots)
    assert pop.standardise(pop.root_means(discordance)) <= indicator <= c.bound


def test_population_refuses_inconsistent_inventories():
    with pytest.raises(ValueError, match="one distractor count"):
        fi.PairPopulation.build(["a", "a"], [6, 7], (6, 7, 8))
    with pytest.raises(ValueError, match="outside the declared"):
        fi.PairPopulation.build(["a"], [5], (6, 7, 8))
    with pytest.raises(ValueError, match="at most two"):
        fi.PairPopulation.build(["a"] * 3, [6] * 3, (6, 7, 8))


def test_superiority_uses_the_indifference_zone_per_repetition():
    assert fi.superiority([[0.002, 0.001, -0.001, -0.002]]).tolist() == [0.5]
    assert fi.superiority([[0.002, 0.002, 0.0, 0.0]]).tolist() == [0.75]


# --- the certificate -------------------------------------------------------------------------


def test_zero_discordance_uses_actual_eligible_denominators():
    pop = population([[2] * 970, [1] * 930, [2] * 870])
    c = certify(pop, np.ones((len(pop.root), 4), int))
    assert c.eligible_roots == (970, 930, 870) and c.discordant_roots == (0, 0, 0)
    expected = [1 - (0.05 / 3) ** (1 / g) for g in (970, 930, 870)]
    assert c.stratum_bounds == pytest.approx(expected)
    assert c.bound == pytest.approx(np.mean(expected)) and c.certified
    assert c.bound > 1 - (0.05 / 3) ** (1 / 1000)  # the quota would overstate the evidence


def test_one_and_two_action_roots_count_once():
    pop = population([(1, 2, 1), (2, 2), (1,)])
    labels = np.ones((len(pop.root), 4), int)
    labels[1, 2] = labels[2, 3] = 0  # both actions of the same D6 root
    labels[0, 0] = 0  # the one-action root
    c = certify(pop, labels)
    assert c.discordant_roots == (2, 0, 0) and c.eligible_roots == (3, 2, 1)
    assert c.stratum_bounds[0] == pytest.approx(stats.beta.ppf(1 - 0.05 / 3, 3, 1))
    assert not c.certified


@pytest.mark.parametrize("hole", range(4))
def test_any_unresolved_label_makes_its_root_discordant_and_keeps_it(hole):
    pop = population([(2, 1), (1,), (1,)])
    labels = np.ones((len(pop.root), 4), int)
    labels[1, hole] = M
    c = certify(pop, labels)
    assert c.discordant_roots == c.unresolved_roots == (1, 0, 0)
    assert c.eligible_roots == (2, 1, 1)
    worst = max(certify(pop, np.where(labels == M, v, labels)).bound for v in (0, 1))
    assert c.bound == worst


def test_all_discordant_and_empty_strata_give_the_trivial_bound():
    pop = population([(1,), (1,), ()])
    labels = np.array([[1, 1, 0, 1], [1, 1, 1, 1]])
    c = certify(pop, labels)
    assert c.stratum_bounds[0] == c.stratum_bounds[2] == 1.0 and not c.certified


@pytest.mark.parametrize("bad", [-1, 4, 1.5])
def test_certificate_refuses_invalid_positions(bad):
    t = table([1, 1, 1, 1])
    with pytest.raises(IntegrityError, match="table positions"):
        fi.discordance_certificate(
            population([(1,)], (4,)), np.array([[0, 1, 2, bad]]), t, mo.Missingness(4, 0)
        )


def test_certification_respects_its_own_cap():
    pop = population([[1] * 1000] * 3)
    labels = np.ones((3000, 4), int)
    c = certify(pop, labels)
    assert c.certified
    over = fi.discordance_certificate(
        pop, np.arange(12000).reshape(3000, 4), table(labels.ravel()), mo.Missingness(12000, 61)
    )
    assert over.bound == c.bound and not over.certified


def test_placebo_is_a_single_stratum_with_its_own_level():
    c = certify(population([[2] * 298], (4,)), np.ones((596, 4), int))
    assert c.bound == pytest.approx(1 - 0.05 ** (1 / 298)) and c.bound > 0.01 and not c.certified


# --- stratified t ----------------------------------------------------------------------------


def textbook(values, pop, alpha):
    """Independent stratified interval for complete data."""
    root = np.array([values[pop.root == g].mean() for g in range(len(pop.roots))])
    parts = [root[pop.stratum == s] for s in range(len(pop.counts))]
    mean = np.mean([x.mean() for x in parts])
    se = np.sqrt(sum(x.var(ddof=1) / len(x) for x in parts)) / len(parts)
    df = min(len(x) for x in parts) - 1
    c = stats.t.ppf(1 - alpha / 2, df)
    return mean, (mean - c * se, mean + c * se), 2 * stats.t.sf(abs(mean) / se, df)


def test_complete_data_reduces_to_the_stratified_t_interval():
    rng = np.random.default_rng(1)
    pop = population([rng.integers(1, 3, 12), rng.integers(1, 3, 9), rng.integers(1, 3, 15)])
    v = rng.normal(0.4, 1, len(pop.root))
    e = fi.stratified_t("T", pop, v, v, (0.005, 0.05))
    for alpha in (0.005, 0.05):
        mean, limits, p = textbook(v, pop, alpha)
        assert e.estimate == pytest.approx((mean, mean))
        assert e.limits[alpha] == pytest.approx(limits)
    assert e.p == pytest.approx(p)
    shifted = fi.stratified_t("T", pop, v + 0.5, v + 0.5, (0.05,), null=0.5)
    assert shifted.p == pytest.approx(p)
    assert shifted.limits[0.05] == pytest.approx(np.array(e.limits[0.05]) + 0.5)


@pytest.mark.parametrize("seed", range(40))
def test_limits_contain_the_interval_of_every_completion(seed):
    rng = np.random.default_rng(seed)
    pop = population([rng.integers(1, 3, 5), rng.integers(1, 3, 5), rng.integers(1, 3, 5)])
    low = np.round(rng.normal(0, 1, len(pop.root)), 2)
    holes = rng.choice(len(low), 4, replace=False)
    high = low.copy()
    high[holes] += rng.uniform(0.1, 2, 4)
    e = fi.stratified_t("T", pop, low, high, (0.05,))
    for pick in itertools.product((False, True), repeat=4):
        v = low.copy()
        v[holes] = np.where(pick, high[holes], low[holes])
        mean, limits, p = textbook(v, pop, 0.05)
        assert e.limits[0.05][0] <= limits[0] + 1e-12 and limits[1] <= e.limits[0.05][1] + 1e-12
        assert (e.p_favourable if mean > 0 else e.p_reverse) >= p - 1e-12


def test_t_is_inconclusive_without_support():
    pop = population([(1, 1), (1, 1), (1,)])
    assert "eligible roots" in fi.stratified_t("T", pop, [0.0] * 5, [0.0] * 5, (0.05,)).reasons[0]
    pop = population([(1, 1)] * 3)
    e = fi.stratified_t("T", pop, [1.0] * 6, [1.0] * 6, (0.05,), missing=mo.Missingness(100, 1))
    assert len(e.reasons) == 2 and e.p == 1.0


@pytest.mark.parametrize("constants", [(0.3, 0.3, 0.3), (0.3, 0.7, 0.1)])
@pytest.mark.parametrize("sizes", [(5, 6, 7), (40, 39, 38), (990, 985, 960)])
def test_exactly_constant_strata_have_no_variance(constants, sizes):
    # 0.3 is not a binary fraction, so a summed mean differs from it by rounding, which used
    # to look like a tiny standard error and an overwhelming p-value.
    pop = population([[1 + g % 2 for g in range(n)] for n in sizes])
    v = np.array(constants)[pop.stratum[pop.root]]
    e = fi.stratified_t("H1c", pop, v, v, (0.01,), null=0.5)
    assert e.reasons == ("no variation between roots",)
    assert e.p == e.p_favourable == e.p_reverse == 1.0 and e.limits == {}
    assert e.estimate == pytest.approx((np.mean(constants),) * 2)  # not the distance to 0.5


def test_one_constant_stratum_contributes_nothing_and_the_rest_stands():
    pop = population([[1] * 9, [2] * 8, [1] * 7])
    v = np.random.default_rng(2).normal(0.4, 0.1, len(pop.root))
    v[pop.stratum[pop.root] == 0] = 0.3
    e = fi.stratified_t("H1c", pop, v, v, (0.05,), null=0.5)
    mean, limits, _ = textbook(v, pop, 0.05)
    assert e.reasons == () and e.estimate == pytest.approx((mean, mean))
    assert e.limits[0.05] == pytest.approx(limits)


@pytest.mark.parametrize("sign", [1, -1])
def test_t_needs_variation_at_both_completion_ends(sign):
    # One missing label gives the far end some variation; the near end still has none.
    pop = population([[1] * 30] * 3)
    near = np.full(90, 0.3 * sign)
    far = near.copy()
    far[0] += 0.1 * sign
    e = fi.stratified_t("T", pop, *((near, far) if sign > 0 else (far, near)), (0.05,))
    assert e.reasons == ("no variation between roots",) and e.p == 1.0
    assert e.estimate == pytest.approx(tuple(sorted((0.3 * sign, (0.3 + 0.1 / 90) * sign))))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_t_refuses_invalid_completion_bounds(bad):
    pop = population([[2] * 3] * 3)
    v = np.random.default_rng(0).normal(size=18)
    broken = v.copy()
    broken[4] = bad
    for low, high in ((broken, v), (v, broken), (broken, broken)):
        with pytest.raises(ValueError, match="completion bounds"):
            fi.stratified_t("T", pop, low, high, (0.05,))
    # Reversed for one action only: the root's average would hide it.
    low, high = v.copy(), v.copy()
    low[0], high[1] = low[0] + 1, high[1] + 2
    with pytest.raises(ValueError, match="completion bounds"):
        fi.stratified_t("T", pop, low, high, (0.05,))


def test_h2ac_end_to_end_with_shared_labels():
    rng = np.random.default_rng(5)
    pop = population([rng.integers(1, 3, 4)] * 3)
    n = len(pop.root)
    p, r = rng.uniform(0, 1, (n, 5)), rng.uniform(0, 1, (n, 5))
    labels = rng.integers(0, 2, (n, 4))
    labels[0, 0] = labels[0, 3] = labels[5, 2] = M
    positions = np.arange(4 * n).reshape(n, 4)
    low, high = mo.product_contrast_bounds(p, r, positions, table(labels.ravel()))
    e = fi.stratified_t("H2a-c", pop, low, high, (0.05,))
    means = []
    for values in itertools.product((0, 1), repeat=3):
        y = labels.copy()
        y[labels == M] = values
        t = ((p - y[:, [0]]) * (p - y[:, [1]]) - (r - y[:, [2]]) * (r - y[:, [3]])).mean(axis=1)
        means.append(textbook(t, pop, 0.05)[0])
    assert e.estimate == pytest.approx((min(means), max(means)))


# --- bootstrap -------------------------------------------------------------------------------


def test_multiplicities_preserve_strata():
    stratum = np.array([0] * 4 + [1] * 6)
    m = fi.stratified_multiplicities(stratum, 50, np.random.default_rng(0))
    assert (m[:, :4].sum(axis=1) == 4).all() and (m[:, 4:].sum(axis=1) == 6).all()
    again = fi.stratified_multiplicities(stratum, 50, np.random.default_rng(0))
    assert np.array_equal(m, again)


def test_bootstrap_p_is_the_drafts_with_complete_data():
    x = np.array([-1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    e = fi.bootstrap_endpoint("H3", (3.0, 3.0), x, x, (0.5,))
    assert e.p_favourable == pytest.approx(2 * 3 / 10)
    assert e.p_reverse == 1.0 and e.p == pytest.approx(0.6)
    assert e.limits[0.5] == (1.0, 5.0)


def test_exact_k_bootstrap_limits_contain_every_completion():
    rng = np.random.default_rng(3)
    n, k = 30, 6
    u, r = rng.normal(size=(n, 5)).round(1), rng.normal(size=(n, 5)).round(1)
    labels = rng.integers(0, 2, 2 * n)
    labels[[0, 7, 20]] = M
    tie, m = rng.permutation(n), fi.stratified_multiplicities(np.arange(n) % 3, 199, rng)
    alternative, baseline = np.arange(0, 2 * n, 2), np.arange(1, 2 * n, 2)

    def run(y):
        gain = mo.switching_gain_interval(alternative, baseline, table(y))
        return mo.policy_difference_bounds(u, r, tie, gain, k, m)

    low, high = run(labels)
    e = fi.bootstrap_endpoint("H4", (low[0], high[0]), low, high, (0.05,))
    for values in itertools.product((0, 1), repeat=3):
        y = labels.copy()
        y[labels == M] = values
        a, b = run(y)
        assert np.array_equal(a, b) and (low <= a).all() and (a <= high).all()
        one = fi.bootstrap_endpoint("H4", (0, 0), a, a, (0.05,))
        assert e.limits[0.05][0] <= one.limits[0.05][0]
        assert one.limits[0.05][1] <= e.limits[0.05][1]
        assert e.p_favourable >= one.p_favourable and e.p_reverse >= one.p_reverse


def test_bootstrap_is_inconclusive_when_unsupported():
    x = np.linspace(1, 2, 1000)
    assert fi.bootstrap_endpoint("H3", (1, 2), x, x, (0.05,)).reasons == ()
    zero = np.zeros(1000)
    assert "degenerate" in fi.bootstrap_endpoint("H4", (0, 0), zero, zero, (0.05,)).reasons[0]
    holed = np.where(np.arange(1000) < 11, np.nan, x)
    assert "undefined" in fi.bootstrap_endpoint("H3", (1, 2), holed, holed, (0.05,)).reasons[0]
    capped = fi.bootstrap_endpoint("H3", (1, 2), x, x, (0.05,), mo.Missingness(6000, 31))
    assert "cap exceeded" in capped.reasons[0] and capped.p == 1.0


@pytest.mark.parametrize("sign", [1, -1])
def test_bootstrap_needs_variation_at_both_completion_ends(sign):
    near, far = np.full(1000, 0.3 * sign), sign * np.linspace(0.4, 0.6, 1000)
    low, high = (near, far) if sign > 0 else (far, near)
    e = fi.bootstrap_endpoint("H4", (low[0], high[0]), low, high, (0.05,))
    assert "degenerate" in e.reasons[0] and e.p == 1.0 and e.limits == {}
    assert fi.holm([e], 0.04) == {"H4": "inconclusive"}


def test_bootstrap_rounding_is_not_variation():
    m = fi.stratified_multiplicities(np.arange(300) % 3, 999, np.random.default_rng(0))
    x = np.array([np.sum(row * 0.3) / 300 for row in m])
    assert np.ptp(x) > 0  # every resample of a constant is that constant, up to rounding
    e = fi.bootstrap_endpoint("H3", (0.3, 0.3), x, x, (0.05,))
    assert "degenerate" in e.reasons[0] and e.p == 1.0


def test_bootstrap_refuses_invalid_completion_bounds():
    x = np.linspace(1, 2, 1000)
    infinite = np.where(np.arange(1000) == 0, -np.inf, x)
    for estimate, low, high in (
        ((1, 2), infinite, x),
        ((1, 2), x, x - 0.5),
        ((1, 2), x, x[:1]),
        ((np.nan, 2), x, x),
        ((2, 1), x, x),
    ):
        with pytest.raises(ValueError, match="completion bounds"):
            fi.bootstrap_endpoint("H3", estimate, low, high, (0.05,))


# --- Holm ------------------------------------------------------------------------------------


def endpoint(name, favourable, reverse=1.0, reasons=()):
    return fi.Endpoint(name, (0.0, 0.0), favourable, reverse, {}, reasons)


def test_holm_thresholds_and_directions():
    a, b = endpoint("H3", 0.02), endpoint("H4", 1.0, 0.04)
    assert fi.holm([a, b], 0.04) == {"H3": "favourable", "H4": "reverse"}
    assert fi.holm([endpoint("H3", 0.021), endpoint("H4", 0.022)], 0.04) == {
        "H3": "not rejected",
        "H4": "not rejected",
    }
    assert fi.holm([endpoint("H1c", 0.005), endpoint("H2a-c", 0.011)], 0.01) == {
        "H1c": "favourable",
        "H2a-c": "not rejected",
    }


def test_an_unsupported_endpoint_does_not_relax_the_family():
    broken = endpoint("H4", 1e-9, reasons=("missingness cap exceeded",))
    assert fi.holm([endpoint("H3", 0.03), broken], 0.04) == {
        "H3": "not rejected",
        "H4": "inconclusive",
    }


def test_a_degenerate_endpoint_releases_no_significance_budget():
    pop = population([[1] * 40] * 3)
    constant = fi.stratified_t("H1c", pop, [0.3] * 120, [0.3] * 120, (0.01,), null=0.5)
    flat = fi.bootstrap_endpoint("H4", (0.3, 0.3), [0.3] * 99, [0.3] * 99, (0.04,))
    # Each partner would pass at the family's full level but not at half of it.
    assert fi.holm([constant, endpoint("H2a-c", 0.007)], 0.01) == {
        "H1c": "inconclusive",
        "H2a-c": "not rejected",
    }
    assert fi.holm([endpoint("H3", 0.03), flat], 0.04) == {
        "H3": "not rejected",
        "H4": "inconclusive",
    }


def test_a_conclusion_must_survive_the_unfavourable_completion():
    pop = population([[1] * 40] * 3)
    v = np.random.default_rng(0).normal(0.5, 1, 120)
    high = v + 0.0
    low = v.copy()
    low[:4] -= 30.0
    ok = fi.stratified_t("T", pop, v, v, (0.05,))
    wide = fi.stratified_t("T", pop, low, high, (0.05,))
    assert fi.holm([ok], 0.05) == {"T": "favourable"}
    assert fi.holm([wide], 0.05) == {"T": "not rejected"}


# --- descriptive H2b -------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [4, 37, 163, 229])
def test_slope_interval_contains_every_completion(seed):
    # Seeds 37, 163 and 229 fail if the standard error is taken at the endpoints only.
    rng = np.random.default_rng(seed)
    n = 60
    p, spread = rng.uniform(0.02, 0.98, (n, 5)), rng.lognormal(size=(n, 5))
    root = np.repeat(np.arange(n // 2), 2)
    successes, missing = rng.binomial(2, 0.6, n), np.zeros(n, int)
    for i, m in ((3, 1), (11, 2), (40, 1)):
        missing[i], successes[i] = m, min(successes[i], 2 - m)
    wide = fi.slope_interval(p, spread, successes, missing, 2, root)
    seen = []
    for extra in itertools.product(range(2), range(3), range(2)):
        k = successes.copy()
        k[[3, 11, 40]] += extra
        one = fi.slope_interval(p, spread, k, np.zeros(n, int), 2, root)
        assert one["slope"][0] == one["slope"][1]
        assert wide["interval"][0] <= one["interval"][0] + 1e-10
        assert one["interval"][1] <= wide["interval"][1] + 1e-10
        seen.append(one["slope"][0])
    assert wide["slope"] == pytest.approx((min(seen), max(seen)), abs=1e-8)
