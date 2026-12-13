"""Completion bounds against exhaustive references that share no code with them."""

import itertools

import numpy as np
import pytest

from robot_uncertainty.analysis import missing_outcomes as mo
from robot_uncertainty.dataset.files import IntegrityError

M = mo.MISSING


def table(labels):
    ids = [f"x{i}" for i in range(len(labels))]
    return mo.OutcomeTable.build(
        ids, {n: (None if v == M else v) for n, v in zip(ids, labels, strict=True)}
    )


def completions(labels):
    """Every assignment of the missing labels, as full label arrays."""
    labels = np.asarray(labels)
    holes = np.flatnonzero(labels == M)
    for values in itertools.product((0, 1), repeat=len(holes)):
        full = labels.copy()
        full[holes] = values
        yield full


# --- labels and the cap ----------------------------------------------------------------------


def test_table_keeps_missing_labels_unknown_and_counts_shared_executions_once():
    t = mo.OutcomeTable.build(["a", "b", "a", "c"], {"a": 1, "b": None})
    assert t.ids == ("a", "b", "c")
    assert t.y.tolist() == [1, M, M]  # unresolved and absent alike; never 0
    references = t.positions([["a", "b"], ["b", "b"]])
    assert mo.missingness(t, references) == mo.Missingness(planned=2, missing=1)


def test_table_refuses_unplanned_unknown_and_nonbinary():
    with pytest.raises(IntegrityError, match="unplanned"):
        mo.OutcomeTable.build(["a"], {"b": 1})
    with pytest.raises(IntegrityError, match="not 0, 1"):
        mo.OutcomeTable.build(["a"], {"a": 2})
    with pytest.raises(IntegrityError, match="outside the planned"):
        table([1]).positions(["nope"])


@pytest.mark.parametrize(
    "planned, missing, ok",
    [(6000, 30, True), (6000, 31, False), (12000, 60, True), (12000, 61, False)]
    + [(200, 1, True), (199, 1, False), (199, 0, True), (0, 0, False)],
)
def test_cap_boundary_is_exact(planned, missing, ok):
    assert mo.Missingness(planned, missing).within_cap is ok


def test_cap_applies_per_analysis_population():
    t = table([M] + [1] * 399)
    assert mo.missingness(t, np.arange(400)).within_cap
    assert not mo.missingness(t, np.arange(100)).within_cap


# --- H2a-c -----------------------------------------------------------------------------------

RNG = np.random.default_rng(20261212)
P, R = RNG.uniform(0.02, 0.98, (1, 5)), RNG.uniform(0.02, 0.98, (1, 5))
ORDER = np.arange(4)[None, :]


def contrast(p, r, y):
    """The definition, repetition by repetition, with one shared completion."""
    values = [(a - y[0]) * (a - y[1]) - (b - y[2]) * (b - y[3]) for a, b in zip(p, r, strict=True)]
    return sum(values) / len(values)


@pytest.mark.parametrize("y", list(itertools.product((0, 1), repeat=4)))
def test_complete_data_gives_the_estimator_for_all_16_assignments(y):
    low, high = mo.product_contrast_bounds(P, R, ORDER, table(list(y)))
    assert low == high
    assert low[0] == pytest.approx(contrast(P[0], R[0], y), abs=1e-15)


@pytest.mark.parametrize(
    "holes", [h for n in range(1, 5) for h in itertools.combinations(range(4), n)]
)
def test_every_pattern_of_missing_labels_matches_exhaustive_completion(holes):
    for base in itertools.product((0, 1), repeat=4):
        labels = [M if i in holes else v for i, v in enumerate(base)]
        values = [contrast(P[0], R[0], y) for y in completions(labels)]
        assert len(values) == 2 ** len(holes)
        low, high = mo.product_contrast_bounds(P, R, ORDER, table(labels))
        assert (low[0], high[0]) == pytest.approx((min(values), max(values)), abs=1e-15)


def test_repetitions_are_averaged_before_optimising():
    # With Y1' and Y2' missing, repetition 0 (p' = .9) is worst at (0, 0) and repetition 1
    # (p' = .1) at (1, 1). One completion cannot be both, so the joint minimum is higher.
    p, r, labels = np.array([[0.2, 0.2]]), np.array([[0.9, 0.1]]), [1, 1, M, M]
    low, high = mo.product_contrast_bounds(p, r, ORDER, table(labels))
    assert (low[0], high[0]) == pytest.approx((0.64 - 0.41, 0.64 + 0.09))
    separate = [
        mo.product_contrast_bounds(p[:, [e]], r[:, [e]], ORDER, table(labels))[0][0] for e in (0, 1)
    ]
    assert np.mean(separate) == pytest.approx(0.64 - 0.81)


def test_a_label_used_twice_by_a_candidate_takes_one_value():
    # Y1 is the same execution in both scenes and the predictions agree, so the contrast is
    # zero whatever that label is; treating the two uses as free would give a range of 0.2.
    p, positions = np.full((1, 5), 0.9), np.array([[0, 1, 0, 2]])
    low, high = mo.product_contrast_bounds(p, p, positions, table([M, 1, 1]))
    assert low[0] == high[0] == 0.0
    free = [contrast(p[0], p[0], (a, 1, b, 1)) for a in (0, 1) for b in (0, 1)]
    assert max(free) - min(free) == pytest.approx(0.2)


def test_negative_corrected_errors_survive():
    # Discordant draws of the full scene at an uncertain prediction: (.5)(-.5) = -.25.
    p, r = np.full((1, 5), 0.5), np.full((1, 5), 1.0)
    low, high = mo.product_contrast_bounds(p, r, ORDER, table([1, 0, 1, 1]))
    assert low[0] == high[0] == -0.25


def test_contrast_refuses_broken_identities_and_missing_predictions():
    with pytest.raises(IntegrityError, match="two independent draws"):
        mo.product_contrast_bounds(P, R, [[0, 0, 1, 2]], table([1, 1, 1]))
    with pytest.raises(IntegrityError, match="cannot share"):
        two = np.repeat(P, 2, axis=0)
        mo.product_contrast_bounds(two, two, [[0, 1, 2, 3], [3, 4, 5, 6]], table([1] * 7))
    with pytest.raises(IntegrityError, match="missing prediction"):
        mo.product_contrast_bounds(P * np.nan, R, ORDER, table([1] * 4))


@pytest.mark.parametrize(
    "positions",
    [
        [[0, 1, 2, 3], [0, 4, 5, 6]],  # same column
        [[0, 1, 2, 3], [4, 0, 5, 6]],  # different columns
        [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 3]],  # rows that are not adjacent
        [[0, 1, 0, 2], [3, 4, 5, 0]],  # a label its first owner legitimately uses twice
    ],
)
def test_an_execution_belongs_to_one_candidate(positions):
    p = np.full((len(positions), 5), 0.5)
    with pytest.raises(IntegrityError, match="cannot share"):
        mo.product_contrast_bounds(p, p, positions, table([1] * 11))


@pytest.mark.parametrize("bad", [-1, 4, 1.5, 1.0, np.nan, True, None])
def test_invalid_positions_are_refused_before_indexing(bad):
    # -1 would silently read the last label and 1.5 would be truncated to another execution.
    t = table([1, 0, 1, 1])
    row = np.array([[0, bad, 2, 3]], dtype=type(bad) if bad is not None else object)
    one = np.ones((4, 5))
    calls = [
        lambda: mo.product_contrast_bounds(P, R, row, t),
        lambda: mo.missingness(t, row),
        lambda: mo.loss_difference_bounds(one, one, row[0], t),
        lambda: mo.switching_gain_interval(row[0, :2], np.array([2, 3]), t),
        lambda: mo.switching_gain_interval(np.array([2, 3]), row[0, :2], t),
        lambda: mo.feasible_successes(row[:, :2], t),
    ]
    for call in calls:
        with pytest.raises(IntegrityError, match="table positions"):
            call()


# --- H3 --------------------------------------------------------------------------------------


def test_loss_difference_averages_repetitions_before_the_shared_label_is_chosen():
    one, zero = np.array([[3.0, -1.0], [0.2, 0.4]]), np.array([[-2.0, 2.0], [0.1, 0.1]])
    low, high = mo.loss_difference_bounds(one, zero, [0, 1], table([M, 1]))
    assert low.tolist() == pytest.approx([0.0, 0.3])  # not (-2 - 1)/2
    assert high.tolist() == pytest.approx([1.0, 0.3])


# --- H4 --------------------------------------------------------------------------------------


def occurrence_level(scores_u, scores_r, tie, sample, gains, k):
    """Reference: explicit copies, sorted one by one, for one completion of the gains."""
    total = 0.0
    for e in range(scores_u.shape[1]):
        for sign, s in ((1, scores_u[:, e]), (-1, scores_r[:, e])):
            ranked = sorted(range(len(sample)), key=lambda j: (-s[sample[j]], tie[sample[j]], j))
            total += sign * sum(gains[sample[j]] for j in ranked[:k])
    return total / (scores_u.shape[1] * len(sample))


def root_labels(y):
    """Labels alternating (alternative, baseline) per root."""
    return np.asarray(y)[0::2] - np.asarray(y)[1::2]


def check_h4(u, r, tie, sample, labels, k):
    n = len(u)
    gain = mo.switching_gain_interval(np.arange(0, 2 * n, 2), np.arange(1, 2 * n, 2), table(labels))
    m = np.bincount(sample, minlength=n)
    low, high = mo.policy_difference_bounds(u, r, tie, gain, k, m)
    values = [occurrence_level(u, r, tie, sample, root_labels(y), k) for y in completions(labels)]
    assert (low[0], high[0]) == pytest.approx((min(values), max(values)), abs=1e-12)
    return low[0], high[0]


def test_copies_with_opposing_weights_share_one_unknown_outcome():
    # Root 0 is drawn twice and its alternative's label is missing. In repetitions 0 and 1 the
    # augmented policy has room for its first copy only; in repetition 2 the risk-only policy
    # takes both copies. Net weights: first copy +1, second copy -1, so root 0 cannot matter.
    u = np.array([[1.0, 1.0, 0.0], [2.0, 2.0, 2.0], [0.0, 0.0, 1.0]])
    r = np.array([[0.0, 0.0, 2.0], [2.0, 2.0, 1.0], [1.0, 1.0, 0.0]])
    tie, sample, labels = np.arange(3), np.array([0, 0, 1, 2]), [M, 0, 1, 0, 1, 1]
    low, high = check_h4(u, r, tie, sample, labels, k=2)
    assert low == high == pytest.approx(1 / 12)  # root 1's gain at net weight +1
    # The historical rule chose the unknown label separately for each copy: a range of +-1.
    copy_weights, gain = np.array([1, -1]), np.array([[0], [1]])
    per_copy = (copy_weights * gain).min(axis=0).sum(), (copy_weights * gain).max(axis=0).sum()
    assert per_copy == (-1, 1)


def test_cutoff_ties_follow_the_shared_order_and_split_copies():
    order = mo.policy_order([0.5, 0.9, 0.5, 0.5], [3, 0, 1, 2])
    assert order.tolist() == [1, 2, 3, 0]
    copies = mo.exact_k_copies(order, [[1, 1, 3, 1], [2, 0, 1, 3]], k=3)
    assert copies.tolist() == [[0, 1, 2, 0], [0, 0, 1, 2]]
    assert copies.sum(axis=1).tolist() == [3, 3]


@pytest.mark.parametrize("seed", range(60))
def test_policy_bounds_match_exhaustive_completion_under_resampling(seed):
    rng = np.random.default_rng(seed)
    n, k = 7, int(rng.integers(1, 6))
    u, r = (rng.integers(0, 3, (n, 5)).astype(float) for _ in range(2))  # many exact ties
    labels = rng.integers(0, 2, 2 * n)
    labels[rng.choice(2 * n, 4, replace=False)] = M
    sample = rng.integers(0, n, n)
    assert len(np.unique(sample)) < n
    check_h4(u, r, rng.permutation(n), sample, labels, k)
    check_h4(u, r, rng.permutation(n), np.arange(n), labels, k)


def test_both_labels_missing_and_identical_policies():
    t = table([M, M, 1, 0])
    low, high = mo.switching_gain_interval([0, 2], [1, 3], t)
    assert (low.tolist(), high.tolist()) == ([-1, 1], [1, 1])
    s = np.array([[0.3], [0.1]])
    assert mo.policy_difference_bounds(s, s, [0, 1], (low, high), 1) == (0.0, 0.0)
    with pytest.raises(IntegrityError, match="two action executions"):
        mo.switching_gain_interval([0, 1], [1, 2], t)


# --- H2b -------------------------------------------------------------------------------------


def h2b_fixture(seed, n=40, repetitions=5, draws=2):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.01, 0.99, (n, repetitions))
    spread = rng.lognormal(0, 1, (n, repetitions))
    labels = (rng.random((n, draws)) < 0.6).astype(int)
    labels.ravel()[rng.choice(n * draws, 6, replace=False)] = M
    return p, spread, labels


def direct_slope(p, spread, y):
    """The frozen statistic written out, residualising by QR of the ridge-augmented basis (the
    Gram matrix is too ill-conditioned for an explicit inverse to serve as a reference)."""
    draws, top, bottom = y.shape[1], 0.0, 0.0
    q, n = y.mean(axis=1), len(y)
    for e in range(p.shape[1]):
        x = mo.spline_basis(p[:, e])
        width = x.shape[1]
        basis, _ = np.linalg.qr(np.vstack([x, np.sqrt(1e-8) * np.eye(width)]))

        def residualise(v, basis=basis, width=width):
            v = np.concatenate([v, np.zeros(width)])
            return (v - basis @ (basis.T @ v))[:n]

        d = residualise(mo.midrank_percentile(spread[:, e]))
        top += d @ residualise((p[:, e] - q) ** 2 - q * (1 - q) / (draws - 1))
        bottom += d @ d
    return top / bottom


@pytest.mark.parametrize("seed", range(4))
def test_slope_bounds_match_exhaustive_completion(seed):
    p, spread, labels = h2b_fixture(seed)
    positions = np.arange(labels.size).reshape(labels.shape)
    successes, missing = mo.feasible_successes(positions, table(labels.ravel()))
    part = mo.PartialSlope.build(p, spread)
    got = mo.partial_slope_bounds(part, p, successes, missing, 2)
    values = [direct_slope(p, spread, y.reshape(labels.shape)) for y in completions(labels.ravel())]
    assert len(values) == 64
    assert (got.lower, got.upper) == pytest.approx((min(values), max(values)), abs=1e-12)


def test_coefficients_are_exact_where_the_ridge_is_not_negligible(monkeypatch):
    # An exaggerated ridge exposes the defect: the residual alone is not the coefficient.
    monkeypatch.setattr(mo, "GRAM_RIDGE", 0.5)
    p, spread, _ = h2b_fixture(9)
    error = np.random.default_rng(1).normal(size=p.shape)
    part = mo.PartialSlope.build(p, spread)
    exact = part.slope(error)
    assert (part.coefficient * error).sum() == pytest.approx(exact, abs=1e-12)
    assert abs((part.residual * error).sum() / part.scale - exact) > 1e-3
    terms = part.root_terms(error, np.repeat(np.arange(20), 2), 20)
    assert terms.sum() == pytest.approx(exact, abs=1e-12)


def test_the_slope_is_pooled_not_a_mean_of_slopes():
    p, spread, labels = h2b_fixture(2)
    y = np.where(labels == M, 1, labels)
    error = mo.corrected_error(p, y.sum(axis=1)[:, None], 2)
    each = [mo.PartialSlope.build(p[:, [e]], spread[:, [e]]).slope(error[:, [e]]) for e in range(5)]
    assert mo.PartialSlope.build(p, spread).slope(error) != pytest.approx(np.mean(each), abs=1e-6)


def test_corrected_error_is_the_product_at_two_draws_and_may_be_negative():
    for a, b in itertools.product((0, 1), repeat=2):
        assert mo.corrected_error(0.3, a + b, 2) == pytest.approx((0.3 - a) * (0.3 - b))
    assert mo.corrected_error(0.5, 1, 2) == -0.25


def test_percentile_is_the_midrank():
    assert mo.midrank_percentile([3.0, 1.0, 3.0, 2.0]).tolist() == [0.875, 0.25, 0.875, 0.5]


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_slope_refuses_nonfinite_inputs(bad):
    # A NaN would take the top disagreement rank and an infinite prediction would be clipped.
    rng = np.random.default_rng(0)
    p, spread = rng.uniform(0.1, 0.9, (40, 5)), rng.lognormal(size=(40, 5))
    part = mo.PartialSlope.build(p, spread)
    broken_p, broken_spread = p.copy(), spread.copy()
    broken_p[3, 1] = broken_spread[3, 1] = bad
    with pytest.raises(IntegrityError, match="finite"):
        mo.PartialSlope.build(p, broken_spread)
    with pytest.raises(IntegrityError, match="finite"):
        mo.PartialSlope.build(broken_p, spread)
    with pytest.raises(IntegrityError, match="finite"):
        mo.partial_slope_bounds(part, broken_p, np.ones(40, int), np.zeros(40, int), 2)
