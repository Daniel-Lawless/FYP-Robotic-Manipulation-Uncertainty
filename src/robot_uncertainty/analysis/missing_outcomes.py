"""Completion bounds for formal analyses with missing physical outcomes (M3.4b, amendments R3, R4).

A missing label stays unknown: it is never scored as a physical failure. Every bound here is
the exact minimum and maximum of a statistic over all assignments of the missing labels to
{0, 1}, conditional on the retained labels and the frozen predictions. That is a finite-sample
fact and says nothing about sampling; confidence limits are formal_inference's job.

Labels live once, in an OutcomeTable keyed by scientific execution identity. Analyses refer to
them by position, so one unknown outcome has one value across ensemble repetitions, bootstrap
copies and every other place it is used, and missingness counts executions, not references.
Reproducibility repeats are not scientific executions and do not belong in a table.

Ensemble predictions are (units, repetitions) arrays throughout. Successor to
src/70_missing_outcome_verification.py of the M3.4b Ultrareview, which is kept unchanged.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np

from robot_uncertainty.dataset.files import IntegrityError

MISSING = -1
BLOCK = 500  # bootstrap replicates handled at once
CAP = (1, 200)  # 0.5 %, as an exact ratio: the boundary itself is accepted

# All assignments of (Y1, Y2, Y1 reduced, Y2 reduced).
COMPLETIONS = np.array(list(np.ndindex(2, 2, 2, 2)), dtype=np.int8)


# --- labels and missingness ------------------------------------------------------------------


@dataclass(frozen=True)
class OutcomeTable:
    """One binary label, or MISSING, per planned scientific execution identity."""

    ids: tuple[str, ...]
    y: np.ndarray

    @classmethod
    def build(cls, planned: Iterable[str], observed: Mapping[str, int | None]) -> OutcomeTable:
        """planned may name an execution repeatedly (shared by analyses). A planned execution
        that is absent from observed, or None there, is unresolved."""
        ids = tuple(dict.fromkeys(planned))
        extra = set(observed) - set(ids)
        if extra:
            raise IntegrityError(f"outcomes for unplanned executions: {sorted(extra)[:3]}")
        y = np.full(len(ids), MISSING, dtype=np.int8)
        for i, name in enumerate(ids):
            value = observed.get(name)
            if value is None:
                continue
            if value not in (0, 1):
                raise IntegrityError(f"{name}: outcome {value!r} is not 0, 1 or unresolved")
            y[i] = int(value)
        return cls(ids, y)

    def positions(self, names) -> np.ndarray:
        """Table positions of an array of execution identities (same shape)."""
        index = {name: i for i, name in enumerate(self.ids)}
        names = np.asarray(names, dtype=object)
        unknown = [n for n in names.ravel() if n not in index]
        if unknown:
            raise IntegrityError(f"executions outside the planned inventory: {unknown[:3]}")
        return np.array([index[n] for n in names.ravel()], dtype=np.int64).reshape(names.shape)


def checked_positions(positions, table: OutcomeTable) -> np.ndarray:
    """positions as integers inside the table. Anything else would index silently: -1 reads the
    last execution, a fraction is truncated to another one and a boolean array is a mask."""
    positions = np.asarray(positions)
    if positions.dtype.kind not in "iu":
        raise IntegrityError(f"table positions must be integers, not {positions.dtype}")
    if np.any((positions < 0) | (positions >= len(table.y))):
        raise IntegrityError(f"table positions must lie in [0, {len(table.y)})")
    return positions.astype(np.int64)


@dataclass(frozen=True)
class Missingness:
    """Unique scientific executions required by one prespecified analysis population."""

    planned: int
    missing: int

    @property
    def within_cap(self) -> bool:
        return self.planned > 0 and self.missing * CAP[1] <= self.planned * CAP[0]


def missingness(table: OutcomeTable, positions) -> Missingness:
    """Apply once per analysis population, with that population's positions."""
    unique = np.unique(checked_positions(positions, table))
    return Missingness(len(unique), int((table.y[unique] == MISSING).sum()))


# --- H2a-c: the two-draw product contrast ----------------------------------------------------


def product_contrast_bounds(p_full, p_reduced, positions, table) -> tuple[np.ndarray, np.ndarray]:
    """Per candidate (lower, upper) of the repetition-averaged
    T = (p - Y1)(p - Y2) - (p' - Y1')(p' - Y2'), over the completions of its missing labels.

    positions is (candidates, 4) in the order Y1, Y2, Y1', Y2' (primes: the reduced scene). The
    same completion is used for all repetitions, which are averaged before the minimum and
    maximum. Negative values are legitimate corrected-error estimates and are kept.
    """
    p, r = np.asarray(p_full, dtype=np.float64), np.asarray(p_reduced, dtype=np.float64)
    positions = checked_positions(positions, table)
    if p.ndim != 2 or p.shape != r.shape or positions.shape != (len(p), 4):
        raise ValueError("predictions must be (candidates, repetitions) and positions (.., 4)")
    if not (np.isfinite(p).all() and np.isfinite(r).all()):
        raise IntegrityError("a missing prediction is an integrity failure, not a missing label")
    if np.any(positions[:, 0] == positions[:, 1]) or np.any(positions[:, 2] == positions[:, 3]):
        raise IntegrityError("the product needs two independent draws of each scene")
    # Record one claimant per execution, then compare every use with it: whichever claimant was
    # recorded, a second candidate using the same execution disagrees.
    candidate = np.broadcast_to(np.arange(len(p))[:, None], positions.shape)
    owner = np.full(len(table.y), -1)
    owner[positions] = candidate
    if np.any(owner[positions] != candidate):
        raise IntegrityError("candidates execute separately; they cannot share a label")

    y = table.y[positions]
    lower, upper = np.full(len(p), np.inf), np.full(len(p), -np.inf)
    for completion in COMPLETIONS:
        # An execution named twice by one candidate must take one value in both places.
        conflict = (positions[:, :, None] == positions[:, None, :]) & (
            completion[:, None] != completion[None, :]
        )
        feasible = ((y == MISSING) | (y == completion)).all(axis=1) & ~conflict.any(axis=(1, 2))
        y1, y2, r1, r2 = completion.astype(np.float64)
        value = ((p - y1) * (p - y2) - (r - r1) * (r - r2)).mean(axis=1)
        lower = np.where(feasible, np.minimum(lower, value), lower)
        upper = np.where(feasible, np.maximum(upper, value), upper)
    return lower, upper


# --- H3: paired loss differences -------------------------------------------------------------


def loss_difference_bounds(if_success, if_failure, positions, table):
    """Per candidate (lower, upper) of the repetition-averaged paired loss difference, given its
    value under each label. Repetitions are averaged first: they share the label."""
    one = np.asarray(if_success, dtype=np.float64).mean(axis=1)
    zero = np.asarray(if_failure, dtype=np.float64).mean(axis=1)
    if not (np.isfinite(one).all() and np.isfinite(zero).all()):
        raise IntegrityError("loss differences must be finite")
    y = table.y[checked_positions(positions, table)]
    known = np.where(y == 1, one, zero)
    missing = y == MISSING
    return (
        np.where(missing, np.minimum(one, zero), known),
        np.where(missing, np.maximum(one, zero), known),
    )


# --- H4: exact-k policies --------------------------------------------------------------------


def switching_gain_interval(alternative, baseline, table) -> tuple[np.ndarray, np.ndarray]:
    """Per root the feasible integer range of D = Y_alternative - Y_baseline."""
    alternative = checked_positions(alternative, table)
    baseline = checked_positions(baseline, table)
    if len(np.unique(np.concatenate([alternative, baseline]))) != 2 * len(alternative):
        raise IntegrityError("every root needs its own two action executions")
    a, b = table.y[alternative].astype(np.int64), table.y[baseline].astype(np.int64)
    low = np.where(a == MISSING, 0, a) - np.where(b == MISSING, 1, b)
    high = np.where(a == MISSING, 1, a) - np.where(b == MISSING, 0, b)
    return low, high


def policy_order(scores, tie_rank) -> np.ndarray:
    """Roots by decreasing score; exact ties follow the shared outcome-blind tie_rank."""
    scores, tie_rank = np.asarray(scores, dtype=np.float64), np.asarray(tie_rank)
    if not np.isfinite(scores).all():
        raise IntegrityError("policy scores must be finite")
    if len(np.unique(tie_rank)) != len(tie_rank):
        raise IntegrityError("tie ranks must be distinct")
    return np.lexsort((tie_rank, -scores))


def exact_k_copies(order, multiplicity, k: int) -> np.ndarray:
    """How many copies of each original root an exact-k policy switches in each resample.

    multiplicity is (replicates, roots). Copies of a root are adjacent in the ranking (equal
    score and tie rank), so filling k places in order gives the occurrence-level allocation
    already summed by root; a root straddling the cutoff contributes only the copies needed.
    """
    m = np.atleast_2d(np.asarray(multiplicity, dtype=np.int64))[:, order]
    if np.any(m.sum(axis=1) < k):
        raise ValueError("fewer roots than interventions")
    before = np.cumsum(m, axis=1) - m
    copies = np.empty_like(m)
    copies[:, order] = np.clip(k - before, 0, m)
    return copies


def policy_difference_bounds(augmented, risk_only, tie_rank, gain, k: int, multiplicity=None):
    """(lower, upper) per resample of the exact-k policy difference, averaged over repetitions.

    augmented and risk_only are (roots, repetitions) scores; gain is switching_gain_interval's
    result. The signed weight of a root is summed over every copy and repetition before its
    gain interval is applied, once, so an unknown outcome has one value everywhere. Integer
    until the final division, so a zero difference is exactly zero. Without multiplicity: the
    original sample (one replicate).
    """
    augmented, risk_only = np.asarray(augmented), np.asarray(risk_only)
    low, high = (np.asarray(g, dtype=np.int64) for g in gain)
    n, repetitions = augmented.shape
    if risk_only.shape != augmented.shape or low.shape != (n,) or high.shape != (n,):
        raise ValueError("scores and gains must describe the same roots")
    m = np.ones((1, n), dtype=np.int64) if multiplicity is None else np.atleast_2d(multiplicity)
    orders = [
        (sign, policy_order(scores[:, e], tie_rank))
        for e in range(repetitions)
        for sign, scores in ((1, augmented), (-1, risk_only))
    ]
    lower, upper = np.empty(len(m)), np.empty(len(m))
    for start in range(0, len(m), BLOCK):  # bounded memory; the result does not depend on it
        rows = slice(start, start + BLOCK)
        weight = sum(sign * exact_k_copies(order, m[rows], k) for sign, order in orders)
        scale = repetitions * m[rows].sum(axis=1)
        lower[rows] = np.minimum(weight * low, weight * high).sum(axis=1) / scale
        upper[rows] = np.maximum(weight * low, weight * high).sum(axis=1) / scale
    return lower, upper


# --- H2b: the pooled partial slope (descriptive) ---------------------------------------------

KNOTS = np.array([-8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 8], dtype=np.float64)
LOGIT_CLIP, GRAM_RIDGE, PROBABILITY_FLOOR = 12.0, 1e-8, 1e-12


def spline_basis(p) -> np.ndarray:
    """final/H2B_FROZEN_SPEC.md: intercept, x and (x - knot)+ for x = clipped logit(p)."""
    p = np.clip(np.asarray(p, dtype=np.float64), PROBABILITY_FLOOR, 1 - PROBABILITY_FLOOR)
    x = np.clip(np.log(p) - np.log1p(-p), -LOGIT_CLIP, LOGIT_CLIP)
    return np.column_stack([np.ones_like(x), x, np.maximum(x[:, None] - KNOTS, 0.0)])


def midrank_percentile(v) -> np.ndarray:
    """Mid-rank divided by n; exact float ties share a rank."""
    _, inverse, counts = np.unique(np.asarray(v), return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inverse] / len(inverse)


def corrected_error(p, successes, draws: int) -> np.ndarray:
    """(p - qhat)^2 - qhat(1 - qhat)/(draws - 1): unbiased for (p - q)^2, possibly negative."""
    q = np.asarray(successes, dtype=np.float64) / draws
    return (p - q) ** 2 - q * (1 - q) / (draws - 1)


@dataclass(frozen=True)
class PartialSlope:
    """The outcome-free part of the frozen H2b statistic.

    With R_e = I - X(X'X + ridge I)^-1 X' for repetition e and D_e the disagreement percentile,

        slope = sum_e (R_e D_e)'(R_e E_e) / sum_e |R_e D_e|^2 = sum_e c_e' E_e,

    c_e = R_e'R_e D_e / sum_e |R_e D_e|^2. The ridge makes R_e symmetric but not idempotent, so
    R_e D_e alone is not the coefficient. This is a pooled slope: repetitions with more
    residual disagreement weigh more. It is not the mean of five repetition-specific slopes.
    """

    basis: tuple[np.ndarray, ...]
    gram: tuple[np.ndarray, ...]
    residual: np.ndarray  # R_e D_e, (candidates, repetitions)
    coefficient: np.ndarray  # c_e, (candidates, repetitions)
    scale: float  # sum_e |R_e D_e|^2

    @classmethod
    def build(cls, p, disagreement) -> PartialSlope:
        p = np.asarray(p, dtype=np.float64)
        disagreement = np.asarray(disagreement, dtype=np.float64)
        if p.ndim != 2 or p.shape != disagreement.shape:
            raise ValueError("predictions and disagreement must be (candidates, repetitions)")
        if not (np.isfinite(p).all() and np.isfinite(disagreement).all()):
            raise IntegrityError("predictions and disagreement must be finite")
        basis, gram = [], []
        for column in p.T:
            x = spline_basis(column)
            basis.append(x)
            gram.append(x.T @ x + GRAM_RIDGE * np.eye(x.shape[1]))
        part = cls(tuple(basis), tuple(gram), np.empty(0), np.empty(0), 0.0)
        ranks = np.column_stack([midrank_percentile(v) for v in disagreement.T])
        residual = part.residualise(ranks)
        scale = float((residual**2).sum())
        if scale <= 1e-12:
            raise ValueError("no residual disagreement variation: the slope is undefined")
        return cls(part.basis, part.gram, residual, part.residualise(residual) / scale, scale)

    def residualise(self, v) -> np.ndarray:
        """R_e applied to column e."""
        columns = zip(self.basis, self.gram, np.asarray(v, dtype=np.float64).T, strict=True)
        return np.column_stack([c - x @ np.linalg.solve(a, x.T @ c) for x, a, c in columns])

    def slope(self, error) -> float:
        return float((self.residual * self.residualise(error)).sum() / self.scale)

    def root_terms(self, error, root, roots: int) -> np.ndarray:
        """Per-root numerator contributions over the scale; they sum to the slope."""
        terms = (self.residual * self.residualise(error)).sum(axis=1) / self.scale
        return np.bincount(root, terms, minlength=roots)


@dataclass(frozen=True)
class SlopeCompletions:
    """Success counts attaining the smallest and largest slope, and those slopes."""

    successes_lower: np.ndarray
    successes_upper: np.ndarray
    lower: float
    upper: float


def feasible_successes(positions, table) -> tuple[np.ndarray, np.ndarray]:
    """(observed successes, missing labels) per candidate from its (candidates, draws) labels."""
    positions = checked_positions(positions, table)
    if len(np.unique(positions)) != positions.size:
        raise IntegrityError("every draw of every candidate is its own execution")
    y = table.y[positions]
    return (y == 1).sum(axis=1), (y == MISSING).sum(axis=1)


def partial_slope_bounds(part: PartialSlope, p, successes, missing, draws: int):
    """Exact slope range: the slope is additive over candidates given the outcome-free
    coefficients, so each candidate's feasible success counts are enumerated separately."""
    p = np.asarray(p, dtype=np.float64)
    if not np.isfinite(p).all():
        raise IntegrityError("predictions must be finite")
    low, high = np.array(successes), np.array(successes)
    for i in np.flatnonzero(missing):
        counts = np.arange(successes[i], successes[i] + missing[i] + 1)
        values = corrected_error(p[i], counts[:, None], draws) @ part.coefficient[i]
        low[i], high[i] = counts[values.argmin()], counts[values.argmax()]
    ends = [part.slope(corrected_error(p, k[:, None], draws)) for k in (low, high)]
    return SlopeCompletions(low, high, *ends)
