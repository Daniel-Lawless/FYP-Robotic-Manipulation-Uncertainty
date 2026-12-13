"""Population weighting, certification and inference for the M3.4b formal analyses (R1 to R4).

One PairPopulation supplies the weighting of every controlled quantity (H1c, H2a-c and the
physical-risk certificate): equal distractor-count weight, then equal eligible-root weight,
then equal eligible-action weight.

Completion bounds (missing_outcomes) are exact; everything inferential here is approximate and
conditional on the frozen ensembles. A favourable conclusion must hold at the lower completion
endpoint and a reverse conclusion at the upper one. Two constructions are provided:

- stratified_t, for H1c and H2a-c (and slope_interval for the descriptive H2b). The limits of
  a t interval also depend on its standard error, which is not extreme at the endpoint
  completions, so a bound on the standard error over all completions is added. The interval
  then contains the complete-data interval of every completion.
- bootstrap_endpoint, for H3 and H4. Replicate by replicate the bounds enclose every
  completion, so percentile limits need no correction.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from robot_uncertainty.analysis.missing_outcomes import (
    MISSING,
    Missingness,
    OutcomeTable,
    PartialSlope,
    checked_positions,
    corrected_error,
    partial_slope_bounds,
)

CERTIFICATE_ALPHA = 0.05
RISK_THRESHOLD = 0.01
MAX_UNDEFINED = 0.01  # draft section 12.6
ROUNDING = 1e-12  # relative spread of replicates that rounding alone can produce


# --- the controlled population ---------------------------------------------------------------


@dataclass(frozen=True)
class PairPopulation:
    """Eligible candidates (root, action) grouped by root, roots grouped by distractor count."""

    roots: tuple[str, ...]
    root: np.ndarray  # root index per candidate
    stratum: np.ndarray  # stratum index per root
    counts: tuple[int, ...]  # distractor count of each stratum

    @classmethod
    def build(cls, root_ids: Sequence[str], counts: Sequence[int], strata: Sequence[int]):
        """One entry per eligible candidate. Roots without an eligible action are absent, so
        denominators are eligible roots and never the planned quota."""
        names, root = np.unique(np.asarray(root_ids, dtype=str), return_inverse=True)
        counts = np.asarray(counts)
        of_root = np.full(len(names), -1)
        of_root[root] = counts
        if np.any(of_root[root] != counts):
            raise ValueError("a root has one distractor count")
        strata = tuple(int(s) for s in strata)
        if not set(of_root.tolist()) <= set(strata):
            raise ValueError("a candidate lies outside the declared strata")
        if np.bincount(root, minlength=len(names)).max(initial=0) > 2:
            raise ValueError("a root has at most two eligible actions")
        stratum = np.array([strata.index(int(c)) for c in of_root], dtype=np.int64)
        return cls(tuple(names.tolist()), root, stratum, strata)

    @property
    def eligible_roots(self) -> np.ndarray:
        return np.bincount(self.stratum, minlength=len(self.counts))

    def root_means(self, candidate_values) -> np.ndarray:
        values = np.asarray(candidate_values, dtype=np.float64)
        if values.shape != self.root.shape:
            raise ValueError("one value per eligible candidate")
        n = len(self.roots)
        return np.bincount(self.root, values, minlength=n) / np.bincount(self.root, minlength=n)

    def standardise(self, root_values) -> float:
        """Equal weight per distractor count of the mean over its eligible roots."""
        sums = np.bincount(self.stratum, root_values, minlength=len(self.counts))
        return float((sums / self.eligible_roots).mean())


def superiority(delta_u, tau: float = 1e-3) -> np.ndarray:
    """H1c contribution per candidate: P(dU > tau) + P(|dU| <= tau)/2 over repetitions."""
    d = np.asarray(delta_u, dtype=np.float64)
    if not np.isfinite(d).all():
        raise ValueError("disagreement changes must be finite")
    return ((d > tau) + 0.5 * (np.abs(d) <= tau)).mean(axis=1)


# --- the physical-risk certificate -----------------------------------------------------------


@dataclass(frozen=True)
class Certificate:
    """Upper bound on the standardised average absolute risk difference |q - q'|, at confidence
    1 - alpha. Separate physical evidence: it is not part of the multiplicity-controlled
    claims, and it shows neither per-scene invariance nor identical trajectories."""

    counts: tuple[int, ...]
    eligible_roots: tuple[int, ...]
    discordant_roots: tuple[int, ...]  # observed discordance or any unresolved label
    unresolved_roots: tuple[int, ...]
    stratum_bounds: tuple[float, ...]
    bound: float
    alpha: float
    missing: Missingness
    certified: bool


def discordance_certificate(
    population: PairPopulation,
    positions,
    table: OutcomeTable,
    missing: Missingness,
    alpha: float = CERTIFICATE_ALPHA,
    threshold: float = RISK_THRESHOLD,
) -> Certificate:
    """Clopper-Pearson on "any discordant pair in the root", Bonferroni over counts.

    positions is (candidates, 4) as in product_contrast_bounds. A root is one Bernoulli unit
    whatever the dependence between its actions and draws. A root with any unresolved label
    counts as discordant and stays in the denominator.
    """
    from scipy.stats import beta

    y = table.y[checked_positions(positions, table)]
    if y.shape != (len(population.root), 4):
        raise ValueError("four labels per eligible candidate")
    unresolved = (y == MISSING).any(axis=1)
    discordant = unresolved | (y[:, 0] != y[:, 2]) | (y[:, 1] != y[:, 3])
    n, strata = len(population.roots), len(population.counts)
    per_root = np.bincount(population.root, discordant, minlength=n) > 0
    open_root = np.bincount(population.root, unresolved, minlength=n) > 0
    k = np.bincount(population.stratum, per_root, minlength=strata).astype(int)
    u = np.bincount(population.stratum, open_root, minlength=strata).astype(int)
    g = population.eligible_roots
    bounds = [
        1.0 if ki == gi else float(beta.ppf(1 - alpha / strata, ki + 1, gi - ki))
        for ki, gi in zip(k.tolist(), g.tolist(), strict=True)
    ]
    bound = float(np.mean(bounds))
    return Certificate(
        population.counts,
        tuple(g.tolist()),
        tuple(k.tolist()),
        tuple(u.tolist()),
        tuple(bounds),
        bound,
        alpha,
        missing,
        bool(bound <= threshold and missing.within_cap and g.min() > 0),
    )


# --- endpoints and the familywise decision ---------------------------------------------------


@dataclass(frozen=True)
class Endpoint:
    """Evidence about one effect. estimate is its completion range and limits its confidence
    limits, both on the effect's own scale (not as distances from the null value). p_favourable
    is the two-sided p-value at the lower completion endpoint and p_reverse at the upper one;
    reasons lists what makes the inference unsupported (then no p-value is used)."""

    name: str
    estimate: tuple[float, float]
    p_favourable: float
    p_reverse: float
    limits: dict[float, tuple[float, float]]
    reasons: tuple[str, ...] = ()

    @property
    def p(self) -> float:
        return 1.0 if self.reasons else min(1.0, self.p_favourable, self.p_reverse)


def _cap_reason(missing: Missingness | None) -> tuple[str, ...]:
    if missing is None or missing.within_cap:
        return ()
    return (f"missingness cap exceeded: {missing.missing} of {missing.planned} executions",)


def _checked_bounds(lower, upper) -> tuple[np.ndarray, np.ndarray]:
    lower, upper = np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64)
    if lower.shape != upper.shape:
        raise ValueError("completion bounds must have the same shape")
    if not (np.isfinite(lower).all() and np.isfinite(upper).all()):
        raise ValueError("completion bounds must be finite")
    if np.any(lower > upper):
        raise ValueError("completion bounds are reversed: lower above upper")
    return lower, upper


def stratified_t(
    name: str,
    population: PairPopulation,
    lower,
    upper,
    alphas: Sequence[float],
    null: float = 0.0,
    missing: Missingness | None = None,
) -> Endpoint:
    """Root-clustered, count-standardised mean with completion bounds lower <= upper per
    candidate (equal where nothing is missing). Degrees of freedom: smallest stratum minus 1.

    Any completion is lower + d with 0 <= d <= width. The standard error is a seminorm, so
    it is at most se(lower) + se(d), and se(d) is bounded over the box; likewise from upper.

    If either end has no variation between roots the endpoint is inconclusive: variation that
    exists only because other labels might be missing differently is not evidence.
    """
    from scipy.stats import t

    low, high = (population.root_means(v) for v in _checked_bounds(lower, upper))
    n = population.eligible_roots
    reasons = _cap_reason(missing)
    if n.min() < 2:
        return Endpoint(name, (np.nan, np.nan), 1.0, 1.0, {}, (*reasons, "too few eligible roots"))
    strata = len(n)

    def se(values):
        mean = np.bincount(population.stratum, values, minlength=strata) / n
        square = np.bincount(
            population.stratum, (values - mean[population.stratum]) ** 2, minlength=strata
        )
        # A rounded mean differs from an exactly constant stratum; its variance is zero.
        least, most = np.full(strata, np.inf), np.full(strata, -np.inf)
        np.minimum.at(least, population.stratum, values)
        np.maximum.at(most, population.stratum, values)
        square[least == most] = 0.0
        return float(np.sqrt((square / (n * (n - 1))).sum()) / strata)

    width = np.bincount(population.stratum, (high - low) ** 2, minlength=strata)
    extra = float(np.sqrt((width / (n * (n - 1))).sum()) / strata)
    ends = population.standardise(low), population.standardise(high)
    spread = se(low), se(high)
    if min(spread) == 0:
        return Endpoint(name, ends, 1.0, 1.0, {}, (*reasons, "no variation between roots"))
    errors = spread[0] + extra, spread[1] + extra
    df = int(n.min()) - 1
    limits = {}
    for alpha in alphas:
        c = float(t.ppf(1 - alpha / 2, df))
        limits[alpha] = (ends[0] - c * errors[0], ends[1] + c * errors[1])
    return Endpoint(
        name,
        ends,
        float(min(1.0, 2 * t.sf((ends[0] - null) / errors[0], df))),
        float(min(1.0, 2 * t.cdf((ends[1] - null) / errors[1], df))),
        limits,
        reasons,
    )


def stratified_multiplicities(stratum, replicates: int, rng: np.random.Generator) -> np.ndarray:
    """(replicates, roots) bootstrap counts, resampling roots within each stratum. H3 and H4
    use the same counts."""
    stratum = np.asarray(stratum)
    counts = np.zeros((replicates, len(stratum)), dtype=np.int16)
    for s in np.unique(stratum):
        members = np.flatnonzero(stratum == s)
        counts[:, members] = rng.multinomial(
            len(members), np.full(len(members), 1 / len(members)), size=replicates
        )
    return counts


def bootstrap_endpoint(
    name: str,
    estimate: tuple[float, float],
    lower,
    upper,
    alphas: Sequence[float],
    missing: Missingness | None = None,
) -> Endpoint:
    """Two-sided percentile-bootstrap evidence from paired replicate bounds (null value zero).

    With complete data this is the draft's section 13.4 p-value. Undefined (NaN) replicates are
    dropped and disclosed by the caller; more than 1 % makes the inference inconclusive, as
    does either completion's resampling distribution having no variation beyond rounding (for
    example identical policies), whatever the other one does.
    """
    _checked_bounds(*estimate)
    lower, upper = np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64)
    if lower.ndim != 1 or lower.shape != upper.shape:
        raise ValueError("completion bounds must be one pair per replicate")
    if np.isinf(lower).any() or np.isinf(upper).any():
        raise ValueError("completion bounds must be finite, or NaN where undefined")
    defined = ~(np.isnan(lower) | np.isnan(upper))
    reasons = list(_cap_reason(missing))
    if (~defined).mean() > MAX_UNDEFINED:
        reasons.append(f"{int((~defined).sum())} of {len(defined)} replicates undefined")
    low, high = _checked_bounds(lower[defined], upper[defined])
    if len(low) == 0 or any(np.ptp(v) <= ROUNDING * np.abs(v).max() for v in (low, high)):
        reasons.append("degenerate resampling distribution")
        return Endpoint(name, estimate, 1.0, 1.0, {}, tuple(reasons))
    b = len(low)
    return Endpoint(
        name,
        estimate,
        float(min(1.0, 2 * (1 + (low <= 0).sum()) / (b + 1))),
        float(min(1.0, 2 * (1 + (high >= 0).sum()) / (b + 1))),
        {a: (float(np.quantile(low, a / 2)), float(np.quantile(high, 1 - a / 2))) for a in alphas},
        tuple(reasons),
    )


def holm(endpoints: Sequence[Endpoint], alpha: float) -> dict[str, str]:
    """Two-sided Holm within one family: favourable, reverse, not rejected or inconclusive.

    An unsupported endpoint keeps its place in the family with p = 1, so it never relaxes the
    threshold of the others.
    """
    decisions = {}
    open_ = True
    for i, e in enumerate(sorted(endpoints, key=lambda e: e.p)):
        open_ = open_ and not e.reasons and e.p <= alpha / (len(endpoints) - i)
        if e.reasons:
            decisions[e.name] = "inconclusive"
        elif open_:
            decisions[e.name] = "favourable" if e.p_favourable <= e.p_reverse else "reverse"
        else:
            decisions[e.name] = "not rejected"
    return {e.name: decisions[e.name] for e in endpoints}


# --- H2b (descriptive) -----------------------------------------------------------------------


def slope_interval(
    p, disagreement, successes, missing_labels, draws: int, root, alpha: float = 0.05
) -> dict:
    """Descriptive H2b: the pooled partial slope's exact completion range and an approximate
    studentised root-clustered interval that contains every completion's own interval.

    Approximate: the standard error uses the numerator's dispersion only and ignores the
    estimation of the denominator, the ranks and the spline; synthetic coverage was 0.921 to
    0.960. Not a test, and not the mean of repetition-specific slopes (see PartialSlope).
    """
    from scipy.stats import t

    p, root = np.asarray(p, dtype=np.float64), np.asarray(root, dtype=np.int64)
    successes, missing_labels = np.asarray(successes), np.asarray(missing_labels)
    roots = int(root.max()) + 1
    part = PartialSlope.build(p, disagreement)
    ends = partial_slope_bounds(part, p, successes, missing_labels, draws)

    def se(terms):
        return float(np.std(terms, ddof=1) * np.sqrt(roots))

    def error(k):
        return corrected_error(p, k[:, None], draws)

    # Bound the standard error over completions, starting from each endpoint. Changing one
    # candidate moves mostly its own root's term: those parts are orthogonal between roots and
    # add in squares; the small remainder elsewhere adds by the triangle inequality.
    out = []
    for k in (ends.successes_lower, ends.successes_upper):
        base, own, rest = error(k), np.zeros(roots), 0.0
        for i in np.flatnonzero(missing_labels):
            local, spill = [], []
            for count in range(successes[i], successes[i] + missing_labels[i] + 1):
                change = np.zeros_like(p)
                change[i] = corrected_error(p[i], count, draws) - base[i]
                terms = part.root_terms(change, root, roots)
                local.append(abs(terms[root[i]]))
                terms[root[i]] = 0.0
                spill.append(se(terms))
            own[root[i]] += max(local)
            rest += max(spill)
        local_se = float(np.sqrt((own**2).sum() * roots / (roots - 1)))
        out.append(se(part.root_terms(base, root, roots)) + local_se + rest)
    c = float(t.ppf(1 - alpha / 2, roots - 1))
    return {
        "slope": (ends.lower, ends.upper),
        "interval": (ends.lower - c * out[0], ends.upper + c * out[1]),
        "level": 1 - alpha,
        "roots": roots,
    }
