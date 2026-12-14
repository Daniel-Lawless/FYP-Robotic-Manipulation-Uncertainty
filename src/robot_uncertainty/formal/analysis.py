"""The confirmatory analyses (protocol sections 18 to 23 and 25 to 27) on frozen inputs.

This module only assembles inputs, in the positions the accepted modules
(analysis.missing_outcomes, analysis.formal_inference) define, and applies the decision rules.
Every physical label is read through one OutcomeTable by scientific execution identity, and
every prediction by (scene, slot).
"""

from __future__ import annotations

import dataclasses
import hashlib
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from robot_uncertainty.analysis import formal_inference as fi
from robot_uncertainty.analysis import missing_outcomes as mo
from robot_uncertainty.dataset.files import IntegrityError
from robot_uncertainty.formal import calibration, config
from robot_uncertainty.formal.calibration import ALTERNATIVE, BASELINE

A = config.ANALYSIS
COMPARATORS = ("risk_only", "augmented")
TAU, MINIMUM_ROOTS = A["superiority_indifference"], A["minimum_informative_roots"]


def alphas(endpoint: str) -> tuple[float, float]:
    """The endpoint's simultaneous level, then the ordinary 95 % level."""
    family = A["endpoints"][endpoint][0]
    return A["families"][family]["simultaneous"], A["precision_level"]


# --- inputs -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Controlled:
    """Eligible (full, reduced) candidates of the declared original counts."""

    population: fi.PairPopulation
    parents: tuple[str, ...]
    slots: tuple[int, ...]
    counts: np.ndarray
    full: np.ndarray  # prediction rows
    reduced: np.ndarray
    positions: np.ndarray  # (candidates, 4): full r0, full r1, reduced r0, reduced r1


@dataclass(frozen=True)
class Representative:
    """Representative parents of the declared counts in canonical order (ascending count, plan
    order), each with its baseline and alternative action."""

    roots: tuple[str, ...]
    counts: np.ndarray
    rows: np.ndarray  # (roots, 2) prediction rows, baseline first
    first: np.ndarray  # (roots, 2) table positions of the first draw
    second: np.ndarray | None  # of the second draw, for the OOD counts


@dataclass(frozen=True)
class Inputs:
    """Everything the analyses may read, bound to one plan."""

    plan: dict
    predictions: object
    package: calibration.Package
    evidence: object
    table: mo.OutcomeTable

    @classmethod
    def bind(cls, loaded, predictions, package, evidence) -> Inputs:
        identity = loaded.plan["plan_identity"]
        if predictions.meta["bindings"]["plan_identity"] != identity:
            raise IntegrityError("the predictions are of another plan")
        if package.content["bindings"]["plan_identity"] != identity:
            raise IntegrityError("the calibration package is of another plan")
        bound = evidence.bindings["R"]["formal"]["prerequisite"]
        if bound["sha256"] != package.sha256:
            raise IntegrityError("the representative run was bound to another calibration package")
        if package.content["bindings"].get("model") != predictions.meta["model"]:
            raise IntegrityError("calibration and evaluation used different predictors")
        return cls(loaded.plan, predictions, package, evidence, evidence.table)

    @cached_property
    def execution(self) -> dict:
        return self.evidence.by_position()

    def positions(self, keys) -> np.ndarray:
        """Table positions of (scene, slot, rollout) keys; an unplanned one is refused."""
        absent = [k for k in keys if k not in self.execution]
        if absent:
            raise IntegrityError(f"executions outside the plan: {absent[:3]}")
        return self.table.positions([self.execution[k] for k in keys])

    def controlled(self, counts: tuple[int, ...]) -> Controlled:
        pairs = [c for c in self.plan["controlled"] if c["parent_count"] in counts]
        parents = [c["parent_root_id"] for c in pairs]
        of = [c["parent_count"] for c in pairs]
        keys = [
            (scene, c["slot"], j)
            for c in pairs
            for scene in (c["parent_root_id"], c["scene_id"])
            for j in (0, 1)
        ]
        return Controlled(
            fi.PairPopulation.build(parents, np.array(of, dtype=np.int64), counts),
            tuple(parents),
            tuple(c["slot"] for c in pairs),
            np.array(of, dtype=np.int64),
            self.predictions.rows([(c["parent_root_id"], c["slot"]) for c in pairs]),
            self.predictions.rows([(c["scene_id"], c["slot"]) for c in pairs]),
            self.positions(keys).reshape(len(pairs), 4),
        )

    def representative(self, counts: tuple[int, ...]) -> Representative:
        roots = sorted(
            (
                r
                for r in self.plan["roots"]
                if r["role"] == "representative" and r["count"] in counts
            ),
            key=lambda r: r["count"],
        )
        names = [r["root_id"] for r in roots]
        _, rows = calibration.paired_rows(self.predictions, names)
        slot = self.predictions.arrays["slot"]
        keys = [(n, int(slot[i])) for n, pair in zip(names, rows, strict=True) for i in pair]
        two = all(c in config.OOD_COUNTS for c in counts)
        return Representative(
            tuple(names),
            np.array([r["count"] for r in roots], dtype=np.int64),
            rows,
            self.positions([(*k, 0) for k in keys]).reshape(-1, 2),
            self.positions([(*k, 1) for k in keys]).reshape(-1, 2) if two else None,
        )

    def prediction(self, name: str, rows: np.ndarray) -> np.ndarray:
        """A per-repetition quantity at rows: (..., repetitions)."""
        return self.predictions.arrays[name][rows]

    def calibrated(self, strategy, purpose, comparator, rows) -> np.ndarray:
        """Deployed failure probabilities, (roots, 2, repetitions). comparator "raw" is the
        clipped ensemble probability; "geometric" the reference, for every repetition."""
        if comparator == "raw":
            return calibration.clip_probability(np.exp(self.prediction("log_failure", rows)))
        if comparator == "geometric":
            f = 1.0 - self.predictions.arrays["p_geometric"][rows]
            return np.repeat(f[..., None], config.REPETITIONS, axis=-1)
        arrays = [
            np.moveaxis(self.prediction(k, rows), -1, 1)
            for k in ("log_success", "log_failure", "u_epi")
        ]
        return np.moveaxis(self.package.failure(strategy, purpose, comparator, *arrays), 1, -1)

    def scores(self, strategy, comparator, rows) -> np.ndarray:
        """Predicted switching gain, (roots, repetitions)."""
        f = self.calibrated(strategy, "intervention", comparator, rows)
        return calibration.switching_score(f)

    def labels(self, positions) -> np.ndarray:
        """Outcomes as floats, NaN where unresolved (descriptive summaries only)."""
        y = self.table.y[positions].astype(np.float64)
        return np.where(y == mo.MISSING, np.nan, y)


def tie_hashes(study: str, names, purpose: str = "policy-tie") -> list[int]:
    return [config.select_hash(config.SEEDS["ties"], purpose, study, n) for n in names]


def tie_ranks(study: str, names, purpose: str = "policy-tie") -> np.ndarray:
    """Outcome-blind rank per name, the same for every policy and repetition."""
    order = config.ranked(names, config.SEEDS["ties"], purpose, study)
    rank = {n: i for i, n in enumerate(order)}
    return np.array([rank[n] for n in names], dtype=np.int64)


# --- controlled endpoints -----------------------------------------------------------------------


def disagreement_change(inputs: Inputs, c: Controlled) -> np.ndarray:
    return inputs.prediction("u_epi", c.full) - inputs.prediction("u_epi", c.reduced)


def h1c(inputs: Inputs, c: Controlled, name="H1c", levels=None) -> fi.Endpoint:
    s = fi.superiority(disagreement_change(inputs, c), TAU)
    return fi.stratified_t(name, c.population, s, s, levels or alphas("H1c"), null=0.5)


def h2ac(inputs: Inputs, c: Controlled, name="H2a-c", levels=None) -> fi.Endpoint:
    low, high = mo.product_contrast_bounds(
        inputs.prediction("p_bar", c.full),
        inputs.prediction("p_bar", c.reduced),
        c.positions,
        inputs.table,
    )
    missing = mo.missingness(inputs.table, c.positions)
    return fi.stratified_t(
        name, c.population, low, high, levels or alphas("H2a-c"), missing=missing
    )


def certificate(inputs: Inputs, c: Controlled) -> fi.Certificate:
    missing = mo.missingness(inputs.table, c.positions)
    return fi.discordance_certificate(c.population, c.positions, inputs.table, missing)


# --- H3 and H4 ----------------------------------------------------------------------------------


def multiplicities(counts: np.ndarray, replicates: int = A["bootstrap_replicates"]) -> np.ndarray:
    """The shared H3/H4 resampling counts, from one SeedSequence(340303)."""
    sequence = np.random.SeedSequence(config.SEEDS["shared_bootstrap"])
    return fi.stratified_multiplicities(
        counts, replicates, np.random.Generator(np.random.PCG64(sequence))
    )


def root_loss_bounds(inputs: Inputs, r: Representative, reference, candidate):
    """Per root the completion range of the mean log-loss reduction from reference to candidate,
    both (roots, 2, repetitions) failure probabilities."""
    reference, candidate = (np.asarray(f).reshape(-1, f.shape[-1]) for f in (reference, candidate))
    low, high = mo.loss_difference_bounds(
        np.log1p(-candidate) - np.log1p(-reference),  # the label is success: F = 0
        np.log(candidate) - np.log(reference),
        r.first.ravel(),
        inputs.table,
    )
    return low.reshape(-1, 2).mean(axis=1), high.reshape(-1, 2).mean(axis=1)


def resampling(endpoint: fi.Endpoint, low, high) -> dict:
    """Section 25.5-25.6's record of one bootstrap endpoint, from its replicate bounds: valid
    and undefined replicates (never replenished), either-end degeneracy, the finite resolution
    2 / (B_v + 1) of the p-value, and every level where the percentile interval and the p-value
    disagree about the null (a finite-resampling boundary difference). An unsupported endpoint
    has no resampling p-value (its p of one is the convention that keeps it in its family), so
    nothing is compared and its reasons are recorded instead."""
    low, high = np.asarray(low, dtype=np.float64), np.asarray(high, dtype=np.float64)
    defined = ~(np.isnan(low) | np.isnan(high))
    b = int(defined.sum())

    def degenerate(v):
        return bool(len(v) == 0 or np.ptp(v) <= fi.ROUNDING * np.abs(v).max())

    boundaries = []
    for a, (lo, hi) in sorted(endpoint.limits.items()) if not endpoint.reasons else ():
        excludes = bool(lo > 0 or hi < 0)
        if excludes != (endpoint.p <= a):
            boundaries.append({"alpha": a, "interval_excludes_null": excludes, "p": endpoint.p})
    return {
        "unsupported": list(endpoint.reasons),
        "replicates": len(low),
        "valid": b,
        "undefined": len(low) - b,
        "undefined_fraction": number((len(low) - b) / len(low)) if len(low) else None,
        "degenerate": {"lower": degenerate(low[defined]), "upper": degenerate(high[defined])},
        "smallest_attainable_p": 2 / (b + 1) if b else None,
        "boundary_differences": boundaries,
    }


def h3(
    inputs: Inputs, r: Representative, m: np.ndarray, strategy="ood", name="H3", levels=None,
    record: dict | None = None,
):  # fmt: skip
    risk, augmented = (inputs.calibrated(strategy, "prediction", s, r.rows) for s in COMPARATORS)
    low, high = root_loss_bounds(inputs, r, risk, augmented)
    n = len(low)
    replicate_low, replicate_high = m @ low / n, m @ high / n
    endpoint = fi.bootstrap_endpoint(
        name,
        (float(low.mean()), float(high.mean())),
        replicate_low,
        replicate_high,
        levels or alphas("H3"),
        mo.missingness(inputs.table, r.first),
    )
    if record is not None:
        record.update(resampling(endpoint, replicate_low, replicate_high))
    return endpoint


def informative_roots(weight: np.ndarray, first: np.ndarray, table: mo.OutcomeTable) -> int:
    """Original roots with both outcomes observed and a nonzero contribution W_g D_g."""
    y = table.y[first]
    observed = (y != mo.MISSING).all(axis=1)
    gain = y[:, ALTERNATIVE].astype(int) - y[:, BASELINE].astype(int)
    return int((observed & (weight * gain != 0)).sum())


def allocation(scores: np.ndarray, ties: np.ndarray, k: int) -> np.ndarray:
    """Exact-k switches on the original sample, (roots, repetitions) of 0 and 1."""
    ones = np.ones((1, len(scores)), dtype=np.int64)
    return np.column_stack(
        [mo.exact_k_copies(mo.policy_order(s, ties), ones, k)[0] for s in scores.T]
    )


def h4(
    inputs: Inputs, r: Representative, m: np.ndarray, strategy="ood", name="H4", levels=None,
    budget=A["primary_budget"],
) -> tuple[fi.Endpoint, dict]:  # fmt: skip
    """(the endpoint with the minimum-support safeguard applied, its support record)."""
    risk, augmented = (inputs.scores(strategy, s, r.rows) for s in COMPARATORS)
    ties = tie_ranks(inputs.plan["spec"]["study"], r.roots)
    k = calibration.exact_budget(budget, len(r.roots))
    gain = mo.switching_gain_interval(r.first[:, ALTERNATIVE], r.first[:, BASELINE], inputs.table)
    estimate = mo.policy_difference_bounds(augmented, risk, ties, gain, k)
    weight = (allocation(augmented, ties, k) - allocation(risk, ties, k)).sum(axis=1)
    informative = informative_roots(weight, r.first, inputs.table)
    low, high = mo.policy_difference_bounds(augmented, risk, ties, gain, k, m)
    endpoint = fi.bootstrap_endpoint(
        name,
        (float(estimate[0][0]), float(estimate[1][0])),
        low,
        high,
        levels or alphas("H4"),
        mo.missingness(inputs.table, r.first),
    )
    if informative < MINIMUM_ROOTS:
        reason = f"{informative} informative roots, fewer than {MINIMUM_ROOTS}"
        endpoint = dataclasses.replace(endpoint, reasons=(*endpoint.reasons, reason))
    record = resampling(endpoint, low, high)  # of the endpoint as decided
    support = {"k": k, "roots": len(r.roots), "informative_roots": informative}
    return endpoint, {**support, "resampling": record}


# --- decisions ----------------------------------------------------------------------------------


# Section 27.4's practical thresholds on each endpoint's original scale, as declared (H1c's are
# 0.44 and 0.56, not 0.5 -/+ 0.06 in floating point: 0.56 - 0.5 = 0.06000000000000005, so a
# limit of exactly 0.56 would otherwise "exceed" the threshold). Checked against A below.
PRACTICAL_BOUNDS = {
    "H1c": (0.44, 0.56),
    "H2a-c": (-0.0025, 0.0025),
    "H3": (-0.005, 0.005),
    "H4": (-0.010, 0.010),
}
assert all(
    abs(PRACTICAL_BOUNDS[k][0] - (null - m)) < 1e-12
    and abs(PRACTICAL_BOUNDS[k][1] - (null + m)) < 1e-12
    for k, (_, null, m) in A["endpoints"].items()
) and set(PRACTICAL_BOUNDS) == set(A["endpoints"])


def decide(endpoint: fi.Endpoint, holm: str) -> list[str]:
    """Section 27.4. Every finding that its own evidence supports; significance, practical size
    and equivalence are separate statements. Every comparison is with a declared original-scale
    threshold, strictly where the protocol says "exceeds"."""
    if endpoint.reasons:
        return ["inconclusive"]
    lower, upper = PRACTICAL_BOUNDS[endpoint.name]
    low, high = endpoint.estimate
    inner, outer = endpoint.limits[alphas(endpoint.name)[0]]
    out = {
        "favourable": ["statistically supported favourable effect"],
        "reverse": ["statistically supported reverse effect"],
        "not rejected": ["no demonstrated effect"],
    }[holm]
    if low >= upper:  # the unfavourable completion end
        out.append("practically meaningful point estimate")
    if high <= lower:
        out.append("practically meaningful reverse point estimate")
    if inner > upper:
        out.append("benefit established above the meaningful threshold")
    if outer < upper:
        out.append("meaningful benefit excluded")
    if outer < lower:
        out.append("material reverse effect established")
    if inner > lower and outer < upper:
        out.append("practical equivalence supported")
    return out


def adjusted(endpoints: list[fi.Endpoint], weight: float) -> dict[str, tuple[float, float]]:
    """Within-family Holm-adjusted p-values and their common-scale values."""
    out, running = {}, 0.0
    for i, e in enumerate(sorted(endpoints, key=lambda e: e.p)):
        running = min(1.0, max(running, (len(endpoints) - i) * e.p))
        out[e.name] = (running, min(1.0, running / weight))
    return out


def family_results(endpoints: list[fi.Endpoint]) -> list[dict]:
    """Holm within each fixed family, adjusted p-values and decision language."""
    by_name = {e.name: e for e in endpoints}
    if set(by_name) != set(A["endpoints"]):
        raise IntegrityError(f"the confirmatory endpoints are {sorted(A['endpoints'])}")
    out = []
    for family, levels in A["families"].items():
        members = [by_name[n] for n, (f, _, _) in A["endpoints"].items() if f == family]
        decisions = fi.holm(members, levels["alpha"])
        values = adjusted(members, A["family_weight"][family])
        for e in members:
            _, null, meaningful = A["endpoints"][e.name]
            out.append(
                {
                    "family": family,
                    "family_alpha": levels["alpha"],
                    **endpoint_json(e),
                    "null": null,
                    "meaningful_distance": meaningful,
                    "simultaneous_level": 1 - levels["simultaneous"],
                    "p_adjusted": values[e.name][0],
                    "p_adjusted_common_scale": values[e.name][1],
                    "holm": decisions[e.name],
                    "findings": decide(e, decisions[e.name]),
                }
            )
    return out


def number(v) -> float | None:
    v = float(v)
    return v if np.isfinite(v) else None


def endpoint_json(e: fi.Endpoint) -> dict:
    """Unsupported inference keeps its estimate, its reasons and effective p = 1."""
    return {
        "endpoint": e.name,
        "supported": not e.reasons,
        "reasons": list(e.reasons),
        "estimate_lower": number(e.estimate[0]),
        "estimate_upper": number(e.estimate[1]),
        "p_favourable": number(e.p_favourable),
        "p_reverse": number(e.p_reverse),
        "p": e.p,
        "intervals": [
            {"level": round(1 - a, 6), "lower": number(lo), "upper": number(hi)}
            for a, (lo, hi) in e.limits.items()
        ],
    }


def certificate_json(c: fi.Certificate) -> dict:
    return {
        "certified": c.certified,
        "bound": number(c.bound),
        "threshold": fi.RISK_THRESHOLD,
        "confidence": 1 - c.alpha,
        "missing": dataclasses.asdict(c.missing) | {"within_cap": c.missing.within_cap},
        "strata": [
            {
                "count": d,
                "eligible_roots": g,
                "discordant_roots": k,
                "unresolved_roots": u,
                "bound": number(b),
            }
            for d, g, k, u, b in zip(
                c.counts,
                c.eligible_roots,
                c.discordant_roots,
                c.unresolved_roots,
                c.stratum_bounds,
                strict=True,
            )
        ],
    }


def evidence_arrays(inputs: Inputs) -> dict[str, np.ndarray]:
    """What every confirmatory number was computed from (section 35.2): the execution at each
    position, the prediction rows, the count strata, the exact-k switch weights and the shared
    bootstrap counts (their digest; the seed and root order regenerate them)."""
    c, r = inputs.controlled(config.OOD_COUNTS), inputs.representative(config.OOD_COUNTS)
    ids = np.array(inputs.table.ids)
    ties = tie_ranks(inputs.plan["spec"]["study"], r.roots)
    k = calibration.exact_budget(A["primary_budget"], len(r.roots))
    risk, augmented = (inputs.scores("ood", s, r.rows) for s in COMPARATORS)
    m = multiplicities(r.counts)
    return {
        "missing_execution_ids": ids[inputs.table.y == mo.MISSING],
        "controlled_parent": np.array(c.parents, dtype=str),
        "controlled_slot": np.array(c.slots, dtype=np.int64),
        "controlled_count": c.counts,
        "controlled_execution_ids": ids[c.positions],  # full r0, full r1, reduced r0, reduced r1
        "controlled_prediction_rows": np.stack([c.full, c.reduced], axis=-1),
        "representative_root": np.array(r.roots, dtype=str),
        "representative_count": r.counts,
        "representative_execution_ids": ids[r.first],  # baseline, alternative
        "representative_second_execution_ids": ids[r.second],
        "representative_prediction_rows": r.rows,
        "policy_tie_rank": ties,
        "risk_only_switch": allocation(risk, ties, k),  # (root, repetition)
        "augmented_switch": allocation(augmented, ties, k),
        "bootstrap_multiplicities_sha256": np.array(
            hashlib.sha256(m.astype("<i2").tobytes()).hexdigest()
        ),
    }


def confirmatory(inputs: Inputs) -> dict:
    """The four confirmatory endpoints, the separate physical-risk certificate and the
    familywise decisions."""
    controlled = inputs.controlled(config.OOD_COUNTS)
    ood = inputs.representative(config.OOD_COUNTS)
    m = multiplicities(ood.counts)
    h4_endpoint, support = h4(inputs, ood, m)
    h3_record: dict = {}
    endpoints = [
        h1c(inputs, controlled),
        h2ac(inputs, controlled),
        h3(inputs, ood, m, record=h3_record),
        h4_endpoint,
    ]
    cert = certificate_json(certificate(inputs, controlled))
    first = mo.missingness(inputs.table, ood.first)
    labels = mo.missingness(inputs.table, controlled.positions)
    needs = {"H1c": None, "H2a-c": labels, "H3": first, "H4": first}
    rows = family_results(endpoints)
    for row in rows:
        missing = needs[row["endpoint"]]
        row["missing"] = (
            None
            if missing is None
            else dataclasses.asdict(missing) | {"within_cap": missing.within_cap}
        )
    return {
        "endpoints": rows,
        "certificate": cert,
        "comparable_physical_risk": (
            "the average absolute physical-risk difference satisfies the prescribed bound"
            if cert["certified"]
            else "not certified: no claim of comparable physical risk, whatever the model effects"
        ),
        "h4_support": {k: v for k, v in support.items() if k != "resampling"},
        "resampling": {"H3": h3_record, "H4": support["resampling"]},
        "bootstrap_replicates": len(m),
    }
