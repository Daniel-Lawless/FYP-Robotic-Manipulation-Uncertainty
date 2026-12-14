"""Every prespecified analysis without confirmatory alpha (protocol sections 21.4, 22.5, 22.6,
23.7 to 24, 28 and 29.5), as JSON values.

Undefined statistics are None, never zero, and every summary carries its denominator. Where an
outcome is unresolved, these summaries use the available labels and say how many there were; the
completion bounds belong to the confirmatory analyses, H2b and the placebo contrast.
"""

from __future__ import annotations

import hashlib

import numpy as np

from robot_uncertainty.analysis import formal_inference as fi
from robot_uncertainty.analysis import missing_outcomes as mo
from robot_uncertainty.ensemble import signals as sig
from robot_uncertainty.formal import analysis as an
from robot_uncertainty.formal import calibration, config
from robot_uncertainty.formal.analysis import Controlled, Inputs, Representative, number
from robot_uncertainty.formal.calibration import ALTERNATIVE, BASELINE, exact_budget

REPS = config.REPETITIONS
LEVEL = config.ANALYSIS["precision_level"]
ALL_COUNTS = (*config.ID_COUNTS, *config.BUFFER_COUNTS, *config.OOD_COUNTS)
GROUPS = {
    "ID": config.ID_COUNTS,
    "ID nonzero": config.ID_COUNTS[1:],
    "buffer": config.BUFFER_COUNTS,
    "OOD": config.OOD_COUNTS,
    **{f"D{d}": (d,) for d in ALL_COUNTS},
}
# (label, calibration strategy, comparator) of every failure predictor and policy reported.
PREDICTORS = (
    ("raw ensemble", "ood", "raw"),
    ("risk-only (OOD-calibrated)", "ood", "risk_only"),
    ("augmented (OOD-calibrated)", "ood", "augmented"),
    ("risk-only (ID-calibrated)", "id", "risk_only"),
    ("augmented (ID-calibrated)", "id", "augmented"),
    ("geometric reference", "ood", "geometric"),
)
MINIMUM_CELL = 30  # candidates per regime before a predicted-risk cell is called populated


def present(counts: np.ndarray) -> dict[str, np.ndarray]:
    """Root masks of the groups that are complete in this population."""
    have = set(counts.tolist())
    return {g: np.isin(counts, c) for g, c in GROUPS.items() if set(c) <= have}


def generator(component: str) -> np.random.Generator:
    """One deterministic stream per descriptive component under master seed 340304."""
    key = int.from_bytes(hashlib.sha256(component.encode()).digest()[:4], "big")
    sequence = np.random.SeedSequence(config.SEEDS["descriptive"], spawn_key=(key,))
    return np.random.Generator(np.random.PCG64(sequence))


def descriptive_multiplicities(counts, component: str) -> np.ndarray:
    n = config.ANALYSIS["descriptive_replicates"]
    return fi.stratified_multiplicities(counts, n, generator(component))


def mean_or_none(v) -> float | None:
    v = np.asarray(v, dtype=np.float64)
    v = v[~np.isnan(v)]
    return number(v.mean()) if len(v) else None


def over_repetitions(values) -> dict:
    """Repetition values with their mean and between-repetition SD, undefined if any is."""
    values = [None if v is None else float(v) for v in values]
    if any(v is None for v in values):
        return {"mean": None, "sd": None, "repetitions": values}
    sd = float(np.std(values, ddof=1)) if len(values) > 1 else None
    return {"mean": float(np.mean(values)), "sd": sd, "repetitions": values}


# --- predictions by cardinality (28.1, 28.2) ----------------------------------------------------

QUANTITIES = {
    "predicted success": "p_bar",
    "predicted failure": "p_fail",
    "JS disagreement": "u_epi",
    "predictive entropy": "u_tot",
    "mean member entropy": "u_ale",
    "member-logit variance": "logit_variance",
    "member-probability SD": "probability_sd",
}
QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)


def prediction_distributions(inputs: Inputs, r: Representative) -> list[dict]:
    out = []
    groups = present(r.counts)
    for name, key in QUANTITIES.items():
        values = inputs.prediction(key, r.rows)  # (roots, 2, repetitions)
        for group, mask in groups.items():
            v = values[mask].reshape(-1, REPS)
            by_count = [values[r.counts == d].mean(axis=(0, 1)) for d in GROUPS[group]]
            out.append(
                {
                    "quantity": name,
                    "group": group,
                    "roots": int(mask.sum()),
                    "candidates": len(v),
                    "equal_count_mean": over_repetitions(np.mean(by_count, axis=0)),
                    "median": over_repetitions(np.median(v, axis=0)),
                    "quantiles": {
                        str(q): number(np.mean(np.quantile(v, q, axis=0))) for q in QUANTILES
                    },
                    "exact_zero_fraction": number((v == 0).mean()),
                    "exact_one_fraction": number((v == 1).mean()) if key[:2] == "p_" else None,
                }
            )
    return out


CELL_BOUNDS = np.array(
    [0.01, 0.025, *(round(0.05 * i, 2) for i in range(1, 20)), 0.975, 0.99], dtype=np.float64
)


def risk_cell(p) -> np.ndarray:
    """Section 24.7's cell per success probability: 0 for exactly zero, then left-open
    right-closed cells up to 0.5 and left-closed right-open ones above, last exactly one."""
    p = np.asarray(p, dtype=np.float64)
    inner = np.where(
        p <= 0.5,
        np.searchsorted(CELL_BOUNDS, p, side="left"),
        np.searchsorted(CELL_BOUNDS, p, side="right"),
    )
    last = len(CELL_BOUNDS) + 2
    return np.where(p == 0.0, 0, np.where(p == 1.0, last, inner + 1))


def cell_name(i: int) -> str:
    edges = [0.0, *CELL_BOUNDS.tolist(), 1.0]
    if i == 0:
        return "0"
    if i == len(edges):
        return "1"
    low, high = edges[i - 1], edges[i]
    return (
        f"({low:g}, {high:g}]" if high <= 0.5 else f"{'(' if low == 0.5 else '['}{low:g}, {high:g})"
    )


def risk_conditioned_disagreement(inputs: Inputs, r: Representative) -> list[dict]:
    """Disagreement by predicted-risk cell and regime. Conditioning is on the model's own
    prediction, not on physical probability."""
    p, u = inputs.prediction("p_bar", r.rows), inputs.prediction("u_epi", r.rows)
    masks = {g: m for g, m in present(r.counts).items() if g in ("ID", "buffer", "OOD")}
    out = []
    for e in range(REPS):
        cells = risk_cell(p[..., e])
        for i in np.unique(cells):
            row = {"repetition": e, "cell": cell_name(int(i)), "regimes": {}}
            for g, mask in masks.items():
                here = (cells == i) & mask[:, None]
                v = u[..., e][here]
                row["regimes"][g] = {
                    "candidates": len(v),
                    "roots": int(here.any(axis=1).sum()),
                    "mean_prediction": mean_or_none(p[..., e][here]),
                    "mean": mean_or_none(v),
                    "median": number(np.median(v)) if len(v) else None,
                    "quartiles": [number(x) for x in np.quantile(v, [0.25, 0.75])]
                    if len(v)
                    else None,
                }
            sizes = [x["candidates"] for x in row["regimes"].values()]
            row["populated"] = min(sizes) >= MINIMUM_CELL
            row["support_gap"] = min(sizes) == 0
            out.append(row)
    return out


# --- failure prediction and selective prediction (22.5, 22.6, 29.5) -----------------------------


def reliability(f, failure) -> dict:
    """Fixed tenths (last closed) and tie-preserving equal-frequency tenths."""

    def table(index):
        return [
            {
                "bin": int(b),
                "count": int((index == b).sum()),
                "mean_predicted": mean_or_none(f[index == b]),
                "empirical": mean_or_none(failure[index == b]),
            }
            for b in range(10)
        ]

    edges = np.arange(1, 10) / 10
    below = np.searchsorted(np.sort(f), f, side="left")  # tied scores share their bin
    return {
        "fixed": table(np.searchsorted(edges, f, side="right")),
        "equal_frequency": table(10 * below // max(len(f), 1)),
    }


def retained_risk(f, failure, ties) -> tuple[np.ndarray, np.ndarray]:
    """(rejection order: highest predicted failure first, ties by rank; retained failure risk of
    every nonempty retained prefix, coverage 1/n ... 1). Retained prefixes run in the reverse of
    the rejection order."""
    descending = np.lexsort((ties, -f))
    ascending = failure[descending[::-1]]
    return descending, np.cumsum(ascending) / np.arange(1, len(f) + 1)


def selective(f, failure, ties) -> dict:
    n = len(f)
    descending, retained = retained_risk(f, failure, ties)
    total = failure.sum()
    out = {"aurc": number(retained.mean()), "budgets": [], "curve": []}
    for budget in config.BUDGETS:
        k = exact_budget(budget, n)
        captured = failure[descending[:k]].sum()
        out["budgets"].append(
            {
                "budget": budget,
                "rejected": k,
                "failure_capture": number(captured / total) if total else None,
                "retained_risk": number((total - captured) / (n - k)),
            }
        )
    for percent in range(5, 101, 5):  # a display grid; the complete curve is risk_coverage.npz
        kept = max(1, percent * n // 100)
        out["curve"].append([percent / 100, float(retained[kept - 1])])
    return out


def complete_curve(f, failure, ties) -> np.ndarray:
    """Section 22.6's complete risk-coverage curve."""
    return retained_risk(f, failure, ties)[1]


def risk_coverage_curves(inputs: Inputs) -> dict[str, np.ndarray]:
    """The complete risk-coverage curves of every predictor, group and repetition on the
    representative first draw, and the complete paired augmented-minus-risk-only differences
    (same candidates, same ties), as arrays for the report's risk_coverage.npz."""
    r = inputs.representative(ALL_COUNTS)
    failure = 1 - inputs.labels(r.first)
    ties = an.tie_ranks(inputs.plan["spec"]["study"], candidate_names(inputs, r), "candidate-tie")
    ties = ties.reshape(-1, 2)
    deployed = {
        label: inputs.calibrated(strategy, "prediction", comparator, r.rows)
        for label, strategy, comparator in PREDICTORS
    }
    out = {}
    for group, mask in present(r.counts).items():
        known = mask[:, None] & ~np.isnan(failure)
        if not known.any():
            continue
        curves = {}
        for label, f in deployed.items():
            curves[label] = np.stack(
                [complete_curve(f[..., e][known], failure[known], ties[known]) for e in range(REPS)]
            )
            out[f"{group}|{label}"] = curves[label]
        for strategy in ("OOD", "ID"):
            a, b = (curves[f"{c} ({strategy}-calibrated)"] for c in ("augmented", "risk-only"))
            out[f"{group}|augmented minus risk-only ({strategy}-calibrated)"] = a - b
    return out


def metrics(f, failure, ties) -> dict:
    y = 1 - failure
    return {
        "nll": number(np.mean(calibration.log_loss(f, failure))),
        "brier": number(np.mean((f - failure) ** 2)),
        "failure_auroc": sig.failure_auroc(f, y),
        "failure_average_precision": sig.failure_average_precision(f, y),
        "calibration_in_the_large": number(f.mean() - failure.mean()),
        "reliability": reliability(f, failure),
        "selective": selective(f, failure, ties),
    }


SCALARS = ("nll", "brier", "failure_auroc", "failure_average_precision", "calibration_in_the_large")


def candidate_names(inputs: Inputs, r: Representative) -> list[str]:
    slots = inputs.predictions.arrays["slot"][r.rows]
    return [f"{n}/a{int(s)}" for n, pair in zip(r.roots, slots, strict=True) for s in pair]


def predictive_performance(inputs: Inputs, r: Representative, clip=None, predictors=PREDICTORS):
    """Every predictor on first-draw outcomes, per group and repetition, with the paired
    augmented-minus-risk-only differences. clip applies one common probability clipping."""
    failure = 1 - inputs.labels(r.first)
    ties = an.tie_ranks(inputs.plan["spec"]["study"], candidate_names(inputs, r), "candidate-tie")
    ties = ties.reshape(-1, 2)
    rows, values = [], {}
    for label, strategy, comparator in predictors:
        f = inputs.calibrated(strategy, "prediction", comparator, r.rows)
        if clip is not None:
            f = np.clip(f, clip, 1 - clip)
        for group, mask in present(r.counts).items():
            known = mask[:, None] & ~np.isnan(failure)
            here = failure[known]
            per = []
            if len(here):
                per = [metrics(f[..., e][known], here, ties[known]) for e in range(REPS)]
            row = {
                "predictor": label,
                "group": group,
                "candidates": int(2 * mask.sum()),
                "unresolved": int(2 * mask.sum()) - len(here),
                "failures": int(here.sum()),
                "prevalence": mean_or_none(here),
            }
            for k in SCALARS:
                row[k] = over_repetitions([p[k] for p in per]) if per else None
            if per:
                row["aurc"] = over_repetitions([p["selective"]["aurc"] for p in per])
                row["repetitions"] = [
                    {"reliability": p["reliability"], "selective": p["selective"]} for p in per
                ]
            rows.append(row)
            values[label, group] = row
    differences = []
    for strategy in ("OOD", "ID"):
        for group in present(r.counts):
            a = values.get((f"augmented ({strategy}-calibrated)", group))
            b = values.get((f"risk-only ({strategy}-calibrated)", group))
            if not (a and b and a.get("aurc")):
                continue
            row = {"strategy": strategy, "group": group}
            for k in (*SCALARS, "aurc"):
                row[k] = paired_difference(a[k]["repetitions"], b[k]["repetitions"])
            selective_a = [p["selective"] for p in a["repetitions"]]
            selective_b = [p["selective"] for p in b["repetitions"]]
            row["budgets"] = []
            for i, budget in enumerate(config.BUDGETS):
                entry = {"budget": budget}
                for key in ("failure_capture", "retained_risk"):
                    entry[key] = paired_difference(
                        [s["budgets"][i][key] for s in selective_a],
                        [s["budgets"][i][key] for s in selective_b],
                    )
                row["budgets"].append(entry)
            differences.append(row)
    return {"predictors": rows, "augmented_minus_risk_only": differences}


def paired_difference(augmented: list, risk_only: list) -> dict:
    """Augmented minus risk-only per repetition, undefined where either member is."""
    values = []
    for x, y in zip(augmented, risk_only, strict=True):
        values.append(None if x is None or y is None else x - y)
    return over_repetitions(values)


def geometric_comparison(inputs: Inputs, r: Representative) -> dict:
    """The reference against the raw ensembles with the reference's clipping on both."""
    clip = config.GEOMETRIC["clip"]
    table = predictive_performance(inputs, r, clip, (PREDICTORS[0], PREDICTORS[-1]))["predictors"]
    for row in table:
        row.pop("repetitions", None)
    return {"clip": clip, "predictors": table}


# --- intervention (23.7 to 23.9) ----------------------------------------------------------------


def policy_summary(switch, score, gain, baseline) -> dict:
    """One policy on one population: switch is boolean per root, gain the realised paired gain
    (NaN unresolved) and baseline the baseline's outcome."""
    known = ~np.isnan(gain)
    s, d = switch & known, np.nan_to_num(gain)
    n = int(known.sum())  # no complete root: success and improvement are undefined, not zero
    success = np.nan_to_num(baseline)[known].sum()
    return {
        "roots": len(gain),
        "complete_roots": n,
        "switches": int(switch.sum()),
        "frequency": mean_or_none(switch),
        "success": number((success + d[s].sum()) / n) if n else None,
        "improvement": number(d[s].sum() / n) if n else None,
        "beneficial": int((d[s] == 1).sum()),
        "harmful": int((d[s] == -1).sum()),
        "neutral": int((d[s] == 0).sum()),
        "nonpositive_gain_switches": None if score is None else int((switch & (score <= 0)).sum()),
        "mean_predicted_gain": None if score is None else mean_or_none(score[switch]),
        "mean_realised_gain": mean_or_none(gain[switch]),
    }


def top(score, ties, k: int) -> np.ndarray:
    out = np.zeros(len(score), dtype=bool)
    out[mo.policy_order(score, ties)[:k]] = True
    return out


def intervention(inputs: Inputs, r: Representative) -> dict:
    """Exact-budget, at-most-budget and frozen online policies of every comparator, the trivial
    and hindsight references, and the overlap of the augmented and risk-only allocations."""
    study = inputs.plan["spec"]["study"]
    ties = an.tie_ranks(study, r.roots)
    fraction = np.array(an.tie_hashes(study, r.roots), dtype=np.float64) / 2.0**64
    y = inputs.labels(r.first)
    gain, baseline = y[:, ALTERNATIVE] - y[:, BASELINE], y[:, BASELINE]
    scores = {p: inputs.scores(p[1], p[2], r.rows) for p in PREDICTORS}
    policies, references, overlaps = [], [], []
    for group, mask in present(r.counts).items():
        d, base, t = gain[mask], baseline[mask], ties[mask]
        n = int(mask.sum())
        for name, switch in (("no intervention", np.zeros(n, bool)), ("always", np.ones(n, bool))):
            references.append(
                {"group": group, "policy": name, **policy_summary(switch, None, d, base)}
            )
        known = np.where(np.isnan(d), -2.0, d)
        for budget in config.BUDGETS:
            k = exact_budget(budget, n)
            best = top(known, t, k)
            for name, switch in (("exact", best), ("at most", best & (known > 0))):
                references.append(
                    {
                        "group": group,
                        "policy": f"hindsight {name} (optimistic realised-outcome benchmark)",
                        "budget": budget,
                        **policy_summary(switch, None, d, base),
                    }
                )
            exact = {}
            for label, strategy, comparator in PREDICTORS:
                s = scores[label, strategy, comparator][mask]
                per: dict[str, list] = {"exact": [], "at most": []}
                for e in range(REPS):
                    switch = top(s[:, e], t, k)
                    exact[label, e] = switch
                    cutoff = np.sort(s[:, e])[::-1][k - 1] if k else None
                    extra = {
                        "cutoff": None if cutoff is None else float(cutoff),
                        "tied_at_cutoff": 0 if cutoff is None else int((s[:, e] == cutoff).sum()),
                    }
                    per["exact"].append({**policy_summary(switch, s[:, e], d, base), **extra})
                    per["at most"].append(policy_summary(switch & (s[:, e] > 0), s[:, e], d, base))
                    if comparator in an.COMPARATORS:
                        c = next(
                            c
                            for c in inputs.package.content["strategies"][strategy]["repetitions"][
                                e
                            ]["intervention"]["cutoffs"][comparator]
                            if c["budget"] == budget
                        )
                        chosen = np.zeros(n, bool)
                        if c["cutoff"] is not None:
                            chosen = (s[:, e] > c["cutoff"]) | (
                                (s[:, e] == c["cutoff"]) & (fraction[mask] < c["fraction"])
                            )
                        for mode, switch in (
                            ("online", chosen),
                            ("online, positive gain", chosen & (s[:, e] > 0)),
                        ):
                            per.setdefault(mode, []).append(
                                policy_summary(switch, s[:, e], d, base)
                            )
                for mode, rows in per.items():
                    policies.append(
                        {
                            "group": group,
                            "comparator": label,
                            "mode": mode,
                            "budget": budget,
                            "k": k,
                            "success": over_repetitions([x["success"] for x in rows]),
                            "improvement": over_repetitions([x["improvement"] for x in rows]),
                            "frequency": over_repetitions([x["frequency"] for x in rows]),
                            "repetitions": rows,
                        }
                    )
            for strategy in ("OOD", "ID"):
                a = [exact[f"augmented ({strategy}-calibrated)", e] for e in range(REPS)]
                b = [exact[f"risk-only ({strategy}-calibrated)", e] for e in range(REPS)]
                weight = np.sum(
                    [x.astype(int) - z.astype(int) for x, z in zip(a, b, strict=True)], 0
                )
                observed = ~np.isnan(d)
                overlaps.append(
                    {
                        "group": group,
                        "strategy": strategy,
                        "budget": budget,
                        "k": k,
                        "shared": [int((x & z).sum()) for x, z in zip(a, b, strict=True)],
                        "augmented_only": [int((x & ~z).sum()) for x, z in zip(a, b, strict=True)],
                        "risk_only_only": [int((~x & z).sum()) for x, z in zip(a, b, strict=True)],
                        "outcome_changing": [
                            int(((x != z) & observed & (np.nan_to_num(d) != 0)).sum())
                            for x, z in zip(a, b, strict=True)
                        ],
                        "contributing_roots": int(
                            (observed & (weight * np.nan_to_num(d) != 0)).sum()
                        ),
                    }
                )
    return {"policies": policies, "references": references, "overlap": overlaps}


def second_draw_hindsight(inputs: Inputs, r: Representative) -> list[dict]:
    """Exploratory: rankings from draw-zero realised gains, evaluated on the independent draw."""
    y0, y1 = inputs.labels(r.first), inputs.labels(r.second)
    d0, d1 = (y[:, ALTERNATIVE] - y[:, BASELINE] for y in (y0, y1))
    ties = an.tie_ranks(inputs.plan["spec"]["study"], r.roots)
    out = []
    for budget in config.BUDGETS:
        k = exact_budget(budget, len(d0))
        switch = top(np.where(np.isnan(d0), -2.0, d0), ties, k)
        out.append({"budget": budget, "k": k, **policy_summary(switch, None, d1, y1[:, BASELINE])})
    return out


def secondary_contrasts(inputs: Inputs, r: Representative) -> dict:
    """H3- and H4-type contrasts outside the confirmatory families: the ID-calibrated strategy,
    the other budgets, and each comparator against the raw ensemble and the reference. Ordinary
    95 % descriptive bootstrap intervals; no p-value is reported."""
    m = descriptive_multiplicities(r.counts, "secondary-contrasts")
    ties = an.tie_ranks(inputs.plan["spec"]["study"], r.roots)
    gain = mo.switching_gain_interval(r.first[:, ALTERNATIVE], r.first[:, BASELINE], inputs.table)
    missing = mo.missingness(inputs.table, r.first)
    n = len(r.roots)

    def interval(name, estimate, low, high):
        row = an.endpoint_json(fi.bootstrap_endpoint(name, estimate, low, high, (LEVEL,), missing))
        return {k: v for k, v in row.items() if k not in ("p", "p_favourable", "p_reverse")}

    pairs = [
        ("augmented vs risk-only (ID-calibrated)", PREDICTORS[3], PREDICTORS[4]),
        ("risk-only (OOD-calibrated) vs raw", PREDICTORS[0], PREDICTORS[1]),
        ("augmented (OOD-calibrated) vs raw", PREDICTORS[0], PREDICTORS[2]),
        ("raw vs geometric", PREDICTORS[5], PREDICTORS[0]),
    ]
    losses, policies = [], []
    for name, reference, candidate in pairs:
        f = [inputs.calibrated(p[1], "prediction", p[2], r.rows) for p in (reference, candidate)]
        if reference is PREDICTORS[5]:  # the reference's clipping on both
            c = config.GEOMETRIC["clip"]
            f = [np.clip(v, c, 1 - c) for v in f]
        low, high = an.root_loss_bounds(inputs, r, *f)
        ends = float(low.mean()), float(high.mean())
        losses.append(interval(name, ends, m @ low / n, m @ high / n))
    confirmatory = ("augmented vs risk-only (OOD-calibrated)", PREDICTORS[1], PREDICTORS[2])
    for name, reference, candidate in (confirmatory, *pairs):
        b, a = (inputs.scores(p[1], p[2], r.rows) for p in (reference, candidate))
        for budget in config.BUDGETS:
            if name == confirmatory[0] and budget == config.ANALYSIS["primary_budget"]:
                continue  # H4 itself
            k = exact_budget(budget, n)
            point = mo.policy_difference_bounds(a, b, ties, gain, k)
            low, high = mo.policy_difference_bounds(a, b, ties, gain, k, m)
            row = interval(name, (float(point[0][0]), float(point[1][0])), low, high)
            policies.append({"budget": budget, "k": k, **row})
    return {"log_loss_reduction": losses, "policy_improvement": policies}


# --- corrected probability error and disagreement (24, 28.3) ------------------------------------


def h2b(inputs: Inputs, r: Representative) -> dict:
    """The frozen pooled partial slope of corrected error on member-logit variance percentile,
    every representative OOD candidate. Descriptive: neither it nor anything else here can
    become confirmatory."""
    rows = r.rows.ravel()
    positions = np.stack([r.first.ravel(), r.second.ravel()], axis=1)
    missing = mo.missingness(inputs.table, positions)
    successes, unresolved = mo.feasible_successes(positions, inputs.table)
    root = np.repeat(np.arange(len(r.roots)), 2)
    out = {
        "candidates": len(rows),
        "measurements": missing.planned,
        "missing": missing.missing,
        "within_cap": missing.within_cap,
        "reference_magnitude": 0.005,
        "defined": False,
        "reason": None,
    }
    if not missing.within_cap:
        return {**out, "reason": "missingness cap exceeded"}
    try:
        result = fi.slope_interval(
            inputs.prediction("p_bar", rows),
            inputs.prediction("logit_variance", rows),
            successes,
            unresolved,
            2,
            root,
            LEVEL,
        )
    except ValueError as error:
        return {**out, "reason": str(error)}
    return {
        **out,
        "defined": True,
        "slope": list(result["slope"]),
        "interval": list(result["interval"]),
        "level": result["level"],
        "roots": result["roots"],
        "half_range_difference": [v / 2 for v in result["slope"]],
    }


def complete_errors(inputs: Inputs, r: Representative):
    """(mask of candidates with both draws, corrected errors (candidates, repetitions)) on the
    flattened (root, action) candidates."""
    y0, y1 = inputs.labels(r.first).ravel(), inputs.labels(r.second).ravel()
    p = inputs.prediction("p_bar", r.rows).reshape(-1, REPS)
    return ~(np.isnan(y0) | np.isnan(y1)), (p - y0[:, None]) * (p - y1[:, None])


def weighted_rank_slopes(u, error, weight, adjust=None) -> np.ndarray:
    """Least-squares slope of error on the mid-rank fraction of u, per row of weight
    (replicates, candidates). Ranks are recomputed with the weights; ties stay together. adjust
    gives group labels whose intercepts are removed. NaN where the denominator vanishes."""
    weight = np.atleast_2d(np.asarray(weight, dtype=np.float64))
    _, group = np.unique(u, return_inverse=True)
    groups = np.zeros((len(weight), group.max() + 1))
    np.add.at(groups.T, group, weight.T)
    below = np.cumsum(groups, axis=1) - groups
    total = weight.sum(axis=1, keepdims=True)
    rank = ((below + 0.5 * groups) / total)[:, group]
    e = np.broadcast_to(error, rank.shape)
    labels = np.zeros(len(u), dtype=int) if adjust is None else np.asarray(adjust)
    numerator, denominator = np.zeros(len(weight)), np.zeros(len(weight))
    for label in np.unique(labels):
        here = labels == label
        w = weight[:, here]
        size = np.maximum(w.sum(axis=1, keepdims=True), 1e-300)
        dr = rank[:, here] - (w * rank[:, here]).sum(axis=1, keepdims=True) / size
        de = e[:, here] - (w * e[:, here]).sum(axis=1, keepdims=True) / size
        numerator += (w * dr * de).sum(axis=1)
        denominator += (w * dr**2).sum(axis=1)
    defined = denominator > 1e-12
    return np.where(defined, numerator / np.where(defined, denominator, 1.0), np.nan)


def descriptive_interval(replicates, defined: bool = True) -> dict:
    """The 95 % percentile interval of descriptive bootstrap replicates (NaN where undefined,
    discarded and never replenished). Beyond section 25.6's limit of 1 % undefined replicates
    the interval is withheld, and says so, rather than computed from the remainder."""
    replicates = np.asarray(replicates, dtype=np.float64)
    fine = replicates[~np.isnan(replicates)]
    undefined = len(replicates) - len(fine)
    withheld = undefined > fi.MAX_UNDEFINED * len(replicates)
    return {
        "interval": None
        if not defined or len(fine) == 0 or withheld
        else [number(np.quantile(fine, q)) for q in (LEVEL / 2, 1 - LEVEL / 2)],
        "undefined_replicates": undefined,
        "interval_withheld": f"{undefined} of {len(replicates)} replicates undefined"
        if withheld
        else None,
    }


def marginal_js(inputs: Inputs, r: Representative) -> dict:
    """Section 24.6: the marginal association of JS disagreement and corrected error."""
    from scipy.stats import spearmanr

    known, error = complete_errors(inputs, r)
    u = inputs.prediction("u_epi", r.rows).reshape(-1, REPS)
    root, counts = np.repeat(np.arange(len(r.roots)), 2), np.repeat(r.counts, 2)
    sequence = np.random.SeedSequence(config.SEEDS["marginal_h2b"])
    m = fi.stratified_multiplicities(
        r.counts,
        config.ANALYSIS["descriptive_replicates"],
        np.random.Generator(np.random.PCG64(sequence)),
    )

    def association(where, adjust=None) -> dict:
        if where.sum() < 2:
            return {"candidates": int(where.sum()), "slope": None, "interval": None}
        labels = None if adjust is None else adjust[where]
        ones = np.ones(int(where.sum()))
        original = [
            weighted_rank_slopes(u[where, e], error[where, e], ones, labels)[0] for e in range(REPS)
        ]
        replicates = np.mean(
            [
                np.concatenate(
                    [
                        weighted_rank_slopes(
                            u[where, e], error[where, e], block[:, root[where]], labels
                        )
                        for block in np.array_split(m, max(1, len(m) // 100))
                    ]
                )
                for e in range(REPS)
            ],
            axis=0,
        )
        return {
            "candidates": int(where.sum()),
            "slope": over_repetitions([number(v) for v in original]),
            **descriptive_interval(replicates, defined=not np.isnan(original).any()),
        }

    percentile = np.full_like(u, np.nan)
    for e in range(REPS):
        v = u[known, e]
        s = np.sort(v)
        percentile[known, e] = (
            np.searchsorted(s, v, "left")
            + 0.5 * (np.searchsorted(s, v, "right") - np.searchsorted(s, v, "left"))
        ) / max(len(v), 1)

    def bands(parts: int) -> list[dict]:
        out = []
        for b in range(parts):
            sizes, means = [], []
            for e in range(REPS):
                here = known & (np.minimum(percentile[:, e] * parts // 1, parts - 1) == b)
                sizes.append(int(here.sum()))
                means.append(mean_or_none(error[here, e]))
            out.append({"band": b, "candidates": sizes, "mean_error": over_repetitions(means)})
        return out

    contrast, sizes = [], []
    for e in range(REPS):
        high, low = known & (percentile[:, e] >= 0.8), known & (percentile[:, e] < 0.2)
        sizes.append([int(high.sum()), int(low.sum())])
        a, b = mean_or_none(error[high, e]), mean_or_none(error[low, e])
        contrast.append(None if a is None or b is None else a - b)

    def rank_correlation(e):
        if known.sum() < 2 or np.ptp(u[known, e]) == 0 or np.ptp(error[known, e]) == 0:
            return None
        return number(spearmanr(u[known, e], error[known, e]).statistic)

    cells = []
    for e in range(REPS):
        cell = risk_cell(inputs.prediction("p_bar", r.rows).reshape(-1, REPS)[:, e])
        slope = (
            weighted_rank_slopes(
                u[known, e], error[known, e], np.ones(int(known.sum())), cell[known]
            )
            if known.sum() > 1
            else [np.nan]
        )
        cells.append(number(slope[0]))
    return {
        "overall": association(known),
        "count_adjusted": association(known, counts),
        "by_count": {
            f"D{d}": association(known & (counts == d)) for d in np.unique(r.counts).tolist()
        },
        "risk_cell_adjusted_slope": over_repetitions(cells),
        "spearman": over_repetitions([rank_correlation(e) for e in range(REPS)]),
        "quintiles": bands(5),
        "deciles": bands(10),
        "top_minus_bottom_quintile": over_repetitions(contrast),
        "top_bottom_sizes": sizes,
    }


def physical_evidence(inputs: Inputs, r: Representative) -> list[dict]:
    """Section 28.3 on the two independent OOD draws."""
    y0, y1 = inputs.labels(r.first), inputs.labels(r.second)
    known, error = complete_errors(inputs, r)
    known, error = known.reshape(-1, 2), error.reshape(-1, 2, REPS)
    p = inputs.prediction("p_bar", r.rows)
    u = inputs.prediction("u_epi", r.rows)
    out = []
    for group, mask in present(r.counts).items():
        both = known[mask]
        brier = (p[mask] - y0[mask][..., None]) ** 2
        out.append(
            {
                "group": group,
                "roots": int(mask.sum()),
                "complete_candidates": int(both.sum()),
                "success_first_draw": mean_or_none(y0[mask]),
                "success_second_draw": mean_or_none(y1[mask]),
                "action_discordance": mean_or_none(
                    np.abs(y0[mask, ALTERNATIVE] - y0[mask, BASELINE])
                ),
                "draw_agreement": mean_or_none(1 - np.abs(y0[mask] - y1[mask])),
                "physical_ambiguity": mean_or_none(np.abs(y0[mask] - y1[mask]) / 2),
                "corrected_error": over_repetitions(
                    [mean_or_none(error[mask][..., e][both]) for e in range(REPS)]
                ),
                "first_draw_brier": over_repetitions(
                    [mean_or_none(brier[..., e]) for e in range(REPS)]
                ),
                "disagreement_association": disagreement_association(
                    u[mask], y0[mask], y1[mask], error[mask], both
                ),
                "resolution": "two draws per candidate: the unbiased ambiguity estimate "
                "|Y0 - Y1| / 2 takes only 0 and 1/2, so it supports aggregated summaries and "
                "very limited resolution per candidate; first-draw Brier differences include "
                "q(1 - q) and are not isolated prediction-error differences",
            }
        )
    return out


def disagreement_association(u, y0, y1, error, both) -> dict:
    """Spearman association of raw JS disagreement with the independently generated physical
    outcomes on candidates with both draws: the ambiguity estimate |Y0 - Y1| / 2 and the
    corrected squared error, per repetition (28.3). Descriptive only."""
    from scipy.stats import spearmanr

    ambiguity = np.abs(y0 - y1) / 2

    def rho(a, b):
        if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
            return None
        return number(spearmanr(a, b).statistic)

    return {
        "candidates": int(both.sum()),
        "with_physical_ambiguity": over_repetitions(
            [rho(u[..., e][both], ambiguity[both]) for e in range(REPS)]
        ),
        "with_corrected_error": over_repetitions(
            [rho(u[..., e][both], error[..., e][both]) for e in range(REPS)]
        ),
    }


# --- controlled explanations (21.4, 28.4 to 28.6) -----------------------------------------------


def nested_mean(values, parents, counts) -> dict:
    """Mean over the available repetitions within a candidate, then over the available actions
    within a root, then over contributing roots within each original count, then equally over the
    counts that have any. values is (candidates, repetitions) with NaN where undefined."""
    values = np.asarray(values, dtype=np.float64).reshape(len(parents), -1)
    valid = ~np.isnan(values)
    any_valid = valid.any(axis=1)
    candidate = np.where(valid, values, 0).sum(axis=1) / np.maximum(valid.sum(axis=1), 1)
    strata = []
    for d in sorted(set(np.asarray(counts).tolist())):
        here = np.flatnonzero(any_valid & (np.asarray(counts) == d))
        roots: dict[str, list[float]] = {}
        for i in here:
            roots.setdefault(parents[i], []).append(candidate[i])
        strata.append(
            {
                "count": int(d),
                "roots": len(roots),
                "candidates": len(here),
                "mean": float(np.mean([np.mean(v) for v in roots.values()])) if roots else None,
            }
        )
    means = [s["mean"] for s in strata if s["mean"] is not None]
    return {
        "equal_count_mean": float(np.mean(means)) if means else None,
        "strata": strata,
        "rows": int(valid.sum()),
    }


def components(inputs: Inputs, rows) -> dict[str, np.ndarray]:
    """JS disagreement, predicted ambiguity p(1 - p), normalised disagreement 2U / p(1 - p) (NaN
    at exact saturation) and member-logit variance."""
    u = inputs.prediction("u_epi", rows)
    p_bar = inputs.prediction("p_bar", rows)
    # The domain test is on the mean success probability itself (protocol: undefined at exact
    # saturation): a stored p_bar of exactly 0 or 1 is saturated even when the separately
    # stable failure probability is positive, and its ambiguity is then 0, not p_bar * p_fail.
    positive = (p_bar > 0) & (p_bar < 1)
    ambiguity = np.where(positive, p_bar * inputs.prediction("p_fail", rows), 0.0)
    return {
        "JS disagreement": u,
        "predicted ambiguity": ambiguity,
        "normalised disagreement": np.where(
            positive, 2 * u / np.where(positive, ambiguity, 1), np.nan
        ),
        "member-logit variance": inputs.prediction("logit_variance", rows),
    }


def decomposition(inputs: Inputs, c: Controlled) -> dict:
    """Full minus reduced: log U = log A + log V - log 2 on identical strictly positive rows. An
    algebraic identity, not a mediation analysis."""
    full, reduced = components(inputs, c.full), components(inputs, c.reduced)
    change = {k: nested_mean(full[k] - reduced[k], c.parents, c.counts) for k in full}
    u, v = (np.stack([full[k], reduced[k]]) for k in ("JS disagreement", "normalised disagreement"))
    a = np.stack([full["predicted ambiguity"], reduced["predicted ambiguity"]])
    valid = ((u > 0) & (a > 0)).all(axis=0)

    def log_change(pair, where):
        with np.errstate(divide="ignore", invalid="ignore"):
            d = np.log(pair[0]) - np.log(pair[1])
        return np.where(where, d, np.nan)

    parts = {
        "log JS disagreement": log_change(u, valid),
        "log predicted ambiguity": log_change(a, valid),
        "log normalised disagreement": log_change(v, valid),
    }
    total, left, right = parts.values()
    gap = np.abs(total - left - right)[valid]
    w = np.stack([full["member-logit variance"], reduced["member-logit variance"]])
    return {
        "native_change": change,
        "log_change": {k: nested_mean(x, c.parents, c.counts) for k, x in parts.items()},
        "log_change_member_logit_variance": nested_mean(
            log_change(w, (w > 0).all(axis=0)), c.parents, c.counts
        ),
        "identity_error": number(gap.max()) if len(gap) else None,
        "rows": int(valid.size),
        "excluded_zero_disagreement": int((u == 0).any(axis=0).sum()),
        "excluded_saturated": int((a == 0).any(axis=0).sum()),
        "stabilised_log_change (sensitivity, log(v + 1e-12))": {
            k: nested_mean(
                np.log(full[k] + 1e-12) - np.log(reduced[k] + 1e-12), c.parents, c.counts
            )
            for k in ("JS disagreement", "normalised disagreement", "member-logit variance")
        },
    }


def chain_rows(inputs: Inputs, variants: dict) -> list[dict]:
    """Per representative candidate of a controlled or placebo count: the prediction row at each
    available removal depth (depth 0 is the parent)."""
    out = []
    for c in variants["candidates"]:
        if c["required_depth"] is None:
            continue
        rows = {0: int(inputs.predictions.rows([(c["parent_root_id"], c["slot"])])[0])}
        for s in c["chain"]:
            if s["status"] == "admitted":
                rows[s["depth"]] = int(inputs.predictions.rows([(s["scene_id"], c["slot"])])[0])
        out.append(
            {"parent": c["parent_root_id"], "slot": c["slot"], "count": c["count"], "rows": rows}
        )
    return out


def dose_response(inputs: Inputs, chains: list[dict]) -> dict:
    """Stepwise removal changes and the range-specific excess X (no confirmatory alpha). A step
    from j to j - 1 distractors with j >= 5 crosses or lies above the trained range."""
    arrays = dict(components(inputs, slice(None)))
    arrays["predicted success"] = inputs.predictions.arrays["p_bar"]
    steps: dict[tuple[int, int], list] = {}
    excess = []
    for c in chains:
        outside, inside = [], []
        for depth in range(1, c["count"] + 1):
            if depth in c["rows"] and depth - 1 in c["rows"]:
                j = c["count"] - depth + 1
                pair = (c["rows"][depth - 1], c["rows"][depth])
                steps.setdefault((c["count"], j), []).append((c["parent"], pair))
                (outside if j >= 5 else inside).append(pair)
        if outside and inside:
            excess.append((c["parent"], c["count"], outside, inside))
    table = []
    for (count, j), rows in sorted(steps.items()):
        parents = [p for p, _ in rows]
        a, b = (np.array([pair[i] for _, pair in rows]) for i in (0, 1))
        table.append(
            {
                "original_count": count,
                "from": j,
                "to": j - 1,
                "range": "outside-to-lower" if j >= 5 else "in-range",
                "changes": {
                    k: nested_mean(v[a] - v[b], parents, [count] * len(rows))["strata"][0]
                    for k, v in arrays.items()
                },
            }
        )
    out = {"steps": table, "excess": {}, "excess_candidates": len(excess)}
    for k, v in arrays.items():

        def average(pairs, v=v):
            d = np.stack([v[i] - v[j] for i, j in pairs])
            return np.where(np.isnan(d).any(axis=0), np.nan, d.mean(axis=0))

        values = [average(o) - average(i) for _, _, o, i in excess]
        out["excess"][k] = (
            nested_mean(values, [p for p, *_ in excess], [n for _, n, *_ in excess])
            if excess
            else None
        )
    return out


def removals_by_dose(inputs: Inputs, chains: list[dict]) -> list[dict]:
    """Superiority and mean JS change for equal numbers of removed objects: in-range removals
    from D4 parents and from the D4 scene of an OOD chain, and the OOD full-to-D4 removals."""
    u = inputs.predictions.arrays["u_epi"]
    found: dict[tuple[str, int], list] = {}
    for c in chains:
        if c["count"] == 4:
            kind, start = "in-range, from D4 parents", 0
        else:
            start = c["count"] - 4
            kind = "in-range, from the D4 scene of an OOD chain"
            if start in c["rows"]:
                found.setdefault(("OOD, full to D4", start), []).append(
                    (c["parent"], c["count"], c["rows"][0], c["rows"][start])
                )
        for depth in c["rows"]:
            if depth > start and start in c["rows"]:
                found.setdefault((kind, depth - start), []).append(
                    (c["parent"], c["count"], c["rows"][start], c["rows"][depth])
                )
    out = []
    for (kind, removed), rows in sorted(found.items()):
        parents, counts, a, b = (list(x) for x in zip(*rows, strict=True))
        change = u[a] - u[b]
        score = fi.superiority(change, an.TAU)[:, None]
        out.append(
            {
                "removals": kind,
                "removed": removed,
                "superiority": nested_mean(score, parents, counts),
                "js_change": nested_mean(change, parents, counts),
            }
        )
    return out


def controlled_details(inputs: Inputs, c: Controlled) -> dict:
    """Count- and repetition-specific versions of the controlled endpoints, the discordance
    descriptives of the certificate, and the tolerance sensitivity of superiority."""
    change = an.disagreement_change(inputs, c)
    y = inputs.labels(c.positions) if len(c.parents) else np.empty((0, 4))
    p, q = (inputs.prediction("p_bar", v) for v in (c.full, c.reduced))
    product = (p - y[:, [0]]) * (p - y[:, [1]]) - (q - y[:, [2]]) * (q - y[:, [3]])
    both = ~np.isnan(y)
    eligible: dict[str, int] = {}
    for parent in c.parents:
        eligible[parent] = eligible.get(parent, 0) + 1

    def superiority(tau, e=slice(None)):
        return fi.superiority(np.atleast_2d(change[:, e].T).T, tau)[:, None]

    return {
        "superiority": nested_mean(superiority(an.TAU), c.parents, c.counts),
        "superiority_by_repetition": over_repetitions(
            [
                nested_mean(superiority(an.TAU, e), c.parents, c.counts)["equal_count_mean"]
                for e in range(REPS)
            ]
        ),
        "superiority_tolerance_sensitivity": {
            str(tau): nested_mean(superiority(tau), c.parents, c.counts)["equal_count_mean"]
            for tau in (0.0, 1e-4, an.TAU, 1e-2)
        },
        "js_change": nested_mean(change, c.parents, c.counts),
        "corrected_error_change (complete labels)": nested_mean(product, c.parents, c.counts),
        "corrected_error_change_by_repetition": over_repetitions(
            [
                nested_mean(product[:, [e]], c.parents, c.counts)["equal_count_mean"]
                for e in range(REPS)
            ]
        ),
        "eligible_candidates": len(c.parents),
        "eligible_roots": len(eligible),
        "one_action_roots": sum(n == 1 for n in eligible.values()),
        "two_action_roots": sum(n == 2 for n in eligible.values()),
        "draw_level_discordance": [
            {
                "draw": j,
                "pairs": int((both[:, j] & both[:, j + 2]).sum()),
                "discordant": int(((y[:, j] != y[:, j + 2]) & both[:, j] & both[:, j + 2]).sum()),
            }
            for j in (0, 1)
        ],
        "discordant_candidates": int(
            (
                ((y[:, 0] != y[:, 2]) & both[:, 0] & both[:, 2])
                | ((y[:, 1] != y[:, 3]) & both[:, 1] & both[:, 3])
            ).sum()
        ),
    }


def placebo(inputs: Inputs, chains: list[dict]) -> dict:
    """D4 to D2: the same estimators as the confirmatory ones on one stratum, with its own
    certificate and no alpha."""
    c = inputs.controlled((config.FORMAL.placebo_count,))
    levels = (LEVEL,)

    def described(endpoint):
        row = an.endpoint_json(endpoint)
        return {k: v for k, v in row.items() if k not in ("p", "p_favourable", "p_reverse")}

    return {
        "superiority": described(an.h1c(inputs, c, "placebo superiority", levels)),
        "corrected_error_change": described(an.h2ac(inputs, c, "placebo corrected error", levels)),
        "certificate": an.certificate_json(an.certificate(inputs, c)),
        "details": controlled_details(inputs, c) if c.parents else None,
        "decomposition": decomposition(inputs, c) if c.parents else None,
        "by_number_removed": removals_by_dose(inputs, chains),
    }


def everything(inputs: Inputs, variants: dict) -> dict:
    full = inputs.representative(ALL_COUNTS)
    ood = inputs.representative(config.OOD_COUNTS)
    controlled = inputs.controlled(config.OOD_COUNTS)
    chains = chain_rows(inputs, variants)
    return {
        "prediction_distributions": prediction_distributions(inputs, full),
        "risk_conditioned_disagreement": risk_conditioned_disagreement(inputs, full),
        "predictive_performance": predictive_performance(inputs, full),
        "geometric_comparison": geometric_comparison(inputs, full),
        "intervention": intervention(inputs, full),
        "second_draw_hindsight (exploratory)": second_draw_hindsight(inputs, ood),
        "secondary_contrasts": secondary_contrasts(inputs, ood),
        "h2b": h2b(inputs, ood),
        "marginal_js": marginal_js(inputs, ood),
        "physical_evidence": physical_evidence(inputs, ood),
        "controlled_details": controlled_details(inputs, controlled)
        if controlled.parents
        else None,
        "decomposition": decomposition(inputs, controlled) if controlled.parents else None,
        "dose_response": dose_response(inputs, chains),
        "placebo": placebo(inputs, chains),
    }
