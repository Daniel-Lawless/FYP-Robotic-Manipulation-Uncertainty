"""The Stage A report, from a complete, unstopped run whose evidence validates (validate.py).

Estimates are per candidate (root, action): q_hat = successes / valid draws, with the
proposal's Jeffreys interval (Beta(k + 1/2, M - k + 1/2), equal-tailed 95%; lower bound 0
at k = 0 and upper bound 1 at k = M). Technical failures are missing outcomes, reported
with the completion bounds [S/M, (S+T)/M]: these are missing-outcome bounds, not
confidence intervals. With M = 20 every estimate is coarse development evidence.

Populations are reported separately (broad, focused_grasp) and never pooled. Regime
summaries are equal-count standardised: the mean over the regime's counts of each count's
mean, so every distractor count weighs the same whatever its number of roots.
Nothing here decides anything: the review criteria are reported against their thresholds
for the owner, and Stage B is never launched from here.
"""

from __future__ import annotations

import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from robot_uncertainty.stochastic import plan as planning
from robot_uncertainty.stochastic import run as running
from robot_uncertainty.stochastic import validate

REGIMES = {
    "ID (D 0-4)": range(0, 5),
    "nonzero ID (D 1-4)": range(1, 5),
    "buffer (D 5)": range(5, 6),
    "OOD (D 6-8)": range(6, 9),
}
INTERIOR = (0.1, 0.9)
LEVEL = 0.95


def jeffreys(k: int, n: int, level: float = LEVEL) -> tuple[float, float] | None:
    if n == 0:
        return None
    from scipy.stats import beta

    a = (1 - level) / 2
    lo = 0.0 if k == 0 else float(beta.ppf(a, k + 0.5, n - k + 0.5))
    hi = 1.0 if k == n else float(beta.ppf(1 - a, k + 0.5, n - k + 0.5))
    return lo, hi


def candidates(
    plan: dict, executions: list[dict], roots: list[dict] | None = None, draws: int | None = None
) -> list[dict]:
    """Per (root, action): planned and valid draws, outcomes, q_hat and both intervals.
    roots and draws default to Stage A's (the combined analysis passes all roots and M)."""
    draws = plan["stage_a"]["draws"] if draws is None else draws
    roots = {r["root_id"]: r for r in (roots or [r for r in plan["roots"] if r["stage_a"]])}
    by = defaultdict(list)
    refs = {}
    for e in executions:
        if e["kind"] == "stochastic":
            by[(e["root_id"], e["slot"])].append(e)
        elif e["kind"] == "reference":
            refs[(e["root_id"], e["slot"])] = e
    out = []
    for rid, root in roots.items():
        for a in root["actions"]:
            es = by[(rid, a["slot"])]
            s = sum(e["status"] == "success" for e in es)
            f = sum(e["status"] in ("failure", "abort") for e in es)
            t = sum(e["status"] == "technical" for e in es)
            valid = s + f
            ref = refs.get((rid, a["slot"]))
            out.append(
                {
                    "root_id": rid,
                    "count": root["count"],
                    "component": root["component"],
                    "slot": a["slot"],
                    "is_baseline": a["is_baseline"],
                    "c_grasp_mm": a["c_grasp_mm"],
                    "planned": draws,
                    "executed": len(es),
                    "valid": valid,
                    "successes": s,
                    "failures": f,
                    "technical": t,
                    "q_hat": s / valid if valid else None,
                    "jeffreys_95": jeffreys(s, valid),
                    "missing_outcome_bounds": [s / draws, (s + t) / draws],
                    "reference_status": None if ref is None else ref["status"],
                    "reference_y": None if ref is None else ref.get("y"),
                }
            )
    return out


def _equal_count(values_by_count: dict[int, list[float]]) -> float | None:
    means = [statistics.fmean(v) for v in values_by_count.values() if v]
    return statistics.fmean(means) if means else None


def interior(q: float | None) -> bool:
    return q is not None and INTERIOR[0] <= q <= INTERIOR[1]


def population_summary(cands: list[dict], component: str) -> dict:
    """By count and by regime. Regime summaries are equal-count standardised over the counts
    that have at least one estimate; the counts and candidates without one are reported."""
    here = [c for c in cands if c["component"] == component]
    out = {"by_count": {}, "by_regime": {}}
    for d in sorted({c["count"] for c in here}):
        cs = [c for c in here if c["count"] == d]
        qs = [c["q_hat"] for c in cs if c["q_hat"] is not None]
        out["by_count"][d] = {
            "candidates": len(cs),
            "candidates_with_estimate": len(qs),
            "candidates_without_estimate": len(cs) - len(qs),
            "roots": len({c["root_id"] for c in cs}),
            "mean_q_hat": statistics.fmean(qs) if qs else None,
            "interior": sum(interior(q) for q in qs),
            "q_hat_zero": sum(q == 0.0 for q in qs),
            "q_hat_one": sum(q == 1.0 for q in qs),
            "technical": sum(c["technical"] for c in cs),
            "q_hats": [None if c["q_hat"] is None else round(c["q_hat"], 4) for c in cs],
        }
    for name, counts in REGIMES.items():
        cs = [c for c in here if c["count"] in counts]
        if not cs:
            continue
        q_by = defaultdict(list)
        i_by = defaultdict(list)
        for c in cs:
            if c["q_hat"] is not None:
                q_by[c["count"]].append(c["q_hat"])
                i_by[c["count"]].append(float(interior(c["q_hat"])))
        declared = [d for d in counts]
        with_estimates = sorted(q_by)
        out["by_regime"][name] = {
            "declared_counts": declared,
            "counts_with_estimates": with_estimates,
            "missing_counts": [d for d in declared if d not in q_by],
            "weight_per_count": None if not with_estimates else 1 / len(with_estimates),
            "candidates": len(cs),
            "candidates_with_estimate": sum(c["q_hat"] is not None for c in cs),
            "candidates_without_estimate": sum(c["q_hat"] is None for c in cs),
            "mean_q_hat_equal_count": _equal_count(q_by),
            "interior_fraction_equal_count": _equal_count(i_by),
            "interior_candidates": sum(interior(c["q_hat"]) for c in cs),
        }
    return out


def paired(
    plan: dict,
    executions: list[dict],
    cands: list[dict],
    roots: list[dict] | None = None,
    draws: int | None = None,
) -> dict:
    """The two actions of each root under common random numbers. Two contrasts, reported
    separately (alternative minus baseline):
    - marginal: q_hat(alternative) - q_hat(baseline), each over its own valid draws (the
      denominators can differ when technical failures are present);
    - CRN: over complete pairs only (both actions valid on the same draw),
      (n01 - n10) / n_pairs, where n01 counts draws with baseline 0 and alternative 1.
    Incomplete pairs are counted as missing, never imputed. roots and draws as candidates."""
    base = {
        r["root_id"]: next(a["slot"] for a in r["actions"] if a["is_baseline"])
        for r in (roots or [r for r in plan["roots"] if r["stage_a"]])
    }
    ys = {}
    for e in executions:
        if e["kind"] == "stochastic":
            ys[(e["root_id"], e["rollout"], e["slot"])] = e.get("y")
    draws = plan["stage_a"]["draws"] if draws is None else draws
    q = {(c["root_id"], c["slot"]): c for c in cands}
    rows = []
    for rid, b in sorted(base.items()):
        root = next(r for r in plan["roots"] if r["root_id"] == rid)
        joint = Counter({k: 0 for k in ("11", "10", "01", "00")})
        missing = 0
        for r in range(draws):
            yb, ya = ys.get((rid, r, b)), ys.get((rid, r, 1 - b))
            if yb is None or ya is None:
                missing += 1
            else:
                joint[f"{yb}{ya}"] += 1
        n = sum(joint.values())
        cb, ca = q[(rid, b)], q[(rid, 1 - b)]
        rows.append(
            {
                "root_id": rid,
                "count": root["count"],
                "component": root["component"],
                "joint": dict(joint),
                "planned_pairs": draws,
                "complete_pairs": n,
                "incomplete_pairs": missing,
                "crn_contrast": (joint["01"] - joint["10"]) / n if n else None,
                "q_baseline": cb["q_hat"],
                "valid_baseline": cb["valid"],
                "q_alternative": ca["q_hat"],
                "valid_alternative": ca["valid"],
                "marginal_difference": None
                if ca["q_hat"] is None or cb["q_hat"] is None
                else ca["q_hat"] - cb["q_hat"],
                "denominators_differ": ca["valid"] != cb["valid"],
            }
        )
    out = {"roots": rows}
    for component in ("broad", "focused_grasp"):
        rs = [r for r in rows if r["component"] == component]
        if not rs:
            continue
        joint = Counter()
        for r in rs:
            joint.update(r["joint"])
        crn = [r["crn_contrast"] for r in rs if r["crn_contrast"] is not None]
        marg = [r["marginal_difference"] for r in rs if r["marginal_difference"] is not None]
        out[component] = {
            "roots": len(rs),
            "joint_counts": dict(joint),
            "complete_pairs": sum(r["complete_pairs"] for r in rs),
            "incomplete_pairs": sum(r["incomplete_pairs"] for r in rs),
            "roots_with_incomplete_pairs": sum(r["incomplete_pairs"] > 0 for r in rs),
            "crn_contrast_mean_over_roots": statistics.fmean(crn) if crn else None,
            "crn_contrast_roots": len(crn),
            "marginal_difference_mean_over_roots": statistics.fmean(marg) if marg else None,
            "marginal_difference_roots": len(marg),
            "roots_with_unequal_denominators": sum(r["denominators_differ"] for r in rs),
            "roots_with_beneficial_switch_draws": sum(r["joint"]["01"] > 0 for r in rs),
            # Potential intervention opportunities: roots whose complete-pair CRN contrast
            # is at least 0.1 in magnitude (development evidence at M = 20, not a matched
            # or tested effect); the marginal difference is shown alongside.
            "intervention_opportunities": [
                {
                    k: r[k]
                    for k in (
                        "root_id",
                        "count",
                        "crn_contrast",
                        "complete_pairs",
                        "incomplete_pairs",
                        "marginal_difference",
                        "valid_baseline",
                        "valid_alternative",
                        "joint",
                    )
                }
                for r in rs
                if r["crn_contrast"] is not None and abs(r["crn_contrast"]) >= 0.1
            ],
        }
    return out


def _quantiles(values: list[float]) -> dict | None:
    if not values:
        return None
    v = sorted(values)

    def q(p):
        return v[min(len(v) - 1, int(round(p * (len(v) - 1))))]

    return {"n": len(v), "min": v[0], "p10": q(0.1), "median": q(0.5), "p90": q(0.9), "max": v[-1]}


def diagnostics_summary(executions: list[dict]) -> dict:
    complete = [e for e in executions if e["status"] != "technical" and e["kind"] != "repeat"]
    anomalies = Counter(
        a for e in executions if e["kind"] != "repeat" for a in e.get("anomalies", [])
    )
    held = [e["held"] for e in complete if "held" in e]
    stages = defaultdict(Counter)
    for e in complete:
        regime = next(
            (n for n, r in REGIMES.items() if e["count"] in r and "nonzero" not in n), None
        )
        stages[f"{e['component']} {regime}"][e["failure_stage"] or "success"] += 1
    timeouts = Counter(t for e in complete for t in e.get("timeouts", []))
    return {
        "anomaly_counts": dict(sorted(anomalies.items())),
        "held_reconstruction_exact": sum(
            h.get("reconstruction", {}).get("exact", False) for h in held
        ),
        "held_evaluated": len(held),
        "held_carried_max_distance_mm": _quantiles(
            [h["carried"]["max"]["distance_mm"] for h in held if "carried" in h]
        ),
        "held_at_close_distance_mm": _quantiles(
            [h["at_close"]["distance_mm"] for h in held if "at_close" in h]
        ),
        "held_grasp_check_distance_mm": _quantiles(
            [h["grasp_check"]["distance_mm"] for h in held if "grasp_check" in h]
        ),
        "held_crossing_executions": sum(h.get("carried", {}).get("crossings", 0) > 0 for h in held),
        "dropped": sum(e["dropped"] for e in complete),
        "grasp_failures": sum(not e["grasp"]["success"] for e in complete),
        "failure_stages": {k: dict(v) for k, v in sorted(stages.items())},
        "timeouts": dict(timeouts),
        "min_joint_margin_rad": _quantiles([e["wrist"]["min_joint_margin_rad"] for e in complete]),
        "min_margin_joint": dict(Counter(e["wrist"]["min_margin_joint"] for e in complete)),
        "joint7_min_margin_rad": _quantiles(
            [e["wrist"]["joint7_min_margin_rad"] for e in complete]
        ),
        "joint_limit_proximity": sum(e["wrist"]["joint_limit_proximity"] for e in complete),
        "command_clipped_executions": sum(
            e["wrist"]["command_clipped_steps"] > 0 for e in complete
        ),
        "actuator_saturated_executions": sum(
            e["wrist"]["actuator_saturated_steps"] > 0 for e in complete
        ),
        "successes_with_scene_diagnostics": [
            {
                "unit_id": e["unit_id"],
                "flags": {k: v for k, v in e["flags"].items() if v},
                "max_distractor_final_displacement_mm": e["scene"][
                    "max_distractor_final_displacement_mm"
                ],
                "max_distractor_peak_displacement_mm": e["scene"][
                    "max_distractor_peak_displacement_mm"
                ],
            }
            for e in complete
            if e["y"] == 1
            and set(e.get("anomalies", []))
            & {"success_scene_diagnostic", "success_distractor_shove"}
        ],
        "wrist_by_outcome": _wrist_by_outcome(complete),
        "trace_warnings": sum(sum(e.get("trace_counters", {}).values()) > 0 for e in executions),
    }


def _wrist_by_outcome(complete: list[dict]) -> dict:
    """Wrist and controller measurements split by outcome (success or earliest failure
    stage), to show whether limit proximity, clipping or saturation concentrate in failures.
    Joint margins are measured; clipping and saturation are counts of control steps."""
    groups = defaultdict(list)
    for e in complete:
        groups[e["failure_stage"] or "success"].append(e["wrist"])
    return {
        stage: {
            "executions": len(ws),
            "joint_limit_proximity": sum(w["joint_limit_proximity"] for w in ws),
            "joint7_min_margin_rad": _quantiles([w["joint7_min_margin_rad"] for w in ws]),
            "command_clipped_steps": _quantiles([w["command_clipped_steps"] for w in ws]),
            "actuator_saturated_steps": _quantiles([w["actuator_saturated_steps"] for w in ws]),
        }
        for stage, ws in sorted(groups.items())
    }


def analyse(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    run, plan = running.load_run(run_dir)
    if run.get("stage") != "A":
        raise validate.RunError("this is the Stage A report; analyse Stage B with `combined`")
    # Only a complete, unstopped run whose shards, records and aggregate all validate.
    v = validate.validate_aggregate(run_dir, run, plan)
    agg, executions, timing = v["aggregate"], v["executions"], v["timing"]
    cands = candidates(plan, executions)
    stochastic = [e for e in executions if e["kind"] == "stochastic"]
    refs = [e for e in executions if e["kind"] == "reference"]
    repeats = [e for e in executions if e["kind"] == "repeat"]
    technical = [e for e in executions if e["status"] == "technical"]
    d0 = [e for e in stochastic if e["count"] == 0 and e["status"] != "technical"]
    broad = [c for c in cands if c["component"] == "broad" and c["q_hat"] is not None]
    by_regime_broad = population_summary(cands, "broad")["by_regime"]
    secs = [t["seconds"] for t in timing]
    sizes = [t["record_bytes"] for t in timing if t["record_bytes"]]
    report = {
        "run": {
            k: run[k]
            for k in ("run_id", "mode", "study", "plan_sha256", "units", "implementation_id")
        },
        "accounting": {
            "executions": len(executions),
            "stochastic": len(stochastic),
            "references": len(refs),
            "repeats": len(repeats),
            "status_counts": dict(Counter(e["status"] for e in executions)),
            "technical": [
                {
                    "unit_id": e["unit_id"],
                    "cause": e.get("technical_cause"),
                    "error": e.get("error", "")[:300],
                    "has_record": e["has_record"],
                }
                for e in technical
            ],
            "technical_rate": len(technical) / len(executions) if executions else None,
            "fatal": False,  # a stopped run does not validate, so it is never analysed
            "complete": agg["complete"],
            "planned_executions": agg["planned_executions"],
        },
        "reproducibility": v["repeats"],
        "d0_reliability": {
            "stochastic_valid": len(d0),
            "successes": sum(e["y"] == 1 for e in d0),
            "rate": sum(e["y"] == 1 for e in d0) / len(d0) if d0 else None,
            "references": [e["status"] for e in refs if e["count"] == 0],
        },
        "q_hat_distribution": {
            "all_candidates": len(cands),
            "broad_interior_fraction_g2": sum(interior(c["q_hat"]) for c in broad) / len(broad)
            if broad
            else None,
            "interior_candidates": [
                {
                    k: c[k]
                    for k in (
                        "root_id",
                        "slot",
                        "count",
                        "component",
                        "q_hat",
                        "jeffreys_95",
                        "c_grasp_mm",
                    )
                }
                for c in cands
                if interior(c["q_hat"])
            ],
        },
        "populations": {
            comp: population_summary(cands, comp) for comp in ("broad", "focused_grasp")
        },
        "interior_coverage_broad": {
            "ID": by_regime_broad.get("ID (D 0-4)", {}).get("interior_fraction_equal_count"),
            "OOD": by_regime_broad.get("OOD (D 6-8)", {}).get("interior_fraction_equal_count"),
        },
        "paired": paired(plan, executions, cands),
        "diagnostics": diagnostics_summary(executions),
        "resources": {
            "execution_seconds": _quantiles(secs),
            "execution_seconds_total": sum(secs),
            "record_bytes": _quantiles(sizes),
            "retained_replays": agg["retained_replays"],
            "retained_replay_bytes": agg["retained_replay_bytes"],
        },
        "candidates": cands,
    }
    report["review_criteria"] = review(report)
    return report


def review(r: dict) -> list[dict]:
    """The Stage A review criteria against their thresholds (for the owner; decides
    nothing)."""
    acc, rep, d0 = r["accounting"], r["reproducibility"], r["d0_reliability"]
    diag = r["diagnostics"]
    cov = r["interior_coverage_broad"]
    return [
        {
            "criterion": "zero fatal integrity errors",
            "value": acc["fatal"],
            "met": not acc["fatal"],
        },
        {
            "criterion": "every predetermined reproducibility repeat approved by R4",
            "value": f"{rep['approved']}/{rep['planned']} approved, "
            f"{rep['unresolved']} unresolved, {rep['disagree']} disagree",
            "met": rep["approved"] == rep["planned"],
        },
        {
            "criterion": "technical failure rate < 0.5% (operational warning)",
            "value": acc["technical_rate"],
            "met": (acc["technical_rate"] or 0) < 0.005,
        },
        {
            "criterion": "D = 0 success >= 95% (operational warning)",
            "value": d0["rate"],
            "met": d0["rate"] is not None and d0["rate"] >= 0.95,
        },
        {
            "criterion": "HELD_RADIUS reconstruction exact on every execution",
            "value": f"{diag['held_reconstruction_exact']}/{diag['held_evaluated']}",
            "met": diag["held_reconstruction_exact"] == diag["held_evaluated"],
        },
        {
            "criterion": "suspected HELD_RADIUS criterion failures (to examine)",
            "value": {
                k: diag["anomaly_counts"].get(k, 0)
                for k in (
                    "held_criterion_grasp",
                    "held_criterion_drop",
                    "placement_proxy_despite_grasp_or_drop",
                )
            },
            "met": None,
        },
        {
            "criterion": "controller or wrist-limit concentration in failures (to examine)",
            "value": {
                stage: {
                    "executions": w["executions"],
                    "joint_limit_proximity": w["joint_limit_proximity"],
                }
                for stage, w in diag["wrist_by_outcome"].items()
            },
            "met": None,
        },
        {
            "criterion": "intermediate-risk candidates in broad ID and broad OOD",
            "value": cov,
            "met": bool(cov["ID"]) and bool(cov["OOD"]),
        },
        {
            "criterion": "successes with scene diagnostics (to examine)",
            "value": len(diag["successes_with_scene_diagnostics"]),
            "met": None,
        },
    ]


def _fmt(v, digits=3):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def markdown(r: dict) -> str:
    lines = [f"# Stage A report ({r['run']['mode']} run {r['run']['run_id'][:12]})", ""]
    lines += [
        f"Study `{r['run']['study']}`, plan `{r['run']['plan_sha256'][:16]}`, "
        f"implementation `{r['run']['implementation_id'][:16]}`.",
        "",
    ]
    acc = r["accounting"]
    lines += [
        "## 1. Accounting",
        "",
        f"{acc['executions']} executions ({acc['stochastic']} stochastic, "
        f"{acc['references']} references, {acc['repeats']} repeats): "
        f"{acc['status_counts']}. Technical rate {_fmt(acc['technical_rate'], 4)}; "
        f"fatal: {acc['fatal']}.",
        "",
    ]
    rep = r["reproducibility"]
    lines += [
        "## 2. Reproducibility",
        "",
        f"{rep['approved']}/{rep['planned']} predetermined repeats approved by R4 "
        f"(complete records, identical, same record_id); {rep['unresolved']} unresolved, "
        f"{rep['disagree']} disagree.",
        "",
    ]
    for row in rep["rows"]:
        if row["resolution"] != "approved":
            lines.append(f"- {row['unit_id']}: {row['resolution']} {row.get('reasons')}")
    lines.append("")
    d0 = r["d0_reliability"]
    lines += [
        "## 3. D = 0 reliability",
        "",
        f"{d0['successes']}/{d0['stochastic_valid']} stochastic successes "
        f"({_fmt(d0['rate'])}); references {d0['references']}.",
        "",
    ]
    lines += [
        "## 4–6. Success probabilities by population and count",
        "",
        "Regime summaries are equal-count standardised: each distractor count in the "
        "regime has weight 1/(number of counts), split equally over that count's "
        "candidates, so counts with more roots (D = 1-8 versus D = 0) do not dominate. "
        "Broad and focused_grasp are never pooled. Interior = q̂ in [0.1, 0.9].",
        "",
    ]
    for comp, pop in r["populations"].items():
        lines += [
            f"### {comp}",
            "",
            "| D | candidates | mean q̂ | interior | q̂=0 | q̂=1 | technical |",
            "|---|---|---|---|---|---|---|",
        ]
        for d, v in pop["by_count"].items():
            lines.append(
                f"| {d} | {v['candidates']} | {_fmt(v['mean_q_hat'])} | "
                f"{v['interior']} | {v['q_hat_zero']} | {v['q_hat_one']} | "
                f"{v['technical']} |"
            )
        lines += [
            "",
            "| regime | candidates (with estimate) | counts with estimates / declared "
            "| missing counts | mean q̂ (eq.) | interior fraction (eq.) |",
            "|---|---|---|---|---|---|",
        ]
        for name, v in pop["by_regime"].items():
            lines.append(
                f"| {name} | {v['candidates']} ({v['candidates_with_estimate']}) "
                f"| {len(v['counts_with_estimates'])}/{len(v['declared_counts'])} "
                f"| {v['missing_counts'] or '—'} | {_fmt(v['mean_q_hat_equal_count'])} "
                f"| {_fmt(v['interior_fraction_equal_count'])} |"
            )
        lines.append("")
    q = r["q_hat_distribution"]
    lines += [
        f"Broad interior fraction (G2 measure, unweighted): "
        f"{_fmt(q['broad_interior_fraction_g2'])}; interior candidates: "
        f"{len(q['interior_candidates'])}.",
        "",
    ]
    lines += [
        "## 7–9. Paired actions (common random numbers)",
        "",
        "Two contrasts, alternative minus baseline, reported separately: the valid-only "
        "marginal difference q̂(alt) − q̂(base), each over its own valid draws (denominators "
        "may differ when technical failures are present), and the complete-pair CRN "
        "contrast (n01 − n10)/n over draws where both actions are valid. Incomplete pairs "
        "are counted, never imputed.",
        "",
        "| population | roots | complete pairs | incomplete pairs | mean CRN contrast "
        "(roots) | mean marginal difference (roots) | unequal denominators | "
        "intervention opportunities (abs CRN ≥ 0.1) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for comp in ("broad", "focused_grasp"):
        if comp in r["paired"]:
            x = r["paired"][comp]
            lines.append(
                f"| {comp} | {x['roots']} | {x['complete_pairs']} | {x['incomplete_pairs']} "
                f"| {_fmt(x['crn_contrast_mean_over_roots'])} ({x['crn_contrast_roots']}) "
                f"| {_fmt(x['marginal_difference_mean_over_roots'])} "
                f"({x['marginal_difference_roots']}) "
                f"| {x['roots_with_unequal_denominators']} "
                f"| {len(x['intervention_opportunities'])} |"
            )
    lines.append("")
    diag = r["diagnostics"]
    lines += [
        "## 10–13. Diagnostics",
        "",
        "```",
        json.dumps(
            {k: v for k, v in diag.items() if k != "successes_with_scene_diagnostics"}, indent=1
        ),
        "```",
        "",
        f"Successes with scene diagnostics: {len(diag['successes_with_scene_diagnostics'])}.",
        "",
    ]
    lines += ["## 14. Resources", "", "```", json.dumps(r["resources"], indent=1), "```", ""]
    lines += [
        "## Review criteria (owner review; nothing is decided here)",
        "",
        "| criterion | value | met |",
        "|---|---|---|",
    ]
    for c in r["review_criteria"]:
        lines.append(f"| {c['criterion']} | {c['value']} | {c['met']} |")
    lines += [
        "",
        "Missing-outcome bounds [S/M, (S+T)/M] and Jeffreys intervals are per "
        "candidate in analysis.json. Bounds are not confidence intervals.",
        "",
    ]
    return "\n".join(lines)


def write_report(run_dir: Path, out: Path | None = None) -> Path:
    out = Path(out) if out else Path(run_dir) / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    r = analyse(run_dir)
    (out / "analysis.json").write_bytes(planning.canonical_json(_jsonable(r)))
    (out / "REPORT.md").write_text(markdown(r))
    return out


def _jsonable(v):
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v
