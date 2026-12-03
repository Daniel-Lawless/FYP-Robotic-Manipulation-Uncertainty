"""The combined Stage A + Stage B feasibility analysis (development evidence, not a dataset).

Each run is validated independently and completely (shards, records, aggregate; a run with
any FATAL or HALTED record does not validate). The Stage B run must bind exactly this Stage A
run (run.json stage_a: identities and aggregate), and both runs' retained execution
identities must share one physical contract (validate.contract_compatibility). The two
schedules must then be disjoint and their union the full design: both references and draws
0..M-1 of both actions on every root, plus each stage's predetermined repeats. Every
execution keeps its source run (stage and run_id); nothing is copied between runs.

Estimates are per candidate (root, action) over its M = 50 planned draws, as in the Stage A
report (analyse.py): q_hat over valid draws, Jeffreys interval, missing-outcome bounds.
Contrasts are alternative minus baseline per root, in two forms kept separate under
missingness: the complete-pair CRN contrast (draws where both actions are valid) and the
valid-only marginal difference. Thresholds are inclusive (|contrast| >= t). The estimated
retrospective oracle headroom of a root is max(0, contrast): the gain from choosing the
better action as estimated from these same draws, which is optimistic (selection on noisy
estimates). Regime summaries are equal-count standardised (each distractor count weighs the
same, whatever its number of roots: D = 0 has 8 broad roots, D = 1..8 have 12 broad and 4
focused_grasp). focused_grasp has no D = 0 cell by design: that absence is structural, not
missing data. Nothing here decides anything.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from robot_uncertainty.stochastic import analyse, validate
from robot_uncertainty.stochastic import plan as planning
from robot_uncertainty.stochastic import run as running
from robot_uncertainty.stochastic.validate import EvidenceError

REGIMES = {"all (D 0-8)": range(0, 9), **analyse.REGIMES}
BANDS = {"[0.10, 0.90]": (0.10, 0.90), "[0.15, 0.85]": (0.15, 0.85)}
STRATA = {  # four interior strata partitioning [0.10, 0.90]
    "[0.10, 0.30)": (0.10, 0.30, False),
    "[0.30, 0.50)": (0.30, 0.50, False),
    "[0.50, 0.70)": (0.50, 0.70, False),
    "[0.70, 0.90]": (0.70, 0.90, True),
}
THRESHOLDS = (0.10, 0.20)
EPS = 1e-9  # contrasts are differences of ratios: compare thresholds with this tolerance
TECHNICAL_REVIEW_RATE = 0.005  # the scientific review criterion (not the operational halt)
INTERPRETATION = (
    "Development evidence for the feasibility of a stochastic risk dataset: a fixed noise law "
    "on a fixed frozen plan, M = 50 draws per candidate. Estimates, contrasts, oracle headroom "
    "and strata describe these roots only; they are not tested effects, not dataset labels, "
    "and they decide nothing."
)


# --- the union of the two schedules -------------------------------------------------------------


def design(plan: dict, stage_a: dict, stage_b: dict) -> Counter:
    """Unit kinds of the full design, independent of how the stages split it."""
    m = planning.SPECS[plan["spec"]["study"]].master_draws
    n = len(plan["roots"])
    return Counter(
        stochastic=2 * m * n,
        reference=2 * n,
        repeat=sum(len(r["order"]) for s in (stage_a, stage_b) for r in s["repeats"]),
    )


def design_ids(plan: dict, stage_a: dict, stage_b: dict) -> set[str]:
    m = planning.SPECS[plan["spec"]["study"]].master_draws
    ids = set()
    for r in plan["roots"]:
        rid = r["root_id"]
        ids |= {f"{rid}/ref/a{s}" for s in (0, 1)}
        ids |= {f"{rid}/r{k:02d}/a{s}" for k in range(m) for s in (0, 1)}
    for stage in (stage_a, stage_b):
        for rep in stage["repeats"]:
            ids |= {f"{rep['root_id']}/rep{rep['rollout']:02d}/a{s}" for s in rep["order"]}
    return ids


def combine(plan: dict, runs: list[tuple[dict, dict, list[dict]]]) -> list[dict]:
    """runs: (run, its plan view, its executions) for Stage A then Stage B. The stages'
    units must be disjoint with the full design as their union; each run's executions
    exactly one per planned unit (schedule order, every planned identity); no execution
    twice. Returns the executions, Stage A's then Stage B's, each with its source run."""
    problems = []
    definitions = [validate.stage_definition(view) for _, view, _ in runs]
    units_of = [validate.schedule(view) for _, view, _ in runs]
    planned = Counter(u["unit_id"] for units in units_of for u in units)
    twice = sorted(k for k, n in planned.items() if n > 1)
    if twice:
        problems.append(f"units planned in both stages: {twice[:5]}")
    want = design_ids(plan, *definitions)
    if set(planned) != want:
        problems.append(
            f"the schedules' union is not the design: missing {sorted(want - set(planned))[:5]}, "
            f"extra {sorted(set(planned) - want)[:5]}"
        )
    seen, out = Counter(), []
    for (run, _, executions), units in zip(runs, units_of, strict=True):
        ids = [e["unit_id"] for e in executions]
        if ids != [u["unit_id"] for u in units]:
            gone = sorted({u["unit_id"] for u in units} - set(ids))
            dup = sorted(k for k, n in Counter(ids).items() if n > 1)
            problems.append(
                f"Stage {run['stage']}: executions are not one per planned unit "
                f"(missing {gone[:5]}, duplicated {dup[:5]})"
            )
            continue
        for u, e in zip(units, executions, strict=True):
            wrong = [k for k in validate.UNIT_FIELDS if e.get(k) != u[k]]
            if wrong:
                problems.append(f"{u['unit_id']}: substituted {wrong}")
            seen[e["unit_id"]] += 1
            out.append({**e, "source": {"stage": run["stage"], "run_id": run["run_id"]}})
    problems += [f"{k} executed in both runs" for k, n in seen.items() if n > 1][:5]
    kinds = Counter(e["kind"] for e in out)
    expected = design(plan, *definitions)
    if not problems and kinds != expected:
        problems.append(f"combined kinds {dict(kinds)} are not the design's {dict(expected)}")
    if problems:
        raise EvidenceError(f"the combined evidence is not the design: {problems[:20]}")
    return out


# --- validation of the two runs ------------------------------------------------------------------


def load(stage_a_dir: Path, stage_b_dir: Path) -> dict:
    """Validate both runs independently, the binding and the physical contract; combine."""
    a_dir, b_dir = Path(stage_a_dir).resolve(), Path(stage_b_dir).resolve()
    a_run, a_plan = running.load_run(a_dir)
    b_run, b_plan = running.load_run(b_dir)
    if a_run.get("stage") != "A" or b_run.get("stage") != "B":
        raise EvidenceError("expected a Stage A run and a Stage B run")
    if a_run["plan_sha256"] != b_run["plan_sha256"]:
        raise EvidenceError("the runs are not of the same plan")
    if {a_run["mode"], b_run["mode"]} != {"scientific"}:
        raise EvidenceError("the combined analysis is of scientific runs only")
    va = validate.validate_aggregate(a_dir, a_run, a_plan)
    vb = validate.validate_aggregate(b_dir, b_run, b_plan)
    binding = validate.stage_a_binding(a_dir, a_run, va)
    if b_run.get("stage_a") != binding:
        diff = sorted(k for k in binding if (b_run.get("stage_a") or {}).get(k) != binding[k])
        raise EvidenceError(f"Stage B is not bound to this validated Stage A run: {diff}")
    if not b_run["compatibility"]["compatible"]:
        raise EvidenceError("Stage B was created without a compatible physical contract")
    compat = validate.contract_compatibility(va["identities"], vb["identities"])
    if not compat["compatible"]:
        raise EvidenceError(f"incompatible physical contracts: {compat['problems']}")
    plan = a_plan  # Stage A's view is the verified plan itself
    return {
        "plan": plan,
        "runs": {"A": (a_dir, a_run, va), "B": (b_dir, b_run, vb)},
        "compatibility": compat,
        "executions": combine(
            plan, [(a_run, a_plan, va["executions"]), (b_run, b_plan, vb["executions"])]
        ),
    }


# --- estimates ---------------------------------------------------------------------------------


def _strata_labels(q: float | None) -> list[str]:
    if q is None:
        return ["no estimate"]
    out = ["q_hat = 0" if q == 0.0 else "q_hat = 1" if q == 1.0 else "0 < q_hat < 1"]
    out += [name for name, (lo, hi) in BANDS.items() if lo - EPS <= q <= hi + EPS]
    for name, (lo, hi, closed) in STRATA.items():
        if lo - EPS <= q and (q <= hi + EPS if closed else q < hi - EPS):
            out.append(f"stratum {name}")
    return out


def strata(cands: list[dict], component: str) -> dict:
    """Boundary, variation, band and interior-stratum counts (candidates and roots) by
    count and by regime, with equal-count band fractions for the regimes."""
    here = [c for c in cands if c["component"] == component]
    labels = (
        ["q_hat = 0", "q_hat = 1", "0 < q_hat < 1"]
        + list(BANDS)
        + [f"stratum {s}" for s in STRATA]
        + ["no estimate"]
    )

    def table(cs):
        return {
            k: {
                "candidates": sum(k in _strata_labels(c["q_hat"]) for c in cs),
                "roots": len({c["root_id"] for c in cs if k in _strata_labels(c["q_hat"])}),
            }
            for k in labels
        }

    out = {"by_count": {}, "by_regime": {}}
    for d in sorted({c["count"] for c in here}):
        out["by_count"][d] = table([c for c in here if c["count"] == d])
    for name, counts in REGIMES.items():
        cs = [c for c in here if c["count"] in counts]
        if not cs:
            continue
        row = table(cs)
        for band in BANDS:
            by = defaultdict(list)
            for c in cs:
                if c["q_hat"] is not None:
                    by[c["count"]].append(float(band in _strata_labels(c["q_hat"])))
            row[band]["fraction_equal_count"] = analyse._equal_count(by)
        out["by_regime"][name] = row
    return out


def contrast_summary(rows: list[dict], key: str) -> dict:
    by = defaultdict(list)
    for r in rows:
        if r[key] is not None:
            by[r["count"]].append(r[key])
    values = [v for vs in by.values() for v in vs]
    out = {
        "roots": len(rows),
        "roots_with_contrast": len(values),
        "roots_without_contrast": len(rows) - len(values),
        "counts_with_contrast": sorted(by),
        "mean_signed_equal_count": analyse._equal_count(by),
        "mean_absolute_equal_count": analyse._equal_count(
            {d: [abs(v) for v in vs] for d, vs in by.items()}
        ),
        "oracle_headroom_equal_count": analyse._equal_count(
            {d: [max(0.0, v) for v in vs] for d, vs in by.items()}
        ),
    }
    for t in THRESHOLDS:
        out[f"beneficial_ge_{t:.2f}"] = sum(v >= t - EPS for v in values)
        out[f"harmful_le_-{t:.2f}"] = sum(v <= -t + EPS for v in values)
        out[f"absolute_ge_{t:.2f}"] = out[f"beneficial_ge_{t:.2f}"] + out[f"harmful_le_-{t:.2f}"]
    return out


def contrasts(paired_rows: list[dict], component: str) -> dict:
    """Signed contrasts, both forms, by regime and by count."""
    here = [r for r in paired_rows if r["component"] == component]
    out = {"by_regime": {}, "by_count": {}}
    for name, counts in REGIMES.items():
        rs = [r for r in here if r["count"] in counts]
        if rs:
            out["by_regime"][name] = {
                "complete_pair_crn": contrast_summary(rs, "crn_contrast"),
                "marginal_valid_only": contrast_summary(rs, "marginal_difference"),
                "roots_with_incomplete_pairs": sum(r["incomplete_pairs"] > 0 for r in rs),
                "roots_with_unequal_denominators": sum(r["denominators_differ"] for r in rs),
            }
    for d in sorted({r["count"] for r in here}):
        rs = [r for r in here if r["count"] == d]
        out["by_count"][d] = {
            "complete_pair_crn": contrast_summary(rs, "crn_contrast"),
            "marginal_valid_only": contrast_summary(rs, "marginal_difference"),
        }
    return out


def structure(plan: dict, component: str) -> dict:
    """Counts at which the population has no cell by design (structural absence)."""
    spec = planning.SPECS[plan["spec"]["study"]]
    absent = [d for d in spec.counts() if component not in spec.quota(d)]
    return {
        "structurally_absent_counts": absent,
        "note": "no cell by design (focused_grasp needs a distractor beside the target); "
        "not missing data, and excluded from every equal-count weight"
        if absent
        else None,
    }


def _technical_rate(executions: list[dict]) -> float | None:
    if not executions:
        return None
    return sum(e["status"] == "technical" for e in executions) / len(executions)


def analyse_combined(stage_a_dir: Path, stage_b_dir: Path) -> dict:
    return report(load(stage_a_dir, stage_b_dir))


def report(c: dict) -> dict:
    plan, executions = c["plan"], c["executions"]
    m = planning.SPECS[plan["spec"]["study"]].master_draws
    cands = analyse.candidates(plan, executions, roots=plan["roots"], draws=m)
    by_stage = defaultdict(Counter)
    for e in executions:
        if e["kind"] == "stochastic":
            by_stage[(e["root_id"], e["slot"])][e["source"]["stage"]] += 1
    for cand in cands:
        cand["draws_by_stage"] = dict(sorted(by_stage[(cand["root_id"], cand["slot"])].items()))
    pair = analyse.paired(plan, executions, cands, roots=plan["roots"], draws=m)
    stochastic = [e for e in executions if e["kind"] == "stochastic"]
    d0 = [e for e in stochastic if e["count"] == 0 and e["status"] != "technical"]
    runs = {}
    for stage, (run_dir, run, v) in c["runs"].items():
        ex = v["executions"]
        runs[stage] = {
            "run_dir": str(run_dir),
            "run_id": run["run_id"],
            "implementation_id": run["implementation_id"],
            "executions": len(ex),
            "kind_counts": dict(sorted(Counter(e["kind"] for e in ex).items())),
            "status_counts": dict(sorted(Counter(e["status"] for e in ex).items())),
            "technical": sum(e["status"] == "technical" for e in ex),
            "technical_rate": _technical_rate(ex),
            "operational_technical_halt": run["stop_conditions"]["technical_halt"],
            "fatal": False,
            "aggregate_sha256": planning.sha256_bytes((run_dir / "aggregate.json").read_bytes()),
        }
    rows = [
        {"stage": stage, **row}
        for stage, (_, _, v) in c["runs"].items()
        for row in v["repeats"]["rows"]
    ]
    rep = Counter(r["resolution"] for r in rows)
    populations = {}
    for comp in ("broad", "focused_grasp"):
        pop = analyse.population_summary(cands, comp)
        absent = structure(plan, comp)["structurally_absent_counts"]
        for v in pop["by_regime"].values():
            v["structurally_absent_counts"] = [d for d in v["missing_counts"] if d in absent]
            v["counts_without_estimates"] = [d for d in v["missing_counts"] if d not in absent]
        populations[comp] = {
            "structure": structure(plan, comp),
            "distribution": pop,
            "strata": strata(cands, comp),
            "contrasts": contrasts(pair["roots"], comp),
            "paired_totals": pair.get(comp),
        }
    complete = [e for e in executions if e["status"] != "technical" and e["kind"] != "repeat"]
    diag = analyse.diagnostics_summary(executions)
    broad_regimes = populations["broad"]["distribution"]["by_regime"]
    out = {
        "interpretation": INTERPRETATION,
        "plan_sha256": c["runs"]["A"][1]["plan_sha256"],
        "runs": runs,
        "compatibility": c["compatibility"],
        "accounting": {
            "executions": len(executions),
            "kind_counts": dict(sorted(Counter(e["kind"] for e in executions).items())),
            "status_counts": dict(sorted(Counter(e["status"] for e in executions).items())),
            "technical_rate": _technical_rate(executions),
            "technical_rate_stage_b": runs["B"]["technical_rate"],
            "fatal": False,
            "fatal_basis": "a run with any FATAL or HALTED record does not validate and is "
            "never analysed; both runs validated complete with no stop record",
            "candidates": len(cands),
            "draws_per_candidate": m,
            "executions_sha256": planning.sha256_bytes(validate.executions_bytes(executions)),
        },
        "reproducibility": {
            "planned": len(rows),
            "approved": rep["approved"],
            "unresolved": rep["unresolved"],
            "disagree": rep["disagree"],
            "rows": rows,
        },
        "d0_reliability": {
            "stochastic_valid": len(d0),
            "successes": sum(e["y"] == 1 for e in d0),
            "rate": sum(e["y"] == 1 for e in d0) / len(d0) if d0 else None,
            "references": [
                e["status"] for e in executions if e["kind"] == "reference" and e["count"] == 0
            ],
        },
        "populations": populations,
        "interior_coverage_broad": {
            "ID": broad_regimes.get("ID (D 0-4)", {}).get("interior_fraction_equal_count"),
            "OOD": broad_regimes.get("OOD (D 6-8)", {}).get("interior_fraction_equal_count"),
        },
        "diagnostics": diag,
        "diagnostic_denominators": {
            "complete_non_repeat_executions": len(complete),
            "non_repeat_executions": sum(e["kind"] != "repeat" for e in executions),
            "all_executions": len(executions),
            "note": "outcome, HELD, wrist and controller diagnostics are over complete "
            "(non-technical) non-repeat executions; anomaly counts over non-repeat "
            "executions; trace warnings over all executions",
        },
        "candidates": cands,
    }
    criteria = []
    for crit in analyse.review(out):
        if crit["criterion"].startswith("technical failure rate"):
            crit = {**crit, "criterion": "combined technical failure rate < 0.5% (review)"}
            criteria.append(
                {
                    "criterion": "Stage B technical failure rate < 0.5% (scientific review "
                    "criterion; the operational halt is > "
                    f"{runs['B']['operational_technical_halt']})",
                    "value": runs["B"]["technical_rate"],
                    "met": (runs["B"]["technical_rate"] or 0) < TECHNICAL_REVIEW_RATE,
                }
            )
        criteria.append(crit)
    out["review_criteria"] = criteria
    return out


# --- the report ----------------------------------------------------------------------------------


def _f(v, digits=3):
    return analyse._fmt(v, digits)


def markdown(r: dict) -> str:
    acc = r["accounting"]
    lines = [
        "# Combined Stage A + Stage B feasibility report",
        "",
        f"> {r['interpretation']}",
        "",
        f"Plan `{r['plan_sha256'][:16]}`. "
        + "; ".join(
            f"Stage {k}: run `{v['run_id'][:12]}`, implementation `{v['implementation_id'][:12]}`"
            for k, v in r["runs"].items()
        )
        + ".",
        "",
        "## 1. Accounting and status",
        "",
        "| run | executions | kinds | statuses | technical rate | operational halt "
        "| stop records (FATAL/HALTED) |",
        "|---|---|---|---|---|---|---|",
    ]
    for k, v in r["runs"].items():
        lines.append(
            f"| Stage {k} | {v['executions']} | {v['kind_counts']} | {v['status_counts']} "
            f"| {_f(v['technical_rate'], 4)} | > {v['operational_technical_halt']} "
            f"| {'none' if not v['fatal'] else 'present'} |"
        )
    lines += [
        f"| combined | {acc['executions']} | {acc['kind_counts']} | {acc['status_counts']} "
        f"| {_f(acc['technical_rate'], 4)} | — | none |",
        "",
        f"Stop records: {acc['fatal_basis']}. The < 0.5% technical rate is a review criterion, "
        "separate from each run's operational halt (1% of its executions).",
        "",
        "## 2. Physical contract and reproducibility",
        "",
        f"Compatible: {r['compatibility']['compatible']}; implementation ids "
        f"{r['compatibility']['implementation_ids']}; runner sources changed: "
        f"{r['compatibility']['runner_sources_changed'] or 'none'}.",
        "",
    ]
    rep = r["reproducibility"]
    lines += [
        f"{rep['approved']}/{rep['planned']} predetermined repeats approved by R4; "
        f"{rep['unresolved']} unresolved, {rep['disagree']} disagree.",
        "",
    ]
    d0 = r["d0_reliability"]
    lines += [
        f"D = 0: {d0['successes']}/{d0['stochastic_valid']} stochastic successes "
        f"({_f(d0['rate'])}).",
        "",
        "## 3. Populations (never pooled; regimes equal-count standardised)",
        "",
    ]
    for comp, pop in r["populations"].items():
        st = pop["structure"]
        lines += [f"### {comp}", ""]
        if st["structurally_absent_counts"]:
            lines += [
                f"Structurally absent counts {st['structurally_absent_counts']}: {st['note']}.",
                "",
            ]
        lines += [
            "| D | candidates | mean q̂ | q̂=0 | q̂=1 | 0<q̂<1 | [0.10,0.90] | [0.15,0.85] "
            "| strata (cand/roots) | technical |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for d, v in pop["distribution"]["by_count"].items():
            s = pop["strata"]["by_count"][d]
            strat = " · ".join(
                f"{s[f'stratum {k}']['candidates']}/{s[f'stratum {k}']['roots']}" for k in STRATA
            )
            lines.append(
                f"| {d} | {v['candidates']} | {_f(v['mean_q_hat'])} | {v['q_hat_zero']} "
                f"| {v['q_hat_one']} | {s['0 < q_hat < 1']['candidates']} "
                f"| {s['[0.10, 0.90]']['candidates']} | {s['[0.15, 0.85]']['candidates']} "
                f"| {strat} | {v['technical']} |"
            )
        lines += [
            "",
            f"Strata: {', '.join(STRATA)} (candidates/roots).",
            "",
            "| regime | counts with estimates | structurally absent | mean q̂ (eq.) "
            "| [0.10,0.90] (eq.) | [0.15,0.85] (eq.) |",
            "|---|---|---|---|---|---|",
        ]
        for name, v in pop["distribution"]["by_regime"].items():
            s = pop["strata"]["by_regime"].get(name, {})
            lines.append(
                f"| {name} | {v['counts_with_estimates']} "
                f"| {v['structurally_absent_counts'] or '—'} "
                f"| {_f(v['mean_q_hat_equal_count'])} "
                f"| {_f(s.get('[0.10, 0.90]', {}).get('fraction_equal_count'))} "
                f"| {_f(s.get('[0.15, 0.85]', {}).get('fraction_equal_count'))} |"
            )
        lines += [
            "",
            "Contrasts (alternative − baseline; CRN = complete pairs, marginal = valid-only):",
            "",
            "| regime | form | roots (with) | mean signed (eq.) | mean abs (eq.) "
            "| ≥ +0.10 | ≤ −0.10 | abs ≥ 0.10 | ≥ +0.20 | ≤ −0.20 | abs ≥ 0.20 "
            "| oracle headroom (eq.) |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for name, v in pop["contrasts"]["by_regime"].items():
            for form in ("complete_pair_crn", "marginal_valid_only"):
                x = v[form]
                lines.append(
                    f"| {name} | {form} | {x['roots']} ({x['roots_with_contrast']}) "
                    f"| {_f(x['mean_signed_equal_count'])} "
                    f"| {_f(x['mean_absolute_equal_count'])} "
                    f"| {x['beneficial_ge_0.10']} | {x['harmful_le_-0.10']} "
                    f"| {x['absolute_ge_0.10']} "
                    f"| {x['beneficial_ge_0.20']} | {x['harmful_le_-0.20']} "
                    f"| {x['absolute_ge_0.20']} "
                    f"| {_f(x['oracle_headroom_equal_count'])} |"
                )
        lines.append("")
    dd = r["diagnostic_denominators"]
    lines += [
        "## 4. Diagnostics",
        "",
        f"Denominators: {dd['note']} ({dd['complete_non_repeat_executions']} complete "
        f"non-repeat, {dd['non_repeat_executions']} non-repeat, {dd['all_executions']} all).",
        "",
        "```",
        json.dumps(
            {k: v for k, v in r["diagnostics"].items() if k != "successes_with_scene_diagnostics"},
            indent=1,
        ),
        "```",
        "",
        "## Review criteria (owner review; nothing is decided here)",
        "",
        "| criterion | value | met |",
        "|---|---|---|",
    ]
    for crit in r["review_criteria"]:
        lines.append(f"| {crit['criterion']} | {crit['value']} | {crit['met']} |")
    lines += [
        "",
        "Oracle headroom is retrospective and optimistic (the better action is chosen on the "
        "same draws that estimate it). Per-candidate estimates, intervals, bounds and source "
        "stages are in analysis.json; every execution with its source run is in "
        "executions.jsonl.",
        "",
    ]
    return "\n".join(lines)


def write_report(stage_a_dir: Path, stage_b_dir: Path, out: Path) -> Path:
    inputs = {"Stage A run": stage_a_dir, "Stage B run": stage_b_dir}
    out = validate.outside_inputs(out, inputs)  # before anything is written
    for name, d in list(inputs.items()):
        inputs[f"{name}'s plan"] = json.loads((Path(d) / "run.json").read_bytes())["plan_dir"]
    out = validate.outside_inputs(out, inputs)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty")
    c = load(stage_a_dir, stage_b_dir)
    r = report(c)
    out.mkdir(parents=True, exist_ok=True)
    (out / "executions.jsonl").write_bytes(validate.executions_bytes(c["executions"]))
    (out / "analysis.json").write_bytes(planning.canonical_json(analyse._jsonable(r)))
    (out / "REPORT.md").write_text(markdown(r))
    return out
