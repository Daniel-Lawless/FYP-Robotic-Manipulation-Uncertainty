"""The complete, reproducible report from frozen inputs (protocol section 35).

It reads the frozen plan, the validated runs, the immutable predictions and the calibration
package, and executes, trains and fits nothing. The same inputs give the same bytes: verify()
recomputes a published report in full and compares every file.
"""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path

import numpy as np

from robot_uncertainty.dataset.files import IntegrityError, npz_bytes, read_bytes
from robot_uncertainty.formal import (
    analysis,
    calibration,
    config,
    descriptive,
    figures,
    instruments,
    outcomes,
    population,
)
from robot_uncertainty.stochastic import plan as planning

REPORT_VERSION = 1
RESULTS_FILE, TEXT_FILE, MANIFEST_FILE = "results.json", "REPORT.md", "MANIFEST.json"
INPUTS_FILE = "analysis_inputs.npz"
CURVES_FILE = "risk_coverage.npz"  # complete risk-coverage curves and paired differences
SOURCES = (
    "analysis/formal_inference.py",
    "analysis/missing_outcomes.py",
    "ensemble/signals.py",
    "formal/analysis.py",
    "formal/calibration.py",
    "formal/config.py",
    "formal/descriptive.py",
    "formal/figures.py",
    "formal/instruments.py",
    "formal/outcomes.py",
    "formal/report.py",
    "formal/schedule.py",
)
LIMITATIONS = (
    "Inference is conditional on the five frozen ensemble repetitions and the frozen calibration "
    "procedures; repetitions and the two nominal actions are not independent populations.",
    "Statistical coverage is approximate and was checked on bounded synthetic scenario families; "
    "Holm's procedure does not correct an inaccurate individual approximation.",
    "The controlled endpoints concern geometrically eligible, transformed scenes, not the "
    "representative population, and cannot identify every source of model disagreement.",
    "A positive H1c establishes a controlled increase in disagreement. It does not establish "
    "recognition of novelty, a learned cardinality boundary or general OOD detection.",
    "The physical-risk certificate is a limited population-average statement. It shows neither "
    "per-candidate risk equality nor identical trajectories, and a certified average risk "
    "difference of 0.01 still permits a risk-related squared-error contribution of 0.02.",
    "Duplicate exclusion induces a small departure from independent root sampling within count.",
    "H2b is descriptive: its interval ignores the uncertainty of its denominator, ranks and "
    "spline, and its power at the declared magnitude was estimated at about 0.11.",
    "The twenty-root rule for H4 is an operational validity safeguard, not a power calculation.",
    "Conditioning on predicted risk is not matching on physical probability.",
    "The geometric reference is a fitted heuristic with no confirmatory role.",
    "Hindsight policies are optimistic realised-outcome benchmarks, not deployable policies.",
    "The simulator and its perturbation law do not establish real-world transfer.",
)
DISCLOSURES = (
    "Development calibration information was exposed on three recorded occasions before this "
    "study (protocol section 37.1): an exploratory M3.3 load printed prevalence across all "
    "development splits; the first M3.3 acceptance probe reported calibration-specific tallies "
    "(its output was deleted and the probe rerun); and the beginning of accounting.json was "
    "displayed during Ultrareview. Some historical scripts and inspections also deserialised "
    "shared outcome files before filtering by split, which is automatic file handling, not "
    "scientific use. The retained investigation identified no scientific use of calibration "
    "outcomes in neural fitting, architecture selection, geometric threshold selection, "
    "statistical method development or formal calibration; this conclusion is limited by the "
    "retained evidence and historical transcript. The development calibration population must "
    "not be described as never inspected; it remains usable for the prespecified secondary "
    "gated procedures. The primary OOD calibration population is independent of these events.",
    "The H2b verification used 2,000 rather than the specified 1,000 synthetic experiments per "
    "cell, after a small benchmark that printed seven cell summaries (section 37.2).",
    "Historical stochastic planning used v2 outcomes; every formal outcome uses v3 rules.",
    "Historical diagnostic inference and physical ablations are exploratory and excluded.",
)


# --- sections -----------------------------------------------------------------------------------


def clean(value):
    """JSON values only: NumPy scalars unwrapped, every nonfinite number refused."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        raise IntegrityError("a nonfinite number reached the results")
    return value


def population_section(loaded) -> dict:
    plan, variants = loaded.plan, loaded.variants
    kinds = Counter(
        (e["kind"], e["count"], e["duplicate_of"].split(":", 1)[0]) for e in plan["exclusions"]
    )
    return {
        "counts": plan["counts"],
        "proposals": plan["accounting"],
        "eligibility": plan["eligibility"],
        "geometry_conflicts": [
            {"kind": k, "count": c, "source": s, "number": n}
            for (k, c, s), n in sorted(kinds.items())
        ],
        "refusals": len(plan["refusals"]),
        "shortfalls": plan["shortfalls"],
        "endpoint_scenes": sum(r["role"] == "endpoint" for r in plan["roots"]),
        "inference_only_scenes": len(variants["scenes"]),
        "unresolved_scenes": len(variants["unresolved_scenes"]),
        "predecessor_entries": plan["inventory"]["entries"],
    }


def _procedure(p: dict) -> str:
    if p["kind"] == "raw":
        return "raw"
    return f"{p['kind']} {'augmented' if p['augmented'] else 'risk-only'}, ridge {p['ridge']:g}"


def calibration_section(package) -> list[dict]:
    """Every selection, comparison and fallback, favourable or not."""
    out = []
    for name, s in package.content["strategies"].items():
        for e, r in enumerate(s["repetitions"]):
            for purpose, choice in (
                ("prediction", r["prediction"]["choice"]),
                ("intervention", r["intervention"]["choices"][-1]),
            ):
                part = r[purpose]
                out.append(
                    {
                        "strategy": name,
                        "gated": s["gated"],
                        "repetition": e,
                        "purpose": purpose,
                        "risk_only": _procedure(part["risk_only"]),
                        "augmented": _procedure(part["augmented"]),
                        "augmented_is_exact_risk_only": part["augmented_is_risk_only"],
                        "fallback_reason": part["augmented_reason"],
                        "risk_only_fallback": part.get("risk_only_reason"),
                        "held_out_comparison": choice["comparison"],
                        "candidates": [
                            {
                                k: c[k]
                                for k in ("kind", "augmented", "ridge", "valid", "reason", "loss")
                            }
                            for c in part["candidates"]
                        ],
                        "paired_feasible": None
                        if purpose == "prediction"
                        else part["paired_feasibility"]["feasible"],
                        "paired_removed": choice.get("paired_removed"),
                    }
                )
    return out


def instrument_section(predictions) -> dict:
    a = predictions.arrays
    support = {
        k.removeprefix("support_"): int(np.asarray(v).reshape(len(a["slot"]), -1).any(axis=1).sum())
        for k, v in a.items()
        if k.startswith("support_")
    }
    return {
        "rows": predictions.meta["rows"],
        "synthetic": predictions.meta["synthetic"],
        "negative_disagreement_corrections": predictions.meta["negative_disagreement_corrections"],
        "support_departures": support,
        "model": predictions.meta["model"],
        "geometric": predictions.meta["geometric"],
    }


def software() -> dict:
    root = Path(__file__).resolve().parents[1]
    environment = calibration.software()
    import matplotlib

    return {
        **{k: environment[k] for k in ("python", "numpy", "scipy", "threads")},
        "matplotlib": matplotlib.__version__,
        "bootstrap": "NumPy PCG64 from the master seeds in the configuration",
        "sources": {p: planning.sha256_bytes((root / p).read_bytes()) for p in SOURCES},
    }


def identities(predictions, package, evidence) -> dict:
    """The five producers, kept apart (section 35.3)."""
    return {
        "trainer": predictions.meta["model"],
        "simulator": {k: b["implementation_id"] for k, b in evidence.bindings.items()},
        "predictor": predictions.meta["sources"],
        "calibrator": package.content["software"],
        "analyser": software()["sources"],
    }


def results(loaded, predictions, package, evidence) -> dict:
    """The complete results value of one bound set of frozen inputs."""
    inputs = analysis.Inputs.bind(loaded, predictions, package, evidence)
    spec = config.check_configuration(loaded.plan["configuration"])
    modes = sorted({b["mode"] for b in evidence.bindings.values()})
    diagnostic = [
        name
        for name, found in (
            ("a diagnostic population", spec.diagnostic),
            ("a diagnostic physical run", modes != ["scientific"]),
            ("synthetic predictions", predictions.meta["synthetic"]),
            ("a synthetic calibration", package.content["bindings"]["synthetic"]),
        )
        if found
    ]
    return clean(
        {
            "report_version": REPORT_VERSION,
            "protocol": {"id": config.PROTOCOL_ID, "sha256": config.PROTOCOL_SHA256},
            "configuration": loaded.plan["configuration"],
            "scientific": not diagnostic,
            "diagnostic_reasons": diagnostic,
            "bindings": {
                "plan_sha256": loaded.sha256,
                "plan_identity": loaded.plan["plan_identity"],
                "predictions_sha256": predictions.sha256,
                "calibration_package_sha256": package.sha256,
                "calibration_bindings": package.content["bindings"],
                "runs": evidence.bindings,
            },
            "software": software(),
            "identities": identities(predictions, package, evidence),
            "population": population_section(loaded),
            "execution": evidence.accounting,
            "calibration_execution": package.content["bindings"]["populations"]["ood"][
                "evidence"
            ].get("accounting", []),
            "instruments": instrument_section(predictions),
            "calibration": calibration_section(package),
            "confirmatory": analysis.confirmatory(inputs),
            "descriptive": descriptive.everything(inputs, loaded.variants),
            "limitations": list(LIMITATIONS),
            "disclosures": list(DISCLOSURES),
        }
    )


# --- text ---------------------------------------------------------------------------------------


def _n(v, digits=5) -> str:
    if v is None:
        return "undefined"
    if isinstance(v, bool):
        return "yes" if v else "no"
    return f"{v:.{digits}g}" if isinstance(v, float) else str(v)


def _table(head, rows) -> list[str]:
    cell = lambda v: _n(v).replace("|", "/").replace("\n", " ")  # noqa: E731
    return [
        "| " + " | ".join(head) + " |",
        "|" + "---|" * len(head),
        *("| " + " | ".join(cell(v) for v in r) + " |" for r in rows),
        "",
    ]


def _range(low, high) -> str:
    return _n(low) if low == high else f"{_n(low)} to {_n(high)} (completions)"


def text(r: dict) -> str:
    """The readable report. Negative, unsupported and inconclusive results appear in the same
    tables and with the same detail as favourable ones; results.json holds every value."""
    c, d, p = r["confirmatory"], r["descriptive"], r["population"]
    out = ["# Formal evaluation report", ""]
    if not r["scientific"]:
        reasons = ", ".join(r["diagnostic_reasons"])
        out += [f"**DIAGNOSTIC OUTPUT: not a scientific result** ({reasons}).", ""]
    out += [
        f"Protocol {r['protocol']['id']}, SHA-256 `{r['protocol']['sha256']}`.",
        f"Plan `{r['bindings']['plan_sha256']}`; predictions "
        f"`{r['bindings']['predictions_sha256']}`; calibration package "
        f"`{r['bindings']['calibration_package_sha256']}`.",
        "",
        "## Confirmatory endpoints",
        "",
        "Holm within fixed families: A (alpha 0.01) H1c and H2a-c; B (alpha 0.04) H3 and H4. An "
        "unsupported endpoint keeps its position with p = 1.",
        "",
    ]
    rows, intervals = [], []
    for e in c["endpoints"]:
        rows.append(
            [
                e["endpoint"], e["family"], _range(e["estimate_lower"], e["estimate_upper"]),
                e["null"], e["p"], e["p_adjusted"], e["p_adjusted_common_scale"], e["holm"],
                "; ".join(e["findings"] + [f"reason: {x}" for x in e["reasons"]]),
            ]
        )  # fmt: skip
        for i in e["intervals"]:
            ordinary = i["level"] == 0.95
            intervals.append(
                [
                    e["endpoint"], f"{i['level']:.1%}",
                    "ordinary precision" if ordinary else "confirmatory simultaneous",
                    i["lower"], i["upper"],
                    e["null"] + e["meaningful_distance"],
                ]
            )  # fmt: skip
    out += _table(
        ["Endpoint", "Family", "Estimate", "Null", "p", "Adjusted p", "Common-scale p", "Holm",
         "Findings"], rows,
    )  # fmt: skip
    out += _table(
        ["Endpoint", "Level", "Interval", "Lower", "Upper", "Meaningful value"], intervals
    )
    out += [
        "Missing required executions: "
        + "; ".join(
            f"{e['endpoint']} {e['missing']['missing']} of {e['missing']['planned']}"
            if e["missing"]
            else f"{e['endpoint']} needs no physical label"
            for e in c["endpoints"]
        )
        + ".",
        "",
        "## Physical-risk certificate (separate evidence)",
        "",
        f"Combined upper bound {_n(c['certificate']['bound'])} against "
        f"{_n(c['certificate']['threshold'])}: "
        f"**{'certified' if c['certificate']['certified'] else 'not certified'}**. "
        f"Interpretation: {c['comparable_physical_risk']}.",
        "",
    ]
    out += _table(
        ["Original count", "Eligible roots", "Discordant", "Unresolved", "Bound"],
        [
            [
                s["count"],
                s["eligible_roots"],
                s["discordant_roots"],
                s["unresolved_roots"],
                s["bound"],
            ]
            for s in c["certificate"]["strata"]
        ],
    )
    s = c["h4_support"]
    out += [
        f"H4 switches exactly {s['k']} of {s['roots']} roots; {s['informative_roots']} original "
        "roots are informative (20 required).",
        "",
        "Bootstrap resampling (section 25.6): undefined replicates are discarded, never "
        "replenished; more than 1 % undefined or either end degenerate makes the inference "
        "unsupported.",
        "",
    ]
    out += _table(
        ["Endpoint", "Replicates", "Valid", "Undefined", "Degenerate (lower, upper)",
         "Smallest attainable p", "Boundary differences"],
        [
            [
                name, r["replicates"], r["valid"], r["undefined"],
                f"{r['degenerate']['lower']}, {r['degenerate']['upper']}",
                _n(r["smallest_attainable_p"]),
                "not applicable (unsupported: p = 1 by convention)"
                if r["unsupported"]
                else "; ".join(f"alpha {b['alpha']}" for b in r["boundary_differences"])
                or "none",
            ]
            for name, r in c["resampling"].items()
        ],
    )  # fmt: skip
    out += [
        "",
        "Complete risk-coverage curves and their paired augmented-minus-risk-only differences "
        f"are in {CURVES_FILE}.",
        "",
        "## Population and execution",
        "",
    ]
    out += _table(
        ["Inventory", "Executions"], [[k, v] for k, v in p["counts"].items() if k != "by_block"]
    )
    out += _table(
        ["Study", "Distractors", "Quota", "Proposals", "Outcome of proposals"],
        [
            [a["study"], a["count"], a["quota"], a["proposals"],
             ", ".join(f"{k} {v}" for k, v in a["reasons"].items())]
            for a in p["proposals"]
        ],
    )  # fmt: skip
    out += _table(
        ["Original count", "Candidates", "Eligible", "One-action roots", "Two-action roots",
         "Action 0", "Action 1"],
        [
            [e["count"], e["candidates"], e["eligible"], e["roots_one_action"],
             e["roots_two_actions"],
             *(", ".join(f"{k} {v}" for k, v in e["status_by_slot"][x].items()) for x in "01")]
            for e in p["eligibility"]
        ],
    )  # fmt: skip
    out += [
        f"{sum(g['number'] for g in p['geometry_conflicts'])} geometry conflicts, {p['refusals']} "
        f"refused admissions, {p['inference_only_scenes']} inference-only scenes, "
        f"{p['predecessor_entries']} historical and diagnostic geometries in the predecessor "
        "inventory, every one excluded from the population.",
        "",
    ]
    out += _table(
        ["Stage", "Block", "Planned", "Success", "Failure", "Unresolved", "Identical repeats"],
        [
            [x["stage"], x["block"], x["planned"],
             *(x.get(k, "") for k in ("success", "failure", "unresolved", "identical"))]
            for x in [*r["calibration_execution"], *r["execution"]]
        ],
    )  # fmt: skip
    out += ["## Calibration selections and fallbacks", ""]
    out += _table(
        ["Strategy", "Repetition", "Purpose", "Risk-only", "Augmented", "Exact risk-only",
         "Held-out gain of augmented (SE)", "Reason"],
        [
            [x["strategy"], x["repetition"] + 1, x["purpose"], x["risk_only"], x["augmented"],
             x["augmented_is_exact_risk_only"],
             "" if x["held_out_comparison"] is None else
             f"{_n(x['held_out_comparison']['mean_loss_reduction'], 3)} "
             f"({_n(x['held_out_comparison']['standard_error'], 3)})",
             "; ".join(filter(None, (x["risk_only_fallback"], x["fallback_reason"])))]
            for x in r["calibration"]
        ],
    )  # fmt: skip
    out += ["## Descriptive analyses (no confirmatory alpha)", "", "### Failure prediction", ""]
    regimes = ("ID", "ID nonzero", "buffer", "OOD")
    performance = [
        x for x in d["predictive_performance"]["predictors"] if x["group"] in regimes and x["nll"]
    ]
    keys = ("nll", "brier", "failure_auroc", "failure_average_precision",
            "calibration_in_the_large", "aurc")  # fmt: skip
    out += _table(
        ["Predictor", "Group", "Candidates", "Unresolved", "Failures", "NLL", "Brier",
         "Failure AUROC", "Failure AP", "Calibration in the large", "AURC"],
        [
            [x["predictor"], x["group"], x["candidates"], x["unresolved"], x["failures"],
             *(x[k]["mean"] for k in keys)]
            for x in performance
        ],
    )  # fmt: skip
    out += ["Geometric reference and raw ensembles, both clipped to [0.001, 0.999]:", ""]
    out += _table(
        ["Predictor", "Group", "NLL", "Brier", "Failure AUROC"],
        [
            [x["predictor"], x["group"], *(x[k]["mean"] for k in keys[:3])]
            for x in d["geometric_comparison"]["predictors"]
            if x["group"] in regimes and x["nll"]
        ],
    )
    out += [
        "### Intervention (representative OOD roots)",
        "",
        "Rates use the roots with both first-draw outcomes resolved; the confirmatory H4 above "
        "keeps every root and bounds the unresolved ones.",
        "",
    ]
    out += _table(
        ["Policy", "Mode", "Budget", "Success", "Improvement", "Frequency"],
        [
            [x["comparator"], x["mode"], x["budget"], x["success"]["mean"],
             x["improvement"]["mean"], x["frequency"]["mean"]]
            for x in d["intervention"]["policies"] if x["group"] == "OOD"
        ]
        + [
            [x["policy"], "reference", x.get("budget", ""), x["success"], x["improvement"],
             x["frequency"]]
            for x in d["intervention"]["references"] if x["group"] == "OOD"
        ],
    )  # fmt: skip
    out += ["### Secondary contrasts (95 % descriptive bootstrap intervals)", ""]
    out += _table(
        ["Contrast", "Quantity", "Budget", "Estimate", "Lower", "Upper", "Not supported"],
        [
            [x["endpoint"], quantity, x.get("budget", ""),
             _range(x["estimate_lower"], x["estimate_upper"]),
             *((x["intervals"][0]["lower"], x["intervals"][0]["upper"]) if x["intervals"]
               else (None, None)), "; ".join(x["reasons"])]
            for quantity, key in (("log-loss reduction", "log_loss_reduction"),
                                  ("policy improvement", "policy_improvement"))
            for x in d["secondary_contrasts"][key]
        ],
    )  # fmt: skip
    h = d["h2b"]
    js = d["marginal_js"]["overall"]
    out += [
        "### Corrected error and disagreement",
        "",
        "H2b, the adjusted slope on member-logit variance percentile: "
        + (
            f"{_range(*h['slope'])}, approximate 95 % descriptive interval "
            f"[{_n(h['interval'][0])}, {_n(h['interval'][1])}], {h['roots']} roots."
            if h["defined"]
            else f"undefined ({h['reason']})."
        ),
        "",
        "Marginal slope on JS percentile: "
        + (
            f"{_n(js['slope']['mean'])}"
            + (
                f", 95 % descriptive interval [{_n(js['interval'][0])}, {_n(js['interval'][1])}]."
                if js["interval"]
                else f"; interval withheld ({js['interval_withheld']})."
                if js.get("interval_withheld")
                else "."
            )
            if js["slope"]
            else "undefined."
        ),
        "",
        "### Removal dose-response and placebo",
        "",
    ]
    excess = d["dose_response"]["excess"]
    out += _table(
        ["Quantity", "Range-specific excess (equal counts)", "Contributing roots"],
        [
            [k, v and v["equal_count_mean"], v and sum(s["roots"] for s in v["strata"])]
            for k, v in excess.items()
        ],
    )
    out += _table(
        ["Removals", "Removed", "Superiority", "JS change", "Roots"],
        [
            [x["removals"], x["removed"], x["superiority"]["equal_count_mean"],
             x["js_change"]["equal_count_mean"], sum(s["roots"] for s in x["js_change"]["strata"])]
            for x in d["placebo"]["by_number_removed"]
        ],
    )  # fmt: skip
    q = d["placebo"]
    out += [
        f"D4 to D2 placebo: superiority {_range(*_ends(q['superiority']))}, corrected-error change "
        f"{_range(*_ends(q['corrected_error_change']))}, own certificate bound "
        f"{_n(q['certificate']['bound'])} "
        f"({'certified' if q['certificate']['certified'] else 'not certified'}).",
        "",
        "## Figures",
        "",
        *(f"![{n}](figures/{n}.png)\n" for n in figures.FIGURES),
        "## Limitations",
        "",
        *(f"- {x}" for x in r["limitations"]),
        "",
        "## Disclosures",
        "",
        *(f"- {x}" for x in r["disclosures"]),
        "",
    ]
    return "\n".join(out)


def _ends(row) -> tuple:
    return row["estimate_lower"], row["estimate_upper"]


# --- publication --------------------------------------------------------------------------------


def render(inputs: dict) -> dict[str, bytes]:
    value = results(**inputs)
    bound = analysis.Inputs.bind(**inputs)
    files = {
        RESULTS_FILE: planning.canonical_json(value),
        INPUTS_FILE: npz_bytes(analysis.evidence_arrays(bound)),
        CURVES_FILE: npz_bytes(descriptive.risk_coverage_curves(bound)),
        TEXT_FILE: text(value).encode("utf-8"),
        **figures.draw(value),
    }
    manifest = {
        "report_version": REPORT_VERSION,
        "scientific": value["scientific"],
        "bindings": value["bindings"],
        "files": {n: planning.sha256_bytes(b) for n, b in sorted(files.items())},
    }
    return {**files, MANIFEST_FILE: planning.canonical_json(manifest)}


def load_inputs(plan_dir, run_r, run_k, predictions_dir, package_dir) -> dict:
    """The five frozen inputs, each verified, as results() takes them."""
    from robot_uncertainty.formal import execution

    population.check_files(Path(plan_dir))
    loaded = population.load(Path(plan_dir))
    execution.check_collection(loaded, Path(run_r), Path(run_k), Path(package_dir))
    return {
        "loaded": loaded,
        "predictions": instruments.load_plan_predictions(
            loaded, "evaluation", Path(predictions_dir)
        ),
        "package": calibration.load_package(Path(package_dir)),
        "evidence": outcomes.evaluation_evidence(loaded, Path(run_r), Path(run_k)),
    }


def publish(out: Path, inputs: dict) -> str:
    """Write the report into a new directory, read-only. Returns the manifest's sha256."""
    files = render(inputs)
    out = Path(out)
    out.mkdir(parents=True)
    (out / "figures").mkdir()
    for name, data in files.items():
        (out / name).write_bytes(data)
        os.chmod(out / name, 0o444)
    return planning.sha256_bytes(files[MANIFEST_FILE])


def verify(out: Path, inputs: dict) -> str:
    """Recompute the whole report from the frozen inputs and require identical bytes."""
    out, files = Path(out), render(inputs)
    present = {str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()}
    if present != set(files):
        raise IntegrityError(f"the report inventory differs: {sorted(present ^ set(files))[:5]}")
    bad = sorted(n for n, data in files.items() if read_bytes(out / n) != data)
    if bad:
        raise IntegrityError(f"the report is not reproduced from its inputs: {bad}")
    return planning.sha256_bytes(files[MANIFEST_FILE])
