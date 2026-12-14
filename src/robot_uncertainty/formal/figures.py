"""The eleven prespecified figures (protocol section 28.7), drawn from results.json alone.

Each figure names its denominators and the kind of every interval: confirmatory simultaneous,
ordinary 95 % precision, or descriptive. Values missing from the results are missing here too.
"""

from __future__ import annotations

import io

import numpy as np

INK, MUTED, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
REGIME = {**dict.fromkeys(range(5), BLUE), 5: YELLOW, **dict.fromkeys((6, 7, 8), ORANGE)}
COUNT_COLOUR = {4: BLUE, 6: ORANGE, 7: AQUA, 8: YELLOW}
COUNT_MARKER = {4: "o", 6: "s", 7: "^", 8: "D"}
SERIES = {  # colour, marker and line follow the comparator in every figure
    "raw ensemble": (BLUE, "o", "-"),
    "risk-only (OOD-calibrated)": (ORANGE, "s", "--"),
    "augmented (OOD-calibrated)": (AQUA, "^", "-"),
    "geometric reference": (YELLOW, "D", ":"),
}
SIMULTANEOUS = "confirmatory simultaneous"


class _Canvas:
    """Axes sharing one style; nothing is drawn for an undefined value."""

    def __init__(self, panels: int, title: str, note: str, width=4.3, height=3.3):
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib.figure import Figure

        self.figure = Figure(figsize=(width * panels, height), layout="constrained")
        self.axes = np.atleast_1d(self.figure.subplots(1, panels)).tolist()
        self.figure.suptitle(title, color=INK, fontsize=11, x=0.01, ha="left")
        self.figure.supxlabel(note, color=MUTED, fontsize=7.5, x=0.01, ha="left")

    def style(self, axis, title, x, y, zero=None):
        axis.set_title(title, color=INK, fontsize=9, loc="left")
        axis.set_xlabel(x, color=MUTED, fontsize=8)
        axis.set_ylabel(y, color=MUTED, fontsize=8)
        axis.tick_params(colors=MUTED, labelsize=7.5, length=0)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            axis.spines[side].set_color(BASE)
        axis.grid(True, axis="y", color=GRID, linewidth=0.7)
        axis.set_axisbelow(True)
        if zero is not None:
            axis.axhline(zero, color=MUTED, linewidth=0.9)
        handles, _ = axis.get_legend_handles_labels()
        if len(handles) > 1:
            axis.legend(fontsize=7, labelcolor=INK, framealpha=0.85, edgecolor="none")

    def data(self) -> bytes:
        out = io.BytesIO()
        self.figure.savefig(
            out, format="png", dpi=160, facecolor="white", metadata={"Software": None}
        )
        return out.getvalue()


def _points(axis, x, y, colour, marker="o", line="none", label=None, size=5):
    keep = [(a, b) for a, b in zip(x, y, strict=True) if b is not None]
    if keep:
        axis.plot(
            *zip(*keep, strict=True), color=colour, marker=marker, linestyle=line, linewidth=1.8,
            markersize=size, markeredgecolor=colour if marker == "_" else "white",
            markeredgewidth=2 if marker == "_" else 0.6, label=label,
        )  # fmt: skip


def _span(axis, x, low, high, colour, width=1.8, label=None):
    if low is not None and high is not None:
        axis.plot([x, x], [low, high], color=colour, linewidth=width, label=label)


def _endpoint(axis, x, row, colour=INK, labels=True):
    """Estimate with its ordinary (thin) and simultaneous (thick) intervals."""
    for interval in sorted(row["intervals"], key=lambda i: -i["level"]):
        ordinary = interval["level"] == 0.95
        _span(
            axis, x + (0.12 if ordinary else 0), interval["lower"], interval["upper"], colour,
            1.2 if ordinary else 3.0,
            f"{interval['level']:.1%} {'ordinary precision' if ordinary else SIMULTANEOUS}"
            if labels
            else None,
        )  # fmt: skip
    ends = [v for v in (row["estimate_lower"], row["estimate_upper"]) if v is not None]
    _points(axis, [x] * len(ends), ends, colour, size=6)
    if not row["supported"]:
        axis.text(
            x + 0.2, ends[0] if ends else 0, "inference\nunsupported", fontsize=7, color=MUTED
        )


def _strata(nested) -> tuple[list, list]:
    rows = [] if nested is None else nested["strata"]
    return [s["count"] for s in rows], [s["mean"] for s in rows]


def _named(results) -> dict:
    return {e["endpoint"]: e for e in results["confirmatory"]["endpoints"]}


def cardinality(results) -> bytes:
    rows = results["descriptive"]["prediction_distributions"]
    c = _Canvas(
        2,
        "Frozen ensemble predictions by distractor count",
        "Representative scenes, both nominal actions, quantiles averaged over five repetitions. "
        "Bars: 25-75 %, lines: 5-95 % of candidates (descriptive).",
    )
    for axis, (quantity, unit) in zip(
        c.axes, (("predicted failure", "probability"), ("JS disagreement", "nats")), strict=True
    ):
        ticks = []
        for r in rows:
            if r["quantity"] == quantity and r["group"][0] == "D":
                d, q = int(r["group"][1:]), r["quantiles"]
                _span(axis, d, q["0.05"], q["0.95"], REGIME[d], 1.2)
                _span(axis, d, q["0.25"], q["0.75"], REGIME[d], 6)
                _points(axis, [d], [r["median"]["mean"]], INK, size=5)
                ticks.append((d, f"{d}\nn={r['candidates']}"))
        axis.set_xticks([t for t, _ in ticks], [s for _, s in ticks])
        c.style(axis, f"{quantity} (dot: median)", "distractors (0-4 trained, 5 buffer)", unit)
    return c.data()


def controlled_change(results) -> bytes:
    details = results["descriptive"]["controlled_details"]
    c = _Canvas(
        2,
        "Controlled change in JS disagreement, full minus reduced scene",
        f"{(details or {}).get('eligible_candidates', 0)} eligible candidates in "
        f"{(details or {}).get('eligible_roots', 0)} roots; equal action, root and count weights. "
        "Count values are descriptive.",
    )
    x, y = _strata(details and details["js_change"])
    _points(c.axes[0], x, y, ORANGE)
    c.axes[0].set_xticks([6, 7, 8])
    c.style(c.axes[0], "mean JS change", "original distractors", "nats", 0)
    x, y = _strata(details and details["superiority"])
    _points(c.axes[1], x, y, ORANGE)
    _endpoint(c.axes[1], 9, _named(results)["H1c"])
    c.axes[1].set_xticks([6, 7, 8, 9], ["6", "7", "8", "H1c"])
    for v in (0.44, 0.56):
        c.axes[1].axhline(v, color=MUTED, linewidth=0.9, linestyle=":")
    c.style(
        c.axes[1], "superiority (dotted: meaningful)", "original distractors", "probability", 0.5
    )
    return c.data()


def decomposition(results) -> bytes:
    d = results["descriptive"]["decomposition"]
    c = _Canvas(
        2,
        "Predicted ambiguity and normalised disagreement",
        "Exact identity on strictly positive rows; "
        + (
            f"{d['excluded_zero_disagreement']} zero and {d['excluded_saturated']} saturated of "
            f"{d['rows']} candidate-repetition rows excluded. "
            if d
            else ""
        )
        + "Descriptive; not a mediation analysis.",
    )
    names = (
        ("log JS disagreement", BLUE, "o"),
        ("log predicted ambiguity", ORANGE, "s"),
        ("log normalised disagreement", AQUA, "^"),
    )
    for name, colour, marker in names if d else ():
        x, y = _strata(d["log_change"][name])
        _points(c.axes[0], x, y, colour, marker, "-", name)
    c.axes[0].set_xticks([6, 7, 8])
    c.style(
        c.axes[0], "change in logs, full minus reduced", "original distractors", "log change", 0
    )
    for name, colour, marker in (
        (
            ("predicted ambiguity", ORANGE, "s"),
            ("normalised disagreement", AQUA, "^"),
        )
        if d
        else ()
    ):
        x, y = _strata(d["native_change"][name])
        _points(c.axes[1], x, y, colour, marker, "-", name)
    c.axes[1].set_xticks([6, 7, 8])
    c.style(c.axes[1], "change on the native scale", "original distractors", "change", 0)
    return c.data()


def dose_response(results) -> bytes:
    steps = results["descriptive"]["dose_response"]["steps"]
    c = _Canvas(
        2,
        "Change per removed distractor",
        "Admitted removal-chain steps; steps from 5 or more reach or lie above the trained range "
        "(shaded). Descriptive, no confirmatory alpha.",
    )
    for axis, quantity in zip(c.axes, ("member-logit variance", "JS disagreement"), strict=True):
        for count in sorted({s["original_count"] for s in steps}):
            rows = [s for s in steps if s["original_count"] == count]
            n = max(s["changes"][quantity]["candidates"] for s in rows)
            _points(
                axis,
                [s["from"] for s in rows],
                [s["changes"][quantity]["mean"] for s in rows],
                COUNT_COLOUR[count],
                COUNT_MARKER[count],
                "-",
                f"from D{count} (at most {n} candidates)",
            )
        axis.axvspan(4.5, 8.5, color=GRID, alpha=0.6, linewidth=0)
        axis.set_xlim(8.5, 0.5)
        c.style(axis, quantity, "distractors before the removal", "mean change", 0)
    return c.data()


def certification(results) -> bytes:
    c = _Canvas(
        2,
        "Eligibility and the physical-risk certificate",
        "Certificate: one-sided Clopper-Pearson, 95 % combined confidence, separate from the "
        "multiplicity-controlled effects. The placebo has its own certificate.",
    )
    rows = results["population"]["eligibility"]
    counts = [r["count"] for r in rows]
    for offset, key, colour, name in (
        (-0.18, "roots_one_action", BLUE, "one eligible action"),
        (0.18, "roots_two_actions", ORANGE, "two eligible actions"),
    ):
        values = [r[key] for r in rows]
        c.axes[0].bar(
            [i + offset for i in range(len(rows))], values, 0.32, color=colour, label=name
        )
        for i, v in enumerate(values):
            c.axes[0].text(i + offset, v, str(v), ha="center", va="bottom", fontsize=7, color=INK)
    c.axes[0].set_xticks(range(len(counts)), [f"D{d}" for d in counts])
    c.style(c.axes[0], "eligible parent roots", "original distractors", "roots")
    cert = results["confirmatory"]["certificate"]
    own = results["descriptive"]["placebo"]["certificate"]
    labels, bounds = [], []
    for s, name in [(s, f"D{s['count']}") for s in cert["strata"]] + [
        (s, "D4\nplacebo") for s in own["strata"]
    ]:
        labels.append(f"{name}\n{s['discordant_roots']}/{s['eligible_roots']}")
        bounds.append(s["bound"])
    labels.insert(3, f"OOD\n{'certified' if cert['certified'] else 'not certified'}")
    bounds.insert(3, cert["bound"])
    _points(c.axes[1], range(len(bounds)), bounds, INK)
    c.axes[1].set_xticks(range(len(labels)), labels)
    c.axes[1].axhline(cert["threshold"], color=MUTED, linewidth=0.9, linestyle=":")
    c.style(
        c.axes[1], "upper bound (dotted: 0.01)", "discordant / eligible roots", "risk difference"
    )
    return c.data()


def corrected_error(results) -> bytes:
    d = results["descriptive"]
    h2b = d["h2b"]
    c = _Canvas(
        3,
        "Corrected probability error",
        f"H2a-c: controlled scenes. H2b: {h2b['candidates']} representative OOD candidates, two "
        "draws each; its interval is approximate and descriptive.",
    )
    x, y = _strata(
        d["controlled_details"]
        and d["controlled_details"]["corrected_error_change (complete labels)"]
    )
    _points(c.axes[0], x, y, ORANGE)
    _endpoint(c.axes[0], 9, _named(results)["H2a-c"])
    c.axes[0].set_xticks([6, 7, 8, 9], ["6", "7", "8", "H2a-c"])
    c.axes[0].axhline(0.0025, color=MUTED, linewidth=0.9, linestyle=":")
    c.style(
        c.axes[0], "full minus reduced (dotted: 0.0025)", "original distractors", "error change", 0
    )
    bands = d["marginal_js"]["quintiles"]
    _points(
        c.axes[1], [b["band"] + 1 for b in bands], [b["mean_error"]["mean"] for b in bands], BLUE
    )
    c.axes[1].set_xticks(range(1, 6))
    c.style(c.axes[1], "by JS disagreement quintile", "quintile", "mean corrected error", 0)
    if h2b["defined"]:
        _span(c.axes[2], 0, *h2b["interval"], BLUE, label="95 % descriptive")
        _points(c.axes[2], [0, 0], h2b["slope"], BLUE)
    else:
        c.axes[2].text(0, 0, f"undefined: {h2b['reason']}", fontsize=7, color=MUTED, ha="center")
    c.axes[2].set_xlim(-1, 1)
    c.axes[2].set_xticks([0], ["H2b"])
    c.style(c.axes[2], "adjusted slope on logit variance", "", "error per unit percentile", 0)
    return c.data()


def _performance(results, label, group="OOD"):
    for r in results["descriptive"]["predictive_performance"]["predictors"]:
        if r["predictor"] == label and r["group"] == group and "repetitions" in r:
            return r
    return None


RELIABILITY = ("fixed", "equal_frequency")  # protocol 22.5: the diagram and its sensitivity


def reliability_points(row, kind: str) -> list[tuple[float, float, float]]:
    """(mean predicted, observed, mean share of candidates) per bin of one reliability table,
    averaged over the repetitions with data in the bin."""
    out = []
    for b in range(10) if row else ():
        cells = [p["reliability"][kind][b] for p in row["repetitions"]]
        cells = [x for x in cells if x["count"]]
        if cells:
            out.append(
                (
                    float(np.mean([x["mean_predicted"] for x in cells])),
                    float(np.mean([x["empirical"] for x in cells])),
                    float(np.mean([x["count"] for x in cells]) / row["candidates"]),
                )
            )
    return out


def reliability(results) -> bytes:
    names = list(SERIES)[:3]
    c = _Canvas(
        4,
        "Reliability of predicted failure on representative OOD scenes",
        "First physical draw; values averaged over the repetitions with data in the bin. Fixed "
        "tenths per predictor; last panel: equal-frequency tenths, tied scores kept in one bin "
        "(descriptive sensitivity). Area follows candidates per bin.",
    )
    for axis, name in zip(c.axes, names, strict=False):
        row = _performance(results, name)
        axis.plot([0, 1], [0, 1], color=BASE, linewidth=1)
        for x, y, size in reliability_points(row, "fixed"):
            axis.scatter(
                x, y, s=20 + 200 * size, color=SERIES[name][0], edgecolor="white", linewidth=0.6
            )
        n = row["candidates"] - row["unresolved"] if row else 0
        c.style(axis, f"{name}\nn={n}", "mean predicted failure", "observed failure")
    axis = c.axes[3]
    axis.plot([0, 1], [0, 1], color=BASE, linewidth=1)
    for name in names:
        colour, marker, line = SERIES[name]
        points = reliability_points(_performance(results, name), "equal_frequency")
        if points:
            x, y, _ = zip(*points, strict=True)
            axis.plot(
                x, y, color=colour, marker=marker, linestyle=line, linewidth=1.2, markersize=5,
                markeredgecolor="white", markeredgewidth=0.6, label=name,
            )  # fmt: skip
    c.style(
        axis, "equal-frequency tenths (sensitivity)", "mean predicted failure", "observed failure"
    )
    return c.data()


def incremental_prediction(results) -> bytes:
    rows = [
        r
        for r in results["descriptive"]["predictive_performance"]["augmented_minus_risk_only"]
        if r["strategy"] == "OOD" and r["group"] == "OOD"
    ]
    n = (_performance(results, "raw ensemble") or {"candidates": 0})["candidates"]
    c = _Canvas(
        2,
        "H3: incremental failure prediction from disagreement",
        f"{n} representative OOD candidates, first draw. Repetition values and risk-coverage "
        "curves are descriptive.",
    )
    if rows:
        values = [None if v is None else -v for v in rows[0]["nll"]["repetitions"]]
        _points(c.axes[0], range(1, 6), values, AQUA, "^")
    _endpoint(c.axes[0], 6.5, _named(results)["H3"])
    c.axes[0].set_xticks([1, 2, 3, 4, 5, 6.5], ["1", "2", "3", "4", "5", "H3"])
    c.axes[0].axhline(0.005, color=MUTED, linewidth=0.9, linestyle=":")
    c.style(c.axes[0], "log-loss reduction (dotted: 0.005)", "ensemble repetition", "nats", 0)
    for name, (colour, _, line) in SERIES.items():
        row = _performance(results, name)
        if row:
            curves = np.mean([p["selective"]["curve"] for p in row["repetitions"]], axis=0)
            c.axes[1].plot(*curves.T, color=colour, linestyle=line, linewidth=1.8, label=name)
    c.style(c.axes[1], "risk of retained candidates", "coverage", "failure rate")
    return c.data()


def _policies(results, label, mode="exact", group="OOD"):
    rows = results["descriptive"]["intervention"]["policies"]
    return [p for p in rows if (p["comparator"], p["mode"], p["group"]) == (label, mode, group)]


def intervention_budget(results) -> bytes:
    references = results["descriptive"]["intervention"]["references"]
    c = _Canvas(
        2,
        "H4: task success against intervention budget",
        "Representative OOD roots, first draw, exact budgets, mean of five repetitions "
        "(descriptive). Reference lines need no score.",
    )
    for name, (colour, marker, line) in SERIES.items():
        rows = _policies(results, name)
        _points(
            c.axes[0],
            [p["budget"] for p in rows],
            [p["success"]["mean"] for p in rows],
            colour,
            marker,
            line,
            name,
        )
    for r in references:
        if r["group"] == "OOD" and r["policy"] in ("no intervention", "always"):
            c.axes[0].axhline(r["success"], color=BASE, linewidth=1.2)
            c.axes[0].text(0.205, r["success"], r["policy"], fontsize=7, color=MUTED)
    c.axes[0].set_xlim(0.03, 0.26)
    c.style(c.axes[0], "success", "fraction of roots switched", "success rate")
    _endpoint(c.axes[1], 0, _named(results)["H4"])
    c.axes[1].set_xlim(-1, 1)
    c.axes[1].set_xticks([0], ["H4: augmented minus risk-only\nat 10 %"])
    c.axes[1].axhline(0.01, color=MUTED, linewidth=0.9, linestyle=":")
    c.style(c.axes[1], "policy improvement (dotted: 0.010)", "", "success difference", 0)
    return c.data()


def policy_overlap(results) -> bytes:
    rows = [
        r
        for r in results["descriptive"]["intervention"]["overlap"]
        if r["group"] == "OOD" and r["strategy"] == "OOD"
    ]
    support = results["confirmatory"]["h4_support"]
    c = _Canvas(
        2,
        "H4: where the augmented and risk-only policies differ",
        f"{support['roots']} representative OOD roots; exact budgets; mean over repetitions. "
        f"{support['informative_roots']} informative roots at 10 % (20 required). Descriptive.",
    )
    bottom = np.zeros(len(rows))
    for key, colour, name in (
        ("shared", BLUE, "switched by both"),
        ("augmented_only", AQUA, "augmented only"),
        ("risk_only_only", ORANGE, "risk-only only"),
    ):
        values = np.array([np.mean(r[key]) for r in rows])
        c.axes[0].bar(
            range(len(rows)), values, 0.5, bottom=bottom, color=colour, label=name,
            edgecolor="white", linewidth=1,
        )  # fmt: skip
        bottom = bottom + values
    c.axes[0].set_xticks(range(len(rows)), [f"{r['budget']:.0%}\nk={r['k']}" for r in rows])
    c.style(c.axes[0], "switched roots", "budget", "roots")
    for e in range(5):
        _points(c.axes[1], range(len(rows)), [r["outcome_changing"][e] for r in rows], MUTED)
    _points(
        c.axes[1],
        range(len(rows)),
        [np.mean(r["outcome_changing"]) for r in rows],
        INK,
        "_",
        size=16,
    )
    c.axes[1].set_xticks(range(len(rows)), [f"{r['budget']:.0%}" for r in rows])
    c.style(c.axes[1], "outcome-changing discordant roots\n(dots: repetitions)", "budget", "roots")
    return c.data()


def effect_summaries(results) -> bytes:
    d = results["descriptive"]
    details = d["controlled_details"]
    nll = {
        r["group"]: r["nll"]
        for r in d["predictive_performance"]["augmented_minus_risk_only"]
        if r["strategy"] == "OOD"
    }

    def gain(group):
        a, b = (
            next(
                (p["success"] for p in _policies(results, n, "exact", group) if p["budget"] == 0.1),
                None,
            )
            for n in ("augmented (OOD-calibrated)", "risk-only (OOD-calibrated)")
        )
        if a is None or b is None:
            return [None] * 5
        return [
            None if x is None or y is None else x - y
            for x, y in zip(a["repetitions"], b["repetitions"], strict=True)
        ]

    def negate(values):
        return [None if v is None else -v for v in values]

    def average(values):
        return None if any(v is None for v in values) else float(np.mean(values))

    empty = {"repetitions": [None] * 5, "mean": None}
    panels = (
        (
            "H1c superiority",
            0.5,
            details["superiority_by_repetition"]["repetitions"] if details else [None] * 5,
            dict(zip(*_strata(details and details["superiority"]), strict=True)),
        ),
        (
            "H2a-c error change",
            0,
            details["corrected_error_change_by_repetition"]["repetitions"]
            if details
            else [None] * 5,
            dict(
                zip(
                    *_strata(details and details["corrected_error_change (complete labels)"]),
                    strict=True,
                )
            ),
        ),
        (
            "H3 log-loss reduction",
            0,
            negate(nll.get("OOD", empty)["repetitions"]),
            {n: average(negate(nll.get(f"D{n}", empty)["repetitions"])) for n in (6, 7, 8)},
        ),
        (
            "H4 policy improvement",
            0,
            gain("OOD"),
            {n: average(gain(f"D{n}")) for n in (6, 7, 8)},
        ),
    )
    c = _Canvas(
        4,
        "Effects by ensemble repetition and by original count",
        "Descriptive point estimates: repetitions share scenes and outcomes and are not "
        "independent. H4 by count reallocates 10 % within the count.",
        width=3.3,
    )
    for axis, (title, zero, repetitions, counts) in zip(c.axes, panels, strict=True):
        _points(axis, range(1, 6), repetitions, BLUE, label="repetition")
        _points(axis, [n + 0.5 for n in counts], list(counts.values()), ORANGE, "s", label="count")
        axis.set_xticks([1, 2, 3, 4, 5, 6.5, 7.5, 8.5], ["1", "2", "3", "4", "5", "D6", "D7", "D8"])
        c.style(axis, title, "repetition | count", "", zero)
    return c.data()


FIGURES = {
    "01_predictions_by_cardinality": cardinality,
    "02_controlled_js_change": controlled_change,
    "03_ambiguity_decomposition": decomposition,
    "04_removal_dose_response": dose_response,
    "05_eligibility_and_certification": certification,
    "06_corrected_error": corrected_error,
    "07_reliability": reliability,
    "08_h3_incremental_prediction": incremental_prediction,
    "09_h4_success_by_budget": intervention_budget,
    "10_h4_policy_overlap": policy_overlap,
    "11_repetition_and_count_effects": effect_summaries,
}


def draw(results: dict) -> dict[str, bytes]:
    return {f"figures/{name}.png": figure(results) for name, figure in FIGURES.items()}
