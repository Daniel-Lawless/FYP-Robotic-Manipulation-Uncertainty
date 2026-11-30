from __future__ import annotations

import math
from pathlib import Path

# Descriptive figures for the pilot audit. Static PNGs, light surface; colours are the
# reference categorical slots in fixed order (blue, orange, aqua, yellow), text stays in
# neutral inks, grids are recessive, and every multi-series figure has a legend. The
# numbers behind every figure are in audit.json (the table view).
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600")
INK, MUTED, GRID = "#1f1f1f", "#5c5c5c", "#e3e3e3"
BAND_COLOUR = {"id": SERIES[0], "ood": SERIES[1]}
COMPONENTS = ("broad", "grasp", "transport")


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _legend(ax) -> None:
    legend = ax.legend(frameon=False, fontsize=8)
    for text in legend.get_texts():
        text.set_color(INK)


def write_plots(directory: Path, result: dict) -> dict:
    """Write the figures; returns {name: file} or {"skipped": reason}."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:  # matplotlib is the optional "analysis" extra
        return {"skipped": f"matplotlib unavailable: {error}"}
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    report, geometry = result["report"], result["geometry_rows"]
    admitted = [g for g in geometry if g["admitted"]]
    written = {}

    def save(fig, name):
        path = directory / f"{name}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        written[name] = str(path)

    # 1. Separation by band (spec 4.2), admitted roots, with the band edges.
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for band in ("id", "ood"):
        values = [1000 * g["separation"] for g in admitted if g["band"] == band]
        if values:
            ax.hist(
                values,
                bins=30,
                histtype="step",
                linewidth=2,
                color=BAND_COLOUR[band],
                label=f"{band.upper()} (n={len(values)})",
            )
    bands = report["dataset"]["bands"]
    for edge in (bands["below_support_max"], bands["ood_max"], bands["id_min"]):
        ax.axvline(1000 * edge, color=MUTED, linewidth=0.8, linestyle="--")
    _style(ax, "Footprint separation of admitted roots", "separation (mm)", "roots")
    _legend(ax)
    save(fig, "separation_by_band")

    # 2. Distractor position in the target's frame, one panel per component.
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
    for ax, component in zip(axes, COMPONENTS, strict=True):
        for band in ("id", "ood"):
            members = [g for g in admitted if g["component"] == component and g["band"] == band]
            ax.scatter(
                [1000 * g["relative_x"] for g in members],
                [1000 * g["relative_y"] for g in members],
                s=14,
                color=BAND_COLOUR[band],
                edgecolors="white",
                linewidths=0.5,
                label=f"{band.upper()} (n={len(members)})",
            )
        ax.scatter([0], [0], marker="s", s=40, facecolors="none", edgecolors=INK, label="target")
        ax.set_aspect("equal", adjustable="datalim")
        _style(ax, component, "along target x (mm)", "along target y (mm)")
        _legend(ax)
    save(fig, "relative_positions")

    # 3. Wrist turns of the baseline and alternative actions (spec 1.2 (3), 10.7).
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for colour, role in zip(SERIES, ("baseline", "alternative"), strict=False):
        values = [
            math.degrees(g[f"{role}_wrist_turn"])
            for g in admitted
            if g.get(f"{role}_wrist_turn") is not None
        ]
        if values:
            ax.hist(
                values,
                bins=36,
                range=(-90, 90),
                histtype="step",
                linewidth=2,
                color=colour,
                label=f"{role} (n={len(values)})",
            )
    _style(ax, "Resolved wrist turn", "wrist turn (degrees)", "actions")
    _legend(ax)
    save(fig, "wrist_turns")

    # 4. Failure prevalence among labelled examples, by component and band.
    table = report["outcomes"]["by_component_band"]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    width = 0.38
    for offset, band in ((-width / 2, "id"), (width / 2, "ood")):
        xs, ys, labels = [], [], []
        for i, component in enumerate(COMPONENTS):
            entry = table.get(f"{component}|{band}")
            if entry and entry["failure_prevalence"] is not None:
                xs.append(i + offset)
                ys.append(100 * entry["failure_prevalence"])
                labels.append(f"n={entry['labelled']}")
        bars = ax.bar(
            xs,
            ys,
            width=width - 0.02,
            color=BAND_COLOUR[band],
            edgecolor="white",
            linewidth=2,
            label=band.upper(),
        )
        for bar, label in zip(bars, labels, strict=True):
            ax.annotate(
                label,
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                ha="center",
                va="bottom",
                fontsize=7,
                color=MUTED,
            )
    ax.set_xticks(range(len(COMPONENTS)), COMPONENTS)
    ax.set_ylim(0, 100)
    _style(ax, "Failure prevalence (labelled examples; technical excluded)", "", "failed (%)")
    _legend(ax)
    save(fig, "failure_prevalence")

    # 5. Paired outcomes (complete pairs), 100% stacked, by component and band.
    pairs = report["pairs"]["by_component_band"]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    names = [k for k in pairs if pairs[k]["complete_pairs"]]
    categories = (
        ("00", "both fail"),
        ("01", "only alternative succeeds"),
        ("10", "only baseline succeeds"),
        ("11", "both succeed"),
    )
    left = [0.0] * len(names)
    for colour, (code, label) in zip(SERIES, categories, strict=True):
        values = [100 * pairs[k]["categories"][code] / pairs[k]["complete_pairs"] for k in names]
        ax.barh(
            range(len(names)),
            values,
            left=left,
            color=colour,
            edgecolor="white",
            linewidth=2,
            label=f"{code}: {label}",
        )
        left = [a + b for a, b in zip(left, values, strict=True)]
    ax.set_yticks(
        range(len(names)),
        [f"{k.replace('|', ' / ')} (n={pairs[k]['complete_pairs']})" for k in names],
    )
    ax.set_xlim(0, 100)
    _style(ax, "Paired outcomes (baseline, alternative)", "complete pairs (%)", "")
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    save(fig, "paired_outcomes")

    # 6. Oracle intervention headroom by budget (spec 10.2), ID and OOD.
    oracle = report["oracle"]["by_band"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True, layout="constrained")
    for ax, band in zip(axes, ("id", "ood"), strict=True):
        entry = oracle.get(band)
        if entry and entry.get("estimable"):
            budgets = sorted(entry["budgets"], key=float)
            xs = [100 * float(b) for b in budgets]
            # Line style and marker as well as colour: the two oracle lines often coincide
            # (no forced harms), and the dashed one stays visible over the solid one.
            styles = (
                ("random_gain_pp", "random (expected)", SERIES[0], "-", "o"),
                ("exactly_k_gain_pp", "oracle, exactly k", SERIES[2], "-", "s"),
                ("at_most_k_gain_pp", "oracle, at most k", SERIES[1], "--", "^"),
            )
            for field, label, colour, line, marker in styles:
                ax.plot(
                    xs,
                    [entry["budgets"][b][field] for b in budgets],
                    color=colour,
                    linewidth=2,
                    linestyle=line,
                    marker=marker,
                    markersize=5,
                    label=label,
                )
            ax.axhline(5, color=MUTED, linewidth=0.8, linestyle=":")
            if band == "id":
                ax.annotate(
                    "5 pp revise threshold (ID, 10% budget)",
                    (xs[-1], 5),
                    xytext=(0, -11),
                    textcoords="offset points",
                    ha="right",
                    fontsize=7,
                    color=MUTED,
                )
            _legend(ax)
        _style(
            ax,
            f"{band.upper()} (n={entry['n'] if entry else 0} complete pairs)",
            "intervention budget (%)",
            "gain over baseline (pp)",
        )
    save(fig, "oracle_headroom")
    return written
