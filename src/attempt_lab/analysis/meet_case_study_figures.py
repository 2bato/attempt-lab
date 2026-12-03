"""Plot pre-meet forecasts and load decisions from a three-lift replay."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

from attempt_lab.analysis.audit import _setup_editorial_style
from attempt_lab.config import FIGURES_DIR

FORECAST = "#285d83"
PRE_MEET = "#626465"
MADE = "#187258"
MISS = "#a54229"
RECORD = "#744d8a"


def _strength_forecasts(lifts: list[dict]) -> Figure:
    fig, ax = plt.subplots(figsize=(9, 3.6), layout="constrained")
    positions = list(range(len(lifts) - 1, -1, -1))
    lower, upper = zip(*(lift["forecast_best_80_pct_kg"] for lift in lifts), strict=True)
    means = [lift["forecast_best_mean_kg"] for lift in lifts]
    results = [lift["recorded_best_kg"] for lift in lifts]
    ax.hlines(positions, lower, upper, color=FORECAST, alpha=0.38, lw=8, label="80% forecast range")
    ax.scatter(means, positions, color=FORECAST, s=54, zorder=3, label="Forecast mean")
    ax.scatter(results, positions, color=MADE, marker="D", s=39, zorder=4, label="Recorded best")
    for row, estimate, actual in zip(positions, means, results, strict=True):
        ax.annotate(
            f"{estimate:.1f}",
            (estimate, row),
            xytext=(-5, 11),
            textcoords="offset points",
            ha="right",
            color=FORECAST,
        )
        ax.annotate(
            f"{actual:g}",
            (actual, row),
            xytext=(6, -17),
            textcoords="offset points",
            ha="left",
            color=MADE,
        )
    ax.set(
        yticks=positions,
        yticklabels=[lift["lift"].title() for lift in lifts],
        ylim=(-0.45, len(lifts) - 0.45),
        xlabel="Best successful lift (kg)",
    )
    ax.grid(axis="y", visible=False)
    fig.legend(loc="outside upper center", ncols=3)
    return fig


def _attempt_forecasts(lifts: list[dict]) -> Figure:
    fig, axes = plt.subplots(3, 3, sharey=True, figsize=(11, 7.5), layout="constrained")
    for lift, panels in zip(lifts, axes, strict=True):
        for attempt, ax in zip(lift["attempts"], panels, strict=True):
            candidates = attempt["candidates"]
            chosen = attempt["chosen_kg"]
            chance = attempt["chosen_probability"]
            color, marker = (MADE, "o") if attempt["made"] else (MISS, "X")
            if "pre_meet_candidates" in attempt:
                initial = attempt["pre_meet_candidates"]
                ax.plot(
                    [c["weight_kg"] for c in initial],
                    [c["make_probability"] for c in initial],
                    color=PRE_MEET,
                    linestyle="--",
                    linewidth=1.3,
                )
            ax.plot(
                [c["weight_kg"] for c in candidates],
                [c["make_probability"] for c in candidates],
                color=FORECAST,
                linewidth=1.6,
                marker=".",
                markersize=3.4,
            )
            chips = [candidate for candidate in candidates if candidate["record_chip"]]
            if chips:
                ax.scatter(
                    [c["weight_kg"] for c in chips],
                    [c["make_probability"] for c in chips],
                    color=RECORD,
                    marker="D",
                    s=18,
                    zorder=3,
                )
            ax.scatter(chosen, chance, color=color, marker=marker, s=54, zorder=4)
            offset = -13 if chance >= 0.75 else 10
            sideways = 0 if attempt["made"] else 7
            ax.annotate(
                f"{chosen:g} kg · {chance:.0%}",
                (chosen, chance),
                xytext=(sideways, offset),
                textcoords="offset points",
                ha="left" if sideways else "center",
                va="top" if offset < 0 else "bottom",
                fontsize=9,
                fontweight="bold",
                color=color,
            )
            ax.set(title=f"{lift['lift'].title()} {attempt['attempt_num']}", ylim=(0, 1.04))
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
            ax.margins(x=0.11)
            ax.grid(axis="x", visible=False)
    fig.supylabel("Forecast make probability")
    fig.supxlabel("Candidate load (kg)")
    legend = [
        Line2D([], [], color=FORECAST, label="At the platform"),
        Line2D([], [], color=PRE_MEET, linestyle="--", label="Before lifting"),
        Line2D([], [], color=MADE, marker="o", linestyle="none", label="Called and made"),
        Line2D([], [], color=MISS, marker="X", linestyle="none", label="Called and missed"),
        Line2D([], [], color=RECORD, marker="D", linestyle="none", label="Record chip"),
    ]
    fig.legend(handles=legend, loc="outside upper center", ncols=len(legend), fontsize=9)
    return fig


def _deadlift_tradeoff(
    last_deadlift: dict, squat_bench_total: float, target_total: float, *, tie_wins: bool
) -> Figure:
    candidates = last_deadlift["candidates"]
    max_gain = max(candidates, key=lambda row: row["expected_added_kg"])
    needed = target_total - squat_bench_total
    threshold = next(
        (
            row["weight_kg"]
            for row in candidates
            if row["weight_kg"] > needed or (tie_wins and row["weight_kg"] == needed)
        ),
        None,
    )
    called = next(row for row in candidates if row["weight_kg"] == last_deadlift["chosen_kg"])
    highlights = [(max_gain, FORECAST)]
    if called != max_gain:
        highlights.append((called, MADE if last_deadlift["made"] else MISS))
    highlights.sort(key=lambda item: item[0]["weight_kg"])
    loads = [row["weight_kg"] for row in candidates]
    fig, (chance, gain) = plt.subplots(1, 2, sharex=True, figsize=(10.7, 3.4), layout="constrained")
    panels: tuple[tuple[Axes, str, str], ...] = (
        (chance, "make_probability", "Chance of a make"),
        (gain, "expected_added_kg", "Expected kilos added"),
    )
    for ax, key, title in panels:
        if threshold is not None:
            ax.axvspan(threshold, max(loads) + 1, color=MADE, alpha=0.1)
        ax.plot(loads, [row[key] for row in candidates], color=FORECAST, marker=".", linewidth=1.6)
        for (point, color), offset, align in zip(
            highlights, ((-6, 11), (7, 11)), ("right", "left"), strict=False
        ):
            value = point[key]
            display = f"{value:.1%}" if key == "make_probability" else f"{value:.1f} kg"
            ax.scatter(point["weight_kg"], value, color=color, s=42, zorder=3)
            ax.annotate(
                f"{point['weight_kg']:g} · {display}",
                (point["weight_kg"], value),
                xytext=offset,
                textcoords="offset points",
                ha=align,
                color=color,
                fontsize=9,
                fontweight="bold",
            )
        ax.set(title=title, xlabel="Candidate load (kg)", xlim=(min(loads) - 1, max(loads) + 1))
        ax.set_ylim(0, 1.33 * max(row[key] for row in candidates))
        ax.grid(axis="x", visible=False)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
    chance.yaxis.set_major_formatter(PercentFormatter(1))
    if threshold is not None:
        action = "Reaches" if tie_wins else "Beats"
        fig.legend(
            [chance.patches[0]],
            [f"{action} {target_total:g} kg if made"],
            loc="outside upper center",
        )
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--prefix", default="09_nationals")
    parser.add_argument("--target-total", type=float, default=752.5)
    parser.add_argument(
        "--tie-wins", action="store_true", help="The lifter passes the rival on a tie"
    )
    args = parser.parse_args()
    entry = json.loads(args.report.read_text(encoding="utf-8"))
    lifts = entry["lifts"]
    squat, bench, deadlift = lifts
    _setup_editorial_style()
    plt.rcParams["axes.titleweight"] = "bold"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figures = {
        "strength_forecast": _strength_forecasts(lifts),
        "attempt_forecasts": _attempt_forecasts(lifts),
        "deadlift_tradeoff": _deadlift_tradeoff(
            deadlift["attempts"][2],
            squat["recorded_best_kg"] + bench["recorded_best_kg"],
            args.target_total,
            tie_wins=args.tie_wins,
        ),
    }
    for suffix, figure in figures.items():
        path = args.output_dir / f"{args.prefix}_{suffix}.png"
        figure.savefig(path, dpi=180)
        plt.close(figure)
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
