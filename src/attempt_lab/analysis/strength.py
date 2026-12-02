"""Plot a lifter's observed bests against their pre-meet strength predictions."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl
from matplotlib import dates as mdates
from scipy.special import ndtri

from attempt_lab.analysis.audit import LIFT_COLORS, _setup_editorial_style
from attempt_lab.config import FIGURES_DIR, LIFTS, MEETS_PARQUET, PROCESSED_DIR
from attempt_lab.eval.strength import PRIOR_FILENAME
from attempt_lab.models.strength import lift_outcomes


def plot_lifter_history(lifter: str, meets: Path, priors: Path, output: Path) -> None:
    outcomes = lift_outcomes(pl.scan_parquet(meets).filter(pl.col("Name") == lifter))
    history = (
        outcomes.join(pl.scan_parquet(priors), on=["meet_entry_id", "lift"], validate="1:1")
        .sort("Date", "meet_entry_id")
        .collect()
    )
    if history.is_empty():
        raise ValueError(f"No strength prior history found for {lifter!r}")

    _setup_editorial_style()
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 7.6), sharex=True, layout="constrained")
    fig.suptitle(f"{lifter} · Pre-meet strength estimates", fontsize=16, fontweight="bold")
    for lift, axis in zip(LIFTS, axes, strict=True):
        rows = history.filter(pl.col("lift") == lift)
        dates = rows["Date"].to_list()
        prior = axis.errorbar(
            dates,
            rows["prior_mean_kg"].to_numpy(),
            yerr=ndtri(0.9) * rows["gap_sd_kg"].to_numpy(),
            fmt="o",
            color=LIFT_COLORS[lift],
            elinewidth=1.3,
            capsize=4,
            markersize=4,
            label="Pre-meet estimate and 80% interval",
        )
        actual = axis.scatter(
            dates,
            rows["best_kg"].to_numpy(),
            marker="D",
            facecolors="none",
            edgecolors="#262522",
            s=37,
            linewidths=1.25,
            zorder=3,
            label="Observed meet best",
        )
        axis.set_ylabel(f"{lift.title()} (kg)")
        axis.grid(axis="x", visible=False)

    axes[-1].xaxis.set_major_locator(mdates.YearLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].set_xlabel("Competition date")
    fig.legend(handles=[prior, actual], loc="outside lower center", ncol=2)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lifter", default="Qiming Fan")
    parser.add_argument("--meets", type=Path, default=MEETS_PARQUET)
    parser.add_argument("--priors", type=Path, default=PROCESSED_DIR / PRIOR_FILENAME)
    parser.add_argument(
        "--output", type=Path, default=FIGURES_DIR / "04_longitudinal_strength_priors.png"
    )
    args = parser.parse_args()
    plot_lifter_history(args.lifter, args.meets, args.priors, args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
