"""Empirical dataset audit, selection-bias diagnostics, and blog-ready figures."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from attempt_lab.config import (
    ATTEMPTS_PARQUET,
    AUDIT_METRICS_PATH,
    ETL_SUMMARY_PATH,
    FIGURES_DIR,
    LIFTS,
    MEETS_PARQUET,
)

LIFT_LABELS = {"squat": "Squat", "bench": "Bench", "deadlift": "Deadlift"}
LIFT_COLORS = {"squat": "#1f4e79", "bench": "#8c3b2b", "deadlift": "#2e6f5e"}
JUMP_BIN_ORDER = [
    "(0, 2.5%]",
    "(2.5, 5%]",
    "(5, 7.5%]",
    "(7.5, 10%]",
    "(10, 12.5%]",
    "(12.5, 15%]",
    ">15%",
]
JUMP_BIN_MIDPOINTS = {
    "(0, 2.5%]": 1.25,
    "(2.5, 5%]": 3.75,
    "(5, 7.5%]": 6.25,
    "(7.5, 10%]": 8.75,
    "(10, 12.5%]": 11.25,
    "(12.5, 15%]": 13.75,
    ">15%": 17.0,
}


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Return (rate, ci_low, ci_high) using the Wilson score interval."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = successes / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def _setup_editorial_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#fcfcfa",
            "axes.facecolor": "#fcfcfa",
            "axes.edgecolor": "#d4d2cb",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": "#eae8e1",
            "grid.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.family": "sans-serif",
            "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "semibold",
            "axes.labelsize": 10,
            "xtick.color": "#4a4945",
            "ytick.color": "#4a4945",
            "text.color": "#1c1b18",
            "legend.frameon": False,
        }
    )


def compute_audit_metrics(
    meets_path: Path = MEETS_PARQUET,
    attempts_path: Path = ATTEMPTS_PARQUET,
) -> dict:
    """Run DuckDB queries over Parquet tables and return structured audit metrics."""
    con = duckdb.connect(database=":memory:")
    meets_sql = f"read_parquet('{meets_path.as_posix()}')"
    attempts_sql = f"read_parquet('{attempts_path.as_posix()}')"

    # 1. Split distribution
    split_rows = con.execute(
        f"""
        SELECT
            split,
            COUNT(*)::BIGINT AS meet_entries,
            COUNT(DISTINCT Name)::BIGINT AS unique_lifters,
            SUM(CASE WHEN is_bombout THEN 1 ELSE 0 END)::BIGINT AS bombouts,
            AVG(CASE WHEN is_bombout THEN 1.0 ELSE 0.0 END) AS bombout_rate,
            MIN(Date)::VARCHAR AS min_date,
            MAX(Date)::VARCHAR AS max_date
        FROM {meets_sql}
        GROUP BY split
        ORDER BY min_date
        """
    ).fetchall()
    splits = [
        {
            "split": r[0],
            "meet_entries": r[1],
            "unique_lifters": r[2],
            "bombouts": r[3],
            "bombout_rate": round(float(r[4]), 6),
            "min_date": r[5],
            "max_date": r[6],
        }
        for r in split_rows
    ]

    # 2. Make rates by lift & attempt_num
    attempt_rows = con.execute(
        f"""
        SELECT
            lift,
            attempt_num,
            COUNT(*)::BIGINT AS n_taken,
            SUM(made)::BIGINT AS n_made,
            AVG(made::DOUBLE) AS make_rate
        FROM {attempts_sql}
        WHERE is_taken
        GROUP BY lift, attempt_num
        ORDER BY lift, attempt_num
        """
    ).fetchall()
    attempt_make_rates = [
        {
            "lift": r[0],
            "attempt_num": int(r[1]),
            "n_taken": r[2],
            "n_made": r[3],
            "make_rate": round(float(r[4]), 6),
        }
        for r in attempt_rows
    ]

    # 3. Conditional make rates after make vs. miss on prior attempt
    cond_rows = con.execute(
        f"""
        SELECT
            lift,
            attempt_num,
            prev_made,
            COUNT(*)::BIGINT AS n_taken,
            SUM(made)::BIGINT AS n_made,
            AVG(made::DOUBLE) AS make_rate
        FROM {attempts_sql}
        WHERE is_taken AND attempt_num IN (2, 3) AND prev_made IS NOT NULL
        GROUP BY lift, attempt_num, prev_made
        ORDER BY lift, attempt_num, prev_made
        """
    ).fetchall()
    conditional_make_rates = [
        {
            "lift": r[0],
            "attempt_num": int(r[1]),
            "prev_made": int(r[2]),
            "n_taken": r[3],
            "n_made": r[4],
            "make_rate": round(float(r[5]), 6),
        }
        for r in cond_rows
    ]

    # 4. Bomb-out rates overall and conditional on missing Attempt 1 or Attempts 1+2 per lift
    overall_bombout = con.execute(
        f"""
        SELECT
            COUNT(*)::BIGINT AS n,
            SUM(CASE WHEN is_bombout THEN 1 ELSE 0 END)::BIGINT AS bombouts,
            AVG(CASE WHEN is_bombout THEN 1.0 ELSE 0.0 END) AS rate
        FROM {meets_sql}
        """
    ).fetchone()

    lift_bombouts = []
    for lift in LIFTS:
        prefix = {"squat": "Squat", "bench": "Bench", "deadlift": "Deadlift"}[lift]
        row = con.execute(
            f"""
            SELECT
                COUNT(*) FILTER (WHERE {prefix}1Kg < 0)::BIGINT AS miss1_n,
                SUM(CASE WHEN {prefix}1Kg < 0 AND is_bombout THEN 1 ELSE 0 END)::BIGINT AS miss1_bo,
                COUNT(*) FILTER (WHERE {prefix}1Kg < 0 AND {prefix}2Kg < 0)::BIGINT AS miss12_n,
                SUM(
                    CASE WHEN {prefix}1Kg < 0 AND {prefix}2Kg < 0 AND is_bombout THEN 1 ELSE 0 END
                )::BIGINT AS miss12_bo
            FROM {meets_sql}
            """
        ).fetchone()
        lift_bombouts.append(
            {
                "lift": lift,
                "miss1_n": row[0],
                "miss1_bombouts": row[1],
                "miss1_bombout_rate": round(row[1] / row[0], 6) if row[0] else 0.0,
                "miss12_n": row[2],
                "miss12_bombouts": row[3],
                "miss12_bombout_rate": round(row[3] / row[2], 6) if row[2] else 0.0,
            }
        )

    # 5. Selection-bias paradox table: Attempt 2 (after making 1) & Attempt 3 (after making 2)
    paradox_rows = con.execute(
        f"""
        WITH binned AS (
            SELECT
                lift,
                attempt_num,
                made,
                CASE
                    WHEN jump_pct <= 0.025 THEN '(0, 2.5%]'
                    WHEN jump_pct <= 0.050 THEN '(2.5, 5%]'
                    WHEN jump_pct <= 0.075 THEN '(5, 7.5%]'
                    WHEN jump_pct <= 0.100 THEN '(7.5, 10%]'
                    WHEN jump_pct <= 0.125 THEN '(10, 12.5%]'
                    WHEN jump_pct <= 0.150 THEN '(12.5, 15%]'
                    ELSE '>15%'
                END AS jump_bin
            FROM {attempts_sql}
            WHERE is_taken
              AND attempt_num IN (2, 3)
              AND prev_made = 1
              AND NOT is_weight_decrease
              AND NOT is_illegal_repeat_after_make
              AND jump_pct > 0
              AND jump_pct <= 0.35
        )
        SELECT
            attempt_num,
            lift,
            jump_bin,
            COUNT(*)::BIGINT AS n,
            SUM(made)::BIGINT AS n_made
        FROM binned
        GROUP BY attempt_num, lift, jump_bin
        """
    ).fetchall()

    paradox_lookup = {(int(r[0]), r[1], r[2]): (int(r[3]), int(r[4])) for r in paradox_rows}
    selection_bias_bins = []
    for attempt_num in (2, 3):
        for lift in LIFTS:
            for bin_label in JUMP_BIN_ORDER:
                n, n_made = paradox_lookup.get((attempt_num, lift, bin_label), (0, 0))
                rate, ci_lo, ci_hi = wilson_ci(n_made, n)
                selection_bias_bins.append(
                    {
                        "attempt_num": attempt_num,
                        "lift": lift,
                        "jump_bin": bin_label,
                        "midpoint_pct": JUMP_BIN_MIDPOINTS[bin_label],
                        "n": n,
                        "n_made": n_made,
                        "make_rate": round(rate, 6),
                        "ci_low": round(ci_lo, 6),
                        "ci_high": round(ci_hi, 6),
                    }
                )

    # 6. Rule anomalies & strategic Deadlift 3 passes
    anomaly_row = con.execute(
        f"""
        SELECT
            SUM(CASE WHEN is_weight_decrease THEN 1 ELSE 0 END)::BIGINT AS weight_decreases,
            SUM(CASE WHEN is_illegal_repeat_after_make THEN 1 ELSE 0 END)::BIGINT AS illegal_repeats
        FROM {attempts_sql}
        WHERE is_taken
        """
    ).fetchone()

    dl3_passes = con.execute(
        f"""
        SELECT
            COUNT(*)::BIGINT AS total_entries,
            COUNT(*) FILTER (
                WHERE Deadlift2Kg IS NOT NULL AND Deadlift3Kg IS NULL
            )::BIGINT AS dl3_skipped,
            COUNT(*) FILTER (
                WHERE Deadlift2Kg IS NOT NULL AND Deadlift3Kg IS NULL AND NOT is_bombout
            )::BIGINT AS dl3_skipped_with_total
        FROM {meets_sql}
        """
    ).fetchone()

    # 7. Annual series for temporal split chart
    annual_rows = con.execute(
        f"""
        SELECT
            year,
            split,
            COUNT(*)::BIGINT AS meet_entries,
            SUM(CASE WHEN is_bombout THEN 1 ELSE 0 END)::BIGINT AS bombouts
        FROM {meets_sql}
        WHERE year BETWEEN 2005 AND 2026
        GROUP BY year, split
        ORDER BY year
        """
    ).fetchall()
    annual_series = [
        {"year": int(r[0]), "split": r[1], "meet_entries": r[2], "bombouts": r[3]}
        for r in annual_rows
    ]

    # 8. Sanity check on Qiming Fan (Andrew Fan)
    qiming_row = con.execute(
        f"""
        SELECT
            COUNT(*)::BIGINT AS meets,
            MIN(Date)::VARCHAR AS first_meet,
            MAX(Date)::VARCHAR AS last_meet,
            MAX(TotalKg) AS best_total_kg,
            MAX(Dots) AS best_dots
        FROM {meets_sql}
        WHERE Name = 'Qiming Fan'
        """
    ).fetchone()

    return {
        "splits": splits,
        "attempt_make_rates": attempt_make_rates,
        "conditional_make_rates": conditional_make_rates,
        "overall_bombout": {
            "n": overall_bombout[0],
            "bombouts": overall_bombout[1],
            "rate": round(float(overall_bombout[2]), 6),
        },
        "lift_bombouts": lift_bombouts,
        "selection_bias_bins": selection_bias_bins,
        "anomalies": {
            "weight_decreases": anomaly_row[0],
            "illegal_repeats_after_make": anomaly_row[1],
            "dl3_skipped": dl3_passes[1],
            "dl3_skipped_with_total": dl3_passes[2],
            "dl3_skip_rate_given_dl2": round(dl3_passes[1] / dl3_passes[0], 6),
        },
        "annual_series": annual_series,
        "qiming_fan_check": {
            "meets": qiming_row[0],
            "first_meet": qiming_row[1],
            "last_meet": qiming_row[2],
            "best_total_kg": qiming_row[3],
            "best_dots": qiming_row[4],
        },
    }


def plot_selection_bias_paradox(metrics: dict, out_path: Path) -> None:
    """Plot Attempt 2 & 3 make rate vs. jump % showing selection-bias confounding."""
    _setup_editorial_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
    x = np.arange(len(JUMP_BIN_ORDER))

    for ax, attempt_num, subtitle in zip(
        axes,
        (2, 3),
        ("Attempt 2 (after making Attempt 1)", "Attempt 3 (after making Attempt 2)"),
        strict=True,
    ):
        for lift in LIFTS:
            rows = [
                r
                for r in metrics["selection_bias_bins"]
                if r["attempt_num"] == attempt_num and r["lift"] == lift
            ]
            rates = np.array([r["make_rate"] * 100.0 for r in rows])
            lo = np.array([(r["make_rate"] - r["ci_low"]) * 100.0 for r in rows])
            hi = np.array([(r["ci_high"] - r["make_rate"]) * 100.0 for r in rows])
            ax.errorbar(
                x,
                rates,
                yerr=[lo, hi],
                marker="o",
                markersize=5,
                linewidth=2.0,
                capsize=3,
                color=LIFT_COLORS[lift],
                label=LIFT_LABELS[lift],
            )
        ax.set_title(subtitle, pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(JUMP_BIN_ORDER, rotation=28, ha="right", fontsize=8.5)
        ax.set_xlabel("Jump from previous attempt (%)")
        ax.set_ylim(38, 96)

    axes[0].set_ylabel("Empirical make rate (%)")
    axes[0].legend(loc="lower right")

    # Annotate the paradox peak on Attempt 2 Squat vs. small grind jumps cleanly inside whitespace.
    sq_a2 = [
        r["make_rate"] * 100.0
        for r in metrics["selection_bias_bins"]
        if r["attempt_num"] == 2 and r["lift"] == "squat"
    ]
    peak_idx = int(np.argmax(sq_a2))
    if peak_idx > 0:
        axes[0].annotate(
            f"Big jumps look safer\n({sq_a2[peak_idx]:.1f}% vs {sq_a2[0]:.1f}%)",
            xy=(peak_idx, sq_a2[peak_idx]),
            xytext=(1.1, 61.0),
            fontsize=8.5,
            color="#1c1b18",
            arrowprops={"arrowstyle": "->", "color": "#6b6962", "lw": 1.0},
        )

    fig.suptitle(
        "The Selection-Bias Paradox in OpenPowerlifting Attempts (Raw Tested SBD)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.5,
        0.01,
        "Error bars show 95% Wilson CIs. Unobserved bar speed drives larger jumps on easy openers.",
        ha="center",
        fontsize=8.5,
        color="#6b6962",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_attempt_funnel_and_bombouts(metrics: dict, out_path: Path) -> None:
    """Plot attempt make-rate funnel alongside conditional bomb-out escalation."""
    _setup_editorial_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    # Left: make rate by attempt number & lift
    attempts_x = np.array([1, 2, 3])
    width = 0.24
    for idx, lift in enumerate(LIFTS):
        rates = [
            next(
                r["make_rate"] * 100.0
                for r in metrics["attempt_make_rates"]
                if r["lift"] == lift and r["attempt_num"] == a
            )
            for a in (1, 2, 3)
        ]
        bars = ax1.bar(
            attempts_x + (idx - 1) * width,
            rates,
            width=width,
            color=LIFT_COLORS[lift],
            label=LIFT_LABELS[lift],
            alpha=0.9,
        )
        for bar, val in zip(bars, rates, strict=True):
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                val + 1.1,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#3b3a36",
            )
    ax1.set_title("Attempt Make Rates by Lift", pad=10)
    ax1.set_xticks(attempts_x)
    ax1.set_xticklabels(["Opener (1)", "Second (2)", "Third (3)"])
    ax1.set_ylabel("Make rate (%)")
    ax1.set_ylim(0, 104)
    ax1.legend(loc="upper right")

    # Right: bomb-out escalation after missing Opener vs Attempts 1+2
    overall_pct = metrics["overall_bombout"]["rate"] * 100.0
    categories = ["Missed Opener (A1)", "Missed A1 & A2"]
    cat_x = np.arange(len(categories))
    for idx, lift in enumerate(LIFTS):
        row = next(r for r in metrics["lift_bombouts"] if r["lift"] == lift)
        vals = [row["miss1_bombout_rate"] * 100.0, row["miss12_bombout_rate"] * 100.0]
        bars = ax2.bar(
            cat_x + (idx - 1) * width,
            vals,
            width=width,
            color=LIFT_COLORS[lift],
            label=LIFT_LABELS[lift],
            alpha=0.9,
        )
        for bar, val in zip(bars, vals, strict=True):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                val + 1.2,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#3b3a36",
            )
    ax2.axhline(
        overall_pct,
        color="#4a4945",
        linestyle="--",
        linewidth=1.1,
        label=f"Overall meet bomb-out ({overall_pct:.2f}%)",
    )
    ax2.set_title("Meet Bomb-Out Probability After Early Misses", pad=10)
    ax2.set_xticks(cat_x)
    ax2.set_xticklabels(categories)
    ax2.set_ylabel("Probability of bombing out (%)")
    ax2.set_ylim(0, 68)
    ax2.legend(loc="upper left", fontsize=8.5)

    total_k = metrics["overall_bombout"]["n"] / 1000.0
    fig.suptitle(
        f"Attempt Attrition and Tail Risk Across {total_k:.0f}K Raw Tested SBD Meet Entries",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_temporal_splits(metrics: dict, out_path: Path) -> None:
    """Plot annual Raw SBD volume colored by strict chronological split."""
    _setup_editorial_style()
    series = metrics["annual_series"]
    years = [r["year"] for r in series]
    counts = [r["meet_entries"] / 1000.0 for r in series]
    split_colors = {
        "train": "#4f6d8a",
        "val": "#c47d3b",
        "test": "#2e6f5e",
    }
    colors = [split_colors[r["split"]] for r in series]

    fig, ax = plt.subplots(figsize=(10.5, 4.3))
    ax.bar(years, counts, color=colors, width=0.72, alpha=0.92)

    legend_handles = [
        Patch(facecolor=split_colors[key], alpha=0.92, label=label)
        for label, key in (
            ("Train (≤ 2023)", "train"),
            ("Validation (2024)", "val"),
            ("Holdout Test (≥ 2025)", "test"),
        )
    ]

    ax.axvline(2023.5, color="#55534d", linestyle="--", linewidth=1.0)
    ax.axvline(2024.5, color="#55534d", linestyle="--", linewidth=1.0)
    ax.set_title("Annual Raw Tested SBD Meet Entries by Chronological Split (2005–2026)", pad=10)
    ax.set_xlabel("Competition year")
    ax.set_ylabel("Deduplicated meet entries (thousands)")
    ax.set_xticks(years[::2])
    ax.legend(handles=legend_handles, loc="upper left")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def run_audit(
    meets_path: Path = MEETS_PARQUET,
    attempts_path: Path = ATTEMPTS_PARQUET,
    out_metrics: Path = AUDIT_METRICS_PATH,
    figures_dir: Path = FIGURES_DIR,
) -> dict:
    """Compute audit metrics, save JSON, and generate figures."""
    metrics = compute_audit_metrics(meets_path=meets_path, attempts_path=attempts_path)
    if ETL_SUMMARY_PATH.exists():
        metrics["etl_summary"] = json.loads(ETL_SUMMARY_PATH.read_text(encoding="utf-8"))

    out_metrics.parent.mkdir(parents=True, exist_ok=True)
    out_metrics.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    plot_selection_bias_paradox(metrics, figures_dir / "01_selection_bias_paradox.png")
    plot_attempt_funnel_and_bombouts(metrics, figures_dir / "02_attempt_funnel_and_bombouts.png")
    plot_temporal_splits(metrics, figures_dir / "03_temporal_splits.png")
    print(f"Wrote audit metrics -> {out_metrics} and 3 figures -> {figures_dir}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meets", type=Path, default=MEETS_PARQUET)
    parser.add_argument("--attempts", type=Path, default=ATTEMPTS_PARQUET)
    args = parser.parse_args()
    run_audit(meets_path=args.meets, attempts_path=args.attempts)


if __name__ == "__main__":
    main()
