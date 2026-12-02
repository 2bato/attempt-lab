"""Generate Figure 06 comparing Stage 1 v1 and Stage 1 v2 heteroscedastic priors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from attempt_lab.analysis.audit import _setup_editorial_style
from attempt_lab.config import FIGURES_DIR, PROCESSED_DIR
from attempt_lab.eval.strength_v2 import V2_REPORT_FILENAME


def build_figure(processed_dir: Path, out_path: Path) -> None:
    report = json.loads((processed_dir / V2_REPORT_FILENAME).read_text(encoding="utf-8"))
    test = report["splits"]["test"]

    quartiles = test["returning_by_strength_quartile"]
    q_labels = ["Q1\n(lightest 25%)", "Q2", "Q3", "Q4\n(strongest 25%)"]
    v1_cov = [q["models"]["v1"]["coverage"]["80%"] * 100.0 for q in quartiles]
    v2_cov = [q["models"]["v2"]["coverage"]["80%"] * 100.0 for q in quartiles]

    cohorts = (
        ("Cold start", test["by_history"]["no_prior_best"]["models"]),
        ("Return ≤1 yr", test["by_history"]["return_within_year"]["models"]),
        ("Return >1 yr", test["by_history"]["return_after_year"]["models"]),
        ("Overall", test["overall"]["models"]),
    )
    c_labels = [c[0] for c in cohorts]
    v1_mae = [c[1]["v1"]["mae_kg"] for c in cohorts]
    v2_mae = [c[1]["v2"]["mae_kg"] for c in cohorts]

    _setup_editorial_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7))

    # Left panel: 80% interval coverage across returning strength quartiles
    x1 = np.arange(len(q_labels))
    ax1.axhline(80.0, color="#4a4945", linestyle="--", linewidth=1.1, label="Nominal 80% target")
    ax1.plot(
        x1, v1_cov, marker="o", linewidth=2.0, color="#4f6d8a", label="Stage 1 v1 (raw-kg SD)"
    )
    ax1.plot(
        x1,
        v2_cov,
        marker="s",
        linewidth=2.2,
        color="#2e6f5e",
        label="Stage 1 v2 (log-scale heteroscedastic)",
    )
    for idx, (y1, y2) in enumerate(zip(v1_cov, v2_cov, strict=True)):
        ax1.text(idx, y1 + 0.9, f"{y1:.1f}%", ha="center", va="bottom", fontsize=8, color="#4f6d8a")
        ax1.text(idx, y2 - 1.5, f"{y2:.1f}%", ha="center", va="top", fontsize=8, color="#2e6f5e")
    ax1.set_title("80% Interval Coverage by Strength Quartile (2025–2026 Returning)", pad=10)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(q_labels)
    ax1.set_ylabel("Empirical 80% coverage (%)")
    ax1.set_ylim(68, 98)
    ax1.legend(loc="lower left", fontsize=8.5)

    # Right panel: MAE (kg) across cohorts
    x2 = np.arange(len(c_labels))
    width = 0.34
    b1 = ax2.bar(
        x2 - width / 2, v1_mae, width=width, color="#4f6d8a", alpha=0.92, label="Stage 1 v1"
    )
    b2 = ax2.bar(
        x2 + width / 2, v2_mae, width=width, color="#2e6f5e", alpha=0.92, label="Stage 1 v2"
    )
    for bar, val in zip(b1, v1_mae, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.35,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#4f6d8a",
        )
    for bar, val in zip(b2, v2_mae, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.35,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#2e6f5e",
        )
    ax2.set_title("Competition Best MAE Across Held-Out Cohorts (2025–2026)", pad=10)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(c_labels)
    ax2.set_ylabel("Mean absolute error (kg)")
    ax2.set_ylim(0, max(v1_mae) + 4.0)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.suptitle(
        "Stage 1 v2: Learned Heteroscedastic Log-Scale Strength Priors",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Wrote figure -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument(
        "--output",
        type=Path,
        default=FIGURES_DIR / "06_stage1_v2_heteroscedastic_priors.png",
    )
    args = parser.parse_args()
    build_figure(args.processed_dir, args.output)


if __name__ == "__main__":
    main()
