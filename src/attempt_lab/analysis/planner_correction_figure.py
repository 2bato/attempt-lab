"""Generate Figure 07 showing the planner Pareto frontier and Worlds plateau resolution."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from attempt_lab.analysis.audit import _setup_editorial_style
from attempt_lab.config import FIGURES_DIR, PROCESSED_DIR
from attempt_lab.eval.planner_correction import REPORT_FILENAME


def build_figure(processed_dir: Path, out_path: Path) -> None:
    report = json.loads((processed_dir / REPORT_FILENAME).read_text(encoding="utf-8"))
    fan_models = report["replays"]["fan"]["models"]
    asein = report["replays"]["asein_worlds_dl3"]
    sweeps = report["test_load_sweeps"]

    _setup_editorial_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    # Left panel: Fan Squat Pareto frontier (Expected Squat vs Bomb-Out Risk)
    for name, label, color, marker in (
        ("base_lightgbm", "Base LightGBM", "#4f6d8a", "o"),
        ("smooth_blend", "Smooth blend", "#2e6f5e", "s"),
        ("smooth_and_upper_tail", "Smooth + upper-tail penalty", "#c47d3b", "^"),
    ):
        frontier = fan_models[name]["squat_frontier"]
        risk = [r["value"]["bombout_probability"] * 100.0 for r in frontier]
        exp_sq = [r["value"]["expected_total_kg"] for r in frontier]
        openers = [r["weight_kg"] for r in frontier]
        ax1.plot(
            risk, exp_sq, marker=marker, markersize=5.5, linewidth=2.0, color=color, label=label
        )
        if name == "smooth_blend":
            offsets = [(6, -12), (-30, 8), (6, -10), (6, 5)]
            for (x, y, w), (dx, dy) in zip(
                zip(risk, exp_sq, openers, strict=True), offsets, strict=True
            ):
                ax1.annotate(
                    f"{w:g} kg",
                    xy=(x, y),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    fontsize=8.0,
                    color="#1c1b18",
                )

    ax1.set_title("Qiming Fan Squat Pareto Frontier (CanPL Nationals)", pad=10)
    ax1.set_xlabel("Modeled squat bomb-out probability (%)")
    ax1.set_ylabel("Expected squat (kg)")
    ax1.set_xlim(0.05, 1.82)
    ax1.set_ylim(265.2, 277.9)
    ax1.legend(loc="lower right", fontsize=8.5)

    # Right panel: Enahoro Asein IPF Worlds 3rd-deadlift curve (385–405 kg)
    weights = np.array([pt["weight_kg"] for pt in asein["curves"]["base_lightgbm"]])
    for name, label, color, ls in (
        ("base_lightgbm", "Base LightGBM (29.1% flat steps)", "#4f6d8a", "--"),
        ("smooth_blend", "Smooth blend (0.04% flat steps)", "#2e6f5e", "-"),
        ("smooth_and_upper_tail", "Smooth + upper-tail penalty", "#c47d3b", "-."),
    ):
        probs = np.array([pt["make_probability"] * 100.0 for pt in asein["curves"][name]])
        ax2.plot(weights, probs, linestyle=ls, linewidth=2.1, color=color, label=label)

    ax2.axvline(392.5, color="#6b6962", linestyle=":", linewidth=1.1)
    ax2.axvline(398.0, color="#6b6962", linestyle=":", linewidth=1.1)
    ax2.text(392.2, 13.8, "Called\n392.5 kg", ha="right", fontsize=8.0, color="#4a4945")
    ax2.text(398.2, 20.6, "WR chip\n398 kg", ha="left", fontsize=8.0, color="#4a4945")

    base_flat = sweeps["base_lightgbm"]["flat_pairs"]
    smooth_flat = sweeps["smooth_blend"]["flat_pairs"]
    ax2.text(
        398.4,
        16.2,
        f"Test sweep flat pairs:\n{base_flat:,} to {smooth_flat}",
        fontsize=8.0,
        color="#2e6f5e",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f5f4ef", "edgecolor": "#d4d2cb"},
    )
    ax2.set_title("Enahoro Asein 3rd-Deadlift Curve (2026 IPF Worlds 83 Open)", pad=10)
    ax2.set_xlabel("Candidate 3rd deadlift (kg)")
    ax2.set_ylabel("Modeled make probability (%)")
    ax2.set_ylim(-1.0, 25.0)
    ax2.legend(loc="lower left", fontsize=8.3)

    fig.suptitle(
        "Milestone 3 Validation: Risk-Return Frontier and Smooth Plateau Resolution",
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
        default=FIGURES_DIR / "07_planner_pareto_and_worlds_curve.png",
    )
    args = parser.parse_args()
    build_figure(args.processed_dir, args.output)


if __name__ == "__main__":
    main()
