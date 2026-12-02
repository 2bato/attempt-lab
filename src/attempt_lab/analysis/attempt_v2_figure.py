"""Generate the Stage 2 progression and load-response figure from saved artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from attempt_lab.analysis.audit import _setup_editorial_style
from attempt_lab.config import FIGURES_DIR, PROCESSED_DIR
from attempt_lab.eval.attempt_backtest import load_attempt_artifact, load_attempt_inputs
from attempt_lab.eval.attempt_v2 import EVALUATION_FILENAME as V2_REPORT
from attempt_lab.eval.attempt_v2 import attach_v2_context
from attempt_lab.eval.attempts import SWEEP_SEED, eligible_attempts
from attempt_lab.eval.longitudinal import HAS_HISTORY
from attempt_lab.eval.structural import EVALUATION_FILENAME as STRUCTURAL_REPORT
from attempt_lab.models.monotonic import load_monotonic_model
from attempt_lab.models.naive import BOOSTING_ROUNDS as NAIVE_ROUNDS
from attempt_lab.models.naive import FEATURES as NAIVE_FEATURES
from attempt_lab.models.naive import PARAMETERS as NAIVE_PARAMS
from attempt_lab.models.naive import _features as naive_features
from attempt_lab.models.structural import StructuralAttemptModel

JUMP_BINS = ("(0, 0.025]", "(0.025, 0.05]", "(0.05, 0.1]", "(0.1, inf]")
JUMP_LABELS = ("(0, 2.5%]", "(2.5, 5%]", "(5, 10%]", ">10%")
JUMP_OFFSETS_KG = np.arange(2.5, 25.1, 2.5)


def _fit_naive_model(attempts: pl.LazyFrame):
    train = eligible_attempts(attempts).filter(pl.col("split") == "train").collect()
    dataset = lgb.Dataset(
        naive_features(train),
        label=train["made"].to_numpy(),
        feature_name=NAIVE_FEATURES,
        categorical_feature=["lift"],
    )
    return lgb.train(NAIVE_PARAMS, dataset, num_boost_round=NAIVE_ROUNDS)


def _sample_dl3_states(returning: pl.LazyFrame, *, n_states: int = 1_000) -> pl.DataFrame:
    return (
        eligible_attempts(returning)
        .filter(
            (pl.col("split") == "test")
            & (pl.col("lift") == "deadlift")
            & (pl.col("attempt_num") == 3)
            & (pl.col("prev_made") == 1)
            & pl.col("prev_weight_kg").is_finite()
            & (pl.col("prev_weight_kg") > 0)
        )
        .with_columns(pl.col("meet_entry_id").hash(seed=SWEEP_SEED).alias("_hash"))
        .sort("_hash", "meet_entry_id")
        .head(n_states)
        .drop("_hash", "made", "split")
        .collect()
    )


def _mean_jump_curve(states: pl.DataFrame, predict_fn) -> np.ndarray:
    offsets = pl.DataFrame({"_jump_kg": JUMP_OFFSETS_KG})
    grid = (
        states.with_row_index("_row_id")
        .join(offsets, how="cross")
        .with_columns(
            (pl.col("prev_weight_kg") + pl.col("_jump_kg")).alias("weight_kg"),
            pl.col("_jump_kg").alias("jump_kg"),
            (pl.col("_jump_kg") / pl.col("prev_weight_kg")).alias("jump_pct"),
        )
        .sort("_row_id", "_jump_kg")
    )
    preds = predict_fn(grid)
    means = (
        grid.with_columns(pl.Series("_p", preds))
        .group_by("_jump_kg")
        .agg(pl.col("_p").mean().alias("mean_p"))
        .sort("_jump_kg")
    )
    return means["mean_p"].to_numpy() * 100.0


def build_figure(processed_dir: Path, out_path: Path) -> None:
    attempts, contexts, policy, provenance = load_attempt_inputs(processed_dir)
    v2_report, v2_bundle = load_attempt_artifact(
        processed_dir,
        V2_REPORT,
        provenance=provenance,
        prior_policy=policy,
        build_target="attempt-v2",
    )
    _, structural_bundle = load_attempt_artifact(
        processed_dir,
        STRUCTURAL_REPORT,
        provenance=provenance,
        prior_policy=policy,
        build_target="structural",
    )

    winner_name = v2_report["selection"]["model"]
    ref_model = load_monotonic_model(v2_bundle["models"]["reference"])
    v2_model = load_monotonic_model(v2_bundle["models"][winner_name]).with_slot_calibration({})
    structural_model = StructuralAttemptModel.from_dict(structural_bundle["model"])

    returning = (
        attach_v2_context(attempts, contexts, processed_dir=processed_dir)
        .filter(HAS_HISTORY)
        .collect()
        .lazy()
    )
    dl3_states = _sample_dl3_states(returning, n_states=1_000)
    naive_booster = _fit_naive_model(attempts)

    naive_curve = _mean_jump_curve(
        dl3_states, lambda df: naive_booster.predict(naive_features(df), num_threads=4)
    )
    ref_curve = _mean_jump_curve(dl3_states, ref_model.predict)
    v2_curve = _mean_jump_curve(dl3_states, v2_model.predict)
    struct_curve = _mean_jump_curve(dl3_states, structural_model.predict)

    # Extract 3rd-deadlift jump-bin bias from v2 evaluation JSON (2025-2026 test)
    ref_bins = {
        r["jump_bin"]: r["bias"] * 100.0
        for r in v2_report["models"]["reference"]["load_response"]["test"]["third_deadlift_by_jump"]
    }
    v2_pooled_bins = {
        r["jump_bin"]: r["bias"] * 100.0
        for r in v2_report["models"][winner_name]["load_response"]["test"]["third_deadlift_by_jump"]
    }
    v2_slot_bins = {
        r["jump_bin"]: r["bias"] * 100.0
        for r in v2_report["models"][winner_name]["slot_calibrated_load_response"]["test"][
            "third_deadlift_by_jump"
        ]
    }

    _setup_editorial_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.9))

    # Left panel: Fixed-state 3rd-deadlift jump curve
    ax1.plot(
        JUMP_OFFSETS_KG,
        naive_curve,
        linestyle="--",
        marker="x",
        markersize=4.5,
        linewidth=1.8,
        color="#8c3b2b",
        label="Unconstrained naive",
    )
    ax1.plot(
        JUMP_OFFSETS_KG,
        ref_curve,
        marker="o",
        markersize=4.5,
        linewidth=2.0,
        color="#4f6d8a",
        label="v1 monotonic (300/63)",
    )
    ax1.plot(
        JUMP_OFFSETS_KG,
        v2_curve,
        marker="s",
        markersize=4.5,
        linewidth=2.2,
        color="#2e6f5e",
        label=f"v2 winner ({winner_name.replace('_', ' ')})",
    )
    ax1.plot(
        JUMP_OFFSETS_KG,
        struct_curve,
        linestyle=":",
        linewidth=2.0,
        color="#7b6d5d",
        label="Structural capacity (64-pt GH)",
    )
    ax1.set_title("Fixed-State 3rd-Deadlift Load Curve (after making 2nd)", pad=10)
    ax1.set_xlabel("Jump above 2nd deadlift (kg)")
    ax1.set_ylabel("Mean predicted make probability (%)")
    ax1.set_xticks(JUMP_OFFSETS_KG[::2])
    ax1.set_ylim(24, 88)
    ax1.legend(loc="lower left", fontsize=8.5)

    # Right panel: 3rd-deadlift calibration bias by jump % bin on 2025-2026 test
    x = np.arange(len(JUMP_BINS))
    width = 0.25
    series = (
        ("v1 reference (pooled)", [ref_bins.get(b, 0.0) for b in JUMP_BINS], "#4f6d8a"),
        ("v2 winner (pooled)", [v2_pooled_bins.get(b, 0.0) for b in JUMP_BINS], "#c47d3b"),
        ("v2 winner (slot cal.)", [v2_slot_bins.get(b, 0.0) for b in JUMP_BINS], "#2e6f5e"),
    )
    for idx, (label, vals, color) in enumerate(series):
        bars = ax2.bar(
            x + (idx - 1) * width, vals, width=width, color=color, alpha=0.92, label=label
        )
        for bar, val in zip(bars, vals, strict=True):
            offset = 0.35 if val >= 0 else -0.45
            va = "bottom" if val >= 0 else "top"
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                val + offset,
                f"{val:+.1f}",
                ha="center",
                va=va,
                fontsize=7.3,
                color="#3b3a36",
            )

    ax2.axhline(0.0, color="#4a4945", linewidth=0.9)
    ax2.set_title("3rd-Deadlift Calibration Bias by Observed Jump % (2025–2026)", pad=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels(JUMP_LABELS)
    ax2.set_xlabel("Observed jump from 2nd deadlift")
    ax2.set_ylabel("Predicted − actual make rate (pp)")
    y_vals = [v for _, vals, _ in series for v in vals]
    ax2.set_ylim(min(-4.5, min(y_vals) - 2.2), max(10.5, max(y_vals) + 2.2))
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.suptitle(
        "Stage 2 Progression: Fixing Monotonicity and Jump-Tail Calibration",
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
        default=FIGURES_DIR / "05_stage2_progression_and_load_response.png",
    )
    args = parser.parse_args()
    build_figure(args.processed_dir, args.output)


if __name__ == "__main__":
    main()
