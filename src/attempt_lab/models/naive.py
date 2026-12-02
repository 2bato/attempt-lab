"""Fit an unconstrained attempt-make baseline and report held-out results."""

import argparse
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from numpy.typing import NDArray

from attempt_lab.config import ATTEMPTS_PARQUET, LIFTS, PROCESSED_DIR
from attempt_lab.eval.attempts import eligible_attempts, evaluate_attempts

REPORT_PATH = PROCESSED_DIR / "naive_attempt_evaluation.json"
FEATURES = ["weight_kg", "jump_kg", "jump_pct", "prev_made", "attempt_num", "lift"]
BOOSTING_ROUNDS = 150
PARAMETERS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 200,
    "deterministic": True,
    "force_col_wise": True,
    "num_threads": 4,
    "seed": 42,
    "verbosity": -1,
}


def _features(frame: pl.DataFrame) -> NDArray[np.float64]:
    return frame.select(
        *FEATURES[:-1],
        pl.col("lift").cast(pl.Enum(LIFTS)).to_physical(),
    ).to_numpy()


def run_naive_baseline(attempts_path: Path = ATTEMPTS_PARQUET) -> dict:
    """Train on the historical split and evaluate without fitting on either later split."""
    with attempts_path.open("rb") as source:
        snapshot_hash = hashlib.file_digest(source, "sha256").hexdigest()
    attempts = pl.scan_parquet(attempts_path)
    train = eligible_attempts(attempts).filter(pl.col("split") == "train").select(*FEATURES, "made")
    train = train.collect()
    if train["made"].n_unique() != 2:
        raise ValueError("The training split must contain both made and missed attempts")

    dataset = lgb.Dataset(
        _features(train),
        label=train["made"].to_numpy(),
        feature_name=FEATURES,
        categorical_feature=["lift"],
    )
    booster = lgb.train(PARAMETERS, dataset, num_boost_round=BOOSTING_ROUNDS)

    def predict(frame: pl.DataFrame) -> NDArray[np.float64]:
        return booster.predict(_features(frame), num_threads=PARAMETERS["num_threads"])

    return {
        "model": "unconstrained_lightgbm",
        "lightgbm_version": lgb.__version__,
        "attempts_parquet_sha256": snapshot_hash,
        "train_attempts": train.height,
        "features": FEATURES,
        "boosting_rounds": BOOSTING_ROUNDS,
        "parameters": PARAMETERS,
        "evaluation": evaluate_attempts(attempts, predict),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempts", type=Path, default=ATTEMPTS_PARQUET)
    parser.add_argument("--output", type=Path, default=REPORT_PATH)
    args = parser.parse_args()

    print(f"Training and evaluating on {args.attempts} ...", flush=True)
    report = run_naive_baseline(args.attempts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
