"""Audit observed attempt calibration and compare fixed-state load curves."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import expit, logit

from attempt_lab.config import PROCESSED_DIR
from attempt_lab.eval.attempt_backtest import load_attempt_artifact, load_attempt_inputs
from attempt_lab.eval.attempts import (
    LOAD_STEP_KG,
    MONOTONICITY_TOLERANCE,
    eligible_attempts,
    load_candidates,
    score_probabilities,
)
from attempt_lab.eval.longitudinal import EVALUATION_FILENAME as LONGITUDINAL_REPORT
from attempt_lab.eval.longitudinal import HAS_HISTORY, PRIOR_VARIANT, attach_history_context
from attempt_lab.eval.structural import EVALUATION_FILENAME as STRUCTURAL_REPORT
from attempt_lab.models.monotonic import PROBABILITY_FLOOR, MonotonicAttemptModel
from attempt_lab.models.structural import StructuralAttemptModel

REPORT_FILENAME = "load_response_evaluation.json"
JUMP_BREAKS = [0.0, 0.025, 0.05, 0.10]
RELATIVE_LOAD_BREAKS = [0.85, 0.95, 1.0, 1.05, 1.15]
STEPS_PER_CONTRAST = 2
OPENING_ANCHOR_FRACTION = 0.90
MODELS = ("longitudinal", "structural", "anchored_structural")


def anchor_load() -> pl.Expr:
    previous = pl.col("prev_weight_kg")
    made = pl.col("prev_made")
    known = previous.is_finite() & (previous > 0) & made.is_in([0, 1])
    return (
        pl.when((pl.col("attempt_num") > 1) & known)
        .then(previous + LOAD_STEP_KG * made)
        .otherwise(pl.col("strength_mean_kg") * OPENING_ANCHOR_FRACTION)
    )


def _log_odds(probabilities: np.ndarray) -> np.ndarray:
    return logit(np.clip(probabilities, PROBABILITY_FLOOR, 1 - PROBABILITY_FLOOR))


def _hybrid(
    structural_raw: np.ndarray, anchor_structural_raw: np.ndarray, anchor_booster: np.ndarray
) -> np.ndarray:
    return expit(
        _log_odds(anchor_booster) + _log_odds(structural_raw) - _log_odds(anchor_structural_raw)
    )


def _score_rows(
    rows: pl.DataFrame, booster: MonotonicAttemptModel, structural: StructuralAttemptModel
) -> pl.DataFrame:
    anchor = rows.with_columns(anchor_load().alias("weight_kg"))
    raw = structural.predict_raw(rows)
    return rows.with_columns(
        pl.Series("longitudinal", booster.predict(rows)),
        pl.Series("structural", structural.calibration.predict(raw)),
        pl.Series(
            "anchored_structural",
            _hybrid(raw, structural.predict_raw(anchor), booster.predict(anchor)),
        ),
    )


def _calibration_by_bin(rows: pl.DataFrame, column: str) -> list[dict]:
    return (
        rows.group_by("lift", "attempt_num", column)
        .agg(
            pl.len().alias("attempts"),
            pl.col("made").mean().alias("make_rate"),
            *((pl.col(model) - pl.col("made")).mean().alias(f"{model}_bias") for model in MODELS),
        )
        .sort("lift", "attempt_num", column)
        .to_dicts()
    )


def _curve_summary(
    rows: pl.DataFrame, booster: MonotonicAttemptModel, structural: StructuralAttemptModel
) -> list[dict]:
    grid = _score_rows(load_candidates(rows), booster, structural)
    shifts = {model: pl.col(model).shift(-STEPS_PER_CONTRAST).over("sweep_id") for model in MODELS}
    return (
        grid.with_columns(*((pl.col(model) - shifts[model]).alias(model) for model in MODELS))
        .filter(pl.col("longitudinal").is_not_null())
        .group_by("lift", "attempt_num")
        .agg(
            pl.len().alias("load_pairs"),
            pl.col("sweep_id").n_unique().alias("states"),
            *(pl.col(model).mean().alias(f"{model}_mean_drop") for model in MODELS),
            *(pl.col(model).quantile(0.9).alias(f"{model}_p90_drop") for model in MODELS),
            *(
                (pl.col(model) < -MONOTONICITY_TOLERANCE).sum().alias(f"{model}_increases")
                for model in MODELS
            ),
        )
        .sort("lift", "attempt_num")
        .to_dicts()
    )


def run_audit(processed_dir: Path) -> dict:
    attempts, contexts, policy, provenance = load_attempt_inputs(processed_dir)
    references = {}
    for name, report_file, target in (
        ("longitudinal", LONGITUDINAL_REPORT, "attempt-longitudinal"),
        ("structural", STRUCTURAL_REPORT, "structural"),
    ):
        report, bundle = load_attempt_artifact(
            processed_dir,
            report_file,
            provenance=provenance,
            prior_policy=policy,
            build_target=target,
        )
        if bundle["prior_variant"] != PRIOR_VARIANT:
            raise ValueError(f"The {name} model uses a different strength prior")
        references[name] = (report["model_artifact"], bundle)
    booster = MonotonicAttemptModel.from_dict(
        references["longitudinal"][1]["models"]["longitudinal"]
    )
    structural = StructuralAttemptModel.from_dict(references["structural"][1]["model"])
    if structural.calibration is None:
        raise ValueError("The structural reference must include its calibrated predictions")
    eligible = eligible_attempts(attach_history_context(attempts, contexts).filter(HAS_HISTORY))
    splits = {}
    for split in ("val", "test"):
        print(f"Auditing {split} calibration and load curves ...", flush=True)
        rows = eligible.filter(pl.col("split") == split).collect()
        scored = _score_rows(rows, booster, structural).with_columns(
            pl.col("jump_pct").cut(JUMP_BREAKS).cast(pl.String).alias("jump_bin"),
            (pl.col("weight_kg") / pl.col("strength_mean_kg"))
            .cut(RELATIVE_LOAD_BREAKS)
            .cast(pl.String)
            .alias("relative_load_bin"),
        )
        splits[split] = {
            "observed": {
                model: score_probabilities(rows["made"].to_numpy(), scored[model].to_numpy())
                for model in MODELS
            },
            "by_jump": _calibration_by_bin(
                scored.filter(pl.col("attempt_num") > 1, pl.col("jump_bin").is_not_null()),
                "jump_bin",
            ),
            "by_relative_load": _calibration_by_bin(scored, "relative_load_bin"),
            "fixed_state_curves": _curve_summary(rows, booster, structural),
        }
    return {
        "provenance": provenance,
        "source_models": {name: reference[0] for name, reference in references.items()},
        "jump_breaks": JUMP_BREAKS,
        "relative_load_breaks": RELATIVE_LOAD_BREAKS,
        "curve_contrast_kg": STEPS_PER_CONTRAST * LOAD_STEP_KG,
        "opening_anchor_fraction": OPENING_ANCHOR_FRACTION,
        "splits": splits,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    report = run_audit(args.processed_dir)
    out = (args.output_dir or args.processed_dir) / REPORT_FILENAME
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
