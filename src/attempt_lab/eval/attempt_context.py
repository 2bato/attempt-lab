"""Measure the gains from earlier attempts and completed lifts on meet day."""

import argparse
import hashlib
import json
from pathlib import Path

import polars as pl

from attempt_lab.config import PROCESSED_DIR
from attempt_lab.eval.attempt_backtest import (
    attach_strength_prior,
    load_attempt_inputs,
    write_attempt_artifacts,
)
from attempt_lab.eval.attempt_history import (
    COMPLETED_LIFT_FEATURES,
    SAME_LIFT_FEATURES,
    attach_completed_lifts,
    attach_same_lift_history,
)
from attempt_lab.eval.attempts import eligible_attempts, score_probabilities
from attempt_lab.eval.monotonic import EVALUATION_FILENAME as BASELINE_REPORT
from attempt_lab.eval.monotonic import fit_and_evaluate
from attempt_lab.models.monotonic import (
    BOOSTING_ROUNDS,
    FEATURE_CONSTRAINTS,
    PARAMETERS,
    MonotonicAttemptModel,
)

PRIOR_VARIANT = "without_return_age"
MODEL_FILENAME = "attempt_context_models.json"
EVALUATION_FILENAME = "attempt_context_evaluation.json"


def _load_baseline(processed_dir: Path, provenance: dict, prior_policy: dict) -> tuple[dict, dict]:
    report_path = processed_dir / BASELINE_REPORT
    if not report_path.exists():
        raise ValueError("The reference attempt model is missing. Run `make monotonic` first.")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    artifact = report["model_artifact"]
    bundle = (processed_dir / artifact["filename"]).read_bytes()
    if hashlib.sha256(bundle).hexdigest() != artifact["sha256"]:
        raise ValueError("The reference model checksum is incorrect. Run `make monotonic` again.")
    saved = json.loads(bundle)
    if saved["provenance"] != provenance or saved["prior_policy"] != prior_policy:
        raise ValueError("The reference model uses different inputs. Run `make monotonic` again.")
    return report, saved["models"][PRIOR_VARIANT]


def _score_by_slot(attempts: pl.LazyFrame, saved: dict) -> dict:
    model = MonotonicAttemptModel.from_dict(saved)
    eligible = eligible_attempts(attempts)
    results = {}
    for split in ("val", "test"):
        frame = eligible.filter(pl.col("split") == split).collect()
        scored = frame.select("lift", "attempt_num", "made").with_columns(
            pl.Series("probability", model.predict(frame))
        )
        results[split] = [
            {
                "lift": lift,
                "attempt_num": attempt_num,
                **score_probabilities(group["made"].to_numpy(), group["probability"].to_numpy()),
            }
            for (lift, attempt_num), group in scored.sort("lift", "attempt_num").group_by(
                "lift", "attempt_num", maintain_order=True
            )
        ]
    return results


def select_context_model(results: dict) -> str:
    """Prefer lower raw 2024 log loss, using simpler models to break ties."""
    return min(
        results,
        key=lambda name: results[name]["raw"]["splits"]["val"]["observed"]["log_loss"],
    )


def run_backtest(processed_dir: Path, output_dir: Path) -> dict:
    import lightgbm as lgb

    attempts, contexts, prior_policy, provenance = load_attempt_inputs(processed_dir)
    baseline, saved_baseline = _load_baseline(processed_dir, provenance, prior_policy)
    if (
        baseline["parameters"] != PARAMETERS
        or baseline["boosting_rounds"] != BOOSTING_ROUNDS
        or baseline["lightgbm_version"] != lgb.__version__
    ):
        raise ValueError("Reference booster settings differ. Rebuild it with `make monotonic`.")
    reference = attach_strength_prior(attempts, contexts, PRIOR_VARIANT)
    models = {}
    results = {
        "baseline": {
            **baseline["models"][PRIOR_VARIANT],
            "calibrated_by_slot": _score_by_slot(reference, saved_baseline),
        }
    }
    same_lift = attach_same_lift_history(reference)
    candidates = {
        "same_lift": (same_lift, SAME_LIFT_FEATURES),
        "completed_lifts": (
            attach_completed_lifts(same_lift),
            SAME_LIFT_FEATURES + COMPLETED_LIFT_FEATURES,
        ),
    }
    for name, (frame, features) in candidates.items():
        print(f"Fitting and evaluating {name} ...", flush=True)
        summary, saved = fit_and_evaluate(frame, context_features=features)
        results[name] = {**summary, "calibrated_by_slot": _score_by_slot(frame, saved)}
        models[name] = saved

    selection = {"split": "val", "metric": "raw_log_loss", "model": select_context_model(results)}
    bundle = {
        "provenance": provenance,
        "prior_policy": prior_policy,
        "prior_variant": PRIOR_VARIANT,
        "baseline_artifact": baseline["model_artifact"],
        "selection": selection,
        "models": models,
    }
    report = {
        "model": "monotonic_lightgbm_with_history",
        "provenance": provenance,
        "prior_policy": prior_policy,
        "prior_variant": PRIOR_VARIANT,
        "baseline_artifact": baseline["model_artifact"],
        "lightgbm_version": lgb.__version__,
        "tree_parameters": {
            name: value for name, value in PARAMETERS.items() if name != "monotone_constraints"
        },
        "boosting_rounds": BOOSTING_ROUNDS,
        "calibration": baseline["calibration"],
        "feature_constraints": {
            "baseline": FEATURE_CONSTRAINTS,
            **{
                name: FEATURE_CONSTRAINTS | dict.fromkeys(features, 0)
                for name, (_, features) in candidates.items()
            },
        },
        "selection": selection,
        "models": results,
    }
    write_attempt_artifacts(
        output_dir,
        bundle=bundle,
        model_filename=MODEL_FILENAME,
        report=report,
        report_filename=EVALUATION_FILENAME,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    output_dir = args.output_dir or args.processed_dir
    run_backtest(args.processed_dir, output_dir)
    print(f"Wrote {EVALUATION_FILENAME} and {MODEL_FILENAME} in {output_dir}")


if __name__ == "__main__":
    main()
