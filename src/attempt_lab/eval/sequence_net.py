"""Compare a recurrent monotone attempt model and its LightGBM ensembles."""

import argparse
from pathlib import Path

import numpy as np
import polars as pl
import torch
from scipy.optimize import minimize_scalar
from scipy.special import expit

from attempt_lab.config import MEETS_PARQUET, PROCESSED_DIR
from attempt_lab.eval.attempt_backtest import (
    ATTEMPT_KEYS,
    _sha256,
    load_attempt_artifact,
    load_attempt_inputs,
    write_attempt_artifacts,
)
from attempt_lab.eval.attempt_effort import CALIBRATION_CHECK_START
from attempt_lab.eval.attempt_effort import CHALLENGER as REFERENCE
from attempt_lab.eval.attempt_effort import EVALUATION_FILENAME as EFFORT_REPORT
from attempt_lab.eval.attempt_stage1_v2 import attach_s1v2_context
from attempt_lab.eval.attempts import eligible_attempts, load_candidates
from attempt_lab.eval.longitudinal import HAS_HISTORY
from attempt_lab.eval.strength import PRIOR_FILENAME
from attempt_lab.eval.strength_v2 import V2_PRIOR_FILENAME
from attempt_lab.eval.training_tweaks import _evaluate_predictions, _predict_member
from attempt_lab.models.monotonic import (
    ALL_MONOTONE_CONSTRAINTS,
    IsotonicCalibration,
    MonotonicAttemptModel,
)
from attempt_lab.models.sequence_net import MeetSequences, SequenceAttemptModel, fit_sequence_model
from attempt_lab.models.smooth_response import fit_smooth_calibration

WEIGH_IN_FEATURES = ("weigh_in_over_class_cap",)
FIELD_FEATURES = ("log_other_entrants", "field_prior_strength", "log_field_history_count")
INPUT_VARIANTS = {"base": (), "weigh-in": WEIGH_IN_FEATURES, "meet-field": FIELD_FEATURES}
MEET_KEY = ("Federation", "Date", "MeetName", "MeetCountry", "MeetState", "MeetTown")


def entry_context(meets: pl.LazyFrame, priors: pl.LazyFrame) -> pl.LazyFrame:
    """Use the declared class ceiling and other entrants' strictly earlier results."""
    previous_total = (
        priors.filter(pl.col("gap_days") > 0)
        .group_by("meet_entry_id")
        .agg(pl.when(pl.len() == 3).then(pl.col("prior_mean_kg").sum()).alias("prior_total"))
    )
    bodyweight = pl.col("BodyweightKg")
    cap = pl.col("WeightClassKg").cast(pl.Float64, strict=False)
    valid_weight = bodyweight.is_finite() & (bodyweight > 0)
    group = (*MEET_KEY, "Sex")
    return (
        meets.select("meet_entry_id", *MEET_KEY, "Sex", "BodyweightKg", "WeightClassKg")
        .join(previous_total, on="meet_entry_id", how="left", validate="1:1")
        .with_columns(
            pl.when(valid_weight & cap.is_finite() & (cap > 0))
            .then(bodyweight / cap)
            .alias(WEIGH_IN_FEATURES[0]),
            pl.when(valid_weight)
            .then(pl.col("prior_total") / bodyweight.pow(2 / 3))
            .alias("_strength"),
        )
        .with_columns(
            (pl.len().over(MEET_KEY) - 1).log1p().alias(FIELD_FEATURES[0]),
            (pl.col("_strength").count().over(group) - pl.col("_strength").is_not_null()).alias(
                "_other_known"
            ),
        )
        .select(
            "meet_entry_id",
            *WEIGH_IN_FEATURES,
            FIELD_FEATURES[0],
            pl.when(pl.col("_other_known") > 0)
            .then(
                (pl.col("_strength").sum().over(group) - pl.col("_strength").fill_null(0))
                / pl.col("_other_known")
            )
            .alias(FIELD_FEATURES[1]),
            pl.col("_other_known").log1p().alias(FIELD_FEATURES[2]),
        )
    )


def _blend_weight(reference: np.ndarray, neural: np.ndarray, made: np.ndarray) -> float:
    def loss(weight: float) -> float:
        probability = np.clip(reference + weight * (neural - reference), 1e-15, 1 - 1e-15)
        return float(-np.where(made, np.log(probability), np.log1p(-probability)).mean())

    fit = minimize_scalar(loss, bounds=(0, 1), method="bounded", options={"xatol": 1e-5})
    return float(min((0.0, 1.0, fit.x), key=loss))


def _blend_predictions(reference: dict, neural: dict, early_weight: float, weight: float) -> dict:
    combined = {}
    for key, values in reference.items():
        fraction = early_weight if key == "late_val_calibrated" else weight
        combined[key] = (1 - fraction) * values + fraction * neural[key]
    return combined


def _predict_neural(
    model: SequenceAttemptModel, sequences: MeetSequences, frames: dict, grids: dict
) -> tuple[dict, np.ndarray, np.ndarray]:
    val = frames["val"]
    early = (val["Date"] < CALIBRATION_CHECK_START).to_numpy()
    val_logit = model.predict_logit(val, sequences)
    test_logit = model.predict_logit(frames["test"], sequences)
    made = val["made"].to_numpy()
    early_intercept, early_slope = fit_smooth_calibration(val_logit[early], made[early])
    intercept, slope = fit_smooth_calibration(val_logit, made)
    model.calibration = (intercept, slope)
    check = val.head(512)
    reloaded = SequenceAttemptModel.from_dict(model.to_dict())
    if not np.allclose(
        reloaded.predict(check, sequences), model.predict(check, sequences), rtol=0, atol=1e-6
    ):
        raise ValueError("Reloaded sequence model produces different predictions")
    predictions = {
        "val_raw": expit(val_logit),
        "test_raw": expit(test_logit),
        "late_val_calibrated": expit(early_intercept + early_slope * val_logit[~early]),
        "test_calibrated": expit(intercept + slope * test_logit),
    }
    for split, grid in grids.items():
        logit = model.predict_logit(grid, sequences)
        predictions[f"{split}_grid_raw"] = expit(logit)
        predictions[f"{split}_grid_calibrated"] = expit(intercept + slope * logit)
    return (
        predictions,
        expit(early_intercept + early_slope * val_logit),
        expit(intercept + slope * val_logit),
    )


def run_backtest(
    processed_dir: Path,
    output_dir: Path,
    *,
    variants: tuple[str, ...],
    epochs: int,
    hidden: int,
    batch_meets: int,
    seed: int,
    device: str,
) -> None:
    import lightgbm as lgb

    attempts, _, policy, provenance = load_attempt_inputs(processed_dir)
    v2_path = processed_dir / V2_PRIOR_FILENAME
    provenance["strength_priors_v2_parquet_sha256"] = _sha256(v2_path)
    report, bundle = load_attempt_artifact(
        processed_dir,
        EFFORT_REPORT,
        provenance=provenance,
        prior_policy=policy,
        build_target="attempt-effort",
    )
    if report["lightgbm_version"] != lgb.__version__:
        raise ValueError("Reference LightGBM version differs")
    saved_reference = bundle["models"][REFERENCE]
    reference = MonotonicAttemptModel.from_dict(saved_reference)
    state_features = tuple(
        name
        for name in reference.booster.feature_name()
        if ALL_MONOTONE_CONSTRAINTS.get(name) != -1
        and name not in ("lift", "attempt_num", "sex_code", "federation_code")
    )

    print("Building chronological meet sequences and the benchmark cohort ...", flush=True)
    sequences = MeetSequences.from_attempts(
        attempts.join(
            pl.scan_parquet(v2_path).select(
                *ATTEMPT_KEYS,
                pl.col("v2_mean_kg").alias("strength_mean_kg"),
                pl.col("v2_sd_kg").alias("strength_sd_kg"),
            ),
            on=ATTEMPT_KEYS,
            how="left",
            validate="m:1",
        )
    )
    contextual = attach_s1v2_context(attempts, processed_dir=processed_dir)
    if any(INPUT_VARIANTS[variant] for variant in variants):
        contextual = contextual.join(
            entry_context(
                pl.scan_parquet(processed_dir / MEETS_PARQUET.name),
                pl.scan_parquet(processed_dir / PRIOR_FILENAME),
            ),
            on="meet_entry_id",
            how="left",
            validate="m:1",
        )
    eligible = eligible_attempts(contextual.filter(HAS_HISTORY)).collect()
    train = eligible.filter(pl.col("split") == "train")
    frames = {split: eligible.filter(pl.col("split") == split) for split in ("val", "test")}
    del eligible, contextual
    published = report["models"][REFERENCE]
    if train.height != published["training_attempts"] or any(
        frame.height != published["raw"]["splits"][split]["observed"]["attempts"]
        for split, frame in frames.items()
    ):
        raise ValueError("Reference and sequence model attempt counts differ")

    grids = {split: load_candidates(frame) for split, frame in frames.items()}
    reference_predictions = _predict_member(reference, frames, grids)
    reference_scores = _evaluate_predictions(reference_predictions, frames, grids)
    if not np.isclose(
        reference_scores["periods"]["2025_2026"]["pooled"]["log_loss"],
        published["calibrated"]["splits"]["test"]["observed"]["log_loss"],
        rtol=0,
        atol=1e-12,
    ):
        raise ValueError("Reference does not reproduce the published benchmark")
    val = frames["val"]
    early = (val["Date"] < CALIBRATION_CHECK_START).to_numpy()
    made = val["made"].to_numpy()
    early_calibration = IsotonicCalibration.fit(
        reference_predictions["val_raw"][early], made[early]
    )
    reference_early = early_calibration.predict(reference_predictions["val_raw"])
    reference_full = reference.calibration.predict(reference_predictions["val_raw"])

    for variant in variants:
        print(f"Training the {variant} sequence model on {train.height:,} attempts ...", flush=True)
        features = (*state_features, *INPUT_VARIANTS[variant])
        model, losses = fit_sequence_model(
            train,
            sequences,
            features=features,
            federation_vocab=reference.federation_vocab,
            epochs=epochs,
            hidden=hidden,
            batch_meets=batch_meets,
            seed=seed,
            device=device,
        )
        print(f"Scoring {variant} and its two LightGBM blends ...", flush=True)
        neural, neural_early, neural_full = _predict_neural(model, sequences, frames, grids)
        early_weight = _blend_weight(reference_early[early], neural_early[early], made[early])
        weight = _blend_weight(reference_full, neural_full, made)
        scores = {
            "reference": reference_scores,
            "sequence": _evaluate_predictions(neural, frames, grids),
        }
        for name, a, b in (("equal_blend", 0.5, 0.5), ("validation_blend", early_weight, weight)):
            predictions = _blend_predictions(reference_predictions, neural, a, b)
            scores[name] = _evaluate_predictions(predictions, frames, grids)
        test_neural = scores["sequence"]["periods"]["2025_2026"]["pooled"]["log_loss"]
        test_blend = scores["validation_blend"]["periods"]["2025_2026"]["pooled"]["log_loss"]
        metadata = {
            "variant": variant,
            "provenance": provenance,
            "prior_policy": policy,
            "source_artifact": report["model_artifact"],
            "torch_version": str(torch.__version__),
            "lightgbm_version": lgb.__version__,
            "settings": {
                "features": features,
                "epochs": epochs,
                "hidden": hidden,
                "batch_meets": batch_meets,
                "seed": seed,
                "device": device,
                "threads": torch.get_num_threads(),
                "parameter_count": sum(p.numel() for p in model.net.parameters()),
            },
            "neural_blend_fraction": {
                "equal": 0.5,
                "early_2024": early_weight,
                "full_2024": weight,
            },
            "calibration": "positive_affine_neural_logit_and_existing_pooled_lightgbm",
        }
        stem = "sequence_" + variant.replace("-", "_")
        write_attempt_artifacts(
            output_dir,
            bundle={
                **metadata,
                "models": {"reference": saved_reference, "sequence": model.to_dict()},
            },
            model_filename=f"{stem}_models.json",
            report={
                **metadata,
                "training_attempts": train.height,
                "training_log_loss": losses,
                "models": scores,
            },
            report_filename=f"{stem}_evaluation.json",
        )
        print(
            f"{variant}: test log loss {test_neural:.6f} neural, "
            f"{test_blend:.6f} validation blend at {weight:.3f} neural fraction",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--variant", choices=(*INPUT_VARIANTS, "all"), default="all")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=24)
    parser.add_argument("--batch-meets", type=int, default=2048)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = parser.parse_args()
    if min(args.epochs, args.hidden, args.batch_meets, args.threads) < 1:
        parser.error("Epochs, hidden units, batch size, and threads must be positive")
    torch.set_num_threads(args.threads)
    run_backtest(
        args.processed_dir,
        args.output_dir or args.processed_dir,
        variants=tuple(INPUT_VARIANTS) if args.variant == "all" else (args.variant,),
        epochs=args.epochs,
        hidden=args.hidden,
        batch_meets=args.batch_meets,
        seed=args.seed,
        device=args.device,
    )


if __name__ == "__main__":
    main()
