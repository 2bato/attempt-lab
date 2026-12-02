"""Snapshot checks, prior inputs, and artifacts shared by attempt-model backtests."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl
from numpy.typing import NDArray

from attempt_lab.config import ATTEMPTS_PARQUET, MEETS_PARQUET
from attempt_lab.eval.attempts import score_probabilities
from attempt_lab.eval.strength import (
    MODEL_COLUMNS,
    PRIOR_FILENAME,
    REPORT_FILENAME,
    apply_bodyweight_policy,
)
from attempt_lab.models.return_age import RETURN_AGE_FACTOR

ATTEMPT_KEYS = ["meet_entry_id", "lift"]
MEET_IDENTITY = ["meet_entry_id", "Name", "Date", "split"]


def _sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _strength_contexts(priors: pl.DataFrame, policy: dict) -> pl.DataFrame:
    priors = apply_bodyweight_policy(priors, policy["bodyweight_by_direction"])
    mean = (
        pl.when(pl.col("gap_days").is_null())
        .then(pl.col(MODEL_COLUMNS[policy["cold_start_model"]][0]))
        .otherwise(pl.col("selected_mean_kg"))
    )
    return priors.select(
        *ATTEMPT_KEYS,
        pl.col("gap_sd_kg").alias("strength_sd_kg"),
        mean.alias("without_return_age"),
        (mean * pl.col(RETURN_AGE_FACTOR)).alias("with_return_age"),
    )


def _assert_matching_meets(attempts: pl.LazyFrame, meets_path: Path) -> None:
    attempt_meets = attempts.select(MEET_IDENTITY).unique().collect()
    meets = pl.read_parquet(meets_path, columns=MEET_IDENTITY)
    if (
        attempt_meets.height != meets.height
        or not attempt_meets.join(meets, on=MEET_IDENTITY, how="anti").is_empty()
    ):
        raise ValueError("Attempts and meets are from different ETL builds. Run `make etl`.")


def load_attempt_inputs(processed_dir: Path) -> tuple[pl.LazyFrame, pl.DataFrame, dict, dict]:
    meets_path = processed_dir / MEETS_PARQUET.name
    attempts_path = processed_dir / ATTEMPTS_PARQUET.name
    priors_path = processed_dir / PRIOR_FILENAME
    strength_report = json.loads((processed_dir / REPORT_FILENAME).read_text(encoding="utf-8"))
    meets_hash = _sha256(meets_path)
    if meets_hash != strength_report["meets_parquet_sha256"]:
        raise ValueError("Strength priors are from a different meet snapshot. Run `make strength`.")
    prior_policy = {
        "bodyweight_by_direction": strength_report["bodyweight"]["selection"]["by_direction"],
        "cold_start_model": strength_report["cold_start_age"]["selection"]["model"],
    }
    attempts = pl.scan_parquet(attempts_path)
    _assert_matching_meets(attempts, meets_path)
    contexts = _strength_contexts(pl.read_parquet(priors_path), prior_policy)
    provenance = {
        "meets_parquet_sha256": meets_hash,
        "attempts_parquet_sha256": _sha256(attempts_path),
        "strength_priors_parquet_sha256": _sha256(priors_path),
        "strength_protocol_version": strength_report["protocol_version"],
    }
    return attempts, contexts, prior_policy, provenance


def attach_strength_prior(
    attempts: pl.LazyFrame, contexts: pl.DataFrame, variant: str
) -> pl.LazyFrame:
    context = contexts.select(
        *ATTEMPT_KEYS, "strength_sd_kg", pl.col(variant).alias("strength_mean_kg")
    ).lazy()
    return attempts.join(context, on=ATTEMPT_KEYS, how="left", validate="m:1")


def load_attempt_artifact(
    processed_dir: Path,
    report_filename: str,
    *,
    provenance: dict,
    prior_policy: dict,
    build_target: str,
) -> tuple[dict, dict]:
    report_path = processed_dir / report_filename
    if not report_path.exists():
        raise ValueError(
            f"The reference attempt model is missing. Run `make {build_target}` first."
        )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    artifact = report["model_artifact"]
    bundle = (processed_dir / artifact["filename"]).read_bytes()
    if hashlib.sha256(bundle).hexdigest() != artifact["sha256"]:
        raise ValueError(
            f"The reference model checksum is incorrect. Run `make {build_target}` again."
        )
    saved = json.loads(bundle)
    if saved["provenance"] != provenance or saved["prior_policy"] != prior_policy:
        raise ValueError(
            f"The reference model uses different inputs. Run `make {build_target}` again."
        )
    return report, saved


def score_by_slot(frame: pl.DataFrame, probabilities: NDArray) -> list[dict]:
    scored = frame.select("lift", "attempt_num", "made").with_columns(
        pl.Series("probability", probabilities)
    )
    return [
        {
            "lift": lift,
            "attempt_num": attempt_num,
            **score_probabilities(group["made"].to_numpy(), group["probability"].to_numpy()),
        }
        for (lift, attempt_num), group in scored.sort("lift", "attempt_num").group_by(
            "lift", "attempt_num", maintain_order=True
        )
    ]


def assert_monotonic(evaluations: dict[str, dict]) -> None:
    for stage, evaluation in evaluations.items():
        for split, results in evaluation["splits"].items():
            increases = results["load_sweep"]["increasing_pairs"]
            if increases:
                raise ValueError(f"{increases} probability increases in the {split} {stage} sweep")


def write_attempt_artifacts(
    output_dir: Path, *, bundle: dict, model_filename: str, report: dict, report_filename: str
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temp_dir:
        directory = Path(temp_dir)
        model_path = directory / model_filename
        model_path.write_text(json.dumps(bundle, allow_nan=False) + "\n", encoding="utf-8")
        report["model_artifact"] = {"filename": model_filename, "sha256": _sha256(model_path)}
        report_path = directory / report_filename
        report_path.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        model_path.replace(output_dir / model_filename)
        report_path.replace(output_dir / report_filename)
