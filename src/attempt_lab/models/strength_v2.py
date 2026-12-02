"""Learned heteroscedastic log-scale distributional strength prior (Stage 1 v2)."""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.optimize import minimize_scalar

from attempt_lab.config import LIFTS
from attempt_lab.eval.strength import apply_bodyweight_policy
from attempt_lab.models.cold_bodyweight import BODYWEIGHT_MEAN_COLUMN
from attempt_lab.models.cold_start import AGE_MEAN_COLUMN
from attempt_lab.models.longitudinal import HISTORY_FEATURES, attach_longitudinal_history
from attempt_lab.models.monotonic import SEX_VALUES, build_federation_vocab
from attempt_lab.models.strength import (
    DAYS_PER_YEAR,
    LIFTER_LIFT,
    MIN_SD_KG,
    add_lift_history,
    lift_outcomes,
)

if TYPE_CHECKING:
    from lightgbm import Booster

N_FOLDS = 5
LOG_SD_MIN = 0.015
LOG_SD_MAX = 0.65
MAX_SQUARED_RESIDUAL = 1.0
MODEL_FORMAT_VERSION = 1

MEAN_PARAMETERS = {
    "objective": "regression",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 200,
    "colsample_bytree": 0.8,
    "deterministic": True,
    "force_col_wise": True,
    "num_threads": 4,
    "seed": 42,
    "verbosity": -1,
}
MEAN_BOOSTING_ROUNDS = 300

VAR_PARAMETERS = {
    "objective": "gamma",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 400,
    "colsample_bytree": 0.8,
    "deterministic": True,
    "force_col_wise": True,
    "num_threads": 4,
    "seed": 42,
    "verbosity": -1,
}
VAR_BOOSTING_ROUNDS = 200

STRENGTH_V2_FEATURES = (
    "lift",
    "sex_code",
    "federation_code",
    "is_ipf_affiliate",
    "has_prior_best",
    "anchor_mean_kg",
    "log_anchor_mean",
    "last_best_kg",
    "log_last_best",
    "gap_days",
    "log_gap_years",
    "career_pr_kg",
    "last_over_career_pr",
    "history_best_count",
    "history_typical_best_kg",
    "last_over_typical_best",
    "history_log_best_slope",
    "history_log_volatility",
    "history_opener_make_rate",
    "history_second_make_rate",
    "history_third_make_rate",
    "last_meet_bombed_lift",
    "meets_last_365d",
    "prior_squat_best_kg",
    "prior_bench_best_kg",
    "prior_deadlift_best_kg",
    "prior_total_kg",
    "lift_share_of_prior_total",
    "BodyweightKg",
    "log_bw",
    "bodyweight_ratio",
    "log_bw_ratio",
    "age_at_meet",
    "prior_meet_count",
    "days_since_prev_meet",
)
STRENGTH_V2_CATEGORICALS = ("lift", "sex_code", "federation_code")


def lifter_fold(name: str, *, n_folds: int = N_FOLDS) -> int:
    """Deterministic CRC32-based group fold assignment by lifter name."""
    return zlib.crc32(name.encode("utf-8")) % n_folds


def _same_lift_trajectory(attempts: pl.LazyFrame) -> pl.DataFrame:
    """Compute strictly per-date same-lift trajectory including career PR and log volatility."""
    weight = pl.col("weight_kg")
    made = pl.col("made")
    taken = attempts.filter(
        pl.col("is_taken"), made.is_in([0, 1]), weight.is_finite(), weight > 0
    )
    per_date = (
        taken.group_by(*LIFTER_LIFT, "Date")
        .agg(weight.filter(made == 1).max().alias("_date_best_kg"))
        .sort("Date")
        .with_columns(
            pl.col("_date_best_kg").log().alias("_log_best"),
            pl.col("_date_best_kg").is_null().cast(pl.Int8).alias("last_meet_bombed_lift"),
            pl.col("_date_best_kg")
            .cum_max()
            .over(LIFTER_LIFT)
            .forward_fill()
            .over(LIFTER_LIFT)
            .alias("career_pr_kg"),
        )
    )
    # Consecutive log-best transitions only across dates with a successful lift.
    transitions = (
        per_date.filter(pl.col("_log_best").is_not_null())
        .with_columns(
            (pl.col("_log_best") - pl.col("_log_best").shift(1).over(LIFTER_LIFT)).alias("_d")
        )
        .with_columns(
            pl.col("_d").is_not_null().cast(pl.Int32).cum_sum().over(LIFTER_LIFT).alias("_n_tr"),
            pl.col("_d").fill_null(0.0).cum_sum().over(LIFTER_LIFT).alias("_sum_d"),
            (pl.col("_d").fill_null(0.0) ** 2).cum_sum().over(LIFTER_LIFT).alias("_sum_d2"),
        )
        .with_columns(
            pl.when(pl.col("_n_tr") >= 2)
            .then(
                (pl.col("_sum_d2") / pl.col("_n_tr") - (pl.col("_sum_d") / pl.col("_n_tr")) ** 2)
                .clip(lower_bound=0.0)
                .sqrt()
            )
            .otherwise(None)
            .alias("history_log_volatility")
        )
        .select(*LIFTER_LIFT, "Date", "history_log_volatility")
    )
    trajectory = (
        per_date.join(transitions, on=[*LIFTER_LIFT, "Date"], how="left")
        .with_columns(
            pl.col("history_log_volatility").forward_fill().over(LIFTER_LIFT),
            pl.col("Date").alias("_traj_date"),
        )
        .select(
            *LIFTER_LIFT,
            "_traj_date",
            "career_pr_kg",
            "history_log_volatility",
            "last_meet_bombed_lift",
        )
    )
    return trajectory.collect()


def _cross_lift_priors(outcomes: pl.DataFrame) -> pl.DataFrame:
    """For each (Name, Date), attach latest strictly earlier successful best per lift."""
    lifter_dates = outcomes.select("Name", "Date").unique().sort("Name", "Date")
    successful = (
        outcomes.filter(pl.col("best_kg").is_not_null())
        .group_by("Name", "lift", "Date")
        .agg(pl.col("best_kg").max().alias("_best"))
        .sort("Date")
    )
    joined = lifter_dates
    for lift in LIFTS:
        sub = successful.filter(pl.col("lift") == lift).select(
            "Name",
            pl.col("Date").alias("_src_date"),
            pl.col("_best").alias(f"prior_{lift}_best_kg"),
        )
        joined = joined.join_asof(
            sub,
            left_on="Date",
            right_on="_src_date",
            by="Name",
            allow_exact_matches=False,
            check_sortedness=False,
        ).drop("_src_date")
    return joined.with_columns(
        (
            pl.col("prior_squat_best_kg")
            + pl.col("prior_bench_best_kg")
            + pl.col("prior_deadlift_best_kg")
        ).alias("prior_total_kg")
    )


def _meets_last_365d(meets: pl.LazyFrame) -> pl.DataFrame:
    """Count strictly earlier competition dates for the same lifter within 365 days."""
    return (
        meets.group_by(["Name", "Date"])
        .agg(pl.len().alias("_n"))
        .sort(["Name", "Date"])
        .collect()
        .rolling(index_column="Date", period="365d", group_by="Name", closed="left")
        .agg(pl.col("_n").sum().fill_null(0).cast(pl.Int32).alias("meets_last_365d"))
    )


def build_strength_v2_features(
    meets: pl.LazyFrame,
    attempts: pl.LazyFrame,
    v1_priors: pl.DataFrame,
    *,
    policy: dict | None = None,
) -> pl.DataFrame:
    """Assemble strictly causal per-(meet_entry_id, lift) features for Stage 1 v2."""
    meets_meta = meets.select(
        "meet_entry_id",
        "Federation",
        "ParentFederation",
        "prior_meet_count",
        "days_since_prev_meet",
    ).with_columns(
        (
            (pl.col("ParentFederation") == "IPF").fill_null(False)
            | (pl.col("Federation") == "IPF").fill_null(False)
        )
        .cast(pl.Int8)
        .alias("is_ipf_affiliate")
    )

    outcomes = lift_outcomes(meets).collect()
    lift_hist = add_lift_history(outcomes)

    # Compute v1 anchor_mean_kg and v1_sd_kg cleanly from v1_priors
    bw_policy = (
        policy["bodyweight_by_direction"]
        if policy is not None
        else {"lighter": "gap_aware", "heavier": "directional_bodyweight"}
    )
    priors_with_bw = apply_bodyweight_policy(v1_priors, bw_policy)
    cold_col = (
        BODYWEIGHT_MEAN_COLUMN
        if BODYWEIGHT_MEAN_COLUMN in priors_with_bw.columns
        else (AGE_MEAN_COLUMN if AGE_MEAN_COLUMN in priors_with_bw.columns else "prior_mean_kg")
    )
    v1_anchors = priors_with_bw.select(
        "meet_entry_id",
        "lift",
        pl.when(pl.col("gap_days").is_null())
        .then(pl.col(cold_col))
        .otherwise(pl.col("selected_mean_kg"))
        .alias("anchor_mean_kg"),
        pl.col("gap_sd_kg").alias("v1_sd_kg"),
        "bodyweight_ratio",
    )

    # Longitudinal summary (typical best, slope, attempt make rates) at meet level
    dummy_slots = (
        outcomes.select("meet_entry_id", "Name", "Date", "lift")
        .with_columns(pl.lit(1, dtype=pl.Int8).alias("attempt_num"))
        .lazy()
    )
    # Use longitudinal helper on actual attempts aggregated per (Name, lift, Date)
    hist_joined = (
        attach_longitudinal_history(
            pl.concat(
                [
                    attempts.select(
                        "Name",
                        "Date",
                        "lift",
                        pl.col("attempt_num").cast(pl.Int8),
                        "is_taken",
                        pl.col("made").cast(pl.Int8),
                        pl.col("weight_kg").cast(pl.Float64),
                    ),
                    dummy_slots.select(
                        "Name",
                        "Date",
                        "lift",
                        "attempt_num",
                        pl.lit(False).alias("is_taken"),
                        pl.lit(None, dtype=pl.Int8).alias("made"),
                        pl.lit(None, dtype=pl.Float64).alias("weight_kg"),
                    ),
                ]
            )
        )
        .filter(~pl.col("is_taken"))
        .unique(subset=["Name", "Date", "lift"])
        .select("Name", "Date", "lift", *HISTORY_FEATURES)
        .collect()
    )

    traj = _same_lift_trajectory(attempts)
    cross_lift = _cross_lift_priors(outcomes)
    freq_365 = _meets_last_365d(meets)

    base = (
        lift_hist.join(v1_anchors, on=["meet_entry_id", "lift"], how="left", validate="1:1")
        .join(meets_meta.collect(), on="meet_entry_id", how="left", validate="m:1")
        .join(hist_joined, on=["Name", "Date", "lift"], how="left", validate="m:1")
        .join(cross_lift, on=["Name", "Date"], how="left", validate="m:1")
        .join(freq_365, on=["Name", "Date"], how="left", validate="m:1")
        .sort("Date")
        .join_asof(
            traj,
            left_on="Date",
            right_on="_traj_date",
            by=LIFTER_LIFT,
            allow_exact_matches=False,
            check_sortedness=False,
        )
        .drop("_traj_date")
    )

    return base.with_columns(
        pl.col("history_best_count").fill_null(0),
        pl.col("last_meet_bombed_lift").fill_null(0),
        pl.col("meets_last_365d").fill_null(0),
        pl.col("last_best_kg").is_not_null().cast(pl.Int8).alias("has_prior_best"),
        pl.col("anchor_mean_kg").log().alias("log_anchor_mean"),
        pl.col("last_best_kg").log().alias("log_last_best"),
        (pl.col("gap_days") / DAYS_PER_YEAR).log1p().alias("log_gap_years"),
        (pl.col("last_best_kg") / pl.col("career_pr_kg")).alias("last_over_career_pr"),
        (pl.col("last_best_kg") / pl.col("history_typical_best_kg")).alias(
            "last_over_typical_best"
        ),
        (pl.col("last_best_kg") / pl.col("prior_total_kg")).alias("lift_share_of_prior_total"),
        pl.when(pl.col("BodyweightKg").is_finite() & (pl.col("BodyweightKg") > 0))
        .then(pl.col("BodyweightKg").log())
        .otherwise(None)
        .alias("log_bw"),
        pl.when(pl.col("bodyweight_ratio").is_finite() & (pl.col("bodyweight_ratio") > 0))
        .then(pl.col("bodyweight_ratio").log())
        .otherwise(None)
        .alias("log_bw_ratio"),
    ).sort("meet_entry_id", "lift")


def encode_strength_v2_features(
    frame: pl.DataFrame, federation_vocab: tuple[str, ...]
) -> NDArray[np.float64]:
    """Encode the Stage 1 v2 feature matrix in canonical column order."""
    fed_map = {fed: idx + 1 for idx, fed in enumerate(federation_vocab)}
    encoded = frame.with_columns(
        pl.col("lift").cast(pl.Enum(LIFTS)).to_physical().alias("lift"),
        pl.col("Sex").cast(pl.Enum(SEX_VALUES), strict=False).to_physical().alias("sex_code"),
        pl.col("Federation")
        .replace_strict(fed_map, default=0, return_dtype=pl.Int32)
        .fill_null(0)
        .alias("federation_code"),
    ).select(*STRENGTH_V2_FEATURES)
    return encoded.to_numpy()


def lognormal_to_kg_moments(
    log_mean: NDArray[np.float64], log_sd: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Convert Log-Normal parameters (mu, sigma) into mean and SD in kilograms."""
    clipped_sd = np.clip(log_sd, LOG_SD_MIN, LOG_SD_MAX)
    mean_kg = np.exp(log_mean + 0.5 * clipped_sd**2)
    sd_kg = np.maximum(mean_kg * np.sqrt(np.expm1(clipped_sd**2)), MIN_SD_KG)
    return mean_kg, sd_kg


@dataclass(frozen=True)
class StrengthV2Model:
    """Heteroscedastic log-scale distributional strength prior model."""

    mean_booster: Booster
    var_booster: Booster
    scale_tau: float
    federation_vocab: tuple[str, ...]

    def predict_log_params(
        self, frame: pl.DataFrame
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        X = encode_strength_v2_features(frame, self.federation_vocab)
        delta_pred = self.mean_booster.predict(X, num_threads=MEAN_PARAMETERS["num_threads"])
        var_pred = self.var_booster.predict(X, num_threads=VAR_PARAMETERS["num_threads"])
        log_mean = np.log(frame["anchor_mean_kg"].to_numpy()) + delta_pred
        log_sd = np.clip(
            self.scale_tau * np.sqrt(np.maximum(var_pred, 1e-8)), LOG_SD_MIN, LOG_SD_MAX
        )
        return log_mean, log_sd

    def predict_kg(self, frame: pl.DataFrame) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        log_mean, log_sd = self.predict_log_params(frame)
        return lognormal_to_kg_moments(log_mean, log_sd)

    def to_dict(self) -> dict:
        return {
            "format_version": MODEL_FORMAT_VERSION,
            "scale_tau": float(self.scale_tau),
            "federation_vocab": list(self.federation_vocab),
            "features": list(STRENGTH_V2_FEATURES),
            "mean_booster": self.mean_booster.model_to_string(),
            "var_booster": self.var_booster.model_to_string(),
        }

    @classmethod
    def from_dict(cls, saved: dict) -> StrengthV2Model:
        import lightgbm as lgb

        if saved.get("format_version") != MODEL_FORMAT_VERSION:
            raise ValueError(f"Unsupported StrengthV2Model version {saved.get('format_version')}")
        return cls(
            mean_booster=lgb.Booster(model_str=saved["mean_booster"]),
            var_booster=lgb.Booster(model_str=saved["var_booster"]),
            scale_tau=float(saved["scale_tau"]),
            federation_vocab=tuple(saved["federation_vocab"]),
        )


def _train_lgb(
    X: NDArray[np.float64],
    y: NDArray[np.float64],
    params: dict,
    rounds: int,
) -> Booster:
    import lightgbm as lgb

    dataset = lgb.Dataset(
        X,
        label=y,
        feature_name=list(STRENGTH_V2_FEATURES),
        categorical_feature=list(STRENGTH_V2_CATEGORICALS),
    )
    return lgb.train(params, dataset, num_boost_round=rounds)


def fit_strength_v2_with_oof(
    features: pl.DataFrame,
    *,
    n_folds: int = N_FOLDS,
    mean_rounds: int = MEAN_BOOSTING_ROUNDS,
    var_rounds: int = VAR_BOOSTING_ROUNDS,
) -> tuple[StrengthV2Model, pl.DataFrame]:
    """Fit Stage 1 v2 with lifter-grouped 5-fold OOF on train and 2024 tau calibration."""
    train_all = features.filter(pl.col("split") == "train")
    train_obs = train_all.filter(
        pl.col("best_kg").is_finite()
        & (pl.col("best_kg") > 0)
        & pl.col("anchor_mean_kg").is_finite()
        & (pl.col("anchor_mean_kg") > 0)
    )
    val_obs = features.filter(
        (pl.col("split") == "val")
        & pl.col("best_kg").is_finite()
        & (pl.col("best_kg") > 0)
        & pl.col("anchor_mean_kg").is_finite()
        & (pl.col("anchor_mean_kg") > 0)
    )

    fed_vocab = build_federation_vocab(train_all, min_attempts=5_000)

    X_train_all = encode_strength_v2_features(train_all, fed_vocab)
    X_train_obs = encode_strength_v2_features(train_obs, fed_vocab)
    y_train_obs = np.log(train_obs["best_kg"].to_numpy()) - np.log(
        train_obs["anchor_mean_kg"].to_numpy()
    )

    obs_folds = np.array([lifter_fold(n, n_folds=n_folds) for n in train_obs["Name"].to_list()])
    all_folds = np.array([lifter_fold(n, n_folds=n_folds) for n in train_all["Name"].to_list()])

    # 1. Lifter-grouped OOF mean predictions on train (both observed and all train rows)
    oof_delta_obs = np.empty(train_obs.height, dtype=np.float64)
    oof_delta_all = np.empty(train_all.height, dtype=np.float64)
    for fold in range(n_folds):
        tr_mask = obs_folds != fold
        va_obs_mask = obs_folds == fold
        va_all_mask = all_folds == fold
        booster = _train_lgb(
            X_train_obs[tr_mask], y_train_obs[tr_mask], MEAN_PARAMETERS, mean_rounds
        )
        if va_obs_mask.any():
            oof_delta_obs[va_obs_mask] = booster.predict(
                X_train_obs[va_obs_mask], num_threads=MEAN_PARAMETERS["num_threads"]
            )
        if va_all_mask.any():
            oof_delta_all[va_all_mask] = booster.predict(
                X_train_all[va_all_mask], num_threads=MEAN_PARAMETERS["num_threads"]
            )

    # 2. Lifter-grouped OOF variance predictions on squared OOF residuals
    sq_residuals = np.clip((y_train_obs - oof_delta_obs) ** 2, 1e-6, MAX_SQUARED_RESIDUAL)
    oof_var_all = np.empty(train_all.height, dtype=np.float64)
    for fold in range(n_folds):
        tr_mask = obs_folds != fold
        va_all_mask = all_folds == fold
        v_booster = _train_lgb(
            X_train_obs[tr_mask], sq_residuals[tr_mask], VAR_PARAMETERS, var_rounds
        )
        if va_all_mask.any():
            oof_var_all[va_all_mask] = v_booster.predict(
                X_train_all[va_all_mask], num_threads=VAR_PARAMETERS["num_threads"]
            )

    # 3. Fit final mean & variance boosters on all <=2023 training data
    final_mean_booster = _train_lgb(X_train_obs, y_train_obs, MEAN_PARAMETERS, mean_rounds)
    final_var_booster = _train_lgb(X_train_obs, sq_residuals, VAR_PARAMETERS, var_rounds)

    # 4. Fit scalar temperature multiplier tau on 2024 validation Gaussian NLL
    X_val = encode_strength_v2_features(val_obs, fed_vocab)
    val_log_mean = np.log(val_obs["anchor_mean_kg"].to_numpy()) + final_mean_booster.predict(
        X_val, num_threads=MEAN_PARAMETERS["num_threads"]
    )
    val_raw_sd = np.sqrt(
        np.maximum(
            final_var_booster.predict(X_val, num_threads=VAR_PARAMETERS["num_threads"]), 1e-8
        )
    )
    val_best = val_obs["best_kg"].to_numpy()

    def _val_gaussian_nll(tau: float) -> float:
        mean_kg, sd_kg = lognormal_to_kg_moments(val_log_mean, tau * val_raw_sd)
        z = (val_best - mean_kg) / sd_kg
        return float(np.mean(np.log(sd_kg) + 0.5 * (np.log(2 * np.pi) + z**2)))

    opt = minimize_scalar(_val_gaussian_nll, bounds=(0.5, 2.0), method="bounded")
    tau = float(opt.x)

    model = StrengthV2Model(
        mean_booster=final_mean_booster,
        var_booster=final_var_booster,
        scale_tau=tau,
        federation_vocab=fed_vocab,
    )

    # 5. Materialize full prior table: OOF for train, final model for val & test
    train_log_mean = np.log(train_all["anchor_mean_kg"].to_numpy()) + oof_delta_all
    train_log_sd = np.clip(tau * np.sqrt(np.maximum(oof_var_all, 1e-8)), LOG_SD_MIN, LOG_SD_MAX)
    train_mean_kg, train_sd_kg = lognormal_to_kg_moments(train_log_mean, train_log_sd)

    later = features.filter(pl.col("split") != "train")
    later_log_mean, later_log_sd = model.predict_log_params(later)
    later_mean_kg, later_sd_kg = lognormal_to_kg_moments(later_log_mean, later_log_sd)

    train_out = train_all.with_columns(
        pl.Series("v2_mean_kg", train_mean_kg),
        pl.Series("v2_sd_kg", train_sd_kg),
        pl.Series("v2_log_mean", train_log_mean),
        pl.Series("v2_log_sd", train_log_sd),
    )
    later_out = later.with_columns(
        pl.Series("v2_mean_kg", later_mean_kg),
        pl.Series("v2_sd_kg", later_sd_kg),
        pl.Series("v2_log_mean", later_log_mean),
        pl.Series("v2_log_sd", later_log_sd),
    )
    combined = pl.concat([train_out, later_out]).sort("meet_entry_id", "lift")
    return model, combined
