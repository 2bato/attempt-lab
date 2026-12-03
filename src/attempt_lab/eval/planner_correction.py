"""Evaluate smooth + upper-tail sparse-support correction and fast DP latency."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import date
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl

from attempt_lab.analysis.meet_case_study import load_case, load_reference, replay_meet
from attempt_lab.config import MEETS_PARQUET, PROCESSED_DIR
from attempt_lab.eval.attempt_backtest import load_attempt_artifact
from attempt_lab.eval.attempt_effort import EVALUATION_FILENAME as REFERENCE_REPORT
from attempt_lab.eval.attempt_stage1_v2 import attach_s1v2_context
from attempt_lab.eval.attempts import (
    MONOTONICITY_TOLERANCE,
    eligible_attempts,
    load_candidates,
    score_probabilities,
)
from attempt_lab.eval.final_deadlift import DIVISION_KEYS, _final_call
from attempt_lab.eval.longitudinal import HAS_HISTORY
from attempt_lab.eval.model_alternatives import EVALUATION_FILENAME as ALT_REPORT
from attempt_lab.eval.model_alternatives import LOW_CHOICE_PROBABILITY
from attempt_lab.eval.planner import BOMBOUT_PENALTIES_KG, prior_load_menu
from attempt_lab.models.smooth_response import SmoothAttemptModel
from attempt_lab.models.weight_choice import WeightChoiceModel
from attempt_lab.planning.correction import (
    SparseMonotoneScorer,
    fit_sparse_correction,
    upper_tail_support,
)
from attempt_lab.planning.lift import LoadMenu, Objective, build_lift_tree
from attempt_lab.planning.lightgbm import score_lift_decisions
from attempt_lab.planning.loads import RecordEligibility, RecordRule
from attempt_lab.planning.placement import placement_probability
from attempt_lab.planning.support import OpenerSupport, candidate_support

REPORT_FILENAME = "planner_correction_evaluation.json"
EARLY_VAL_END = date(2024, 6, 30)
ASEIN_SWEEP_KG = tuple(np.arange(385.0, 405.5, 2.5).tolist()) + (398.0,)


def _score_observed(
    frame: pl.DataFrame,
    scorer,
    openers: OpenerSupport,
    jumps: WeightChoiceModel,
) -> dict:
    made = frame["made"].to_numpy()
    probs = scorer.predict(frame)
    dl3 = (frame["lift"] == "deadlift").to_numpy() & (frame["attempt_num"] == 3).to_numpy()
    jump_pct = frame["jump_pct"].to_numpy()
    prev_made = frame["prev_made"].to_numpy()
    small_dl3 = dl3 & np.isfinite(jump_pct) & (jump_pct > 0) & (jump_pct <= 0.025)
    after_make = small_dl3 & (prev_made == 1)
    after_miss = small_dl3 & (prev_made == 0)

    later = (frame["attempt_num"] > 1).to_numpy() & np.isfinite(jump_pct)
    later_support = np.ones(frame.height)
    later_upper = np.ones(frame.height)
    if later.any():
        later_rows = frame.filter(pl.Series(later))
        later_support[later] = candidate_support(later_rows, openers, jumps)
        later_upper[later] = upper_tail_support(later_rows, openers, jumps)
    low_choice = later & (later_support <= LOW_CHOICE_PROBABILITY)
    sparse_upper = later & (later_upper <= 0.05)

    def _sub(mask: np.ndarray) -> dict:
        if not mask.any():
            return {"attempts": 0}
        return {
            **score_probabilities(made[mask], probs[mask]),
            "mean_pred": float(probs[mask].mean()),
            "signed_bias": float((probs[mask] - made[mask]).mean()),
        }

    return {
        "overall": score_probabilities(made, probs),
        "third_deadlift": _sub(dl3),
        "small_dl3": _sub(small_dl3),
        "small_dl3_after_make": _sub(after_make),
        "small_dl3_after_miss": _sub(after_miss),
        "low_choice_later": _sub(low_choice),
        "sparse_upper_later": _sub(sparse_upper),
    }


def _score_load_sweep(states: pl.DataFrame, scorer) -> dict:
    candidates = load_candidates(states.drop("made", "split"))
    probs = scorer.predict(candidates.drop("sweep_id"))
    swept = candidates.with_columns(pl.Series("_p", probs)).with_columns(
        pl.col("_p").diff().over("sweep_id").alias("_diff")
    )
    diffs = swept.filter(pl.col("_diff").is_not_null())
    increases = int((diffs["_diff"] > MONOTONICITY_TOLERANCE).sum())
    flats = int((diffs["_diff"].abs() <= MONOTONICITY_TOLERANCE).sum())
    pairs = diffs.height
    if increases:
        raise ValueError(f"Detected {increases} monotonicity violations in load sweep")

    drops = (
        swept.with_columns(
            (pl.col("_p") - pl.col("_p").shift(-2).over("sweep_id")).alias("drop_5kg")
        )
        .filter(pl.col("drop_5kg").is_not_null())
        .group_by("lift", "attempt_num")
        .agg(pl.col("drop_5kg").mean().alias("mean_drop_5kg"))
    )
    drop_map = {
        f"{r['lift']}_a{r['attempt_num']}": float(r["mean_drop_5kg"]) for r in drops.to_dicts()
    }
    return {
        "adjacent_pairs": pairs,
        "increasing_pairs": increases,
        "flat_pairs": flats,
        "flat_pair_rate": flats / pairs if pairs else 0.0,
        "mean_drop_5kg": drop_map,
    }


def _benchmark_latency(
    fan_case: dict,
    yen_case: dict,
    processed_dir: Path,
    base_model,
    corr_model: SparseMonotoneScorer,
) -> dict:
    """Measure build_lift_tree and recursive vs. vectorized solve latency across 6 lifts."""
    recursive_single_ms: list[float] = []
    vector_single_ms: list[float] = []
    recursive_pareto_ms: list[float] = []
    vector_pareto_ms: list[float] = []
    build_unlocked_base_ms: list[float] = []
    build_locked_base_ms: list[float] = []
    build_unlocked_corr_ms: list[float] = []
    build_locked_corr_ms: list[float] = []
    penalties = np.linspace(0.0, 4_000.0, 20).tolist()

    for case in (fan_case, yen_case):
        meet = case["meet"]
        _, states, _ = load_case(meet["name"], processed_dir, date.fromisoformat(meet["date"]))
        banked = 0.0
        for lift in case["lifts"]:
            name = lift["lift"]
            record_kg = case["applicable_records_kg"].get(name)
            record = (
                RecordRule(RecordEligibility.ELIGIBLE, record_kg) if record_kg else RecordRule()
            )
            opener = states.filter(pl.col("lift") == name, pl.col("attempt_num") == 1)
            menu = prior_load_menu(opener, record)
            opener_kg = lift["attempts"][0]["chosen_kg"]
            rng = (menu.low_kg, menu.high_kg)
            locked_menu = LoadMenu(*rng, record, ((opener_kg, opener_kg), rng, rng))

            t0 = perf_counter()
            tree_base = build_lift_tree(menu, partial(score_lift_decisions, base_model, opener))
            build_unlocked_base_ms.append((perf_counter() - t0) * 1000)

            t0 = perf_counter()
            build_lift_tree(locked_menu, partial(score_lift_decisions, base_model, opener))
            build_locked_base_ms.append((perf_counter() - t0) * 1000)

            t0 = perf_counter()
            build_lift_tree(menu, partial(score_lift_decisions, corr_model, opener))
            build_unlocked_corr_ms.append((perf_counter() - t0) * 1000)

            t0 = perf_counter()
            build_lift_tree(locked_menu, partial(score_lift_decisions, corr_model, opener))
            build_locked_corr_ms.append((perf_counter() - t0) * 1000)

            # Warm up compiled CSR representation once before measuring steady-state solves
            obj = Objective(banked)
            ref_val = tree_base._solve_recursive(obj).chosen.value.expected_total_kg
            vec_val = tree_base.solve(obj).chosen.value.expected_total_kg
            if abs(ref_val - vec_val) > 1e-12:
                raise ValueError("Vectorized solve diverged from recursive baseline")

            for _ in range(10):
                t0 = perf_counter()
                tree_base._solve_recursive(obj)
                recursive_single_ms.append((perf_counter() - t0) * 1000)

                t0 = perf_counter()
                tree_base.solve(obj)
                vector_single_ms.append((perf_counter() - t0) * 1000)

            for _ in range(5):
                t0 = perf_counter()
                for pen in penalties:
                    tree_base._solve_recursive(Objective(banked, pen))
                recursive_pareto_ms.append((perf_counter() - t0) * 1000)

                t0 = perf_counter()
                for pen in penalties:
                    tree_base.solve(Objective(banked, pen))
                vector_pareto_ms.append((perf_counter() - t0) * 1000)

            if lift["recorded_best_kg"] is not None:
                banked += lift["recorded_best_kg"]

    def _stats(vals: list[float]) -> dict:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "median_ms": float(np.median(arr)),
            "p95_ms": float(np.percentile(arr, 95)),
            "max_ms": float(np.max(arr)),
        }

    return {
        "solve_single_recursive": _stats(recursive_single_ms),
        "solve_single_vectorized": _stats(vector_single_ms),
        "solve_pareto_20pt_recursive": _stats(recursive_pareto_ms),
        "solve_pareto_20pt_vectorized": _stats(vector_pareto_ms),
        "build_unlocked_base": _stats(build_unlocked_base_ms),
        "build_locked_base": _stats(build_locked_base_ms),
        "build_unlocked_corrected": _stats(build_unlocked_corr_ms),
        "build_locked_corrected": _stats(build_locked_corr_ms),
    }


def _replay_case_with_scorers(
    case: dict,
    target_total: float,
    top: int,
    processed_dir: Path,
    scorers: dict[str, object],
) -> dict:
    meet = case["meet"]
    meet_date = date.fromisoformat(meet["date"])
    _, states, _ = load_case(meet["name"], processed_dir, meet_date)
    meets = pl.scan_parquet(processed_dir / MEETS_PARQUET.name)
    focus = meets.filter(pl.col("meet_entry_id") == meet["entry_id"]).collect().row(0, named=True)
    division = meets.filter(
        *(pl.col(k).eq_missing(focus[k]) for k in DIVISION_KEYS),
        pl.col("Place").ne_missing(pl.lit("G")),
    ).collect()
    dl3_state = states.filter(pl.col("lift") == "deadlift", pl.col("attempt_num") == 3)
    banked_squat_bench = sum(
        lift["recorded_best_kg"] for lift in case["lifts"] if lift["lift"] != "deadlift"
    )

    from attempt_lab.analysis.meet_case_study import load_reference

    attempts, _, _, _ = load_reference(processed_dir)
    source = attempts.filter(
        pl.col("Name").is_in(division["Name"].to_list()), pl.col("Date") <= meet_date
    )
    rival_dl3 = eligible_attempts(
        attach_s1v2_context(source, processed_dir=processed_dir).filter(
            HAS_HISTORY,
            pl.col("Date") == meet_date,
            pl.col("lift") == "deadlift",
            pl.col("attempt_num") == 3,
            pl.col("meet_entry_id").is_in(division["meet_entry_id"].to_list()),
            pl.col("meet_entry_id") != meet["entry_id"],
        )
    ).collect()

    out = {"meet": meet, "target_total_kg": target_total, "top": top, "models": {}}
    dl_lift = next(lift for lift in case["lifts"] if lift["lift"] == "deadlift")
    dl_opener_ctx = states.filter(pl.col("lift") == "deadlift", pl.col("attempt_num") == 1)
    dl_record_kg = case["applicable_records_kg"].get("deadlift")
    dl_record = (
        RecordRule(RecordEligibility.ELIGIBLE, dl_record_kg) if dl_record_kg else RecordRule()
    )
    dl_menu = prior_load_menu(dl_opener_ctx, dl_record)
    dl_actual_opener = dl_lift["attempts"][0]["chosen_kg"]
    dl_rng = (dl_menu.low_kg, dl_menu.high_kg)
    dl_locked_menu = LoadMenu(
        *dl_rng, dl_record, ((dl_actual_opener, dl_actual_opener), dl_rng, dl_rng)
    )

    sq_lift = next(lift for lift in case["lifts"] if lift["lift"] == "squat")
    sq_opener_ctx = states.filter(pl.col("lift") == "squat", pl.col("attempt_num") == 1)
    sq_menu = prior_load_menu(sq_opener_ctx, RecordRule())

    for name, scorer in scorers.items():
        dl_tree = build_lift_tree(dl_menu, partial(score_lift_decisions, scorer, dl_opener_ctx))
        dl_locked_tree = build_lift_tree(
            dl_locked_menu, partial(score_lift_decisions, scorer, dl_opener_ctx)
        )
        sq_tree = build_lift_tree(sq_menu, partial(score_lift_decisions, scorer, sq_opener_ctx))

        sq_frontier = [
            {"penalty_kg": pen, **asdict(sq_tree.solve(Objective(0.0, pen)).chosen)}
            for pen in BOMBOUT_PENALTIES_KG
        ]

        # Placement scoring on 3rd deadlift
        rival_scores = (
            dict(
                zip(
                    rival_dl3["meet_entry_id"],
                    scorer.predict(rival_dl3.drop("made")),
                    strict=True,
                )
            )
            if rival_dl3.height
            else {}
        )
        rivals_miss = []
        rivals_make = []
        for entry in division.iter_rows(named=True):
            if entry["meet_entry_id"] == meet["entry_id"]:
                continue
            w = abs(entry["Deadlift3Kg"] or 0) or None
            p = rival_scores.get(entry["meet_entry_id"]) if w else 0.0
            rivals_miss.append(_final_call(entry, w, float(p) if p is not None else 0.0))
            rivals_make.append(_final_call(entry, w, float(p) if p is not None else 1.0))

        dl3_cands = dl_lift["attempts"][2]["candidates"]
        cand_weights = [c["weight_kg"] for c in dl3_cands]
        grid = dl3_state.drop("weight_kg", "made").join(
            pl.DataFrame({"weight_kg": cand_weights}), how="cross"
        )
        cand_probs = scorer.predict(grid)
        placement_rows = []
        for w, p in zip(cand_weights, cand_probs, strict=True):
            call = _final_call(focus, float(w), float(p))
            placement_rows.append(
                {
                    "weight_kg": float(w),
                    "make_probability": float(p),
                    "expected_total_kg": call.expected_total(),
                    "placement_prob_min": placement_probability(call, rivals_make, top),
                    "placement_prob_max": placement_probability(call, rivals_miss, top),
                }
            )
        best_place = max(
            placement_rows,
            key=lambda r: (
                r["placement_prob_min"],
                r["placement_prob_max"],
                r["expected_total_kg"],
            ),
        )
        out["models"][name] = {
            "squat_frontier": sq_frontier,
            "deadlift_unlocked_expected": asdict(
                dl_tree.solve(Objective(banked_squat_bench)).chosen
            ),
            "deadlift_unlocked_target": asdict(
                dl_tree.solve(Objective(banked_squat_bench, target_total_kg=target_total)).chosen
            ),
            "deadlift_locked_expected": asdict(
                dl_locked_tree.solve(Objective(banked_squat_bench)).chosen
            ),
            "deadlift_locked_target": asdict(
                dl_locked_tree.solve(
                    Objective(banked_squat_bench, target_total_kg=target_total)
                ).chosen
            ),
            "best_dl3_by_placement": best_place,
            "dl3_candidates": placement_rows,
        }
        _ = sq_lift  # kept for clarity
    return out


def _asein_worlds_dl3_sweep(processed_dir: Path, scorers: dict[str, object]) -> dict:
    case = replay_meet(
        "Enahoro Asein",
        processed_dir=processed_dir,
        meet_date=date(2026, 6, 13),
        applicable_records={"deadlift": 380.0},
    )
    _, states, _ = load_case("Enahoro Asein", processed_dir, date(2026, 6, 13))
    dl3_state = states.filter(pl.col("lift") == "deadlift", pl.col("attempt_num") == 3)
    weights = sorted(set(ASEIN_SWEEP_KG))
    grid = dl3_state.drop("weight_kg", "made").join(
        pl.DataFrame({"weight_kg": weights}), how="cross"
    )
    curves = {}
    for name, scorer in scorers.items():
        probs = scorer.predict(grid)
        curves[name] = [
            {"weight_kg": float(w), "make_probability": float(p)}
            for w, p in zip(weights, probs, strict=True)
        ]
    return {"meet": case["meet"], "weights_kg": weights, "curves": curves}


def run_evaluation(processed_dir: Path, out_path: Path) -> dict:
    attempts, artifact, provenance, base_model = load_reference(processed_dir)
    ref_report = json.loads((processed_dir / REFERENCE_REPORT).read_text(encoding="utf-8"))
    alt_report, alt_bundle = load_attempt_artifact(
        processed_dir,
        ALT_REPORT,
        provenance=provenance,
        prior_policy=ref_report["prior_policy"],
        build_target="model-alternatives",
    )
    smooth_model = SmoothAttemptModel.from_dict(alt_bundle["models"]["monotone_spline"])
    jumps = WeightChoiceModel.from_dict(alt_bundle["models"]["weight_choice"])

    print("Building cohort for sparse correction & fast solver evaluation ...", flush=True)
    eligible = eligible_attempts(
        attach_s1v2_context(attempts, processed_dir=processed_dir).filter(HAS_HISTORY)
    )
    train_openers = (
        eligible.filter(pl.col("split") == "train", pl.col("attempt_num") == 1)
        .select("lift", "Sex", "strength_mean_kg", "weight_kg")
        .collect()
    )
    openers = OpenerSupport.fit(train_openers)

    val_df = eligible.filter(pl.col("split") == "val").collect()
    early_val = val_df.filter(pl.col("Date") <= EARLY_VAL_END)
    late_val = val_df.filter(pl.col("Date") > EARLY_VAL_END)
    test_df = eligible.filter(pl.col("split") == "test").collect()

    print("Fitting early-2024 sparse corrections and scoring late-2024 ...", flush=True)
    early_smooth = fit_sparse_correction(
        early_val, base_model, smooth_model, openers, jumps, allow_tail_penalty=False
    )
    early_tail = fit_sparse_correction(
        early_val, base_model, smooth_model, openers, jumps, allow_tail_penalty=True
    )
    late_2024_scores = {
        "base_lightgbm": _score_observed(late_val, base_model, openers, jumps),
        "smooth_blend": _score_observed(late_val, early_smooth, openers, jumps),
        "smooth_and_upper_tail": _score_observed(late_val, early_tail, openers, jumps),
    }

    print("Fitting full-2024 sparse corrections and scoring 2025–2026 test ...", flush=True)
    full_smooth = fit_sparse_correction(
        val_df, base_model, smooth_model, openers, jumps, allow_tail_penalty=False
    )
    full_tail = fit_sparse_correction(
        val_df, base_model, smooth_model, openers, jumps, allow_tail_penalty=True
    )
    scorers = {
        "base_lightgbm": base_model,
        "smooth_blend": full_smooth,
        "smooth_and_upper_tail": full_tail,
    }
    test_scores = {
        name: _score_observed(test_df, sc, openers, jumps) for name, sc in scorers.items()
    }
    load_sweeps = {name: _score_load_sweep(test_df, sc) for name, sc in scorers.items()}

    print("Replaying Nationals (Fan, Yen) and IPF Worlds (Asein) ...", flush=True)
    fan_case = replay_meet(
        "Qiming Fan", processed_dir=processed_dir, meet_date=date(2026, 3, 14)
    )
    yen_case = replay_meet(
        "Tung Hsuan Yen", processed_dir=processed_dir, meet_date=date(2026, 3, 14)
    )
    fan_replay = _replay_case_with_scorers(fan_case, 755.0, 1, processed_dir, scorers)
    yen_replay = _replay_case_with_scorers(yen_case, 745.0, 5, processed_dir, scorers)
    asein_sweep = _asein_worlds_dl3_sweep(processed_dir, scorers)

    print("Benchmarking recursive vs. vectorized solve latency ...", flush=True)
    latency = _benchmark_latency(fan_case, yen_case, processed_dir, base_model, full_smooth)

    report = {
        "provenance": provenance,
        "make_model": artifact,
        "alternatives_artifact": alt_report["model_artifact"],
        "early_2024_fits": {
            "smooth_blend": {
                "smooth_alpha": early_smooth.smooth_alpha,
                "opener_tail_beta": early_smooth.opener_tail_beta,
                "later_tail_beta": early_smooth.later_tail_beta,
            },
            "smooth_and_upper_tail": {
                "smooth_alpha": early_tail.smooth_alpha,
                "opener_tail_beta": early_tail.opener_tail_beta,
                "later_tail_beta": early_tail.later_tail_beta,
            },
        },
        "full_2024_fits": {
            "smooth_blend": {
                "smooth_alpha": full_smooth.smooth_alpha,
                "opener_tail_beta": full_smooth.opener_tail_beta,
                "later_tail_beta": full_smooth.later_tail_beta,
            },
            "smooth_and_upper_tail": {
                "smooth_alpha": full_tail.smooth_alpha,
                "opener_tail_beta": full_tail.opener_tail_beta,
                "later_tail_beta": full_tail.later_tail_beta,
            },
        },
        "late_2024": late_2024_scores,
        "test": test_scores,
        "test_load_sweeps": load_sweeps,
        "replays": {"fan": fan_replay, "yen": yen_replay, "asein_worlds_dl3": asein_sweep},
        "latency": latency,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--output", type=Path, default=PROCESSED_DIR / REPORT_FILENAME)
    args = parser.parse_args()
    run_evaluation(args.processed_dir, args.output)


if __name__ == "__main__":
    main()
