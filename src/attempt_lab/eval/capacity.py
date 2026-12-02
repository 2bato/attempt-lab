"""Compare LightGBM capacities with the history-eligible cohort and inputs fixed."""

import argparse
import json
from pathlib import Path

from attempt_lab.config import PROCESSED_DIR
from attempt_lab.eval.attempt_backtest import (
    load_attempt_artifact,
    load_attempt_inputs,
    write_attempt_artifacts,
)
from attempt_lab.eval.attempt_context import select_context_model
from attempt_lab.eval.longitudinal import (
    EVALUATION_FILENAME as LONGITUDINAL_REPORT,
)
from attempt_lab.eval.longitudinal import (
    HAS_HISTORY,
    MEET_DAY_FEATURES,
    PRIOR_VARIANT,
    attach_history_context,
    score_subgroups,
)
from attempt_lab.eval.monotonic import fit_and_evaluate
from attempt_lab.models.longitudinal import HISTORY_FEATURES
from attempt_lab.models.monotonic import BOOSTING_ROUNDS, PARAMETERS

MODEL_FILENAME = "attempt_capacity_models.json"
EVALUATION_FILENAME = "attempt_capacity_evaluation.json"
REFERENCE = "longitudinal"
CHALLENGERS = {
    "300_trees_31_leaves": {"boosting_rounds": 300, "num_leaves": 31},
    "300_trees_63_leaves": {"boosting_rounds": 300, "num_leaves": 63},
}


def run_backtest(processed_dir: Path, output_dir: Path) -> dict:
    import lightgbm as lgb

    attempts, contexts, prior_policy, provenance = load_attempt_inputs(processed_dir)
    source_report, source_bundle = load_attempt_artifact(
        processed_dir,
        LONGITUDINAL_REPORT,
        provenance=provenance,
        prior_policy=prior_policy,
        build_target="attempt-longitudinal",
    )
    settings = {name: value for name, value in PARAMETERS.items() if name != "monotone_constraints"}
    if (
        source_bundle["prior_variant"] != PRIOR_VARIANT
        or source_report["lightgbm_version"] != lgb.__version__
        or source_report["tree_parameters"] != settings
        or source_report["boosting_rounds"] != BOOSTING_ROUNDS
    ):
        raise ValueError("Reference settings differ. Rebuild with `make attempt-longitudinal`.")

    print("Building the shared history-eligible cohort ...", flush=True)
    returning = attach_history_context(attempts, contexts).filter(HAS_HISTORY).collect().lazy()
    configs = {
        REFERENCE: {"boosting_rounds": BOOSTING_ROUNDS, "num_leaves": settings["num_leaves"]},
        **CHALLENGERS,
    }
    models = {REFERENCE: source_bundle["models"][REFERENCE]}
    results = {REFERENCE: source_report["models"][REFERENCE]}
    for name, config in CHALLENGERS.items():
        print(f"Fitting and evaluating {name} ...", flush=True)
        summary, saved = fit_and_evaluate(
            returning, context_features=MEET_DAY_FEATURES + HISTORY_FEATURES, **config
        )
        results[name] = {**summary, "calibrated_subgroups": score_subgroups(returning, saved)}
        models[name] = saved

    for name, result in results.items():
        result["serialized_model_bytes"] = len(json.dumps(models[name]).encode("utf-8"))
    selection = {"split": "val", "metric": "raw_log_loss", "model": select_context_model(results)}
    metadata = {
        "provenance": provenance,
        "prior_policy": prior_policy,
        "prior_variant": PRIOR_VARIANT,
        "history_policy": source_bundle["history_policy"],
        "source_artifact": source_report["model_artifact"],
        "selection": selection,
        "capacity": configs,
    }
    report = {
        **metadata,
        "model": "monotonic_lightgbm_capacity_comparison",
        "lightgbm_version": lgb.__version__,
        "coverage": source_report["coverage"],
        "models": results,
    }
    write_attempt_artifacts(
        output_dir,
        bundle={**metadata, "models": models},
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
