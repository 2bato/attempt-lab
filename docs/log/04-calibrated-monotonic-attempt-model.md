# 04 — Calibrated Monotonic Attempt Models

The unconstrained baseline increased predicted make probability on 48,569 of 171,106
adjacent load steps in the 2025–2026 test sweep. Both final constrained LightGBM models
had zero increases on the same states and weights. The calibrated model without the
returning-age adjustment lowered test log loss from 0.44563 to 0.44254.

## Model and calibration

Train on 4,130,257 scored attempts from meets through 2023. Fit one pooled isotonic
calibration map per model on 923,184 attempts from 2024. Both variants use the prior
selected for cold starts, the selected weigh-in rules for returning lifters, and the
gap-dependent standard deviation. The comparison varies whether to apply the
returning-age adjustment. The 2024 data also informed those earlier strength-prior
choices. [Lab Log 03](03-longitudinal-strength-priors.md)

At a fixed state, increasing the load increases all three constrained inputs. These
are the weight in kilograms, the ratio to the prior mean, and the difference from the
prior mean in standard deviations. The remaining features describe the prior, lift,
attempt number, and preceding attempt. The isotonic map is non-decreasing, so it
preserves a non-increasing raw response to weight. [ADR-013](../decisions.md#adr-013-verify-the-load-response-before-saving-an-attempt-model)

The first full-data run with LightGBM's `advanced` mode produced 823 raw probability
increases in the validation sweep without the returning-age adjustment. Both final
variants use the `basic` mode and passed the fixed sweep before and after calibration.
The runner checks both stages before publishing a model bundle. [LightGBM parameter documentation](https://lightgbm.readthedocs.io/en/stable/Parameters.html#monotone-constraints-method)

## Held-out results

All rows score the same 1,660,377 observed test attempts and sweep 18,000 states. ECE
is expected calibration error, shown in percentage points. The sweep uses standard
2.5 kg loads. [ADR-006](../decisions.md#adr-006-standard-load-sweeps-and-record-attempts)

| Model | Brier score | Log loss | ECE (pp) | ROC AUC | Increasing steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unconstrained baseline | 0.14239 | 0.44563 | 0.628 | 0.75457 | 48,569 |
| Constrained, without returning age, raw | 0.14161 | 0.44266 | 0.408 | 0.76046 | 0 |
| Constrained, without returning age, calibrated | 0.14156 | 0.44254 | 0.248 | 0.76044 | 0 |
| Constrained, with returning age, raw | 0.14162 | 0.44275 | 0.397 | 0.76026 | 0 |
| Constrained, with returning age, calibrated | 0.14159 | 0.44267 | 0.264 | 0.76024 | 0 |

Calibration improved test ECE in both variants. The version without the returning-age
adjustment had slightly lower test log loss. This comparison combines the strength
features and model constraints, so the improvement over the unconstrained baseline
measures their joint effect. The sweep measures how scores change at fixed attempt
state. Historical outcomes at chosen weights are the evidence for observed calibration.

## Reproduction

Run `make etl` and `make monotonic`. The latter rebuilds the strength priors and writes
`monotonic_attempt_evaluation.json` and `monotonic_attempt_models.json` to `data/processed/`.
The bundle has both boosters and calibration maps. The report records the hashes of the
inputs and model bundle, the selected priors, and results before and after calibration.
The attempt Parquet for this comparison has SHA-256
`618eabe3ffbc890e4d4227ab5aa5a26eb89e79eb779d6531e9377cbd0ae72f05`. Run `make baseline`
on that snapshot for the unconstrained comparison. Repeating the constrained backtest
produced a byte-identical report and model bundle.

The next experiment tests the structural latent-capacity model on this same attempt
protocol, including how it updates the estimated make probability after an observed
attempt.
