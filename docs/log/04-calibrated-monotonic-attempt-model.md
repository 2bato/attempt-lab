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

## Structural capacity comparison

The structural model represents meet-day capacity as a Gaussian per lift. It rescales
the strength prior's mean and spread, then adds independent Gaussian execution noise
to each attempt. A make occurs when capacity plus execution noise clears the load.
The model uses the simpler strength prior without the returning-age adjustment for
direct comparison with the corresponding LightGBM variant.

After each observed make or miss, the model weights possible capacities by how likely
they were to produce that result. A third attempt can use both previous outcomes on
the same lift. Missing attempts contribute no evidence. Openers have a closed-form
Gaussian prediction, and subsequent attempts use 64-point Gauss–Hermite quadrature.
The same parameters apply across attempt slots. At a fixed state, each possible capacity
gives a decreasing response to candidate load, so averaging over the updated distribution
preserves monotonicity.

Fit three parameters per lift on a deterministic sample of 90,000 attempts through
2023, with 10,000 per lift and attempt slot. Fit the isotonic map on all 923,184 scored
2024 attempts. The comparison without updates holds the fitted parameters fixed and
omits earlier attempt evidence. For example, with a 200 kg squat prior mean and 15 kg
spread, the raw model gives a 205 kg candidate an 80.4% chance before seeing a 200 kg
attempt, 81.1% after a make, and 77.1% after a miss.

| Model | Test log loss | Test ECE (pp) | Test ROC AUC | Increasing load steps |
| --- | ---: | ---: | ---: | ---: |
| Structural, without updates | 0.52585 | 2.378 | 0.62507 | 0 |
| Structural, with updates | 0.51720 | 2.412 | 0.62910 | 0 |
| Structural, with updates and calibration | 0.49982 | 0.422 | 0.62990 | 0 |
| Calibrated LightGBM, without returning age | 0.44254 | 0.248 | 0.76044 | 0 |

All rows score the same 1,660,377 test attempts and 171,106 adjacent load comparisons.
Updating improved log loss, while calibration brought the structural probabilities
closer to observed make rates. LightGBM still had substantially better test discrimination.
The execution-noise fraction reached its fit ceiling of 0.35 for every lift, and
deadlift reached the location-scale ceiling. The model uses a shared execution-noise
scale across attempt slots, and its estimates reflect lifters' historical choices.
Treat the fitted scales as parameters of this observational model.
[ADR-014](../decisions.md#adr-014-start-the-planner-with-calibrated-lightgbm)

Run `make structural` after `make etl`. It writes `structural_attempt_evaluation.json`
and `structural_attempt_model.json` under `data/processed/`. The report includes input
and artifact hashes, fitted parameters, and all three evaluation modes. A repeat run
produced byte-identical outputs. As an independent check, doubling the quadrature order
to 128 on the 189,106 test sweep candidates changed raw probabilities by at most 0.017
percentage points.

## Earlier attempts and completed lifts

Within each lift, the reference booster sees the immediately preceding attempt. We compared it with two
extensions from the model backlog. The same-lift variant also sees the opener on thirds
and counts all earlier makes on the current lift. The completed-lifts variant adds the
best successful squat and bench relative to their pre-meet priors and the number of makes.
Squat results enter only on bench and deadlift. Bench results enter only on deadlift.
A completed lift with three misses has a zero make count and an unknown successful best.
[ADR-015](../decisions.md#adr-015-use-earlier-results-as-meet-day-context)

Both extensions use the same training attempts through 2023, strength prior, LightGBM
settings, and pooled 2024 isotonic calibration as the reference. The new inputs stay
fixed during candidate-weight sweeps. Model selection uses raw 2024 log loss, before
calibration. The completed-lifts model won that comparison.

| Model | Raw 2024 log loss | Calibrated test log loss | Test ROC AUC | Test ECE (pp) | Increasing steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference | 0.44268 | 0.44254 | 0.76044 | 0.248 | 0 |
| Same-lift history | 0.44243 | 0.44232 | 0.76073 | 0.247 | 0 |
| Same-lift history and completed lifts | 0.43778 | 0.43762 | 0.76789 | 0.246 | 0 |

| Third attempt | Reference test AUC | Same-lift test AUC | Completed-lifts test AUC |
| --- | ---: | ---: | ---: |
| Squat | 0.57467 | 0.58179 | 0.58109 |
| Bench | 0.58903 | 0.59090 | 0.60892 |
| Deadlift | 0.65483 | 0.65542 | 0.67947 |

Completed-lift context accounted for most of the gain. Third-deadlift ranking improved,
while its calibration error rose from 1.70 to 1.75 percentage points. That subgroup is
the main target for comparing slot-specific calibration. Both variants passed all
171,106 adjacent test load comparisons before and after calibration.

Run `make monotonic` to generate the reference once, then `make attempt-context` to
fit the two extensions. The latter writes `attempt_context_evaluation.json` and
`attempt_context_models.json` to `data/processed/`. The report includes the reference
artifact hash, the validation selection, and calibrated metrics for each lift and slot.
The repeated run reproduced all candidate metrics and the model bundle byte-for-byte.

## Calibration by lift and attempt

Hold the completed-lifts booster fixed and compare one pooled isotonic map with nine
maps, one per lift and attempt number. A slot requires both outcomes to fit its own
map. The pooled map supplies probabilities for the other slots. Calibration is
non-decreasing in the raw score within each slot. [ADR-016](../decisions.md#adr-016-use-pooled-calibration-for-the-general-planner)

Fit on 491,184 attempts from January through June 2024. Compare on 432,000 attempts
from July through December. Select by overall log loss with pooled calibration as
the tie-break, then refit both methods on all 923,184 attempts from 2024 for the test
comparison. The selected model artifact uses the pooled fit. The earlier booster
comparison also used 2024 to select its feature set.

| Metric | Pooled | Per slot |
| --- | ---: | ---: |
| Late-2024 overall log loss | 0.43402 | 0.43428 |
| Late-2024 third-deadlift ECE (pp) | 1.470 | 0.928 |
| 2025–2026 overall log loss | 0.43762 | 0.43759 |
| 2025–2026 overall ECE (pp) | 0.246 | 0.262 |
| 2025–2026 third-deadlift ECE (pp) | 1.746 | 0.787 |
| 2025–2026 increasing load steps | 0 | 0 |

Pooled calibration stays the default under the selection rule. The two test log-loss
scores were close. The per-slot map's lower calibration error on third deadlifts
appeared in both chronological comparisons, giving the podium benchmark a targeted
calibration candidate. Both methods passed all 171,106 adjacent test load comparisons.

Run `make attempt-calibration` after `make attempt-context`. It writes
`attempt_calibration_evaluation.json` and `attempt_calibrated_model.json` to
`data/processed/`. The report records the source model hash, the fit and selection dates,
and metrics by slot. A rerun reproduced both artifacts byte-for-byte.

## Testing bodyweight-aware cold-start openers

Refit the completed-lifts booster with the age-and-bodyweight prior for lifts with no
earlier best. Use the same attempt cohort, tree settings, and pooled isotonic calibration
as the age-only reference. Cold-start opener scoring includes valid opens for lifters
without a prior best, including those who missed every attempt. Use raw 2024 cold-start
opener log loss to select the challenger before interpreting the calibrated test scores.
[Lab Log 03](03-longitudinal-strength-priors.md#bodyweight-and-the-cold-start-prior)

| Metric | Age-only prior | Age and bodyweight prior |
| --- | ---: | ---: |
| 2024 cold-start opener log loss, raw | 0.32549 | 0.32539 |
| 2025–2026 cold-start opener log loss, calibrated | 0.32972 | 0.32996 |
| 2025–2026 cold-start opener AUC, calibrated | 0.65427 | 0.65302 |
| 2025–2026 all-attempt log loss, calibrated | 0.43762 | 0.43732 |
| 2025–2026 increasing load steps | 0 | 0 |

The 2024 selection used 106,952 cold-start openers. The test comparison used 174,860.
The bodyweight fit improved strength MAE by 2.14 kg on test and slightly improved
all-attempt log loss. Calibrated opener log loss rose slightly, and cold-start squat
opener AUC fell from 0.513 to 0.505. The results support better strength estimates
and show where opener probabilities still need work. Both models passed all 171,106
adjacent test load comparisons. [ADR-017](../decisions.md#adr-017-evaluate-cold-start-strength-and-openers-separately)

Run `make cold-bodyweight` after `make attempt-context`. It writes
`cold_start_bodyweight_priors.parquet`, `cold_bodyweight_attempt_model.json`, and
`cold_bodyweight_evaluation.json` to `data/processed/`. The report records source
and artifact hashes, strength metrics, and opener results overall and by lift.
A rerun reproduced all three artifacts byte-for-byte.

## Restricting the comparison to lifts with recorded history

The first planner requires a successful result in the same lift on an earlier meet
date. Match that population when fitting the new baseline and calibration map.
[ADR-018](../decisions.md#adr-018-require-prior-same-lift-history)

Join the strength priors to the same attempt pipeline on meet entry and lift. Build the
meet-day context before filtering rows, then use positive `gap_days` to identify lifts with
an earlier make. This retains 1,139,679 of 1,660,377 valid observed test attempts (68.6%).

Compare the saved completed-lifts booster with its original pooled map and with an
isotonic map fit on that cohort. Also refit the booster on the 2,336,616 training attempts
in the cohort, using the same features and tree settings. Fit the validation maps on
January–June 2024 and score July–December. Refit the maps on all of 2024 to score the
existing 2025–2026 test window. Score all three candidates on the same history-eligible
rows in each window. The source model bundle is `attempt_context_models.json`, SHA-256
`1acc5bac3334e51eaa29de85d99bf80cfac84a771f39ae2d17406a97462c4eef`.

| Booster training | Pooled calibration fit | Late-2024 log loss | Test log loss | Test third-deadlift log loss |
| --- | --- | ---: | ---: | ---: |
| All attempts | All attempts | 0.42324 | 0.42596 | 0.63410 |
| All attempts | Prior same-lift make | 0.42311 | 0.42595 | 0.63449 |
| Prior same-lift make | Prior same-lift make | 0.42284 | 0.42568 | 0.63397 |

The refit modestly improved overall log loss in both windows. Changing the calibration
cohort alone had a small overall effect and increased third-deadlift log loss. A
planner backtest needs the history-eligible baseline and calibration metrics by slot.
These diagnostic scores cover observed weights on the existing data snapshot.

## Using the full recorded competition history

Keep the latest-best prior, the meet-day features, and the LightGBM settings fixed.
Add six inputs from strictly earlier dates for the same lifter and lift. Use the count
of successful dates, the weighted geometric mean and annual log trend of their bests,
and weighted make rates for openers, seconds, and thirds. Use one best per date and
all recorded makes and misses in the first three slots. A result one year older has
half the weight. A single successful date supplies a level and the trend starts with
two dates. [ADR-019](../decisions.md#adr-019-include-earlier-meets-in-the-attempt-model)

Train both models on the same 2,336,616 attempts through 2023 and fit pooled
isotonic maps on the same 603,933 attempts in 2024. Select by raw 2024 log loss.
Score both calibrated models on 1,139,679 attempts from 2025–2026, representing
68.6% of valid attempts in that window. The latest-best comparison reproduces the
earlier diagnostic refit's overall test log loss.

| Metric | Latest best | Full history |
| --- | ---: | ---: |
| 2024 raw log loss | 0.42668 | 0.42424 |
| Test calibrated log loss | 0.42568 | 0.42294 |
| Test ROC AUC | 0.77966 | 0.78393 |
| Test ECE (pp) | 0.226 | 0.234 |
| Test log loss, one prior best | 0.44755 | 0.44597 |
| Test log loss, multiple prior bests | 0.41773 | 0.41457 |
| Test third-deadlift log loss | 0.63397 | 0.62971 |
| Test third-deadlift ROC AUC | 0.67243 | 0.68047 |
| Test third-deadlift ECE (pp) | 1.836 | 1.581 |
| Test increasing load steps | 0 | 0 |

Test log loss fell by 0.64%. The gain was larger for lifters with multiple earlier
bests. Pooled calibration error rose slightly, while third-deadlift calibration error
fell. Both models passed all 171,256 adjacent standard-load comparisons on the test
cohort before and after calibration. The results measure probability forecasts at
historically chosen weights.

Run `make attempt-longitudinal` to rebuild the priors and write
`longitudinal_attempt_models.json` and `longitudinal_attempt_evaluation.json`
under `data/processed/`. The report records the input and model hashes, eligibility
counts by split, model settings, and calibrated scores by lift, slot, and history size.
A second run reproduced both artifacts byte-for-byte.

## Auditing load response at fixed attempt states

Separate calibration at recorded weights from sensitivity to changing the weight
within an attempt state. Score the history-eligible attempts in each lift and slot by
jump percentage and by load divided by the strength prior. Report the signed gap
between mean prediction and make rate. The 2024 scores describe the calibration
period and the 2025–2026 scores measure the later period.

Third-deadlift jumps above 10% were the clearest high-jump discrepancy. The full-history
model overpredicted success by 8.46 percentage points across 1,933 such attempts in
2024 and by 8.03 points across 4,358 in 2025–2026. It also overpredicted on increases
up to 2.5% by 5.78 points in 2025–2026, and underpredicted on 2.5–5% increases by
0.49 points. These comparisons measure different lifters' chosen attempts. The effect
of an extra 5 kg at a fixed state remains a model assumption.

Use the same standard-load grid for the calibrated LightGBM and structural models.
Compare a third curve that starts at the LightGBM probability for a fixed anchor
and applies the change in structural raw log odds from the anchor to each candidate.
Anchor openers at 90% of the strength prior and later attempts at the previous load
plus 2.5 kg after a make or at the previous load after a miss. These anchors are
reference points for comparing curves.

| 2025–2026 | LightGBM | Structural | Anchored structural |
| --- | ---: | ---: | ---: |
| Observed log loss | 0.42294 | 0.48702 | 0.42847 |
| Mean probability drop over +5 kg, squat opener (pp) | 0.65 | 1.70 | 1.27 |
| Mean probability drop over +5 kg, deadlift opener (pp) | 0.49 | 1.15 | 0.49 |
| Mean probability drop over +5 kg, third deadlift (pp) | 2.74 | 1.96 | 2.76 |

The structural curve dropped more on openers and less on third deadlifts. Openers
have no earlier attempts in the same lift and still reflect preparation and
self-selection.
The anchored structural curve had higher observed log loss in both periods and
underpredicted deadlift openers above 115% of the prior by 19.03 points on test.
Keep LightGBM as the main probability model and use the anchored curve to test how
recommendations respond to a different load response.

Run `make load-response` with the longitudinal and structural bundles available.
The report `load_response_evaluation.json` records both model hashes, bin counts,
signed calibration gaps, and the distributions of predicted drops by lift and slot.
A second run reproduced the report byte-for-byte.

## Comparing LightGBM capacity

Use the saved full-history model as the reference and fit two candidates with the
same features, 2,336,616 training attempts, monotone constraints, learning rate,
and pooled 2024 calibration. Compare fixed capacities of 150 and 300 trees and
leaf caps of 31 and 63. Select by raw 2024 log loss before inspecting results at
the 1,139,679 observed 2025–2026 loads.

| Trees / leaf cap | 2024 raw log loss | Test log loss | Test AUC | Test third-deadlift log loss | Single model JSON (MB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 150 / 31 | 0.42424 | 0.42294 | 0.78393 | 0.62971 | 0.56 |
| 300 / 31 | 0.42370 | 0.42233 | 0.78475 | 0.62869 | 1.10 |
| 300 / 63 | 0.42346 | 0.42212 | 0.78503 | 0.62824 | 2.16 |

The selected 300-tree, 63-leaf candidate reduced overall test log loss by 0.20%
relative to the reference. The 31-leaf candidate gave about three quarters of the
gain at about half the selected candidate's uncompressed size. Each model passed
171,256 test standard-load comparisons before and after calibration.

On the 4,358 test third deadlifts with jumps above 10%, the overprediction was
8.03 percentage points at 150 trees, 8.10 points at 300 trees with a 31-leaf cap,
and 8.02 points at 300 trees with a 63-leaf cap. Score the same subgroup with each
saved model using the audit's history eligibility and observed jump definition.
Across the same 15,202 fixed-state third-deadlift load pairs, the predicted mean
drop over +5 kg increased from 2.74 to 3.01 to 3.18 percentage points.
Use the larger model for the offline replay and retain the structural curve for
sensitivity checks. [ADR-020](../decisions.md#adr-020-benchmark-the-planner-with-load-response-sensitivity)

Run `make attempt-capacity` after `make attempt-longitudinal` to generate
`attempt_capacity_models.json` and `attempt_capacity_evaluation.json`.
A second run reproduced both artifacts byte-for-byte.
