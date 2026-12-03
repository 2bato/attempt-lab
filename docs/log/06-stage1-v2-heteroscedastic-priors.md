# 06 — Stage 1 v2: Learned Heteroscedastic Log-Scale Priors

Replacing Stage 1's closed-form raw-kilogram heuristic with a learned distributional model in log-strength (`StrengthV2Model`) cut overall 2025–2026 competition-best MAE from `13.69 kg` to **`11.96 kg`** (`-12.6%`), lowered Gaussian NLL from `4.366` to **`4.039`** (`CRPS 10.33 → 8.72 kg`), and scaled interval width naturally across bodyweights and strength quartiles.

Feeding those out-of-fold Stage 1 v2 priors, `-1`-constrained `weight_over_career_pr`, and `2023`-early-stopped regularization into Stage 2 lowered 2025–2026 attempt log loss from `0.41846` to **`0.41758`** and pushed ROC AUC past `0.79` (**`0.79103`**) with **0 / 171,256** monotonicity violations ([ADR-022](../decisions.md#adr-022-adopt-stage-1-v2-heteroscedastic-priors-and-tuned-stage-2)).

![Stage 1 v2: Learned Heteroscedastic Log-Scale Strength Priors](../figures/06_stage1_v2_heteroscedastic_priors.png)

## Stage 1 v2 Architecture

Stage 1 v1 (`strength.py`) anchored returning lifters solely to `last_best_kg` (adjusted only for heavier weigh-ins) and computed `gap_sd_kg` in **raw kilograms**, assigning nearly the same ~15.8 kg spread to a 60 kg lifter and a 120 kg lifter.

Stage 1 v2 (`strength_v2.py`) models $\log(\text{best}_\ell)$ relative to the Stage 1 v1 anchor using `35` strictly causal features (same-lift trajectory including `career_pr_kg`, `history_log_volatility`, `history_log_best_slope`, `last_meet_bombed_lift`, `meets_last_365d`; cross-lift prior bests and `prior_total_kg`; plus `BodyweightKg`, `bodyweight_ratio`, `age_at_meet`, `Sex`, `is_ipf_affiliate`, and `40`-federation vocabulary):

1. **5-fold lifter-grouped OOF cross-fitting (`<= 2023`):** Deterministic CRC32 assignment by `Name` ensures no lifter spans train and out-of-fold validation. Mean boosters (`num_leaves=63`, `300` rounds) predict log-residuals $\hat{\delta}$, and Gamma MLE variance boosters (`objective="gamma"`, `num_leaves=31`, `200` rounds) predict heteroscedastic log-variance from OOF squared residuals.
2. **2024 scalar temperature calibration (`tau = 1.0047`):** Fitted on 2024 observed bests minimizing Gaussian NLL — confirming the OOF Gamma variance model was already well-calibrated (`tau ≈ 1.00`).
3. **Zero Stage 2 leakage:** `strength_priors_v2.parquet` exports **OOF predictions** for all `<= 2023` training rows and final model predictions for `2024` validation and `2025–2026` test.

## Stage 1 Held-Out Results (2025–2026, `551,560` Bests)

| Cohort | Bests | v1 MAE (kg) | v2 MAE (kg) | v1 NLL | v2 NLL | v1 CRPS (kg) | v2 CRPS (kg) | v1 → v2 80% cov |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Overall | 551,560 | 13.69 | **11.96** | 4.366 | **4.039** | 10.33 | **8.72** | 89.5% → 85.8% |
| Cold start | 171,985 | 22.84 | **20.73** | 4.773 | **4.644** | 16.51 | **14.77** | 85.7% → **81.2%** |
| Return ≤ 1 yr | 306,696 | 8.54 | **7.28** | 4.124 | **3.696** | 6.78 | **5.45** | 91.6% → 87.9% |
| Return > 1 yr | 72,879 | 13.75 | **10.97** | 4.423 | **4.059** | 10.67 | **8.16** | 89.7% → 87.6% |

Log-Normal NLL (evaluated with exact $-\log(\text{best}_\ell)$ Jacobian) likewise fell overall from `4.549` to **`4.228`**, and mean predictive SD tightened from `21.2 kg` to **`16.7 kg`**.

### Heteroscedastic Calibration Across Strength Quartiles (Returning Lifters)

Grouping returning lifters by pre-meet `last_best_kg` quartile within each lift shows why raw-kg SD failed lighter lifters:

| Strength Quartile | v1 mean SD (kg) | v2 mean SD (kg) | v1 80% cov | v2 80% cov | v1 Gaussian NLL | v2 Gaussian NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q1 (lightest 25%) | 15.8 | **8.9** | 93.8% | **85.6%** | 4.265 | **3.433** |
| Q2 | 15.8 | **11.0** | 91.3% | **87.6%** | 4.021 | **3.658** |
| Q3 | 15.9 | **13.4** | 90.2% | **88.7%** | 4.097 | **3.881** |
| Q4 (strongest 25%) | 15.8 | **15.1** | 89.7% | **89.6%** | 4.338 | **4.095** |

### Case Study (`Qiming Fan` Deadlift Trajectory)
- **Aug 2021** (returning after 588 days while gaining `87.5 → 99.1 kg`): Stage 1 v2 moved the prior up from `190 kg` to **`223.3 ± 23.2 kg`** (actual `225.0 kg`).
- **Dec 2025** (1,035-day layoff + drop to `82.4 kg`): uncertainty widened appropriately to **`250.0 ± 30.5 kg`** (`295.0 kg` actual).
- **Mar 2026** (90 days later): tightened immediately to **`293.7 ± 17.7 kg`** (`295.0 kg` actual).

## Downstream Stage 2 Evaluation (History-Eligible Cohort, `1,139,679` Test Attempts)

Replacing Stage 1 v1 (`strength_mean_kg`, `strength_sd_kg`) with Stage 1 v2's OOF/val/test priors, adding `-1`-constrained `weight_over_career_pr` and `8` pre-meet context features, and tuning regularization (`lr=0.03`, `feature_fraction=0.8`, `lambda_l2=5.0`, early-stopped on `2023` at `988` trees — keeping `2024` strictly untouched for calibration & selection):

| Model | Size (MB) | Trees | 2024 raw LL | Test LL | Test Brier | Test ECE | Test AUC | DL3 AUC | DL3 >10% bias | Increasing steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v2_s1_v1` (`ADR-021` ref) | 2.12 | 300 | 0.41916 | 0.41846 | 0.13309 | 0.226 pp | 0.78978 | 0.69281 | -0.03 pp | 0 / 171,256 |
| `v2_s1_v2_fixed` | 2.12 | 300 | 0.41834 | 0.41797 | 0.13292 | **0.163 pp** | 0.79048 | 0.69372 | +0.70 pp | 0 / 171,256 |
| **`v2_s1_v2_tuned` (selected)** | 6.83 | 988 | **0.41788** | **0.41758** | **0.13278** | 0.199 pp | **0.79103** | **0.69505** | +0.24 pp | 0 / 171,256 |

With per-slot 2024 calibration on `v2_s1_v2_tuned`, third-deadlift ECE dropped from `0.786 pp` to **`0.533 pp`** (`DL3 >10%` bias `-0.19 pp`). Notice also that `v2_s1_v2_fixed` captures roughly half the log-loss gain (`0.41846 → 0.41797`, lowest overall ECE `0.163 pp`) in the same `2.12 MB` footprint if browser bundle size matters for `andrew.fan`.

## Reproduction

Run `make strength-v2`, `make strength-v2-figure`, and `make attempt-s1v2` after `make etl` and `make strength`.

- Stage 1 v2 outputs: `strength_priors_v2.parquet` (`0960e8b5...`), `strength_v2_model.json`, `strength_v2_evaluation.json`.
- Stage 2 integration outputs: `attempt_s1v2_models.json` (`efdce9ec...`), `attempt_s1v2_evaluation.json`.

## Earlier attempts relative to the strength prior

The tuned model overpredicted third deadlifts with a positive jump of at most 2.5%
by 5.72 percentage points on test. The error depended on the second attempt result.
It overpredicted by about 7.5 points after a make (12,464 attempts) and
underpredicted by about 7.5 points after a miss (1,680 attempts). Separate
isotonic maps for third deadlifts after a make and after a miss barely changed
small-jump bias and slightly raised third-deadlift log loss in both chronological
comparisons. For that diagnostic, compare against a single third-deadlift map
using January–June 2024 fits on July–December 2024, then use all 2024 for the
2025–2026 comparison.

Give the booster the previous attempt and opener weights as ratios to the pre-meet
strength mean and as deviations in prior standard deviations. Also express the
candidate jump in prior standard deviations. The earlier-attempt features stay
fixed as the candidate load changes. The standardized jump is recomputed for each
weight and receives a decreasing constraint. Missing earlier weights produce
missing inputs.

Hold the Stage 1 v2 inputs, training rows, and tuned 988-tree configuration fixed.
Fit pooled and per-slot maps on 2024 and compare the models on raw 2024 log loss.
To check small jumps within 2024, fit a pooled map on January–June and score the
July–December target subgroup. Stage 1's prior scale still uses the established
2024 calibration. The 2025–2026 comparison reuses the existing model benchmark.

| Metric | Tuned reference | Strength-relative attempts |
| --- | ---: | ---: |
| 2024 raw log loss | 0.41788 | 0.41731 |
| 2025–2026 pooled log loss | 0.41758 | 0.41710 |
| 2025–2026 pooled ROC AUC | 0.79103 | 0.79179 |
| 2025–2026 third-deadlift log loss | 0.62054 | 0.62036 |
| Late-2024 small-jump log loss, early-2024 pooled map | 0.68189 | 0.67833 |
| Late-2024 small-jump overprediction (pp), early-2024 pooled map | 6.14 | 5.29 |
| 2025–2026 small-jump overprediction (pp), pooled | 5.72 | 4.89 |
| 2025–2026 small-jump overprediction (pp), per-slot | 4.90 | 4.01 |
| 2025–2026 increasing standard-load steps | 0 | 0 |

The new features won on raw 2024 log loss. Overall pooled log loss fell 0.11%
on the same 1,139,679 test attempts. Small-jump overprediction fell in both
windows and remains material. Within the test small-jump group, pooled bias
after a make moved from +7.50 to +6.45 percentage points and bias after a
miss moved from −7.49 to −6.68 points. The challenger passed all 171,256 test load
comparisons with raw, pooled, and per-slot probabilities.

Run `make attempt-effort` after `make attempt-s1v2`. It writes
`attempt_effort_evaluation.json` and `attempt_effort_models.json` with both
models, the source hashes, and the selection result.
[ADR-023](../decisions.md#adr-023-include-strength-relative-earlier-attempts)

## Difficulty-adjusted attempt history

Raw historical make rates combine execution with weight selection. Give each
scorable past attempt an expected make rate based on its lift, attempt number,
previous outcome, and load divided by the latest earlier meet best. Use load
ratio cut points of 0.80, 0.90, 0.95, 1.00, 1.05, 1.10, and 1.20. Smooth each
cell toward its lift, slot, and previous-outcome average using 40 pseudo-attempts.

Fit the expected rates with results from strictly earlier dates, freezing the
population tables after 2023. Attempts without an earlier same-lift best, or
without earlier population evidence for the slot, supply no residual. Within
each lifter and lift, summarize actual minus expected makes overall and separately
by attempt number. Use a one-year half-life and shrink each estimate toward zero
with ten effective neutral attempts at the prediction date. The state uses only
earlier dates. Personal history can still update from earlier 2024–2026 meets.

Keep the latest benchmark's feature set, 988-tree training settings, historical
rows, and calibration procedure and add the four adjusted history features.
Select by raw 2024 log loss. For small third-deadlift jumps, use a pooled map fit
on January–June 2024 to score July–December, then use the same 2025–2026
benchmark for both candidates. Audit small jumps after a make and after a miss
separately.

| Metric | Strength-relative reference | Difficulty-adjusted history |
| --- | ---: | ---: |
| 2024 raw log loss | 0.417307 | 0.417233 |
| 2025–2026 raw log loss | 0.416987 | 0.416997 |
| 2025–2026 pooled log loss | 0.417102 | 0.417007 |
| 2025–2026 pooled third-deadlift log loss | 0.62036 | 0.61963 |
| Late-2024 small-jump bias after a make (pp) | +6.43 | +6.27 |
| Late-2024 small-jump bias after a miss (pp) | −5.01 | −5.24 |
| 2025–2026 pooled small-jump bias after a make (pp) | +6.45 | +6.27 |
| 2025–2026 pooled small-jump bias after a miss (pp) | −6.68 | −6.76 |
| 2025–2026 pooled small-jump log loss | 0.67834 | 0.67857 |

The adjusted features won the raw 2024 selection by 0.000074. On the same
1,139,679 test attempts, their pooled log loss improved by 0.000095 and their raw
log loss was nearly identical. Nonzero adjusted history features were available
on 838,000 test attempts. After a make, small-jump overprediction fell slightly.
After a miss, underprediction increased in both evaluation windows. Retain the
strength-relative model as the working reference and keep the challenger for a fresh
comparison. Both models passed all 171,256 test load comparisons in raw, pooled,
and per-slot scoring.

With later rows removed, the expected make rates reproduced exactly for all
1,820,144 scored observations through 2022. Run `make attempt-reliability` after
`make attempt-effort` to generate `attempt_reliability_models.json` and
`attempt_reliability_evaluation.json`.

## A smooth logistic curve for each attempt state

Compare the working strength-relative model with a challenger that has an explicit
load-response curve. Express candidate load in pre-meet prior standard deviations
as `z = (weight_kg - strength_mean_kg) / strength_sd_kg`. The challenger uses log odds
`state_score + group_intercept - group_slope * z`. The group uses lift, attempt
number, and the previous result, with a shared lift-and-slot fallback for unseen
results. Fit positive slopes and shrink group parameters toward the broader group
with a quadratic penalty of 32.

Fit initial group curves on the training period. Train a 300-tree, 31-leaf-cap
LightGBM to predict a log-odds correction using the reference model's fixed state
features. Use the initial curve as the per-row training offset. Refit the group
curves with the learned correction held fixed. Candidate weight enters through
the explicit curve. A positive affine recalibration of log odds fit on 2024
preserves its smooth decreasing shape.

Fit a constrained LightGBM control at the same 300-tree, 31-leaf budget,
learning rate, feature sampling fraction, and regularization. This control uses
the reference's dynamic load features and pooled isotonic calibration. The
raw score comparison precedes the Stage 2 calibration.

Use the same history-eligible dates, lift priors, and observed attempts for all
three models. Compare raw 2024 log loss for selection and scores in the existing
2025–2026 benchmark. Score small third-deadlift jumps after makes and misses
separately. Measure the predicted drop for an additional 5 kg on the same
fixed-state grids. The curves describe model sensitivity at alternative loads.

| Metric | Strength-relative reference | Compact LightGBM | Smooth curve |
| --- | ---: | ---: | ---: |
| Trees / leaf cap | 988 / 63 | 300 / 31 | 300 / 31 |
| Calibration-inclusive model JSON (MB) | 7.12 | 1.13 | 1.12 |
| 2024 raw log loss | 0.41731 | 0.41919 | 0.41999 |
| 2025–2026 raw log loss | 0.41699 | 0.41864 | 0.41956 |
| 2025–2026 pooled log loss | 0.41710 | 0.41864 | 0.41949 |
| 2025–2026 pooled ECE (pp) | 0.203 | 0.235 | 0.113 |
| 2025–2026 third-deadlift log loss | 0.62036 | 0.62218 | 0.62448 |
| 2025–2026 small third-deadlift jump log loss | 0.67834 | 0.67878 | 0.68168 |
| Small-jump bias after a make (pp) | +6.45 | +6.54 | +7.08 |
| Small-jump bias after a miss (pp) | −6.68 | −6.73 | −7.99 |
| Mean predicted drop for +5 kg on third deadlift (pp) | 8.07 | 7.20 | 3.42 |
| Increasing steps / standard-load comparisons | 0 / 171,256 | 0 / 171,256 | 0 / 171,256 |

All three score the same 1,139,679 test attempts. The compact control improved
on the smooth model's raw and calibrated log loss at a comparable artifact size.
The smooth model improved pooled calibration error and had higher error on third
deadlifts and small jumps. Its 3.42-point drop per 5 kg is an average prediction
over the same 15,202 third-deadlift load pairs. Historical choices directly assess
forecasts at recorded loads. Retain the strength-relative reference and use the
smooth model as a sensitivity comparison.

Run `make smooth-response` after `make attempt-effort` to write
`smooth_response_models.json` and `smooth_response_evaluation.json`. The smooth
model payload and its metrics reproduced exactly when the run included the
capacity-matched control.

## Shared readiness, monotone splines, and historical weight choice

### Shared meet-day readiness

Use a single meet-day log-odds adjustment shared across squat, bench, and deadlift.
Start with a zero-centered Normal prior with standard deviation 0.65 and update
nine quadrature weights after each scorable result. The likelihood uses the earlier
attempt's chronological expected make rate from the difficulty-adjusted history
experiment. It clips the rate to 0.001–0.999 and adds the hypothesized readiness
adjustment in log odds. The current attempt sees only evidence strictly before it in
squat, bench, deadlift order. Add the posterior mean and spread to the 988-tree
reference, with its training rows, other features, and settings held fixed.

### Monotone spline

Keep the compact smooth model's state inputs, 300-tree budget, and calibration.
Replace the single slope in prior standard deviations with three nonnegative
slopes for lighter, middle, and heavier loads. Use smooth transitions at the
prior mean and one prior standard deviation above it, with width 0.25 standard
deviations. The derivative is a nonpositive weighted sum of the three slopes, so
the shape can bend while make probability remains non-increasing.

### Historical weight choice

Train a 150-round multiclass LightGBM to predict the observed jump band on a later
attempt with a known previous result. Use the same load-independent state as the
spline. The classes are repeat, positive jump up to 2.5%, 2.5–5%, 5–10%, and over
10%. The frequency control uses training counts grouped by lift, slot, and previous
result with one pseudo-count per class. Both distributions exclude repeats after
makes. Compare multiclass log loss on later meets and measure the model disagreement
about a 5 kg increase when either candidate's jump band has at
most 5% estimated selection probability. The grid uses standard loads and observed
choice scoring retains the recorded load precision.

### Make-probability results

| Model | 2024 raw log loss | 2025–2026 pooled log loss | Small third-deadlift jump log loss | Mean third-deadlift drop for +5 kg (pp) |
| --- | ---: | ---: | ---: | ---: |
| Strength-relative reference | 0.417307 | 0.417102 | 0.67834 | 8.07 |
| Shared readiness | 0.417241 | 0.417023 | 0.67813 | 8.06 |
| Compact LightGBM | 0.419191 | 0.418642 | 0.67878 | 7.20 |
| Single-slope logistic curve | 0.419987 | 0.419493 | 0.68168 | 3.42 |
| Monotone spline | 0.419863 | 0.419326 | 0.68221 | 3.53 |

All five models score the same 1,139,679 test attempts. Readiness won the raw
2024 selection and reduced pooled test log loss by 0.000078. Its raw test log
loss was effectively tied with the reference (0.417002 versus 0.416987).
For small third-deadlift jumps, the pooled bias after a make fell from +6.45
to +6.18 percentage points and bias after a miss moved from −6.68 to −7.05
points. Keep the strength-relative model as the working make-probability baseline
and the readiness model for a fresh comparison.

The spline improved overall log loss relative to the single-slope model and
lagged the compact LightGBM at the same tree budget. Both smooth models showed
substantially shallower fixed-state curves. All models passed the 171,256 test
standard-load comparisons before and after calibration.

### Choice-support results

| 2025–2026 choice metric | Frequency control | Context model |
| --- | ---: | ---: |
| Jump-band log loss | 0.98979 | 0.80555 |
| Top-band accuracy | 59.31% | 65.11% |
| Third-deadlift jump-band log loss | 1.09237 | 0.94553 |

The test includes 756,370 later attempts with known previous loads and outcomes.
For third deadlifts, the model estimated a mean selection rate of 1.52% among
the legal state-band pairs it scored at 5% or below. Those bands were selected
1.68% of the time. Of the 15,202 fixed-state third-deadlift load pairs separated
by 5 kg, 4,226 had at least one candidate in a band estimated at 5% or below.
The reference and spline predictions for the 5 kg drop differed by 8.17 points
on average in those pairs, compared with 4.78 points in the other pairs.
Retain choice probabilities as a measure of historical support at the band level.
The curve disagreement describes sensitivity at candidate weights.

Run `make model-alternatives` after `make smooth-response`. It writes
`model_alternatives_models.json` and `model_alternatives_evaluation.json`.

## Separate training-weight and blend experiments

Use the saved strength-relative booster as the common reference. Run each
comparison independently on the same history-eligible cohort. Both refits use
the same features, 988-tree settings, and training dates as the reference.
Normalize training weights to mean one. Calibrate each model on the unweighted
2024 cohort.

- **Small jumps.** Assign 2× relative weight to a third deadlift with an increase
  greater than zero and up to 2.5% and a known previous result. Leave other
  attempts at equal relative weight. Report small-jump scores and calibration
  after makes and misses separately.
- **Recency.** Give training attempts exponential decay with a five-year
  half-life measured backward from the end of 2023. Compare the same fitted
  models in July–December 2024, 2025, and 2026.
- **Blend.** Average the existing reference and shared-readiness probabilities
  with fixed weights of 0.5. Fit no new booster. Each member uses its own
  unweighted pooled calibration map. For the July–December 2024 check, fit the
  Stage 2 maps on January–June. Average raw probabilities to compare before
  Stage 2 calibration.

Report each fit and its fixed-state load checks separately. Stage 1 priors use
the existing 2024 scale calibration. The 2025–2026 comparison uses the already
examined benchmark.

### Small-jump training weights

The 2× weighting reduced pooled small-jump log loss from 0.67834 to 0.67592
on the 14,144 observed test attempts in that group. The pooled whole-cohort
log loss moved from 0.417102 to 0.417081. The 2024 raw comparison moved from
0.417307 to 0.417273.

| 2025–2026 small third-deadlift jump | Equal weights | 2× target weight |
| --- | ---: | ---: |
| After-make signed bias (pp) | +6.45 | +5.52 |
| After-miss signed bias (pp) | −6.68 | −5.91 |
| After-make log loss | 0.68025 | 0.67744 |
| After-miss log loss | 0.66417 | 0.66469 |

Absolute bias fell in both previous-result groups in late 2024 and in both
test years. The test improvement in small-jump log loss came from the
after-make group. Keep the weighted model as a candidate for fresh small-jump
validation.

### Recency training weights

| Pooled log loss | Equal weights | Five-year half-life |
| --- | ---: | ---: |
| Late 2024 | 0.413606 | 0.413661 |
| 2025 | 0.414741 | 0.414593 |
| 2026 | 0.419890 | 0.419784 |
| 2025–2026 | 0.417102 | 0.416973 |

Raw full-year 2024 log loss improved from 0.417307 to 0.417227. With the
early-2024 calibration map, pooled late-2024 log loss rose slightly. The
weighted fit improved both test years. Its effective sample size was
2.08 million from 2.34 million training rows. Small-jump log loss rose from
0.67834 to 0.67887, while after-miss underprediction fell from 6.68 to
6.28 percentage points.

### Fixed reference/readiness blend

The equal blend reduced pooled test log loss from 0.417102 to 0.416857.
Both raw and calibrated log loss improved in late 2024, 2025, and 2026.
Small-jump pooled log loss fell from 0.67834 to 0.67785. After a make, signed
bias fell from +6.45 to +6.31 percentage points. After a miss, bias moved
from −6.68 to −6.86 points and log loss rose from 0.66417 to 0.66464.
Compare the gain on fresh meets before adopting the two-model inference cost.

All three experiments passed the 171,256 test standard-load comparisons before and
after calibration. Retain the common reference. The blend had the lowest overall
log loss on the reused test window, and targeted weighting had the lowest
small-jump log loss and the smallest absolute bias in both previous-result groups.
The [fresh chronological holdout](07-fresh-attempt-holdout.md) records the frozen
comparison and cutoff for both candidates.

Run `make attempt-small-jump`, `make attempt-recency`, and `make attempt-blend`
independently. Each writes its own `training_*_evaluation.json` and
`training_*_models.json`, with the source artifact and experiment settings recorded.
