# 03 — Longitudinal Strength Priors

The original backtest and first weigh-in comparison use the guest-excluding cohort
through commit `4c3e520`. The later comparisons use the rebuilt cohort with guests.
[ADR-009](../decisions.md#adr-009-include-guests-in-performance-data)

For test lifters returning after more than a year, allowing uncertainty to grow with the
gap improved Gaussian negative log likelihood from 4.738 to 4.492. The nominal 80%
intervals then covered 86.4% of observed bests, up from 76.2% with fixed uncertainty.

## What the priors predict

The target is the heaviest success among a lift's first three attempts, at the recorded
precision. We score lifts with a valid best. The test split contains 544,088 observed
bests, 6,622 lifts where every recorded attempt was missed, and 1,479 lifts without a
taken attempt. The latter two groups receive priors and are counted independently of the
scored results. The scores measure predictions of competition bests. Estimating latent
capacity also requires accounting for attempt choices and execution. [ADR-007](../decisions.md#adr-007-benchmark-strength-priors-against-competition-bests)

For a returning lifter, both models center the prior on the best from the latest
successful date for that lift. The fixed model uses the root mean squared training error
per lift. The gap-aware model regresses squared error on gap years per lift and requires
variance to stay flat or rise with time away. With no prior best, both models estimate
the mean and variance from earlier first observed bests by sex and lift. Sparse groups
fall back to all lifters for that lift and then to a broad starting distribution.

Same-day results never enter each other's priors. Training rows use expanding pooled
statistics from earlier training dates. Validation and test use statistics fit through
2023. A lifter's own history still updates as earlier meets become available.

## Held-out backtest

NLL is Gaussian negative log likelihood. CRPS measures distribution error in kilograms.
Lower values are better for both. The point predictions are identical, so the difference
comes from how each model sets uncertainty.

| Cohort | Scored bests | NLL fixed | NLL gap-aware | CRPS fixed | CRPS gap-aware |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2024 validation | 303,472 | 4.493 | 4.496 | 11.80 | 11.70 |
| 2025–2026 test | 544,088 | 4.454 | 4.438 | 11.56 | 11.46 |
| 2025–2026 test, returning after >365 days | 73,204 | 4.738 | 4.492 | 11.60 | 11.56 |

| Test cohort | Scored bests | MAE (kg) | 80% coverage fixed | 80% coverage gap-aware |
| --- | ---: | ---: | ---: | ---: |
| No prior best | 171,062 | 26.53 | 79.4% | 79.4% |
| Returning within 365 days | 299,822 | 9.19 | 91.8% | 89.8% |
| Returning after >365 days | 73,204 | 15.32 | 76.2% | 86.4% |

The gap-aware model gives more uncertainty to long layoffs and improves their NLL on
both splits. Coverage remains above nominal for both returning test cohorts under that
model. Overall validation NLL rose slightly even as CRPS fell. Keep both models in the
benchmark while improving the point estimate and testing which prior works better for
predicting attempt outcomes.

## Case study

![Qiming Fan's recorded bests, pre-meet strength estimates, and 80% prediction intervals](../figures/04_longitudinal_strength_priors.png)

Before Qiming Fan's December 2025 return after 1,035 days, the deadlift prior had a mean
of 270 kg and a gap-aware standard deviation of 29.3 kg. After he pulled 295 kg, the
next meet was 90 days later. The prior moved to 295 kg with a standard deviation of
16.1 kg. The chart also shows a limit of carrying forward the last result. In August
2021 his squat improved by 77.5 kg, beyond the model's 80% interval.

## Reproduction

Run `make strength` after `make etl`. It writes `strength_prior_evaluation.json` and
`strength_priors.parquet` under `data/processed/`. The Parquet contains one row per
`(meet_entry_id, lift)` and can join onto the Stage 2 attempt features. Run
`make strength-figure` to recreate the chart from the same meet and prior tables.

This run used the snapshot from [Lab Log 01](01-openpowerlifting-data-audit.md). Its meet
Parquet had SHA-256 `f6c5953f9e4121159682519ac020f479d7da61fb2f8af022f15cefae7f92ee28`.
Repeating the run in the same environment produced a byte-identical report and prior table.

## Follow-up on weigh-in changes

The bodyweight-aware variant starts with the last best and scales it by
`(current weigh-in / weigh-in at the last best) ** exponent`. For each lift, we pool pairs
from the same lifter and regress log changes in best on log changes in bodyweight. On
the held-out splits, these exponents were 0.657 for squat,
0.651 for bench, and 0.430 for deadlift. The scaling is anchored at the last best when
bodyweight is unchanged. It models a predictive association across meets, where training,
age, and time away may also affect strength. [ADR-008](../decisions.md#adr-008-use-weigh-in-changes-as-optional-strength-context)

The fits use earlier training dates and stop updating after 2023. The same bodyweight
ratio range, 0.80–1.25, limits fitting and use of the adjustment to avoid extrapolating
large changes. A missing weigh-in, missing previous best, or out-of-range ratio falls
back to the original estimate. Both variants use the gap-aware standard deviation.

| Cohort | Scored bests | MAE without adjustment (kg) | MAE with adjustment (kg) |
| --- | ---: | ---: | ---: |
| 2024 validation | 303,472 | 15.83 | 15.37 |
| 2025–2026 test | 544,088 | 15.47 | 15.05 |
| Test, weighed in at least 2.5% lighter within the fitted range | 45,550 | 10.60 | 11.26 |
| Test, weighed in at least 2.5% heavier within the fitted range | 87,739 | 13.74 | 10.96 |
| Test, within 2.5% of prior weigh-in | 235,593 | 8.52 | 8.47 |

In December 2025, Qiming Fan weighed in at 82.40 kg after a previous meet at 90.99 kg.
The adjustment lowered the deadlift estimate from 270.0 to 258.7 kg. The observed best
was 295.0 kg. Test coverage of the nominal 80% intervals rose from 86.1% to 87.3% with
the same interval widths. The overall gain in point accuracy came predominantly from
heavier weigh-ins. Testing separate adjustments for lighter and heavier weigh-ins is
the next step before choosing which prior to use in the attempt model.

`make strength` produces protocol v2 of `strength_prior_evaluation.json`, including the
frozen exponents and bodyweight cohorts. The Parquet adds `bodyweight_ratio` and
`bodyweight_mean_kg` alongside the original prior columns. The repeat run produced
byte-identical outputs.

## Selecting an adjustment by weigh-in direction

The new candidate estimates one slope for lighter weigh-ins and one for heavier weigh-ins
for each lift. The slopes use training pairs through 2023 and the same ratio range of
0.80–1.25. The prior remains anchored to the previous best when the ratio is 1. All
candidates use the same gap-dependent uncertainty.

We chose by mean absolute error (MAE) in 2024 among the original prior, the shared
bodyweight adjustment, and the separate slopes. Every eligible nonzero change counts in
this comparison. Ties prefer the original prior and then the shared adjustment.

| 2024 weigh-in | Scored bests | Original MAE (kg) | Shared MAE (kg) | Separate slopes MAE (kg) | Choice |
| --- | ---: | ---: | ---: | ---: | --- |
| Lighter | 73,490 | 9.01 | 9.48 | 9.31 | Original prior |
| Heavier | 121,858 | 11.07 | 9.63 | 9.49 | Separate adjustment |

With those choices fixed, we scored 2025–2026. Unknown, unchanged, and out-of-range
weigh-ins use the original prior. The table includes subsets of the pooled test results.

| Test cohort | Scored bests | Original MAE (kg) | Shared MAE (kg) | Selected policy MAE (kg) |
| --- | ---: | ---: | ---: | ---: |
| All observed bests | 551,560 | 15.41 | 15.00 | 14.85 |
| Lighter | 146,932 | 9.02 | 9.42 | 9.02 |
| Heavier | 222,531 | 10.71 | 9.43 | 9.32 |
| Lighter after more than 365 days | 24,817 | 12.32 | 12.66 | 12.32 |
| Heavier after more than 365 days | 44,846 | 15.41 | 13.12 | 12.90 |

The weigh-in comparison used measured bodyweight and lift history. It excluded age, age
class, entered division, and weight class. A performance listed under both Junior and
Open contributes one outcome per lift. [Deduplication decision](../decisions.md#adr-003-deduplicate-multi-division-entries-to-physical-performances)

Protocol v3 added selection metadata and a long-layoff breakdown to `make strength`.
The prior table added `directional_mean_kg`. All candidate estimates in that table use only
earlier training data for fitting. The 2024-selected policy is scored in the test report.
The guest-inclusive meet Parquet had SHA-256
`c4281e931d89e2920fd8f88e75a7f7854b9eb22068f95ac8a3632a93f75528bb`. A repeat run produced
byte-identical results. The previous guest-excluding cohort led to the same policy choices.

## Age and the cold-start prior

The population prior uses sex and lift when the lifter has no prior competition best
for that lift. The age variant uses the same groups and weights earlier first bests
by how close their reported ages are to the lifter's age. The Gaussian bandwidth is
five years. Missing ages and total weight below 30 fall back to the population prior.
The age estimate uses past training dates only and freezes the pooled data after 2023.
Both variants use the same standard deviation. [ADR-010](../decisions.md#adr-010-use-reported-age-for-cold-start-strength)

The guest-inclusive snapshot has 673,126 of 757,018 meets with usable reported ages
after reconciling duplicate rows. Of those, 385,169 are approximate half-year ages.
The groups below use numeric age, including half-year values. A lifter enters the
19 to under 24 row based on recorded age regardless of whether they entered Junior or Open.

On the same 105,247 cold-start validation bests, age lowered MAE from 25.58 to 24.18 kg.
That selected the age variant before scoring 2025–2026.

| 2025–2026 cold-start cohort | Scored bests | Population MAE (kg) | Age MAE (kg) | 80% interval coverage, population → age |
| --- | ---: | ---: | ---: | ---: |
| All cold starts | 171,985 | 26.55 | 24.98 | 79.5% → 82.2% |
| Under 19 | 35,391 | 30.31 | 27.73 | 75.4% → 79.6% |
| 19 to under 24 | 42,052 | 25.02 | 24.49 | 83.1% → 84.0% |
| 24 to under 40 | 55,781 | 25.41 | 23.87 | 80.2% → 82.8% |
| 40 to under 50 | 10,274 | 22.82 | 22.80 | 82.2% → 82.5% |
| 50 and older | 7,240 | 31.43 | 21.77 | 68.5% → 86.6% |
| Missing age | 21,247 | 26.47 | 26.47 | 80.0% → 80.0% |

The largest gain came from lifters aged 50 and older. With the original widths, their
intervals covered 86.6% of results at a nominal 80%. Combining the selected cold-start and
weigh-in models lowered test MAE across all observed bests from 14.85 to 14.36 kg.

Protocol v4 added `age_at_meet` to the meet Parquet, which for this run had
SHA-256 `486239c6dce83467ef27d6498a3297a007462d078baec713a3e8915b110af372`.
The prior table includes `cold_start_age_mean_kg`. The report records the validation
choice, held-out age breakdown, and results for the combined model. A repeat produced
byte-identical report and prior files.

## Estimating earlier ages from later meets

Of 83,892 meets without an observed numeric age, **9,617** gained a retrospective estimate.
For each, we used the same lifter's next date with a consistent reported age. The
calculation projects possible birthdays back to the missing date, accounting for the
two possible ages represented by a half-year value. Where a missing age can be estimated,
`retrospective_age_at_meet` holds the estimate and `retrospective_age_source_date` identifies
its source. For observed ages, the retrospective field copies `age_at_meet` and the source
date is empty. [ADR-011](../decisions.md#adr-011-label-ages-estimated-from-later-meets)

The prediction experiments read `age_at_meet`. On a later-data rebuild, the attempt
Parquet and the earlier prior predictions matched the previous outputs.

## Age and time away for returning lifters

Fit the log change in best against `log(1 + gap_years)` with the same five-year Gaussian
age weighting as the cold-start model. Use prior matches with weigh-ins within 2.5%, so
the estimated change reflects age and time away among lifters who weighed in similarly.
Apply the resulting multiplier to the selected weigh-in prior. The fit uses at least
30 total weight in training samples and a ridge penalty of 5 to stabilize sparse age
ranges. It covers gaps of 1 through 1,825 days. Use the weigh-in prior for missing age,
insufficient support, and gaps outside that range. Interval widths come from the same
gap-aware standard deviation in both comparisons. [ADR-012](../decisions.md#adr-012-test-age-and-time-away-for-returning-lifters)

In 2024, returning-lifter MAE fell from 9.69 to 9.41 kg across 201,261 observed bests.
That selected the age adjustment before scoring the later meets.

| 2025–2026 returning cohort | Scored bests | Weigh-in prior MAE (kg) | With age and gap MAE (kg) |
| --- | ---: | ---: | ---: |
| All returning lifters | 379,575 | 9.54 | 9.51 |
| Within 365 days | 306,696 | 8.54 | 8.43 |
| After more than 365 days | 72,879 | 13.75 | 14.07 |
| Under 19 | 49,671 | 11.45 | 10.37 |
| 19 to under 24 | 102,409 | 9.94 | 9.74 |
| 24 to under 40 | 139,308 | 9.10 | 9.50 |

For under-19 lifters returning after more than a year, MAE fell from 22.73 to 20.69 kg.
In the full returning test cohort, Gaussian NLL increased from 4.181 to 4.187. The small
average MAE gain came with weaker overall distribution scores and larger errors for
long layoffs. Carry both priors into Stage 2 to test the effect on make probabilities.

Run `make etl` and `make strength` for protocol v5. The meet Parquet has SHA-256
`07bc72ef6d113ac5ef20c91a2b34b780de3c411cf04437dd6874d6396bb77578`. The prior table
adds `return_age_factor`. The report records the 2024 selection and test metrics by age
and gap. A repeat produced byte-identical report and prior files.

## Bodyweight and the cold-start prior

Within each sex and lift, fit log competition best against log bodyweight using
the same five-year age bandwidth as the age-only prior. Apply the fitted slope to
the difference between the lifter's log weigh-in and the group's weighted mean log
bodyweight. The resulting multiplier adjusts the age-only mean. The fit uses only
earlier training dates and freezes after 2023. [ADR-017](../decisions.md#adr-017-evaluate-cold-start-strength-and-openers-separately)

Require a reported age, a positive measured weigh-in, and at least 30 total weight
from nearby first bests. Apply the adjustment within three weighted standard deviations
of the group's mean log bodyweight. Elsewhere, use the age-only estimate. Both models
use the same interval widths for the comparison.

| Cohort | Scored bests | Adjusted bests | Age-only MAE (kg) | With bodyweight (kg) | Nominal 80% coverage, age-only → with bodyweight |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2024 validation | 105,247 | 91,933 | 24.18 | 21.96 | 83.3% → 87.0% |
| 2025–2026 test | 171,985 | 149,385 | 24.98 | 22.84 | 82.2% → 85.7% |

The point estimates improved, and the intervals covered more results than their nominal
probability. The opener benchmark evaluates how much of the strength gain carries through
to make probabilities. [Lab Log 04](04-calibrated-monotonic-attempt-model.md#testing-bodyweight-aware-cold-start-openers)
