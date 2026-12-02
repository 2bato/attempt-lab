# 03 — Longitudinal Strength Priors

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
