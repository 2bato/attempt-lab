# 02 — Why Naive Attempt Models Fail

On the 2025–2026 test split, an unconstrained LightGBM model scored 0.755 ROC AUC on the
weights lifters chose. When we held attempt state fixed and changed only the load, the model
predicted better odds at a heavier weight in 16,551 of 18,000 sampled states (91.95%).

## Experiment

LightGBM 4.7.0 trained for 150 rounds on 4,094,093 attempts from meets through 2023. Its six
features were the current load, the jump in kilograms and as a percentage, the previous
attempt's outcome, the attempt number, and the lift. Both later splits were scored with the
same fitted model. We used no post-fit calibration or validation-based model selection for
this baseline.

The scoring cohort includes taken attempts with a recorded make or miss and a valid weight.
It excludes skipped slots and the ETL's flagged weight decreases or repeats after a make.

## Performance on observed attempts

| Split | Scored attempts | Brier score | Log loss | ECE | ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2024 validation | 914,148 | 0.1421 | 0.4454 | 0.63 pp | 0.7535 |
| 2025–2026 test | 1,638,231 | 0.1425 | 0.4459 | 0.62 pp | 0.7545 |

Expected calibration error (ECE) uses 15 equal-width probability bins. The test split runs
from January 3, 2025 through November 22, 2026.

## Performance when the load changes

The planner will compare several possible loads in the same state, so we need a direct
test of how a model responds when only the candidate load changes. We used a fixed 2.5 kg
grid to give later models the same comparison without estimating record eligibility.

The sweep picks up to 2,000 states per lift and attempt number in each split. For each
state, it rounds the recorded weight to the nearest 2.5 kg and sweeps up to 15 kg on either
side. All candidates are at least 2.5 kg. After a miss, they are at least as heavy as the
previous load. After a make, they are at least 2.5 kg heavier. Follow-up attempts with an
unknown previous outcome or load are omitted from the sweep. For every candidate, we
recalculate both jump features against the fixed previous weight.

| Split | States with an increase | Adjacent 2.5 kg steps with an increase | Largest increase |
| --- | ---: | ---: | ---: |
| 2024 validation | 16,561 / 18,000 (92.01%) | 48,238 / 170,016 (28.37%) | 30.92 pp |
| 2025–2026 test | 16,551 / 18,000 (91.95%) | 48,498 / 171,010 (28.36%) | 22.63 pp |

The table counts predicted increases greater than `1e-9`. On test second deadlifts, the
probability rose on 9,562 of 19,474 adjacent steps (49.10%). The largest test increase was
on a third deadlift. The pooled rates reflect equal sampling across lift and attempt
groups, with fewer eligible load steps in some groups because of the jump rules.

An optimizer using these probabilities can favor extra weight because the model says it
will improve the chance of a make. The sweep diagnoses the fitted response. Estimating the
effect on actual make rates would require outcomes at loads the lifters did not choose.

### Record chip plates

Training and observed-attempt scoring kept the original loads. In the test split, 2,322
attempts increased the previous successful load by more than zero and less than 2.5 kg.
That count measures the recorded change in load. Identifying actual record attempts
requires the applicable record and evidence of eligibility. The planner needs those inputs
to add record-chip candidates. [ADR-006](../decisions.md#adr-006-standard-load-sweeps-and-record-attempts)

## Reproduction

The results above use the guest-excluding cohort from commit `0591237`. The current ETL
also includes valid guest performances. [ADR-009](../decisions.md#adr-009-include-guests-in-performance-data)

Run `make baseline` after `make etl`. On macOS, the LightGBM wheel requires an OpenMP
runtime such as Homebrew's `libomp`. [LightGBM installation guide](https://lightgbm.readthedocs.io/en/stable/Installation-Guide.html)

The output at `data/processed/naive_attempt_evaluation.json` includes the full model
configuration, protocol version, split ranges, sweep denominators, and breakdowns by lift
and attempt. This run used the `openpowerlifting-2026-11-28-8f6b8c6a.csv` snapshot from
[Lab Log 01](01-openpowerlifting-data-audit.md). The generated attempt Parquet had SHA-256
`e5df8b1297e30809e8179dafca1b33b3d8725defbb448537fe35472b52957034`. Repeating the fit on
that Parquet in the same environment produced a byte-identical report.

## Next experiment

Estimate a pre-meet strength distribution using strictly earlier meets. Use that estimate
as context for the monotonic models, fit probability calibration on 2024, and apply the same
evaluation protocol to the 2025–2026 test split after the model settings are fixed.
