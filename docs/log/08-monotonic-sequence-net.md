# A recurrent network with a smooth load response

Use a PyTorch GRU to learn from ordered squat, bench, and deadlift attempts.
Each of the nine positions gets a prediction before its own token enters the
GRU. The token records whether the lift was observed, its outcome, and its
load relative to that lift's prior. The network also sees the benchmark's
pre-attempt features and longitudinal summaries. Prediction uses the same
history-eligible rows and the same Stage 1 v2 priors as the LightGBM reference.

The head learns an intercept and positive coefficients for a linear term and
six sigmoid basis functions of the proposed load in prior standard deviations.
It subtracts those terms from the make logit. The curve is smooth and decreases
as load rises with the attempt history held fixed. A positive affine calibration
of neural logits preserves that property. A convex blend with LightGBM preserves
monotonicity and inherits the tree model's steps.

## Separate input experiments

- **Base** uses the same fixed context as the strength-relative LightGBM, plus
  the ordered attempt tokens.
- **Weigh-in** adds measured bodyweight divided by a finite weight-class
  ceiling. Unlimited classes and missing weigh-ins use the missing value. The
  ratio measures proximity to the limit. Hydration and pre-cut weight are
  unobserved.
- **Meet field** adds other starters on the same meet date and two summaries
  of other same-sex entrants with three recorded prior competition bests. The
  summaries are the mean prior total divided by current bodyweight to the
  two-thirds power, and the number of such peers. Current meet results and
  placings never enter the field-strength calculation. OpenPowerlifting's
  recorded participants proxy the starter list. Deployment would require
  that list before scoring.

## Comparison

Train each network through 2023 at the same budget. Use early 2024 to fit the
smooth calibrator and fit a single convex LightGBM blend weight for the late-2024
check. Use full-year 2024 calibration and blend weights for the 2025–2026
benchmark. Score the neural model and both the fixed 50/50 and validation-fitted
ensembles on paired attempts. Report overall and small third-deadlift log loss,
signed bias after a second-attempt make or miss, and the standard-load monotonicity
checks. The existing benchmark has informed earlier experiments and serves as a
screen before any independent holdout.

Run `make sequence-net` after `make attempt-effort`. The optional `sequence`
extra provides PyTorch. Each fit saves `sequence_*_models.json` and
`sequence_*_evaluation.json`. Use `--variant base`, `--variant weigh-in`, or
`--variant meet-field` with `python -m attempt_lab.eval.sequence_net` to run
one configuration.

## Results on the 2025–2026 benchmark

PyTorch 2.15.0 on CPU, with 24 GRU units, eight epochs, 2,048 meet entries
per batch, and seed 42. Each fit used 2,336,616 training attempts and scored
the same 1,139,679 eligible test attempts as the reference.

| Neural inputs | Neural alone | 50/50 blend | 2024-fit blend | Neural share in 2024-fit blend |
| --- | ---: | ---: | ---: | ---: |
| LightGBM reference | 0.417102 | — | — | — |
| Base | 0.418852 | 0.416996 | 0.416781 | 14.2% |
| Weigh-in | 0.418650 | 0.416928 | 0.416747 | 17.2% |
| Meet field | 0.418427 | 0.416769 | 0.416651 | 20.8% |

The table reports pooled log loss. Each network trailed LightGBM on its own.
All three validation-weighted blends improved on it. The meet-field blend
had the lowest overall log loss in late 2024, 2025, and 2026 among these
runs. Its test gain was 0.000451 log loss (0.11% relative), and AUC moved
from 0.79179 to 0.79216. The field result uses the recorded roster proxy and
represents one seed on a benchmark reused for earlier experiments.

| Period or cohort | LightGBM | 2024-fit meet-field blend |
| --- | ---: | ---: |
| Late-2024 log loss, weights and calibration from early 2024 | 0.413606 | 0.413390 |
| 2025 log loss | 0.414741 | 0.414297 |
| 2026 log loss | 0.419890 | 0.419431 |
| Small positive third-deadlift jumps, log loss (14,144) | 0.678342 | 0.677578 |
| After a second-attempt make, signed bias (12,464) | +6.45 pp | +6.51 pp |
| After a second-attempt miss, signed bias (1,680) | −6.68 pp | −6.90 pp |

The blend improved log loss on small third-deadlift jumps while both
previous-result groups moved farther from zero bias. Keep LightGBM as the
reference. The meet-field blend merits an independent chronological test
once a starter roster can be reconstructed for the test meets. The existing
[holdout registration](07-fresh-attempt-holdout.md) stays fixed.

All models passed 171,256 test load-pair comparisons both before and after
calibration. The 56-test suite includes checks for causal masking, a negative
load derivative between grid points, and exclusion of current meet outcomes
from the field features.

The frozen run outputs are archived locally in `.local/sequence-benchmark/`.

| Model bundle | SHA-256 |
| --- | --- |
| `sequence_base_models.json` | `8fd9abcc7537effbf0fd785d2fc6ae92cefbfffc34aabc3f787bf7e535162775` |
| `sequence_weigh_in_models.json` | `5a72ad2ef1abe871936c45ef5486d23bc74a61a5ad60c0ff70a2ce340e170b1e` |
| `sequence_meet_field_models.json` | `313e703eedcaa0deaf08c69fe950099546395b8c988768796e24181f6719b733` |

## Live input check for a second bench attempt

Replay the same 125,122 second bench attempts from the 2025–2026 benchmark.
Each lifter had earlier same-lift meet history and recorded all three squats
and the bench opener. Keep the observed second-bench load and pre-meet context
fixed. Withhold the weight and outcome together from any hidden attempt, both
in the GRU tokens and in the engineered current-meet features. Use the saved
models, calibrators, and blend weight throughout.

| Entered attempts | LightGBM log loss | Sequence log loss | Meet-field blend log loss |
| --- | ---: | ---: | ---: |
| No attempts from the current meet | 0.44723 | 0.44133 | 0.44185 |
| Three squats | 0.47087 | 0.45721 | 0.46697 |
| Bench opener | 0.43221 | 0.44345 | 0.43183 |
| Three squats and bench opener | 0.42641 | 0.42778 | 0.42619 |

For the blend, adding squats to the bench opener reduced log loss by 0.00565
overall, by 0.00534 after a made opener, and by 0.01011 after a missed opener.
Among 8,170 attempts after a missed opener, blend log loss moved from 0.55007
with the opener to 0.53995 with all four attempts. Squats alone improved
the blend's AUC from 0.63779 to 0.65737 while worsening log loss. This compares
the deployed input paths of the existing fits. A missing opener is unusual at
bench two, and the models were not refitted or recalibrated for partial entry.
The results apply to forecasting the observed called load. The replay cannot
score what would have happened at an alternative load.
