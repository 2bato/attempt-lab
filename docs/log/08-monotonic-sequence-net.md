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
