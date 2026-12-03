# Historical support for planner calls

The [Milestone 3 replay](11-planner-and-final-round.md#what-the-optimizer-surfaced)
exposed a 315 kg target-driven opener for Fan when similar lifters rarely
opened at that relative load. This experiment keeps the frozen
strength-relative LightGBM and pooled calibration and tests a separate signal
for how often lifters chose similar loads. A make forecast and a historical
choice frequency answer different questions.

## Support checks

- **Openers.** Fit an empirical upper tail on 789,884 recorded training
  openers through 2023. Compare the candidate's load divided by its Stage 1
  strength forecast with the same ratio among earlier choices in the same
  lift, sex, and training strength quartile. Each group uses its pooled
  lift-and-sex sample when the quartile has fewer than 500 observations. A
  pooled group below 500 returns unknown support. The test cutoff is 1% or
  less for historical choices at least as heavy.
- **Seconds and thirds.** Use the existing frozen LightGBM [jump-choice model](06-stage1-v2-heteroscedastic-priors.md#historical-weight-choice).
  The cutoff is 5% or less estimated probability of choosing the candidate's
  jump band in that state. The band is coarser than the exact load. A 310 kg
  and a 315 kg third after a made 295 kg second share the 5–10% band.

The audit evaluates support on recorded validation and test calls and
replays the same Nationals decisions with the existing make forecasts.
It compares the original menu, the opener cutoff alone, both cutoffs, and
the recorded opener fixed with the later-attempt cutoff. These are
separate planner runs. A low-support action is masked only in the
specified policy comparison. Its make forecast is still available for
inspection, and unknown support stays visible.

## Observed calls

| Period | Phase | Recorded calls | Flagged by cutoff | Make rate on flagged calls | Mean make forecast on flagged calls |
| --- | --- | ---: | ---: | ---: | ---: |
| 2024 validation | Openers | 203,103 | 2,197 (1.08%) | 86.9% | 87.4% |
| 2024 validation | Later attempts | 400,805 | 7,235 (1.81%) | 61.8% | 66.0% |
| 2025–2026 test | Openers | 383,263 | 3,962 (1.03%) | 86.7% | 87.4% |
| 2025–2026 test | Later attempts | 756,370 | 14,074 (1.86%) | 60.4% | 64.8% |

The later-attempt flag identifies a weaker calibration region. The pooled
model overpredicted flagged test calls by 4.45 percentage points on
average. The other scored later-attempt bands averaged 0.29 percentage
points of underprediction. The flagged openers had a smaller 0.67-point
overprediction. Twenty-two validation openers and 87 test openers had
unknown support. The averages describe the actions lifters actually called.

## Nationals replay

| Policy | Fan opener for 755 kg | Modeled target chance | Yen opener for 745 kg | Modeled target chance |
| --- | ---: | ---: | ---: | ---: |
| Original planner | 315 kg | 97.0% | 295 kg | 98.0% |
| Opener cutoff | 300 kg | 79.7% | 295 kg | 98.0% |
| Opener and jump cutoffs | 300 kg | 79.7% | 295 kg | 98.0% |
| Recorded opener fixed and jump cutoff | 280 kg | 45.5% | 262.5 kg | 56.8% |

Fan's 315 kg candidate fell in the 0.34% opener upper tail, and his 300 kg
candidate survived at 2.40%. Yen's 295 kg candidate survived at 1.39%.
The cutoff removed the more extreme Fan call and still admitted unusually
heavy openers on both lifters.

Masking later jumps also changed what the optimizer wanted earlier in the
tree. For Fan's expected-total objective it pushed the recommended opener
**up from 280 to 302.5 kg**, even with the opener cutoff active. The 302.5 kg
call had 1.72% opener support. After his actual made opener, the same jump
cutoff moved the target second from 315 to 302.5 kg. The filter can
encourage the solver to seek the load sooner when larger later jumps are
masked.

All 18 recorded Nationals calls passed the support checks in their observed
states. The last-deadlift choices stayed intact. Fan's expected-kilos and
target choices were 310 and 315 kg, both with 15.4% estimated selection
probability for their shared jump band. Yen's 295 kg third also survived,
with 24.1% estimated selection probability for its band. These frequencies
label the bands around the candidate weights, with no calibration of the
make probability at individual counterfactual loads.

For live planning, keep the coach's opener and round bounds as the action
menu and surface historical support alongside make probability. The tested
hard cutoffs alone produced heavy openers and changed incentives upstream.
The later-attempt calibration gap motivates a separate test of a monotone
load-response correction before using support to change make forecasts.

## Retraining and evaluation

The production refit can use additional historical dates once a later
calibration period and prospective test are available. Refitting model
weights changes the scores that the pooled isotonic map sees, so reuse
of the old calibration map requires evidence or a fresh calibration fit.
The current experiment fits only the empirical opener support baseline.
The outcome model, its calibrator, and its benchmark splits stay frozen.
The already registered [prospective holdout](07-fresh-attempt-holdout.md)
retains its original models and cutoffs.

## Reproduction

```sh
uv run --locked --extra modeling python -m attempt_lab.eval.planner_support \
  --case .local/case-studies/qiming-fan-2026-nationals.json 755 \
  --case .local/case-studies/tung-hsuan-yen-2026-nationals.json 745 \
  --output .local/case-studies/planner-support.json
```

The local report SHA-256 is
`a304157bc68e2a4123dc69449525ae065d234dc85cef569a1cf67b7c6ec22b70`.
