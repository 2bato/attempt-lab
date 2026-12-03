# Decision Log

Lightweight Architecture Decision Records (ADRs) capturing key modeling and engineering choices as the project evolves.

Use the milestone checklist to track delivery and this log to record why modeling and
engineering choices were made. Record the evidence, limitations, and reproduction steps
for each experiment in its lab log. [Milestone checklist](../README.md#milestones)

---

## ADR-001: Restrict v1 Scope to `Equipment == "Raw"`, `Event == "SBD"`, and `Tested == "Yes"`
- **Status:** Accepted (Milestone 1)
- **Context:** OpenPowerlifting covers raw, wraps, single-ply, multi-ply, single-lift events, and both drug-tested and untested federations. Tested vs. untested meets differ meaningfully in weigh-in windows (2-hour IPF/CPU/USAPL vs. 24-hour untested water cuts), peaking/progression variance, and equipment/judging norms (e.g., stiff bars & walkouts vs. deadlift bars & monoliths).
- **Decision:** Filter v1 to `Event == "SBD"`, `Equipment == "Raw"`, and `Tested == "Yes"`, retaining `Federation` as a feature.
- **Consequences:** Cleaner physiological and ruleset homogeneity, direct alignment with drug-tested IPF/CPU/USAPL competition, and still ~749K deduped entries (~6.65M taken attempts). Untested, single-lift, and equipped slices remain clean future extensions.

## ADR-002: Retain Bomb-Outs (`Place == "DQ"`) and Exclude `NS` / `G` / `DD`
- **Status:** Original Milestone 1 cohort. Guest exclusion was superseded by [ADR-009](#adr-009-include-guests-in-performance-data).
- **Context:** Standard analyses often filter on `TotalKg.is_not_null()`, which silently discards every lifter who bombed out (0/3 on at least one lift).
- **Decision:** Exclude only `Place` in `{"NS", "G", "DD"}` (no-shows, guest lifters without standard placing, doping/rule disqualifications unrelated to attempt execution) and **explicitly keep `Place == "DQ"`** and rows with taken attempts even when `TotalKg` is null.
- **Consequences:** Preserves true tail-risk / bomb-out probabilities required by the Stage 3 MDP. Requires careful handling of null `TotalKg` in Stage 1 evaluation (e.g., evaluating per-lift bests or censored likelihoods).

## ADR-003: Deduplicate Multi-Division Entries to Physical Performances
- **Status:** Accepted (Milestone 1)
- **Context:** A lifter entering both Junior and Open divisions at the same meet generates two rows in OpenPowerlifting with identical `Squat1Kg..Deadlift3Kg` values.
- **Decision:** Deduplicate on `(Name, Date, MeetName, Federation, Equipment, Event)` using a deterministic tie-break (most non-null attempts, non-null total, lowest numeric place, lexicographical division) while storing `divisions_count`.
- **Consequences:** Prevents double-counting attempts in training/calibration and avoids leaking same-meet outcomes inside longitudinal features.

Deduplication chooses the physical performance from available attempts and totals. One lifter can meet eligibility for several divisions at the same age. For example, IPF Junior covers the calendar years a lifter turns 19 through 23 and Open eligibility starts in the year they turn 19. [IPF Technical Rulebook, p. 5](https://www.powerlifting.sport/fileadmin/ipf/data/rules/technical-rules/english/2026_IPF_Technical_Rulebook__effective_01_March_2026__v3.pdf#page=5)

OpenPowerlifting records age separately and describes `Division` as federation-specific text. Reconcile age metadata independently of the row chosen for attempt results. In the guest-inclusive snapshot, 89 of 47,714 duplicate groups have conflicting non-null ages. Assess age-related prediction error without treating Open entry as evidence of elite Junior ability. [OpenPowerlifting data dictionary](https://gitlab.com/openpowerlifting/opl-data/blob/main/docs/data-readme.md)

The weigh-in experiment used neither the selected division label nor age. For a Junior
age cohort in an IPF analysis, use the calendar years the lifter turns 19 through 23,
regardless of their entered division. The later cold-start experiment uses reconciled
numeric age only. [Lab Log 03](log/03-longitudinal-strength-priors.md#selecting-an-adjustment-by-weigh-in-direction) · [ADR-010](#adr-010-use-reported-age-for-cold-start-strength)

## ADR-004: Strict Chronological Splits (`<=2023` / `2024` / `>=2025`)
- **Status:** Accepted (Milestone 1)
- **Context:** Random row splits leak future meet environments and inflate accuracy when lifters appear in both train and test within overlapping time periods.
- **Decision:** Train on meets `<= 2023-12-31`, validate/calibrate on `2024`, and hold out `>= 2025-01-01` strictly for final evaluation.
- **Consequences:** Realistic forward-looking evaluation; ensures hyperparameter tuning and isotonic calibration never touch 2025+ meets.

## ADR-005: Python 3.12 + `uv` + Polars/DuckDB + Parquet
- **Status:** Accepted (Milestone 1)
- **Context:** The OpenPowerlifting CSV contains ~3.5M+ rows and sparse columns (`Squat4Kg`, etc.) that cause schema mis-inference if not typed explicitly. Later stages will use `lightgbm` and `onnx` exports.
- **Decision:** Pin Python 3.12 via `uv`, use Polars with explicit `Float64` overrides for ETL into partitioned/columnar Parquet, and use DuckDB/Polars for fast analytical audits.
- **Consequences:** Fast (<10s) local ETL and clean wheel compatibility for downstream ML/ONNX tooling.

## ADR-006 Standard Load Sweeps and Record Attempts

**Status** — Evaluation protocol in use. Planner support is tracked in Milestone 3.

**Why sweep.** The planner compares multiple loads in the same attempt state. Scores on
recorded attempts measure predictions at the weights lifters chose. Sweeping loads around
each recorded choice tests whether increasing the weight can raise the model's estimated
make probability while the previous attempt stays fixed.

**Why 2.5 kg.** A fixed grid of standard IPF loads gives successive models the same test
without assuming which lifters could take a record attempt. Protocol v1 applies its grid
only to candidate weights. Training and observed-attempt evaluation use recorded loads at
their original precision, so fractional attempts remain in both cohorts. The reported
violation rates describe the standard grid. [Lab Log 02](log/02-why-naive-attempt-models-fail.md)

**Planner requirement.** Generate candidates from the meet's rules and live state. For
IPF record attempts, check the lifter's eligibility and the current applicable record
before adding off-grid loads that clear the record by at least 0.5 kg. Fractional loads
can change the best feasible choice for a total or placing. In a replay, record eligibility
requires meet and record evidence. Mark that coverage as unknown when the evidence is
unavailable and report the choices evaluated under standard loading rules. [IPF Technical Rulebook, p. 33](https://www.powerlifting.sport/fileadmin/ipf/data/rules/technical-rules/english/2026_IPF_Technical_Rulebook__effective_01_March_2026__v3.pdf#page=33)

Before offering record loads, check the model's response at those increments and test
candidate generation with eligible, ineligible, and unknown record situations. The solver
should use the same candidate rules in live planning and replay.

## ADR-007 Benchmark Strength Priors Against Competition Bests

**Status** — In use for the first longitudinal backtest.

The data record which weights lifters took and made. The best of the first three attempts
gives Stage 1 an observable target at the same point in every meet. A lift with three
misses provides execution evidence and has no successful load to score. Keep predictions
for these lifts and report their counts separately. Measured coverage applies to recorded
competition bests, which also reflect the attempt weights lifters chose.

Use the last successful date for the estimate and compare two uncertainty models with the
same mean. This isolates the effect of the layoff before changing the strength estimate.
During training, fit the pooled statistics through the day before each meet. Freeze them
after training while updating personal history as new prior meets become available.
[Lab Log 03](log/03-longitudinal-strength-priors.md)

## ADR-008 Use Weigh-in Changes as Optional Strength Context

**Status** — Backtested for Stage 1. Both estimates are available for Stage 2 comparisons.

Use the bodyweight recorded with the previous best so the adjustment starts from the
weight at which the lifter actually performed that lift. Fit a separate relationship for
each lift from within-lifter changes on earlier training dates. The current weigh-in is
available before any attempt and can condition a meet-day prediction. Before weigh-in,
the planner can use the baseline or accept a planned weigh-in as a scenario input. The
benchmark uses the actual recorded weigh-ins.

Evaluate the adjustment at the same uncertainty as the gap-aware prior to isolate its
effect on the mean. Keep the unadjusted estimate available because the shared adjustment
worsened predictions for lighter weigh-ins on both held-out splits. [Lab Log 03 follow-up](log/03-longitudinal-strength-priors.md#follow-up-on-weigh-in-changes)

The next comparison fit separate slopes for losses and gains. Selecting by mean absolute
error in 2024 preferred the original estimate for lighter weigh-ins and the separate
adjustment for heavier weigh-ins. Report this choice on later meets and keep all candidate
priors available for Stage 2. [Lab Log 03](log/03-longitudinal-strength-priors.md#selecting-an-adjustment-by-weigh-in-direction)

## ADR-009 Include Guests in Performance Data

**Status** — In use for attempt and strength modeling.

The original ETL excluded guests in the placing filter. OpenPowerlifting uses `G` for
successful lifters who were ineligible for awards. Guest performances with attempt data
belong in the strength and make-probability cohorts. Deduplicate them with other entries
for the same performance and retain the recorded place code. Treat a guest designation
as a successful total for bomb-out metrics when the total field is missing. A future
podium replay needs the actual placing eligibility for its division. [OpenPowerlifting data dictionary](https://gitlab.com/openpowerlifting/opl-data/blob/main/docs/data-readme.md)

## ADR-010 Use Reported Age for Cold-Start Strength

**Status** — Selected on 2024 cold-start error and evaluated on later meets.

Build an age-conditioned estimate for lifts without a prior best. Take the unique valid
reported age across a physical performance's retained rows and treat conflicting values
as missing. Keep approximate half-year ages as numeric midpoints and use the same
continuous weighting for exact and approximate ages. [OpenPowerlifting data dictionary](https://gitlab.com/openpowerlifting/opl-data/blob/main/docs/data-readme.md)

Use a Gaussian age bandwidth of five years within sex and lift. Require a total weight
of at least 30 from earlier training observations. This smooths adjacent recorded ages
and keeps the existing population estimate available when age is missing or sparsely
supported. Compare the means on the same validation lifts with the same interval widths.
Report age-specific error and coverage before changing how the model handles uncertainty
or returning lifters. [Lab Log 03](log/03-longitudinal-strength-priors.md#age-and-the-cold-start-prior)

## ADR-011 Label Ages Estimated From Later Meets

**Status** — Available in the meet Parquet for historical analysis.

When a lifter's earlier meet lacks age, find their next meet date with a consistent
reported age. Project the range of possible birthdays back to the earlier date and
store the midpoint of the possible ages. Record the source date beside the estimate.
Leave conflicting ages and estimates with implausible birthday ranges unknown.

Use `retrospective_age_at_meet` for historical rows and `age_at_meet` for prediction.
The later report was unavailable on the earlier meet date. The backfill recovered
9,617 rows in this snapshot. [Lab Log 03](log/03-longitudinal-strength-priors.md#estimating-earlier-ages-from-later-meets)

## ADR-012 Test Age and Time Away for Returning Lifters

**Status** — Evaluated as a candidate for Stage 2.

Smooth changes in competition best by recorded age within sex and lift. Fit the change
on pairs with similar weigh-ins to reduce overlap with the existing weight adjustment.
Anchor the adjustment at zero gap and use the weigh-in-adjusted prior when age is missing,
there is insufficient training support, or the gap exceeds the fitted range.

Select by returning-lifter MAE in 2024 while scoring both candidates on later meets.
The age adjustment reduced held-out error for younger lifters and increased it for
returns after a year in aggregate. Keep both candidates for the attempt-model backtest.
[Lab Log 03](log/03-longitudinal-strength-priors.md#age-and-time-away-for-returning-lifters)

## ADR-013 Verify the Load Response Before Saving an Attempt Model

**Status** — Accepted for the constrained LightGBM backtest.

The planner compares candidate weights while prior strength and previous attempt state
are fixed. The three features that move with weight all receive decreasing constraints.
Fit a non-decreasing isotonic map on 2024 scores, so the calibration preserves the raw
score order. Flat stretches are valid for the planner's comparison.

The first full run using LightGBM's `advanced` method produced raw probability increases
on 823 adjacent validation steps. The `basic` method passed both held-out sweeps for
both priors. Use it in the reproducible backtest and check the raw and calibrated load
responses before writing artifacts. [LightGBM parameter documentation](https://lightgbm.readthedocs.io/en/stable/Parameters.html#monotone-constraints-method) · [Lab Log 04](log/04-calibrated-monotonic-attempt-model.md)

## ADR-014 Start the Planner With Calibrated LightGBM

**Status** — Accepted for the first Stage 3 benchmark.

Updating structural capacity improved make prediction relative to the same fitted
model with a fixed capacity prior. Both scored monotonically over the shared load
sweep. Calibrated LightGBM had lower held-out log loss and better calibration and
discrimination than the structural model. Use the LightGBM variant without the
returning-age adjustment for the first planner benchmark. Keep the compact structural
model for experiments that need to inspect how evidence updates the capacity estimate.
[Lab Log 04](log/04-calibrated-monotonic-attempt-model.md#structural-capacity-comparison)

## ADR-015 Use Earlier Results as Meet-Day Context

**Status** — Selected on 2024 log loss for states with completed-lift context.

Use the opener and the count of earlier makes to distinguish thirds after different
same-lift histories. For bench and deadlift, use completed earlier lifts in squat,
bench, deadlift order. Score pre-meet states with the reference or same-lift model when
completed results are unavailable. [IPF Technical Rulebook, p. 30](https://www.powerlifting.sport/fileadmin/ipf/data/rules/technical-rules/english/2026_IPF_Technical_Rulebook__effective_01_March_2026__v3.pdf#page=30)

Keep all added features fixed during a load sweep. Compare against the same strength
prior, tree settings, and calibration procedure. The richer context improved held-out
ranking, and pooled calibration left a larger error on third deadlifts. Report performance
by lift and attempt number when comparing future calibrators. [Lab Log 04](log/04-calibrated-monotonic-attempt-model.md#earlier-attempts-and-completed-lifts)

## ADR-016 Use Pooled Calibration for the General Planner

**Status** — Selected on late-2024 log loss for the completed-lifts booster.

Compare one pooled isotonic map with separate maps for each lift and attempt number.
Use the same booster scores for both. Fit on early 2024 and select by overall log loss
on late 2024. A pooled map supplies probabilities for any slot without both outcomes
in the calibration fit. Both methods preserve load ordering within a fixed slot.

Pooled calibration won the general selection criterion. Per-slot calibration cut the
third-deadlift calibration error in late 2024 and again in 2025–2026. Keep that result
available for the podium benchmark, where third deadlifts are the target cohort.
[Lab Log 04](log/04-calibrated-monotonic-attempt-model.md#calibration-by-lift-and-attempt)

## ADR-017 Evaluate Cold-Start Strength and Openers Separately

**Status** — Bodyweight improved the strength prior. The opener comparison was mixed.

Condition the cold-start prior on the measured weigh-in using earlier first bests
within sex and lift, weighted by proximity in age. Anchor the adjustment at the
typical bodyweight in that group. Fall back to the age-based prior when measurement
or training support is insufficient. [Lab Log 03](log/03-longitudinal-strength-priors.md#bodyweight-and-the-cold-start-prior)

Hold the attempt-training recipe fixed and compare the refit on openers for lifters
without a prior best. Raw 2024 log loss slightly favored the new prior. Calibrated
test opener log loss rose slightly even as strength MAE fell.
[Lab Log 04](log/04-calibrated-monotonic-attempt-model.md#testing-bodyweight-aware-cold-start-openers)
· [ADR-018](#adr-018-require-prior-same-lift-history)

## ADR-018 Require Prior Same-Lift History

**Status** — Accepted for the first planner and its model benchmark.

Require a recorded make in the same lift on a strictly earlier meet date. Eligibility
is per lift. A lifter with an earlier squat make and no earlier deadlift make can
receive a squat recommendation. A plan for a full total requires history in all
three lifts.

The age-and-bodyweight prior improved estimates of first competition bests. On held-out
cold-start squat openers, its attempt model reached 0.505 AUC. An individual recommendation
needs an individual strength reference. [Lab Log 04](log/04-calibrated-monotonic-attempt-model.md#testing-bodyweight-aware-cold-start-openers)

Use attempts with prior same-lift history for the new model baseline, pooled calibration,
and planner replay. The calibration fit should reflect the lifters the planner serves.
Retain the complete historical data and count the share of valid attempts excluded by
the history requirement to report coverage.

## ADR-019 Include Earlier Meets in the Attempt Model

**Status** — Selected on 2024 raw log loss for the history-eligible planner benchmark.

Add each lift's track record to the latest-best model. Summarize strictly earlier
competition dates with the count of bests, the recent strength level and trend, and
prior make rates by attempt number. Give recent results more weight with a one-year
half-life. Keep the history inputs fixed when scoring candidate weights.

The same-cohort comparison improved overall log loss on both chronological splits
and improved held-out ranking on all three third attempts. Use the full-history
LightGBM as the candidate for the first planner replay.
[Lab Log 04](log/04-calibrated-monotonic-attempt-model.md#using-the-full-recorded-competition-history)

## ADR-020 Benchmark the Planner With Load-Response Sensitivity

**Status** — Accepted for the offline planner replay.

Use the full-history booster with 300 trees and a 63-leaf cap, selected on raw
2024 log loss. The 31-leaf model at 300 trees is a candidate for compact export.
Measure deployment size on the exported representation.

Audit recommendations under both the LightGBM and anchored structural curves.
Report differences in recommended load and predicted risk, especially for third
deadlift jumps above 10%, where the LightGBM fits remained overconfident on
historical attempts. Use recorded outcomes to check forecasts at the weights
actually taken. Treat alternative outcomes as model estimates.
[Load-response audit](log/04-calibrated-monotonic-attempt-model.md#auditing-load-response-at-fixed-attempt-states)
· [Capacity comparison](log/04-calibrated-monotonic-attempt-model.md#comparing-lightgbm-capacity)

## ADR-021 Adopt Full-Context Jump-Constrained Booster

**Status** — Accepted as the Stage 2 v2 model for Milestone 3 planning.

Extend the `300`-tree, `63`-leaf monotonic LightGBM model with dynamically recomputed
`-1`-constrained jump ratios (`jump_kg`, `jump_pct`, `weight_over_opener`,
`weight_over_typical_best`) and strictly pre-meet lifter/gap/federation context
(`gap_days`, `bodyweight_ratio`, `BodyweightKg`, `age_at_meet`, `prior_meet_count`,
`days_since_prev_meet`, `sex_code`, `is_ipf_affiliate`, `federation_code` using a
`48`-federation training vocabulary with unseen/null mapped to `0`).

Partitioning into separate `per_slot_boosters` (`3` boosters, `6.18 MB`) or
`per_lift_slot_boosters` (`9` boosters, `18.26 MB`) did not beat the shared
`full_context` booster (`2.12 MB`) on 2024 raw log loss (`0.41916` vs. `0.41926`
and `0.42019`), while `full_context` reduced 2025–2026 test log loss to `0.41846`
(`0.78978` ROC AUC) and cut `>10%` third-deadlift overprediction from `+8.02 pp`
to `-0.03 pp` with zero monotonicity violations. Keep pooled calibration for the
general planner and per-slot calibration (`0.494 pp` third-deadlift ECE) as a
selectable option for podium/third-deadlift replays.
[Lab Log 05](log/05-stage2-feature-and-slot-upgrades.md)

## ADR-022 Adopt Stage 1 v2 Heteroscedastic Priors and Tuned Stage 2

**Status** — Accepted as the Stage 1 and Stage 2 benchmark models.

Replace Stage 1's raw-kilogram heuristic with `StrengthV2Model`, which predicts
log-strength residuals and Gamma-MLE log-variance via 5-fold lifter-grouped OOF
cross-fitting inside `<= 2023` training data (plus 2024 scalar temperature
calibration `tau = 1.0047`). Export strictly OOF Stage 1 predictions for `<= 2023`
so Stage 2 receives zero in-sample Stage 1 overfitting.

Feed Stage 1 v2 priors, `-1`-constrained `weight_over_career_pr`, and additional
trajectory/cross-lift context into a regularized monotonic LightGBM (`lr=0.03`,
`feature_fraction=0.8`, `lambda_l2=5.0`, early-stopped on `2023` at `988` trees).
Selected on 2024 raw log loss (`0.41788` vs. `0.41916` reference), `v2_s1_v2_tuned`
improved 2025–2026 test log loss to `0.41758` (`0.79103` ROC AUC, `0` monotonicity
violations); retain `v2_s1_v2_fixed` (`2.12 MB`, `0.41797` test log loss, `0.163 pp`
ECE) as the compact deployment option.
[Lab Log 06](log/06-stage1-v2-heteroscedastic-priors.md)

## ADR-023 Include Strength-Relative Earlier Attempts

**Status** — Selected on 2024 raw log loss for the next attempt-model comparison.

Add earlier weights relative to the prior mean and spread as fixed attempt state.
Constrain the current jump in prior standard deviations to decrease make
probability as load rises. The controlled refit improved pooled log loss and
reduced small-jump overprediction on the same history-eligible cohort. The
remaining small-jump calibration gap stays a target for model development.
[Backtest and reproduction](log/06-stage1-v2-heteroscedastic-priors.md#earlier-attempts-relative-to-the-strength-prior)

## ADR-024 Vectorize Exact DP and Adopt Pure Readiness Smoothing (`smooth_blend`) for Live Planning

**Status** — Accepted for Milestone 3 and live Milestone 4 planning.

Compile `LiftTree.solve` into depth-grouped contiguous NumPy arrays with a
signature cache keyed on `(len(probabilities), total_edges)` and rewrite
`decision_frame()` via columnar list expansion + `horizontal_extend` so exact
parity (`1e-12`) holds while single-lift solve median latency drops from
`74.558 ms` to `0.385 ms` (`~194x`) and 20-point Pareto sweeps drop from
`1,434.306 ms` to `5.488 ms` (`~261x`) across six CanPL Nationals lifts.

Adopt `SparseMonotoneScorer` with pure readiness smoothing (`smooth_alpha = 0.02`,
`opener_tail_beta = 0.0`, `later_tail_beta = 0.0`) as the default scoring rule:
on 2025–2026 test it preserves log loss (`0.41710`), improves ECE (`0.197 pp`
vs. `0.203 pp`), reduces flat `2.5 kg` sweep pairs from `49,813` (`29.09%`) to
`61` (`0.04%`), resolves Enahoro Asein's IPF Worlds `392.5–398.0 kg` plateau into
a strictly decreasing curve, and avoids the upstream heavy-opener distortion
(`280.0 -> 302.5 kg`) caused by asymmetric later-attempt tail penalties
(`later_tail_beta = 0.0975` vs. `opener_tail_beta = 0.0098`).
[Lab Log 13](log/13-sparse-correction-and-fast-solver.md)
