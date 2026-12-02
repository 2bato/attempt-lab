# System Architecture

## Problem Statement

Given a lifter's historical competition record and live attempt outcomes, choose three weights for each of Squat, Bench, and Deadlift to optimize the meet objective (expected total with bomb-out penalty, qualifying-total probability, or podium/win probability). The meet rules and live state determine which weights are allowed at each attempt.

## Data Layer

1. **Ingestion (`attempt_lab.data.download`):** Fetches the public `openpowerlifting-latest.zip` snapshot and records provenance (`etag`, `last_modified`, `sha256`, `csv_filename`) in `data/raw/manifest.json`.
2. **Canonicalization (`attempt_lab.data.etl`):**
   - Scope (v1): `Event == "SBD"`, `Equipment == "Raw"`, `Tested == "Yes"` (Raw Tested SBD).
   - Filtering: Excludes no-shows (`NS`), doping disqualifications (`DD`), and historical meets without attempt detail. Includes guests (`G`) and retains `DQ` entries with attempts. [ADR-009](decisions.md#adr-009-include-guests-in-performance-data)
   - Deduplication: Multi-division entries (e.g. Junior + Open at the same meet) are collapsed to one physical performance per `(Name, Date, MeetName, Federation, Equipment, Event)`.
   - Age for modeling comes from the consistent numeric age across the retained entries for that performance. Missing or conflicting ages remain unknown. [ADR-010](decisions.md#adr-010-use-reported-age-for-cold-start-strength)
   - The meet table also provides retrospective age estimates and their source dates for historical analysis. Forecasts use the observed age field. [ADR-011](decisions.md#adr-011-label-ages-estimated-from-later-meets)
   - Outputs:
     - `data/processed/meets.parquet`: One row per physical meet entry, enriched with strictly causal longitudinal fields (`prior_meet_count`, `days_since_prev_meet`).
     - `data/processed/attempts.parquet`: Long-format table of 9 attempt slots `(lift, attempt_num)` per `meet_entry_id`, with signed-attempt parsing, legal jump calculations, and anomaly flags.

## Temporal Split Protocol

All feature engineering, calibration, and model selection respect strict chronological order:

- **Train:** `Date <= 2023-12-31`
- **Validation:** `2024-01-01 <= Date <= 2024-12-31`
- **Test:** `Date >= 2025-01-01`

No random row splits or lifter-grouped random splits are permitted, because talent depth, federation rules, and scoring distributions shift over time.

## Three-Stage Modeling & Decision Pipeline

### Stage 1: Longitudinal Latent Strength Prior
Estimates pre-meet strength $(\mu_{\ell}, \sigma_{\ell})$ for each lift using strictly earlier results.
- **Implemented baseline.** Predict the best successful load in the next meet. Compare the same estimate with fixed and gap-dependent uncertainty. Use the prior population for a lift with no earlier make. [Lab Log 03](log/03-longitudinal-strength-priors.md)
- **Weigh-in variant.** Compare the current weigh-in with the one paired to the previous best and use a fitted per-lift adjustment to the estimate. Use the baseline estimate when either weight is unknown or the change is outside the fitted range. [ADR-008](decisions.md#adr-008-use-weigh-in-changes-as-optional-strength-context)
- **Cold-start age variant.** For a lift with no prior best, smooth earlier first bests by reported age within sex and lift. Use the population estimate for missing or sparsely supported ages. [ADR-010](decisions.md#adr-010-use-reported-age-for-cold-start-strength)
- **Cold-start bodyweight variant.** Adjust the age-based estimate by measured weigh-in within the age group's supported range. Compare its strength estimates and downstream opener probabilities. [ADR-017](decisions.md#adr-017-evaluate-cold-start-strength-and-openers-separately)
- **Returning-age variant.** Learn changes in best by age and time away from earlier stable weigh-ins. This adds a multiplier to the existing estimate. Held-out gains concentrate in younger lifters. [ADR-012](decisions.md#adr-012-test-age-and-time-away-for-returning-lifters)
- **Planned model.** Improve the estimate using pre-meet context and earlier trajectories. Model what makes and misses reveal about latent capacity. Evaluate probabilistic predictions with NLL, CRPS, and empirical coverage.

### Stage 2: Calibrated Monotonic Attempt-Make Model
Estimates $p_k(w) = P(\text{make}_k \mid w_k = w, \text{prior}, \text{in-meet state})$.
- **Selection-bias problem:** Because OpenPowerlifting lacks bar-speed/RPE annotations, lifters who take large Attempt 1 → 2 jumps are self-selected for easy openers. Unconstrained classifiers invert the true load-response curve.
- **Models tested.**
  1. **Structural Bayesian Latent-Capacity Model.** Rescale the Gaussian strength prior by lift and model each result as capacity plus Gaussian execution noise clearing the attempted load. Update the capacity distribution with earlier same-lift outcomes using one-dimensional quadrature. [Lab Log 04](log/04-calibrated-monotonic-attempt-model.md#structural-capacity-comparison)
  2. **Monotonic GBDT:** `LightGBM` constrains absolute load, load relative to the strength mean, and load in prior standard deviations. Isotonic calibration uses the 2024 validation split and preserves a non-increasing load response. [Lab Log 04](log/04-calibrated-monotonic-attempt-model.md)
- **Audit metrics:** Brier score, log-loss, Expected Calibration Error (ECE), and monotonicity verification on a fixed sweep of standard loads. [ADR-006](decisions.md#adr-006-standard-load-sweeps-and-record-attempts)
- **Planner starting point.** The first Stage 3 benchmark uses calibrated LightGBM. The structural model provides an interpretable comparison for updating after attempts. [ADR-014](decisions.md#adr-014-start-the-planner-with-calibrated-lightgbm)
- **Meet-day context.** An expanded LightGBM variant uses earlier same-lift outcomes and completed squat and bench results as they become available. Its load constraints and evaluation follow the existing protocol. [ADR-015](decisions.md#adr-015-use-earlier-results-as-meet-day-context)
- **Competition history.** The history-eligible model also uses earlier same-lift bests
  and outcomes to describe progression and make rates. These features are available
  before the meet and stay fixed across candidate weights.
  [ADR-019](decisions.md#adr-019-include-earlier-meets-in-the-attempt-model)

### Stage 3: Exact 3-Attempt MDP + 3rd-Deadlift Game Engine
- **Eligibility.** A lift requires a recorded make on a strictly earlier meet date.
  Use this cohort for the model baseline, probability calibration, and planner replay.
  Report how much of the observed cohort the history requirement covers.
  [ADR-018](decisions.md#adr-018-require-prior-same-lift-history)
- **Single-lifter DP.** Exact backward induction over the available loads at each of three attempts optimizes either of these objectives, with a solve-time target under 1 ms. The candidate set includes standard loads and any off-grid loads the lifter is eligible to take for a record. [ADR-006](decisions.md#adr-006-standard-load-sweeps-and-record-attempts)
  - Expected total minus bomb-out penalty $\lambda \cdot \mathbb{1}[\text{Total} = 0]$ (sweeping $\lambda$ yields the risk-reward Pareto frontier).
  - Qualifying total probability $\mathbb{1}[\text{Total} \ge T_{\text{QT}}]$.
- **Multi-lifter solver:** Monte Carlo podium simulation and best-response / Nash-style 3rd-deadlift selection accounting for live subtotals and bodyweight tiebreakers.

## Serving Plan (`andrew.fan`)

Export lightweight model weights (<2 MB ONNX or JSON parameters) for zero-backend browser inference via a Web Worker / ONNX Runtime Web, paired with live OpenPowerlifting lifter lookup via `/api/liftercsv/<slug>`.
