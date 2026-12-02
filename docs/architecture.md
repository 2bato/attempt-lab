# System Architecture

## Problem Statement

Given a lifter's historical competition record prior to meet day and their live attempt outcomes during a meet, choose attempt weights $w_1, w_2, w_3 \in 2.5\,\mathbb{Z}_{>0}$ for Squat, Bench, and Deadlift to optimize a meet objective (expected total with bomb-out penalty, qualifying-total probability, or podium/win probability).

## Data Layer

1. **Ingestion (`attempt_lab.data.download`):** Fetches the public `openpowerlifting-latest.zip` snapshot and records provenance (`etag`, `last_modified`, `sha256`, `csv_filename`) in `data/raw/manifest.json`.
2. **Canonicalization (`attempt_lab.data.etl`):**
   - Scope (v1): `Event == "SBD"`, `Equipment == "Raw"`, `Tested == "Yes"` (Raw Tested SBD).
   - Filtering: Excludes `Place` in `{"NS", "G", "DD"}` and historical meets lacking individual attempt columns (`Squat1Kg..Deadlift3Kg`). Explicitly retains `Place == "DQ"` (bomb-outs) to avoid survivorship bias.
   - Deduplication: Multi-division entries (e.g. Junior + Open at the same meet) are collapsed to one physical performance per `(Name, Date, MeetName, Federation, Equipment, Event)`.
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
Predicts each lifter's pre-meet true 1RM distribution $(\mu_{\ell}, \sigma_{\ell})$ for $\ell \in \{\text{Squat}, \text{Bench}, \text{Deadlift}\}$ using only meets strictly prior to `Date`:
- **Baseline:** Exponentially weighted recency estimate with time-decay variance.
- **Primary:** Distributional GBDT / sequence model trained with Gaussian or Student-$t$ NLL (and right-censored handling for bomb-outs), evaluated on NLL, CRPS, and 50%/80%/90% empirical coverage.

### Stage 2: Calibrated, Strictly Monotonic Attempt-Make Model
Estimates $p_k(w) = P(\text{make}_k \mid w_k = w, \text{prior}, \text{in-meet state})$.
- **Selection-bias problem:** Because OpenPowerlifting lacks bar-speed/RPE annotations, lifters who take large Attempt 1 → 2 jumps are self-selected for easy openers. Unconstrained classifiers invert the true load-response curve.
- **Solution:** Compare and combine:
  1. **Structural Bayesian Latent-Capacity Model:** Meet-day capacity $C_{\ell} \sim \mathcal{N}(\hat{\mu}_{\ell} + \delta_{\text{day}}, \hat{\sigma}_{\ell}^2)$ with execution noise $\varepsilon_k$, updated via 1D quadrature after each observed attempt.
  2. **Monotonic GBDT:** `LightGBM` with strict negative monotonicity constraints on absolute and relative load, post-hoc calibrated on the 2024 validation split.
- **Audit metrics:** Brier score, log-loss, Expected Calibration Error (ECE), and strict monotonicity verification.

### Stage 3: Exact 3-Attempt MDP + 3rd-Deadlift Game Engine
- **Single-lifter DP:** Because legal increments are 2.5 kg steps over a 3-attempt horizon, exact backward induction computes the optimal policy in under 1 ms for:
  - Expected total minus bomb-out penalty $\lambda \cdot \mathbb{1}[\text{Total} = 0]$ (sweeping $\lambda$ yields the risk-reward Pareto frontier).
  - Qualifying total probability $\mathbb{1}[\text{Total} \ge T_{\text{QT}}]$.
- **Multi-lifter solver:** Monte Carlo podium simulation and best-response / Nash-style 3rd-deadlift selection accounting for live subtotals and bodyweight tiebreakers.

## Serving Plan (`andrew.fan`)

Export lightweight model weights (<2 MB ONNX or JSON parameters) for zero-backend browser inference via a Web Worker / ONNX Runtime Web, paired with live OpenPowerlifting lifter lookup via `/api/liftercsv/<slug>`.
