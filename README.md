# Attempt Lab

Calibrated powerlifting attempt selection, longitudinal strength priors, and meet-day game theory built on the OpenPowerlifting dataset.

Designed both as an open-source research codebase and a documented lab log for an interactive case study on [andrew.fan](https://andrew.fan/powerlifting).

## Architecture

```
OpenPowerlifting Bulk ZIP (~3.5M+ rows)
        │
        ▼
[Offline ETL: Polars + DuckDB → Parquet]
  • Scope: Raw Tested SBD (Equipment=Raw, Event=SBD, Tested=Yes)
  • Dedupe multi-division entries per meet
  • Retain bomb-outs (DQ); exclude NS / G / DD
  • Strict temporal splits (≤2023 train / 2024 val / ≥2025 test)
        │
        ├──► Stage 1: Longitudinal Strength Prior ──► (μ_S, σ_S), (μ_B, σ_B), (μ_D, σ_D)
        │
        ├──► Stage 2: Calibrated Monotonic Attempt Model ──► P(make_k | load, prior, state)
        │
        └──► Stage 3: Exact 3-Attempt MDP + 3rd-Deadlift Podium Solver
```

## Repo Layout

```
attempt-lab/
├── docs/
│   ├── architecture.md          # Full 3-stage modeling & serving design
│   ├── decisions.md             # Architecture & data decision log (ADRs)
│   ├── figures/                 # Blog-ready audit & evaluation figures
│   └── log/                     # Chronological lab-log entries
├── src/attempt_lab/
│   ├── config.py                # Paths, constants, temporal split boundaries
│   ├── data/
│   │   ├── download.py          # Idempotent OpenPowerlifting snapshot fetcher
│   │   └── etl.py               # Polars ETL -> meets.parquet & attempts.parquet
│   ├── analysis/
│   │   └── audit.py             # Empirical diagnostics, selection-bias audit & plots
│   ├── eval/attempts.py         # Held-out scores and legal load sweeps
│   └── models/naive.py          # Unconstrained LightGBM baseline
├── tests/
│   └── test_etl_invariants.py   # Data invariants & unit tests
├── Makefile
└── pyproject.toml
```

## Quickstart

```bash
uv sync
make all
```

Individual targets:

- `make download` — fetch `openpowerlifting-latest.zip`, extract CSV, write `data/raw/manifest.json`
- `make etl` — build `data/processed/meets.parquet`, `attempts.parquet`, and `etl_summary.json`
- `make audit` — compute `data/processed/audit_metrics.json` and regenerate `docs/figures/*.png`
- `make baseline` — fit the unconstrained LightGBM model and write `data/processed/naive_attempt_evaluation.json` from the existing attempt Parquet
- `make strength` — export per-lift priors and score the fixed and gap-aware models on later meets
- `make strength-figure` — regenerate the strength-prior case study figure
- `make strength-v2` — fit 5-fold OOF Stage 1 v2 heteroscedastic log-scale priors and score against Stage 1 v1
- `make strength-v2-figure` — regenerate `docs/figures/06_stage1_v2_heteroscedastic_priors.png`
- `make monotonic` — regenerate the strength priors, fit and calibrate both constrained LightGBM variants, and write the evaluation and model bundle
- `make structural` — regenerate the strength priors and backtest the latent-capacity model with and without attempt updates
- `make attempt-context` — after `make monotonic`, compare earlier-attempt and completed-lift features on the same splits and load sweep
- `make attempt-calibration` — after `make attempt-context`, compare pooled and per-slot calibration with the saved booster
- `make cold-bodyweight` — after `make attempt-context`, backtest bodyweight-aware cold-start strength and opener predictions
- `make attempt-longitudinal` — compare the latest-best and full-history models on attempts with a prior same-lift make
- `make load-response` — after `make attempt-longitudinal` and `make structural`, audit calibration by load and compare fixed-state curves
- `make attempt-capacity` — after `make attempt-longitudinal`, compare larger constrained boosters on the same history-eligible cohort
- `make attempt-v2` — after `make attempt-capacity`, evaluate `-1`-constrained jump ratios, pre-meet context, and slot-partitioned boosters
- `make attempt-v2-figure` — regenerate `docs/figures/05_stage2_progression_and_load_response.png`
- `make attempt-s1v2` — evaluate Stage 2 with Stage 1 v2 priors, `weight_over_career_pr`, and `2023`-early-stopped tuning
- `make attempt-effort` — after `make attempt-s1v2`, compare strength-relative earlier-attempt features, including calibration on small third-deadlift jumps
- `make attempt-reliability` — after `make attempt-effort`, compare make-rate history adjusted for the difficulty of past loads
- `make smooth-response` — after `make attempt-effort`, compare a contextual logistic load curve with the working LightGBM reference
- `make model-alternatives` — after `make smooth-response`, compare shared readiness, monotone splines, and historical jump selection
- `make attempt-small-jump` — after `make attempt-effort`, compare 2× small third-deadlift training weights with equal weights
- `make attempt-recency` — after `make attempt-effort`, compare five-year recency training weights with equal weights
- `make attempt-blend` — after `make model-alternatives`, compare a fixed reference/readiness blend with the reference
- `make sequence-net` — after `make attempt-effort`, compare a causal PyTorch GRU, LightGBM ensembles, and optional context ([Lab Log 08](docs/log/08-monotonic-sequence-net.md))
- `make planner-correction` — benchmark vectorized `LiftTree.solve` latency, smooth readiness blending, and upper-tail support correction on `2025–2026` test and Nationals/Worlds replays ([Lab Log 13](docs/log/13-sparse-correction-and-fast-solver.md))
- `make planner-correction-figure` — regenerate `docs/figures/07_planner_pareto_and_worlds_curve.png`
- [Fresh attempt holdout](docs/log/07-fresh-attempt-holdout.md) — compare the frozen reference, small-jump refit, and blend on a later OpenPowerlifting export
- `make test` — run `pytest` invariants
- `make lint` — run `ruff check`

On macOS, install the OpenMP runtime with `brew install libomp` before running the
LightGBM targets. Each installs the modeling extra.

## Milestones

- [x] **Milestone 1 — Data Pipeline & Diagnostics:** Reproducible Polars/DuckDB ETL, data-invariant test suite, and empirical selection-bias audit ([Lab Log 01](docs/log/01-openpowerlifting-data-audit.md))
- [x] **Milestone 2 — Stage 1 & 2 Models:** Longitudinal strength prior + calibrated monotonic attempt-make models with strict temporal backtests
  - [x] Freeze attempt evaluation and measure where the unconstrained baseline fails ([Lab Log 02](docs/log/02-why-naive-attempt-models-fail.md))
  - [x] Backtest fixed and gap-aware longitudinal priors ([Lab Log 03](docs/log/03-longitudinal-strength-priors.md))
  - [x] Backtest the effect of weigh-in changes ([Lab Log 03 follow-up](docs/log/03-longitudinal-strength-priors.md#follow-up-on-weigh-in-changes))
  - [x] Test separate adjustments for lighter and heavier weigh-ins ([Lab Log 03](docs/log/03-longitudinal-strength-priors.md#selecting-an-adjustment-by-weigh-in-direction))
  - [x] Test recorded age for lifters with no prior competition best ([Lab Log 03](docs/log/03-longitudinal-strength-priors.md#age-and-the-cold-start-prior))
  - [x] Test measured bodyweight for cold-start strength and opener predictions ([Lab Log 03](docs/log/03-longitudinal-strength-priors.md#bodyweight-and-the-cold-start-prior))
  - [x] Test age and time away for returning lifters ([Lab Log 03](docs/log/03-longitudinal-strength-priors.md#age-and-time-away-for-returning-lifters))
  - [x] Estimate missing ages for historical analysis ([ADR-011](docs/decisions.md#adr-011-label-ages-estimated-from-later-meets))
  - [x] Fit and calibrate monotonic LightGBM and compare strength priors ([Lab Log 04](docs/log/04-calibrated-monotonic-attempt-model.md))
  - [x] Backtest the structural latent-capacity model on the same attempt protocol ([Lab Log 04](docs/log/04-calibrated-monotonic-attempt-model.md#structural-capacity-comparison))
  - [x] Backtest earlier-attempt and completed-lift context ([Lab Log 04](docs/log/04-calibrated-monotonic-attempt-model.md#earlier-attempts-and-completed-lifts))
  - [x] Compare strength-relative earlier attempts and audit small third-deadlift jumps ([ADR-023](docs/decisions.md#adr-023-include-strength-relative-earlier-attempts))
  - [x] Compare history-based make rates adjusted for earlier attempt difficulty ([Lab Log 06](docs/log/06-stage1-v2-heteroscedastic-priors.md#difficulty-adjusted-attempt-history))
  - [x] Compare smooth logistic load-response curves with constrained LightGBM at matched capacity ([Lab Log 06](docs/log/06-stage1-v2-heteroscedastic-priors.md#a-smooth-logistic-curve-for-each-attempt-state))
  - [x] Evaluate shared meet readiness, monotone splines, and historical jump-choice support ([Lab Log 06](docs/log/06-stage1-v2-heteroscedastic-priors.md#shared-readiness-monotone-splines-and-historical-weight-choice))
  - [x] Run separate targeted weights, recency weights, and blend experiments ([Lab Log 06](docs/log/06-stage1-v2-heteroscedastic-priors.md#separate-training-weight-and-blend-experiments))
- [x] **Milestone 3 — MDP & Podium Backtest:** Exact 3-attempt DP, Pareto frontier, and 3rd-deadlift game solver replayed on Nationals/Worlds meets
  - [x] Check calibration separately by lift and attempt slot before the planner replay ([Lab Log 04](docs/log/04-calibrated-monotonic-attempt-model.md#calibration-by-lift-and-attempt))
  - [x] Establish the history-eligible model benchmark and compare latest-best with full-history features ([Lab Log 04](docs/log/04-calibrated-monotonic-attempt-model.md#using-the-full-recorded-competition-history))
  - [x] Audit load-response sensitivity and compare larger constrained boosters ([ADR-020](docs/decisions.md#adr-020-benchmark-the-planner-with-load-response-sensitivity))
  - [x] Add constrained jump ratios, pre-meet context, and test slot-partitioned boosters ([Lab Log 05](docs/log/05-stage2-feature-and-slot-upgrades.md))
  - [x] Upgrade Stage 1 to learned heteroscedastic log-scale priors and tune Stage 2 ([Lab Log 06](docs/log/06-stage1-v2-heteroscedastic-priors.md))
  - [x] Replay all nine attempt decisions at CanPL Nationals with the frozen model ([Lab Log 09](docs/log/09-nationals-attempt-replay.md))
  - [x] Replay Tung Hsuan Yen's nine makes and the fifth-place deadlift threshold ([Lab Log 10](docs/log/10-yen-nationals-attempt-replay.md))
  - [x] Compare the exact three-attempt planner with observed choices and sweep bomb-out penalties ([Lab Log 11](docs/log/11-planner-and-final-round.md))
  - [x] Add and test eligible record-chip loads in the planner and historical replay ([ADR-006](docs/decisions.md#adr-006-standard-load-sweeps-and-record-attempts))
  - [x] Replay fixed-call placement choices at CanPL Nationals and IPF Worlds ([Lab Log 11](docs/log/11-planner-and-final-round.md#final-deadlift-placement))
  - [x] Audit historical support for heavy openers and rare jumps ([Lab Log 12](docs/log/12-planner-historical-support.md))
  - [x] Validate a monotone load-response correction in sparse states and benchmark a faster solve before live planning ([Lab Log 13](docs/log/13-sparse-correction-and-fast-solver.md), [ADR-024](docs/decisions.md#adr-024-vectorize-exact-dp-and-adopt-pure-readiness-smoothing-smooth_blend-for-live-planning))
- [ ] **Milestone 4 — Web App & Write-up:** Export compact model artifacts and launch interactive planner + technical post on `andrew.fan`
  - [x] Replay Austin Perkins at Sheffield V with the frozen Nationals model and verified record-chip loads ([Lab Log 14](docs/log/14-sheffield-v-attempt-replay.md))
  - [x] Draft the technical article and both replays on the local website at `/blog/attempt-lab` (personal-website commit `a6d1992`)
  - [x] Use Will Ball's 93 kg Open Worlds replay in the article so both cases compare class totals ([Lab Log 15](docs/log/15-will-ball-open-worlds-replay.md))
