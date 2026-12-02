# 05 — Constrained Jump Ratios, Pre-Meet Context, and Slot Partitioning

Adding four `-1`-constrained jump features (`jump_kg`, `jump_pct`, `weight_over_opener`, `weight_over_typical_best`) and strictly pre-meet lifter/federation context lowered 2025–2026 test log loss from `0.42212` to **`0.41846`** (`0.78978` ROC AUC) with **0 / 171,256** monotonicity violations, while eliminating the `+8.02 pp` overprediction on third-deadlift jumps above 10% (`-0.03 pp` pooled, `-0.54 pp` slot-calibrated).

Partitioning into separate slot or lift-slot boosters did not beat the shared `full_context` booster on 2024 raw log loss (`0.41916` vs. `0.41926` and `0.42019`), so a single `2.12 MB` booster stays the Stage 2 winner ([ADR-021](../decisions.md#adr-021-adopt-full-context-jump-constrained-booster)).

![Stage 2 progression: fixing monotonicity and jump-tail calibration](../figures/05_stage2_progression_and_load_response.png)

## Experiment Ladder

All challengers use the exact same history-eligible cohort (`2,336,616` train attempts through 2023, `603,933` validation attempts in 2024, `1,139,679` holdout test attempts in 2025–2026), fixed `300`-tree / `63`-leaf capacity (`learning_rate = 0.05`, `monotone_constraints_method = "basic"`), and pooled 2024 isotonic calibration (`ADR-019`, `ADR-020`):

1. **`reference`:** Saved `300_trees_63_leaves` booster from [Lab Log 04](04-calibrated-monotonic-attempt-model.md#comparing-lightgbm-capacity).
2. **`jump_constrained`:** Adds `jump_kg`, `jump_pct`, `weight_over_opener`, and `weight_over_typical_best`, all dynamically recomputed from `weight_kg` and constrained to `-1` (non-increasing in load).
3. **`full_context`:** Adds strictly pre-meet features constrained to `0`: `gap_days`, `bodyweight_ratio`, `BodyweightKg`, `age_at_meet`, `prior_meet_count`, `days_since_prev_meet`, `sex_code`, `is_ipf_affiliate`, and `federation_code` (`48` training federations with `>= 5,000` eligible attempts; unseen/null mapped to `0`).
4. **`per_slot_boosters`:** Fits 3 dedicated boosters partitioned by `attempt_num` on the `full_context` feature set (dropping constant/absent slot features per partition).
5. **`per_lift_slot_boosters`:** Fits 9 dedicated boosters partitioned by `(lift, attempt_num)` on `full_context`.

Model selection uses raw 2024 log loss before calibration.

## Held-Out Results

| Model | Size (MB) | 2024 raw log loss | Test log loss | Test Brier | Test ECE (pp) | Test ROC AUC | Increasing steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `reference` (v1 300/63) | 2.06 | 0.42346 | 0.42212 | 0.13445 | 0.206 | 0.78503 | 0 / 171,256 |
| `jump_constrained` | 2.10 | 0.42305 | 0.42163 | 0.13425 | 0.245 | 0.78548 | 0 / 171,256 |
| **`full_context` (selected)** | **2.12** | **0.41916** | **0.41846** | **0.13309** | **0.226** | **0.78978** | **0 / 171,256** |
| `per_slot_boosters` (3) | 6.18 | 0.41926 | 0.41855 | 0.13310 | 0.208 | 0.78963 | 0 / 171,256 |
| `per_lift_slot_boosters` (9) | 18.26 | 0.42019 | 0.41952 | 0.13338 | 0.196 | 0.78827 | 0 / 171,256 |

With per-`(lift, attempt_num)` isotonic calibration applied on top of `full_context`, overall test log loss nudged slightly (`0.41880`, AUC `0.78981`, ECE `0.254 pp`), while third-deadlift calibration improved substantially (below).

## What Changed on Third Deadlifts & Load Curves

Because `reference` had to infer jump ratios indirectly across separate `weight_kg` (`-1`) and `prev_weight_kg` (`0`) splits, it flattened out on heavy jumps and overpredicted `>10%` third-deadlift jumps by `+8.02 pp`. Adding explicit `-1`-constrained jump ratios fixed that immediately, and adding pre-meet context brought third-deadlift ranking from `0.682` to `0.693`:

| Model (2025–2026 test) | DL3 log loss | DL3 ECE (pp) | DL3 AUC | DL3 >10% jump bias (`n=4,358`) | DL3 (0, 2.5%] chip bias (`n=14,144`) | Fixed-state DL3 +5 kg drop (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `reference` (pooled) | 0.62824 | 1.449 | 0.68233 | +8.02 pp | +5.78 pp | 3.18 |
| `jump_constrained` (pooled) | 0.62628 | 1.236 | 0.68487 | +1.22 pp | +6.26 pp | 6.96 |
| `full_context` (pooled) | **0.62150** | 0.790 | 0.69281 | **-0.03 pp** | +5.53 pp | 7.94 |
| `full_context` (slot-cal.) | 0.62163 | **0.494** | 0.69259 | -0.54 pp | +4.64 pp | — |
| `per_slot_boosters` (slot-cal.) | 0.62152 | 0.431 | **0.69308** | -0.72 pp | +4.73 pp | — |

### Honest Residual Caveat
Even with full pre-meet context and slot calibration, tiny **`(0, 2.5%]` third-deadlift chips remain overpredicted by `+4.64 pp` (`+5.53 pp` pooled)** (`n = 14,144`). Without bar speed / RPE data, the model cannot directly see that a 2.5 kg chip usually follows an all-out Attempt 2 grinder—reinforcing why an interactive opener/second RPE control in the web UI is valuable and why Milestone 3 should inspect planner sensitivity on narrow chips.

## Reproduction

Run `make attempt-v2` after `make attempt-capacity`, then `make attempt-v2-figure` to regenerate `docs/figures/05_stage2_progression_and_load_response.png`.

- Inputs (`meets.parquet` `07bc72ef...`, `attempts.parquet` `618eabe3...`, `strength_priors.parquet` `2903bcdf...`, `attempt_capacity_models.json` `fc95e06e...`).
- Outputs: `data/processed/attempt_v2_evaluation.json` and `attempt_v2_models.json` (SHA-256 `4cbd91ea7ad3d183edf72ffc0d2e8f8c3104780ba485010eb3e4d3b260311a77`).
