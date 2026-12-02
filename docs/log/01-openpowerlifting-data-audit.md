# 01 — OpenPowerlifting Data Audit & The Selection-Bias Paradox

## Later cohort revision

The original audit below used the guest-excluding cohort. Rebuilding the same snapshot
with guests gives 757,018 physical meet entries and 6,713,834 taken attempts, up from
749,412 and 6,646,488. The rebuilt table contains 7,611 guest entries. Five performances
previously represented by a `DQ` division entry now use a guest entry with a recorded
total. The historical audit and figures describe the original cohort. [ADR-009](../decisions.md#adr-009-include-guests-in-performance-data)

Before training a single model, we built a reproducible Polars + DuckDB pipeline over the full OpenPowerlifting bulk export (`openpowerlifting-2026-11-28-8f6b8c6a.csv`, `834.5 MB` uncompressed) to canonicalize drug-tested Raw SBD entries, preserve tail risk, and measure the exact selection bias Stage 2 must overcome.

## 1. Ingestion & Deduplication Funnel

| Stage | Rows | Notes |
| :--- | ---: | :--- |
| Raw OpenPowerlifting CSV | 4,079,444 | All equipment, events, and divisions |
| Raw full-meet (`Equipment == "Raw"`, `Event == "SBD"`) | 1,212,104 | Raw 3-lift entries |
| Drug-tested filter (`Tested == "Yes"`) | 1,007,575 | Excludes 204,529 untested entries (ADR-001) |
| Exclude non-performances (`NS`: 1,761, `G`: 8,321, `DD`: 589) | 996,904 | **Retains `DQ` bomb-outs** |
| Require attempt-level columns (`Squat1Kg`, `Bench1Kg`, or `Deadlift1Kg`) | 797,429 | Drops 199,475 summary-only rows |
| **Deduplicated physical meet entries** | **749,412** | **Collapses 48,017 multi-division duplicates** |

Key takeaways from the funnel:
- **Tested homogeneity:** Filtering to `Tested == "Yes"` keeps **83.1%** of Raw SBD volume while removing federation differences such as 24-hour weigh-in water cuts and untested progression curves.
- **Multi-division inflation:** Roughly **6.0%** (`48,017 / 797,429`) of attempt-level rows are duplicate records of the exact same physical performance (e.g., a Junior lifting in both Junior and Open at the same meet). Training on raw rows without deduplicating on `(Name, Date, MeetName, Federation, Equipment, Event)` silently upweights multi-division lifters and corrupts longitudinal history.
- **Bomb-out retention:** We retain **26,008 `DQ` entries** (`3.47%` overall meet bomb-out rate) across **293,236 unique lifters** and **6,646,488 taken attempts**. Dropping `TotalKg == null` would erase virtually all meet-ending failure modes.
- **Sanity check:** Querying `Qiming Fan` returns all **7** Raw Tested SBD meets (`2020-01-18` to `2026-03-14`, across `CPU`, `AMP`, and `CANPL`), career-best total **735.0 kg** (**497.51 DOTS**), matching competition records cleanly.

## 2. Strict Chronological Splits

![Annual Raw Tested SBD Meet Entries by Chronological Split](../figures/03_temporal_splits.png)

| Split | Date Range | Meet Entries | Unique Lifters | Bomb-Outs | Bomb-Out Rate |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `train` | `1974-04-20` – `2023-12-24` | 462,789 | 200,235 | 16,429 | 3.55% |
| `val` | `2024-01-01` – `2024-12-29` | 102,560 | 72,365 | 3,366 | 3.28% |
| `test` | `2025-01-03` – `2026-11-22` | 184,063 | 103,405 | 6,213 | 3.38% |

Because competition volume grew rapidly post-2015 (with the visible 2020 dip) and dipped slightly in the partial 2026 snapshot, 2024 and 2025–2026 provide large, modern out-of-time calibration and holdout evaluation sets without temporal leakage.

## 3. Attempt Attrition, Tail Risk, and Data Quirks

![Attempt Attrition and Tail Risk](../figures/02_attempt_funnel_and_bombouts.png)

Overall empirical make rates follow expected fatigue/ceiling gradients across the three lifts:

| Lift | Opener (1) | Second (2) | Third (3) |
| :--- | ---: | ---: | ---: |
| Squat | 88.40% | 83.79% | 66.24% |
| Bench | 91.82% | 80.69% | 47.82% |
| Deadlift | 95.25% | 88.60% | 62.07% |

Conditional on missing early attempts, meet-level bomb-out risk escalates sharply from the **3.47%** baseline:
- **Missed Opener (A1):** `15.72%` (Squat), `20.09%` (Bench), `20.14%` (Deadlift).
- **Missed A1 & A2:** `44.79%` (Squat), `59.42%` (Bench), `57.87%` (Deadlift).

Note also two structural behaviors we surfaced in the audit:
- **Strategic Deadlift 3 passes:** Out of `749,412` entries, `15,370` (`2.05%`) took a 2nd deadlift and skipped their 3rd—of which `14,358` already had a secured total. Passing Deadlift 3 after clinching a placing is a strategic decision, not a physical miss, so Stage 2 must filter skipped slots rather than treating them as failed pulls.
- **Rare rule anomalies:** Only `10` taken attempts out of `6.65M` show a weight decrease and `7` repeat/drop weight after a make (scoring typos/oddities), which we flag rather than silently dropping at ETL time.

## 4. Quantifying the Selection-Bias Paradox

![The Selection-Bias Paradox](../figures/01_selection_bias_paradox.png)

The central hypothesis of this project—that raw attempt data violates monotonicity due to unobserved bar speed (RPE)—shows up unambiguously across hundreds of thousands of tested lifts:

- **Squat Attempt 2 (after making A1):** Lifters taking a small `(0, 2.5%]` grind jump make it **75.0%** of the time (`n = 14,306`), whereas lifters jumping `(5, 7.5%]` make **87.1%** (`n = 285,903`)—and even `>15%` jumps succeed **81.4%** of the time (`n = 17,125`).
- **Bench Attempt 2 (after making A1):** `(0, 2.5%]` makes **72.3%** (`n = 12,468`) vs. **83.4%** on `(5, 7.5%]` (`n = 238,465`).
- **Deadlift Attempt 2 (after making A1):** `(0, 2.5%]` makes **75.1%** (`n = 14,689`), rising in the raw data up to **90.9%** at `(7.5, 10%]` (`n = 164,226`) and **90.1%** above `>15%` (`n = 17,787`).
- **Attempt 3 (after making A2):** The same inversion holds for small jumps on Squat (**60.2%** at `(0, 2.5%]` vs. **70.8%** at `(5, 7.5%]`) and Deadlift (**54.9%** at `(0, 2.5%]` vs. **68.0%** at `(5, 7.5%]`).

An unconstrained classifier trained directly on `(jump_pct, weight_kg) -> made` will inherit this inverted curve and tell lifters to take larger jumps to boost their odds of success.

## Next: Milestone 2

With canonical Parquet tables, automated invariant tests, and a clean temporal split in place, Milestone 2 will:
1. Build **Stage 1** longitudinal strength priors $(\mu_\ell, \sigma_\ell)$ from strictly prior meets.
2. Demonstrate an unconstrained baseline failing monotonicity on Stage 2, then resolve the paradox with a **structural Bayesian latent-capacity model** and **monotonically constrained LightGBM**, calibrated on the 2024 validation split.
