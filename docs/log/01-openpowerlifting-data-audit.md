# 01 — OpenPowerlifting Data Audit & The Selection-Bias Paradox

Before training a single model, we built a reproducible Polars + DuckDB pipeline over the full OpenPowerlifting bulk export (`openpowerlifting-2026-11-28-8f6b8c6a.csv`, `834.5 MB` uncompressed) to canonicalize meet entries, preserve tail risk, and measure the exact selection bias we need Stage 2 to overcome.

## 1. Ingestion & Deduplication Funnel

| Stage | Rows | Notes |
| :--- | ---: | :--- |
| Raw OpenPowerlifting CSV | 4,079,444 | All equipment, events, and divisions |
| Raw full-meet (`Equipment == "Raw"`, `Event == "SBD"`) | 1,212,104 | Scope for v1 |
| Exclude non-performances (`NS`: 2,109, `G`: 8,642, `DD`: 595) | 1,200,758 | **Retains `DQ` bomb-outs** |
| Require attempt-level columns (`Squat1Kg`, `Bench1Kg`, or `Deadlift1Kg`) | 938,728 | Drops 262,030 summary-only rows |
| **Deduplicated physical meet entries** | **877,180** | **Collapses 61,548 multi-division duplicates** |

Key takeaways from the funnel:
- **Multi-division inflation:** Roughly **6.6%** (`61,548 / 938,728`) of attempt-level rows are duplicate records of the exact same physical performance (e.g., a Junior lifting in both Junior and Open at the same meet). Training on raw rows without deduplicating on `(Name, Date, MeetName, Federation, Equipment, Event)` silently upweights multi-division lifters and corrupts longitudinal history.
- **Bomb-out retention:** We retain **31,468 `DQ` entries** (`3.59%` overall meet bomb-out rate) across **346,510 unique lifters** and **7,766,860 taken attempts**. Dropping `TotalKg == null` would erase virtually all meet-ending failure modes.
- **Sanity check:** Querying `Qiming Fan` returns **7** Raw SBD meets (`2020-01-18` to `2026-03-14`), career-best total **735.0 kg** (**497.51 DOTS**), matching competition records cleanly.

## 2. Strict Chronological Splits

![Annual Raw SBD Meet Entries by Chronological Split](../figures/03_temporal_splits.png)

| Split | Date Range | Meet Entries | Unique Lifters | Bomb-Outs | Bomb-Out Rate |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `train` | `1965-09-04` – `2023-12-24` | 546,210 | 238,821 | 20,179 | 3.69% |
| `val` | `2024-01-01` – `2024-12-29` | 119,213 | 84,424 | 3,969 | 3.33% |
| `test` | `2025-01-01` – `2026-11-22` | 211,757 | 120,327 | 7,320 | 3.46% |

Because competition volume grew exponentially post-2015 (with the visible 2020 dip) and dipped slightly in the partial 2026 snapshot, 2024 and 2025–2026 provide large, modern out-of-time calibration and holdout evaluation sets without temporal leakage.

## 3. Attempt Attrition, Tail Risk, and Data Quirks

![Attempt Attrition and Tail Risk](../figures/02_attempt_funnel_and_bombouts.png)

Overall empirical make rates follow expected fatigue/ceiling gradients across the three lifts:

| Lift | Opener (1) | Second (2) | Third (3) |
| :--- | ---: | ---: | ---: |
| Squat | 88.28% | 83.58% | 66.17% |
| Bench | 91.60% | 80.35% | 47.46% |
| Deadlift | 95.09% | 88.42% | 62.09% |

Conditional on missing early attempts, meet-level bomb-out risk escalates sharply from the **3.59%** baseline:
- **Missed Opener (A1):** `15.90%` (Squat), `20.27%` (Bench), `20.45%` (Deadlift).
- **Missed A1 & A2:** `44.82%` (Squat), `59.16%` (Bench), `57.61%` (Deadlift).

Note also two structural behaviors we surfaced in the audit:
- **Strategic Deadlift 3 passes:** Out of `877,180` entries, `19,500` (`2.22%`) took a 2nd deadlift and skipped their 3rd—of which `18,235` already had a secured total. Passing Deadlift 3 after clinching a placing is a strategic decision, not a physical miss, so Stage 2 must filter skipped slots rather than treating them as failed pulls.
- **Rare rule anomalies:** Only `14` taken attempts out of `7.77M` show a weight decrease and `9` repeat/drop weight after a make (scoring typos/oddities), which we flag rather than silently dropping at ETL time.

## 4. Quantifying the Selection-Bias Paradox

![The Selection-Bias Paradox](../figures/01_selection_bias_paradox.png)

The central hypothesis of this project—that raw attempt data violates monotonicity due to unobserved bar speed (RPE)—shows up unambiguously across hundreds of thousands of lifts:

- **Squat Attempt 2 (after making A1):** Lifters taking a small `(0, 2.5%]` grind jump make it **75.3%** of the time (`n = 16,827`), whereas lifters jumping `(5, 7.5%]` make **86.8%** (`n = 328,143`)—and even `>15%` jumps succeed **81.2%** of the time (`n = 21,380`).
- **Bench Attempt 2 (after making A1):** `(0, 2.5%]` makes **72.3%** (`n = 14,387`) vs. **83.1%** on `(5, 7.5%]` (`n = 275,930`).
- **Deadlift Attempt 2 (after making A1):** `(0, 2.5%]` makes **75.9%** (`n = 17,308`), rising monotonically in the raw data up to **90.8%** at `(10, 12.5%]` (`n = 62,147`) and **90.2%** above `>15%` (`n = 21,933`).
- **Attempt 3 (after making A2):** The same inversion holds for small jumps on Squat (**60.3%** at `(0, 2.5%]` vs. **70.7%** at `(5, 7.5%]`) and Deadlift (**54.7%** at `(0, 2.5%]` vs. **68.6%** above `>15%`).

An unconstrained classifier trained directly on `(jump_pct, weight_kg) -> made` will inherit this inverted curve and tell lifters to take larger jumps to boost their odds of success.

## Next: Milestone 2

With canonical Parquet tables, automated invariant tests, and a clean temporal split in place, Milestone 2 will:
1. Build **Stage 1** longitudinal strength priors $(\mu_\ell, \sigma_\ell)$ from strictly prior meets.
2. Demonstrate an unconstrained baseline failing monotonicity on Stage 2, then resolve the paradox with a **structural Bayesian latent-capacity model** and **monotonically constrained LightGBM**, calibrated on the 2024 validation split.
