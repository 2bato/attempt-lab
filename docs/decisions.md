# Decision Log

Lightweight Architecture Decision Records (ADRs) capturing key modeling and engineering choices as the project evolves.

---

## ADR-001: Restrict v1 Scope to `Equipment == "Raw"`, `Event == "SBD"`, and `Tested == "Yes"`
- **Status:** Accepted (Milestone 1)
- **Context:** OpenPowerlifting covers raw, wraps, single-ply, multi-ply, single-lift events, and both drug-tested and untested federations. Tested vs. untested meets differ meaningfully in weigh-in windows (2-hour IPF/CPU/USAPL vs. 24-hour untested water cuts), peaking/progression variance, and equipment/judging norms (e.g., stiff bars & walkouts vs. deadlift bars & monoliths).
- **Decision:** Filter v1 to `Event == "SBD"`, `Equipment == "Raw"`, and `Tested == "Yes"`, retaining `Federation` as a feature.
- **Consequences:** Cleaner physiological and ruleset homogeneity, direct alignment with drug-tested IPF/CPU/USAPL competition, and still ~749K deduped entries (~6.65M taken attempts). Untested, single-lift, and equipped slices remain clean future extensions.

## ADR-002: Retain Bomb-Outs (`Place == "DQ"`) and Exclude `NS` / `G` / `DD`
- **Status:** Accepted (Milestone 1)
- **Context:** Standard analyses often filter on `TotalKg.is_not_null()`, which silently discards every lifter who bombed out (0/3 on at least one lift).
- **Decision:** Exclude only `Place` in `{"NS", "G", "DD"}` (no-shows, guest lifters without standard placing, doping/rule disqualifications unrelated to attempt execution) and **explicitly keep `Place == "DQ"`** and rows with taken attempts even when `TotalKg` is null.
- **Consequences:** Preserves true tail-risk / bomb-out probabilities required by the Stage 3 MDP. Requires careful handling of null `TotalKg` in Stage 1 evaluation (e.g., evaluating per-lift bests or censored likelihoods).

## ADR-003: Deduplicate Multi-Division Entries to Physical Performances
- **Status:** Accepted (Milestone 1)
- **Context:** A lifter entering both Junior and Open divisions at the same meet generates two rows in OpenPowerlifting with identical `Squat1Kg..Deadlift3Kg` values.
- **Decision:** Deduplicate on `(Name, Date, MeetName, Federation, Equipment, Event)` using a deterministic tie-break (most non-null attempts, non-null total, lowest numeric place, lexicographical division) while storing `divisions_count`.
- **Consequences:** Prevents double-counting attempts in training/calibration and avoids leaking same-meet outcomes inside longitudinal features.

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
