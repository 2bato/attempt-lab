# Lab Log 13 — Monotone Plateau Resolution, Upper-Tail Sparse Penalty, and Vectorized DP

> **Date:** 2026-12-02  
> **Stage:** Milestone 3 (Solver Latency, Monotone Smoothing, and Sparse-Tail Validation)  
> **Code:** [`src/attempt_lab/planning/lift.py`](../../src/attempt_lab/planning/lift.py), [`src/attempt_lab/planning/lightgbm.py`](../../src/attempt_lab/planning/lightgbm.py), [`src/attempt_lab/planning/correction.py`](../../src/attempt_lab/planning/correction.py), [`src/attempt_lab/eval/planner_correction.py`](../../src/attempt_lab/eval/planner_correction.py), [`src/attempt_lab/analysis/planner_correction_figure.py`](../../src/attempt_lab/analysis/planner_correction_figure.py)

![Milestone 3 Validation: Risk-Return Frontier and Smooth Plateau Resolution](../figures/07_planner_pareto_and_worlds_curve.png)

## Summary

Two remaining gaps separated Milestone 3 from live-planning readiness before moving to Milestone 4:

1. **Solver throughput and feature assembly speed.** The exact recursive `LiftTree.solve` took a median of `74.558 ms` (`157.928 ms` p95) for a single `lambda` and `1,434.306 ms` (`3,184.366 ms` p95) for a 20-point Pareto sweep across our six CanPL Nationals lifts, while `decision_frame()` built rows via Python tuples and cross-joins.
2. **Tree staircase plateaus and sparse upper-tail extrapolation.** Even with strict `-1` monotone constraints on `weight_kg`, LightGBM step functions produced `49,813` zero-slope adjacent `2.5 kg` steps out of `171,256` (`29.09%`) on the 2025–2026 counterfactual sweep—including a flat plateau across `392.5` to `398.0 kg` in Enahoro Asein's IPF Worlds third-deadlift replay (`18.1926%` across all four weights). Meanwhile, Lab Log 12 showed that rare heavy jumps and low-support choices remained slightly optimistic (`+4.45 pp` bias on `low_choice_later`, `+1.10 pp` on `sparse_upper_later`).

We resolved the throughput bottleneck with a compiled bottom-up array DP and columnar Polars `decision_frame()` construction, cutting single-solve median latency to `0.385 ms` (`~194x` speedup) and 20-point Pareto sweeps to `5.488 ms` (`~261x` speedup) at `1e-12` parity. We then benchmarked a strictly monotone post-hoc correction (`SparseMonotoneScorer`) combining a small `smooth_alpha = 0.02` readiness logistic blend with fitted upper-tail extrapolation penalties. Pure smooth blending (`smooth_blend`) eliminates `99.88%` of flat steps (`49,813` down to `61`, `0.04%`) with zero distortion of expected-total openers, while adding the asymmetric upper-tail penalty (`smooth_and_upper_tail`) fixes historical sparse-tail calibration (`-0.23 pp` vs. `+1.10 pp` bias on `sparse_upper_later`) at the cost of distorting dynamic-programming openers upward (`280.0` to `302.5 kg` for Fan's unlocked expected-total deadlift). Consequently, **`smooth_blend` is selected as the default Milestone 3 scoring rule**, leaving `smooth_and_upper_tail` as an optional audit overlay.

---

## 1. Vectorized Bottom-Up DP & Columnar Feature Assembly

`LiftTree.solve` now compiles the reachable tree DAG once per probability map (`_CompiledTree`, keyed by `(len(self.probabilities), total_edges)` so in-place probability edits invalidate the cache cleanly) into contiguous NumPy layers grouped by depth:

- Each depth layer evaluates `(total_value, neg_bomb, best_weight)` over contiguous make/miss index arrays and resolves exact lexicographic tie-breaking with `_lexmax_first_per_state` (matching the recursive first-seen action convention).
- In [`src/attempt_lab/planning/lightgbm.py`](../../src/attempt_lab/planning/lightgbm.py), `decision_frame()` replaces Python row-tuple loops and `.join(..., how="cross")` with columnar lists, `repeat_by(n).explode(empty_as_null=True)`, and `pl.concat(..., how="horizontal_extend")`.

Across the six CanPL Nationals lifts (`Fan` and `Yen` across Squat, Bench, and Deadlift):

| Stage | Recursive / Baseline Median (ms) | Vectorized Median (ms) | Vectorized p95 (ms) | Max / Speedup |
| :--- | :---: | :---: | :---: | :---: |
| Single `solve(penalty)` | `74.558` (p95 `157.928`, max `166.991`) | **`0.385`** | **`0.560`** | max `0.635 ms` (**~194x**) |
| 20-point Pareto sweep | `1,434.306` (p95 `3,184.366`) | **`5.488`** | **`9.529`** | **~261x** |
| Build unlocked candidate tree | `125.786` (base) | `144.052` (corrected) | — | — |
| Build locked-opener tree | `9.684` (base) | `10.116` (corrected) | — | — |

Exact parity between vectorized `solve` and `_solve_recursive` (`1e-12` tolerance on value, bomb-out risk, and identical winning opener/branch actions, plus mutation cache invalidation) is locked in by `tests/test_planner_correction.py`.

---

## 2. Sparse-State Correction & Monotone Smoothing

In [`src/attempt_lab/planning/correction.py`](../../src/attempt_lab/planning/correction.py), `SparseMonotoneScorer` adjusts LightGBM log-odds inside a strictly monotone log-odds envelope:

1. **Readiness smoothing (`smooth_alpha`):** Blends base LightGBM make probability `p_lgb` with a smooth Normal readiness survival curve anchored at the Stage 1 prior (`loc` and `sd`, monotone and smooth everywhere in load).
2. **Upper-tail sparse-support penalty (`opener_tail_beta`, `later_tail_beta`):** Computes a monotone-increasing upper-tail jump/overshoot proxy (`upper_tail_support`) that activates only above empirical support boundaries and subtracts `beta * s(w)` in logit space.

Both variants were fitted on **Early 2024**, evaluated out-of-sample on **Late 2024**, and refitted on **Full 2024** before frozen evaluation on **2025–2026 Test** (`1,139,679` eligible taken attempts, `171,256` adjacent standard `2.5 kg` sweep pairs):

- **Early 2024 fitted parameters:**
  - `smooth_blend`: `smooth_alpha = 0.02`, `opener_tail_beta = 0.0`, `later_tail_beta = 0.0`
  - `smooth_and_upper_tail`: `smooth_alpha = 0.02`, `opener_tail_beta = 0.015156022963821916`, `later_tail_beta = 0.10255210916453482`
- **Full 2024 fitted parameters:**
  - `smooth_blend`: `smooth_alpha = 0.02`, `opener_tail_beta = 0.0`, `later_tail_beta = 0.0`
  - `smooth_and_upper_tail`: `smooth_alpha = 0.02`, `opener_tail_beta = 0.009760910865795825`, `later_tail_beta = 0.09753694113595632`

### Observed Calibration & Tail Slice Metrics

| Split / Policy | Overall LL | AUC | ECE (pp) | DL3 LL | smDL3 LL / Bias | `low_choice_later` LL / Bias | `sparse_upper_later` LL / Bias |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Late 2024** (`low_choice n=3,398`, `sparse_upper n=1,851`) | | | | | | | |
| `base_lightgbm` | `0.41320` | `0.79152` | `0.228` | `0.61926` | `0.67878` (`+5.69 pp`) | `0.59595` (`+3.67 pp`) | `0.54707` (`+0.42 pp`) |
| `smooth_blend` | `0.41321` | `0.79144` | `0.228` | `0.61925` | `0.67878` (`+5.71 pp`) | `0.59599` (`+3.73 pp`) | `0.54714` (`+0.53 pp`) |
| `smooth_and_upper_tail` | `0.41321` | `0.79145` | `0.240` | `0.61921` | `0.67878` (`+5.71 pp`) | `0.59555` (`+2.93 pp`) | `0.54633` (`-0.94 pp`) |
| **2025–2026 Test** (`n=1,139,679`; `low_choice n=14,074`, `sparse_upper n=7,947`) | | | | | | | |
| `base_lightgbm` | `0.41710` | `0.79179` | `0.203` | `0.62036` | `0.67834` (`+4.89 pp`) | `0.59991` (`+4.45 pp`) | `0.55341` (`+1.10 pp`) |
| `smooth_blend` | `0.41710` | `0.79177` | `0.197` | `0.62032` | `0.67836` (`+4.91 pp`) | `0.59999` (`+4.52 pp`) | `0.55340` (`+1.22 pp`) |
| `smooth_and_upper_tail` | `0.41709` | `0.79177` | `0.203` | `0.62027` | `0.67836` (`+4.91 pp`) | `0.59979` (`+3.70 pp`) | `0.55305` (`-0.23 pp`) |

### Counterfactual `2.5 kg` Load Sweeps (`171,256` pairs on 2025–2026 Test)

- `base_lightgbm`: `0` increasing pairs, **`49,813` flat pairs (`29.09%`)**, mean `+5 kg` drops: `sq1 = 0.93 pp`, `dl1 = 0.56 pp`, `dl3 = 8.07 pp`.
- `smooth_blend`: `0` increasing pairs, **`61` flat pairs (`0.04%`)**, mean `+5 kg` drops: `sq1 = 0.93 pp`, `dl1 = 0.56 pp`, `dl3 = 8.00 pp`.
- `smooth_and_upper_tail`: `0` increasing pairs, **`139` flat pairs (`0.08%`)**, mean `+5 kg` drops: `sq1 = 0.94 pp`, `dl1 = 0.56 pp`, `dl3 = 8.35 pp`.

---

## 3. Nationals & IPF Worlds Replays: Why `smooth_blend` Wins for Planning

Replaying CanPL Nationals (`Fan` and `Yen`) and Enahoro Asein's `392.5` to `398.0 kg` IPF Worlds 3rd-deadlift record chip shows why global log-loss accuracy on rare jumps does not automatically yield better multi-stage DP policies:

- **Enahoro Asein (IPF Worlds 83 Open, DL3 `392.5 -> 398.0 kg`):** `base_lightgbm` is completely flat at `18.1926%` across `392.5`, `395.0`, `397.5`, and `398.0 kg`, giving the DP zero reason to distinguish the chip from `392.5 kg` in make probability. Both `smooth_blend` and `smooth_and_upper_tail` restore strict decay (`18.3724% -> 18.3562% -> 18.3403% -> 18.3372%`).
- **Qiming Fan (CanPL Nationals):**
  - `base_lightgbm` and `smooth_blend` align closely: unlocked deadlift EV opener `280.0 kg` (`E[Total] = 744.8 kg`, `best_dl3 = 315.0 kg`, `p_min = 31.6%`), unlocked target `315.0 kg` (`97.0%` vs. `96.9%`), locked-opener target `280.0 kg` (`71.1%` vs. `71.2%`), and matching squat frontier openers `267.5 / 265.0 / 242.5 / 227.5 kg`.
  - `smooth_and_upper_tail` learns a much steeper upper-tail penalty on later attempts (`later_tail_beta = 0.0975` vs. `opener_tail_beta = 0.0098`). Under three-attempt dynamic programming, penalizing big later jumps pushes the optimizer upstream into **heavier openers**—shifting Fan's unlocked deadlift EV opener from `280.0` to `302.5 kg` (lower `E[Total] = 744.0 kg` and `67.6%` locked-target reachability) and shifting the `penalty = 1000` squat opener up from `242.5` to `247.5 kg` (`0.49%` vs. `0.39%` bomb-out). This is the exact same asymmetric-conditioning distortion identified in [Lab Log 12](12-planner-historical-support.md).
- **Tung Hsuan Yen (CanPL Nationals):** Across `base_lightgbm`, `smooth_blend`, and `smooth_and_upper_tail`, unlocked deadlift EV opener stays at `282.5 kg`, unlocked target at `295.0 kg` (`98.0% / 98.0% / 97.9%`), locked-opener target at `262.5 kg` (`83.9% / 84.0% / 82.7%`), and `best_dl3 = 295.0 kg` (`p_min = 51.4% / 51.6% / 51.6%`).

Accordingly, **`smooth_blend` (`alpha = 0.02`, `beta = 0`) is selected as the default planner scoring layer** (`ADR-024`): it eliminates `99.88%` of staircase plateaus, gives Asein's Worlds chip curve clean monotone slope, improves 2025–2026 ECE (`0.197 pp` vs. `0.203 pp`), and preserves balanced three-attempt openers.

---

## Reproduction

```bash
DYLD_LIBRARY_PATH=$PWD/.local/libomp/23.1.6/lib .venv/bin/python -m attempt_lab.eval.planner_correction
.venv/bin/python -m attempt_lab.analysis.planner_correction_figure
```

Outputs are written to `data/processed/planner_correction_evaluation.json` and [`docs/figures/07_planner_pareto_and_worlds_curve.png`](../figures/07_planner_pareto_and_worlds_curve.png).
