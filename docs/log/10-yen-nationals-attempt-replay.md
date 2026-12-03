# Tung Hsuan Yen at the 2026 CanPL Nationals

Yen went **9 for 9** at 82.03 kg in the men's 83 kg Open class, with a
250 kg squat, 200 kg bench, and 287.5 kg deadlift for **737.5 kg** and sixth
place. OpenPowerlifting dates the Nationals entry March 14, 2026. His prior
raw tested full-power meet in the model's records was Westerns, 160 days
earlier, where he totaled 722.5 kg at 81.78 kg. The replay uses nine earlier
full-power meets and the same frozen LightGBM and pooled 2024 calibration
as the [Fan case study](09-nationals-attempt-replay.md).
[OpenPowerlifting profile](https://www.openpowerlifting.org/u/tunghsuanyen) · [Official results](https://data.powerlifting.ca/results/2026/1511-canpl-nationals-2026)

## Before lifting

The pre-meet strength forecasts summed to **726.9 kg**. All three recorded
bests finished above their forecast means and within their central 80% ranges.
The squat accounted for the largest gap, at 5.2 kg above forecast.

![Pre-meet forecast means and central 80% ranges alongside Yen's recorded bests.](../figures/10_yen_nationals_strength_forecast.png)

| Lift | Last meet best | Forecast best, mean | Central 80% range | Nationals best |
| --- | ---: | ---: | ---: | ---: |
| Squat | 242.5 | 244.8 | 231.5–258.4 | 250 |
| Bench | 197.5 | 197.2 | 188.8–205.8 | 200 |
| Deadlift | 282.5 | 284.9 | 262.1–308.3 | 287.5 |

| Opener | Called load | Forecast before lifting | Forecast at the platform |
| --- | ---: | ---: | ---: |
| Squat | 227.5 kg | 96.3% | 96.3% |
| Bench | 185 kg | 90.5% | 95.1% |
| Deadlift | 262.5 kg | 91.4% | 96.0% |

The bench and deadlift openers each gained about five percentage points in
the forecasts once the previous lifts were complete. The pre-meet opener
forecasts treat those results as missing. The platform forecasts use the
observed results through that point in the meet.

## All nine attempts

Each panel and row holds the prior results fixed and changes the called load
for that attempt alone. The next state follows the actual meet, so changing
a second here leaves the third in its observed context.

![Load-response curves for all nine attempts, with recorded calls, pre-meet opener forecasts, and eligible bench record chips.](../figures/10_yen_nationals_attempt_forecasts.png)

| Attempt | Lighter option | Actual call and make forecast | Heavier option |
| --- | ---: | ---: | ---: |
| Squat 1 | 225 · 96.3% | 227.5 · 96.3% | 232.5 · 95.5% |
| Squat 2 | 235 · 92.6% | 240 · 92.5% | 245 · 91.2% |
| Squat 3 | 247.5 · 76.4% | 250 · 76.4% | 255 · 70.4% |
| Bench 1 | 182.5 · 95.5% | 185 · 95.1% | 187.5 · 94.5% |
| Bench 2 | 190 · 85.8% | 192.5 · 85.8% | 197.5 · 82.3% |
| Bench 3 | 197.5 · 58.7% | 200 · 58.4% | 202.5 · 53.0% |
| Deadlift 1 | 260 · 96.0% | 262.5 · 96.0% | 267.5 · 95.8% |
| Deadlift 2 | 270 · 91.7% | 275 · 91.6% | 282.5 · 90.5% |
| Deadlift 3 | 285 · 64.2% | 287.5 · 62.3% | 295 · 51.4% |

**Squat.** After making 240 kg, he called 250 kg and added 7.5 kg to his
previous best. The model gives 252.5 kg a 75.2% make chance, close to the
76.4% at 250. The 260 kg option had a 58.4% forecast and maximized expected
kilos added within the squat-three sweep.

**Bench.** The jump from 192.5 to 200 kg took his best 2.5 kg above Westerns.
The model sees little difference between 197.5 and 200 kg in this state.
The verified 205 kg Open national bench record makes 205.5 kg the first
record-chip option. It scored 43.4% as a third, versus 58.4% at 200 kg.
The squat and deadlift national records were outside the swept loads.
[CanPL Open national records](https://www.powerlifting.ca/national-records/classic/men/open) · [IPF record loading rules](https://www.powerlifting.sport/fileadmin/ipf/data/rules/technical-rules/english/2026_IPF_Technical_Rulebook__effective_01_March_2026__v3.pdf#page=33)

**Deadlift.** The 275 kg second banked a 725 kg total. His 287.5 kg third
added 12.5 kg to that total and raised his deadlift best by 2.5 kg over
the 285 kg he made at 2024 Nationals. The model gave 287.5 and 290 kg
the same 62.3% forecast. Those equal scores illustrate the model's
limited resolution between nearby loads. It uses earlier makes and
misses and has no bar-speed or RPE input.
[CanPL lifter results](https://data.powerlifting.ca/lifters/9966-tung-hsuan-yen)

## The third-deadlift decision

Timothy Zelensky finished fifth on 745 kg at 82.41 kg. With 450 kg from
squat and bench, Yen needed **295 kg** to tie him and take fifth on the
bodyweight tiebreak. His actual 287.5 kg call scored 62.3%, compared with
51.4% for 295 kg. The 295 kg option also gave the highest expected kilos
added in the sweep, within 0.1 kg of the 292.5 kg option. These are
single-attempt comparisons with everyone else's final results held fixed.
[Official results](https://data.powerlifting.ca/results/2026/1511-canpl-nationals-2026) · [IPF tiebreak rule](https://www.powerlifting.sport/fileadmin/ipf/data/rules/technical-rules/english/2026_IPF_Technical_Rulebook__effective_01_March_2026__v3.pdf#page=4)

![Make probability and expected kilos added on deadlift three, with the fifth-place threshold at 295 kg.](../figures/10_yen_nationals_deadlift_tradeoff.png)

| Third deadlift | Make probability | Total if made | Expected kilos added | Placing if made |
| ---: | ---: | ---: | ---: | --- |
| **287.5 kg (called)** | **62.3%** | 737.5 kg | 7.8 kg | Sixth |
| 290 kg | 62.3% | 740 kg | 9.3 kg | Sixth |
| 292.5 kg | 58.4% | 742.5 kg | 10.2 kg | Sixth |
| **295 kg** | **51.4%** | 745 kg | **10.3 kg** | Fifth on bodyweight |
| 297.5 kg | 43.2% | 747.5 kg | 9.7 kg | Fifth |
| 300 kg | 33.9% | 750 kg | 8.5 kg | Fifth |

Expected kilos added multiply the increase over the banked 275 kg by the
make probability. A miss preserves the 725 kg total. In the recorded
standings that would have been eighth on bodyweight among the three lifters
at 725 kg. [Official results](https://data.powerlifting.ca/results/2026/1511-canpl-nationals-2026)

## Complete load grids

Bold marks the called weight for each state. A dash marks a weight outside
the state's sweep. Off-grid national bench options are marked as record chips.

<!-- BEGIN YEN LOAD TABLES -->

<details>
<summary>Squat load grid</summary>

| Load (kg) | Opener before lifting | Opener at platform | Second | Third |
| ---: | ---: | ---: | ---: | ---: |
| 212.5 | 96.3% | 96.3% | — | — |
| 215 | 96.3% | 96.3% | — | — |
| 217.5 | 96.3% | 96.3% | — | — |
| 220 | 96.3% | 96.3% | — | — |
| 222.5 | 96.3% | 96.3% | — | — |
| 225 | 96.3% | 96.3% | — | — |
| 227.5 | **96.3%** | **96.3%** | — | — |
| 230 | 95.8% | 95.8% | 93.1% | — |
| 232.5 | 95.5% | 95.5% | 93.1% | — |
| 235 | 95.1% | 95.1% | 92.6% | — |
| 237.5 | 94.5% | 94.5% | 92.5% | — |
| 240 | 93.8% | 93.8% | **92.5%** | — |
| 242.5 | 92.5% | 92.5% | 91.7% | 76.4% |
| 245 | — | — | 91.2% | 76.4% |
| 247.5 | — | — | 88.5% | 76.4% |
| 250 | — | — | 83.6% | **76.4%** |
| 252.5 | — | — | 81.6% | 75.2% |
| 255 | — | — | 77.5% | 70.4% |
| 257.5 | — | — | — | 63.8% |
| 260 | — | — | — | 58.4% |
| 262.5 | — | — | — | 43.4% |
| 265 | — | — | — | 36.9% |

</details>

<details>
<summary>Bench load grid</summary>

| Load (kg) | Opener before lifting | Opener at platform | Second | Third |
| ---: | ---: | ---: | ---: | ---: |
| 170 | 91.2% | 95.8% | — | — |
| 172.5 | 90.6% | 95.8% | — | — |
| 175 | 90.6% | 95.8% | — | — |
| 177.5 | 90.6% | 95.8% | — | — |
| 180 | 90.6% | 95.8% | — | — |
| 182.5 | 90.5% | 95.5% | — | — |
| 185 | **90.5%** | **95.1%** | — | — |
| 187.5 | 90.5% | 94.5% | 86.2% | — |
| 190 | 89.3% | 93.8% | 85.8% | — |
| 192.5 | 86.9% | 92.5% | **85.8%** | — |
| 195 | 85.3% | 92.3% | 84.7% | 59.3% |
| 197.5 | 83.6% | 91.6% | 82.3% | 58.7% |
| 200 | 82.3% | 89.5% | 76.4% | **58.4%** |
| 202.5 | — | — | 69.3% | 53.0% |
| 205 | — | — | 66.6% | 43.9% |
| 205.5 (record chip) | — | — | 64.2% | 43.4% |
| 206 (record chip) | — | — | 60.3% | 36.9% |
| 206.5 (record chip) | — | — | 58.7% | 36.7% |
| 207 (record chip) | — | — | 53.6% | 31.8% |
| 207.5 | — | — | 53.0% | 31.4% |
| 208 (record chip) | — | — | — | 27.0% |
| 208.5 (record chip) | — | — | — | 25.3% |
| 209 (record chip) | — | — | — | 22.9% |
| 209.5 (record chip) | — | — | — | 22.0% |
| 210 | — | — | — | 19.3% |
| 210.5 (record chip) | — | — | — | 18.2% |
| 211 (record chip) | — | — | — | 18.2% |
| 211.5 (record chip) | — | — | — | 16.0% |
| 212 (record chip) | — | — | — | 16.0% |
| 212.5 | — | — | — | 13.8% |
| 213 (record chip) | — | — | — | 12.1% |
| 213.5 (record chip) | — | — | — | 12.1% |
| 214 (record chip) | — | — | — | 12.1% |
| 214.5 (record chip) | — | — | — | 11.0% |
| 215 | — | — | — | 11.0% |

</details>

<details>
<summary>Deadlift load grid</summary>

| Load (kg) | Opener before lifting | Opener at platform | Second | Third |
| ---: | ---: | ---: | ---: | ---: |
| 247.5 | 91.6% | 96.0% | — | — |
| 250 | 91.6% | 96.0% | — | — |
| 252.5 | 91.6% | 96.0% | — | — |
| 255 | 91.6% | 96.0% | — | — |
| 257.5 | 91.6% | 96.0% | — | — |
| 260 | 91.4% | 96.0% | — | — |
| 262.5 | **91.4%** | **96.0%** | — | — |
| 265 | 90.5% | 95.8% | 91.7% | — |
| 267.5 | 90.5% | 95.8% | 91.7% | — |
| 270 | 90.5% | 95.5% | 91.7% | — |
| 272.5 | 89.3% | 94.8% | 91.6% | — |
| 275 | 89.3% | 94.5% | **91.6%** | — |
| 277.5 | 87.0% | 93.8% | 91.6% | 66.6% |
| 280 | — | — | 91.2% | 65.3% |
| 282.5 | — | — | 90.5% | 65.3% |
| 285 | — | — | 89.3% | 64.2% |
| 287.5 | — | — | 84.7% | **62.3%** |
| 290 | — | — | 82.8% | 62.3% |
| 292.5 | — | — | — | 58.4% |
| 295 | — | — | — | 51.4% |
| 297.5 | — | — | — | 43.2% |
| 300 | — | — | — | 33.9% |
| 302.5 | — | — | — | 27.0% |

</details>

<!-- END YEN LOAD TABLES -->

## Reproduction

```sh
mkdir -p .local/case-studies
uv run --locked --extra modeling python -m attempt_lab.analysis.meet_case_study \
  --name 'Tung Hsuan Yen' --date 2026-03-14 \
  --record squat 308 --record bench 205 --record deadlift 367.5 \
  --output .local/case-studies/tung-hsuan-yen-2026-nationals.json
uv run --locked python -m attempt_lab.analysis.meet_case_study_figures \
  --report .local/case-studies/tung-hsuan-yen-2026-nationals.json \
  --prefix 10_yen_nationals --target-total 745 --tie-wins
```

The runner verified the saved model and data hashes and all twelve load
sweeps were non-increasing. Local report SHA-256
`7547e3567e26c27314db87025d897310b0ee69c79a99a944c7243cde0eecfb41`.
