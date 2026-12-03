# 2026 CanPL Nationals case study

The latest meet in the public results is CanPL Nationals in St. John’s. The
OpenPowerlifting snapshot dates the entry March 14, 2026. Qiming weighed in
at 82.61 kg, made seven attempts, and totaled 735 kg in the 83 kg Junior
class. The six earlier meets include a 725 kg total at 82.40 kg, 90 days
before Nationals. [OpenPowerlifting profile](https://www.openpowerlifting.org/u/qimingfan) · [Official meet results](https://data.powerlifting.ca/results/2026/1511-canpl-nationals-2026)

The replay asks two questions. How close did the pre-meet model get to
Qiming's bests, and how did the available loads look as he progressed through
the meet? The three bests came in 8 kg above the sum of the forecasts. The
last deadlift showed the clearest decision trade-off. At 310 kg the model
expected the most kilos added, while 315 kg was the first standard load that
could beat the winning total.

## Before lifting

The Stage 1 v2 strength prior combines earlier meet results and the current
weigh-in. Its forecast targets the best successful competition lift. The
central 80% prediction range comes from the saved lognormal distribution. The
bench forecast was the tightest of the three. The deadlift range was about
45 kg wide, reflecting the uncertainty the model carried into the meet.

![Pre-meet forecast means and central 80% ranges alongside the three recorded best lifts.](../figures/09_nationals_strength_forecast.png)

| Lift | Last meet best | Forecast best, mean | 80% range | Nationals best |
| --- | ---: | ---: | ---: | ---: |
| Squat | 252.5 | 256.0 | 236.7–275.9 | 260 |
| Bench | 177.5 | 177.3 | 166.9–188.0 | 180 |
| Deadlift | 295 | 293.7 | 271.4–316.7 | 295 |

| Opener | Lighter option before lifting | Chosen load before lifting | Chosen load at the platform |
| --- | ---: | ---: | ---: |
| Squat | 235 kg · 94.8% | 240 kg · 94.4% | 94.4% |
| Bench | 170 kg · 94.4% | 175 kg · 91.6% | 95.1% |
| Deadlift | 275 kg · 90.6% | 280 kg · 89.3% | 95.1% |

The 280 kg deadlift opener had the lowest pre-meet make forecast of the
three. The bench and deadlift forecasts increased once the preceding
lifts were complete. Their pre-meet scores use missing values for those
results. The forecast change is the model's response to the additional
inputs in this replay.

## Attempt-by-attempt load checks

This uses the frozen `strength_relative_attempts` LightGBM and its pooled 2024
calibration. Each row holds the logged attempts up to that point fixed and
changes only the candidate load. Future attempts follow the actual meet path
in the next row. The table shows example alternatives from the full replay.

![Nine panels show make probability by load, the recorded calls, and the pre-meet opener forecasts.](../figures/09_nationals_attempt_forecasts.png)

| Attempt | Lighter option | Called load and forecast | Heavier option |
| --- | ---: | ---: | ---: |
| Squat 1 | 235 · 94.8% | 240 · 94.4% · made | 245 · 93.5% |
| Squat 2 | 247.5 · 87.9% | 252.5 · 87.0% · made | 257.5 · 86.2% |
| Squat 3 | 257.5 · 68.1% | 260 · 68.1% · made | 265 · 66.6% |
| Bench 1 | 172.5 · 95.8% | 175 · 95.1% · made | 177.5 · 94.5% |
| Bench 2 | 177.5 · 84.7% | 180 · 83.6% · made | 182.5 · 83.5% |
| Bench 3 | 182.5 · 58.7% | 185 · 58.4% · missed | 187.5 · 53.6% |
| Deadlift 1 | 275 · 95.8% | 280 · 95.1% · made | 285 · 93.8% |
| Deadlift 2 | 290 · 84.7% | 295 · 83.6% · made | 300 · 80.3% |
| Deadlift 3 | 310 · 51.7% | 315 · 36.7% · missed | 317.5 · 27.0% |

### Squat

The 240 kg opener and 252.5 kg second both made, giving Qiming a second-attempt
best equal to his December result. On squat three, the frozen model assigned
**68.1%** to each of 257.5, 260, and 262.5 kg. The 260 kg call was 7.5 kg above
December and 5 kg above his previous competition best. The neighboring scores
were flat enough that the model gave little guidance on the extra 2.5 kg. At
270 kg the forecast was still 63.8%, just 4.3 percentage points below 260.
The replay had the weights and results of the first two squats. Bar speed
and RPE were unobserved.

### Bench

After the 175 kg opener made, the 180 kg second was an 83.6% call and took
the meet best 2.5 kg above December. A 182.5 kg second scored 83.5% in the
same state. A successful 182.5 kg second would have made 185 kg the next
standard minimum for the third. From the actual 180 kg make, 182.5 and
185 kg were both available. The model gave the lighter option just 0.3
percentage points more, at 58.7% versus 58.4%. The 185 kg miss was a
roughly 42% outcome under the model. This is a case where the forecast
still leaves room for the lifter's and coach's read of the second attempt.

### Deadlift

The 280 kg opener made and the 295 kg second matched Qiming's December
best. After the opener, 290 kg scored 84.7%, 295 kg scored 83.6%, and
300 kg scored 80.3%. Banking 295 kg brought the total to 735 kg and left
the third for a larger increase or a shot at first place.

## Deadlift three and the winning total

With 440 kg banked before deadlift and 295 kg already made, the expected
kilos added are the extra load times its make probability. A missed third
leaves the 735 kg total in place. The table holds everyone else's final
results fixed. [Official results](https://data.powerlifting.ca/results/2026/1511-canpl-nationals-2026)

![Third-deadlift make probability and expected kilos added, with the winning-total region starting at 315 kg.](../figures/09_nationals_deadlift_tradeoff.png)

| Third deadlift | Make probability | Total if made | Expected kilos added | Placing if made |
| ---: | ---: | ---: | ---: | --- |
| 300 kg | 57.0% | 740 kg | 2.9 kg | Second |
| 307.5 kg | 53.6% | 747.5 kg | 6.7 kg | Second |
| **310 kg** | **51.7%** | 750 kg | **7.8 kg** | Second |
| 312.5 kg | 43.2% | 752.5 kg | 7.6 kg | Second on bodyweight |
| **315 kg (called)** | **36.7%** | 755 kg | **7.3 kg** | First |
| 317.5 kg | 27.0% | 757.5 kg | 6.1 kg | First |

Laurent Marsolais finished at 752.5 kg and weighed 82.08 kg to Qiming's
82.61 kg. The 312.5 kg pull would have tied him and left Qiming second on
bodyweight. The 315 kg call traded about 15 percentage points of make
probability and 0.4 expected kilos compared with 310 kg. In return it turned
a make into a win in this replay. [Official results](https://data.powerlifting.ca/results/2026/1511-canpl-nationals-2026) · [IPF tiebreak rule](https://www.powerlifting.sport/fileadmin/ipf/data/rules/technical-rules/english/2026_IPF_Technical_Rulebook__effective_01_March_2026__v3.pdf#page=4)

## Record-chip options

The candidate sweep uses standard 2.5 kg loads plus off-grid lifts that
would clear verified eligible national records. The 197 kg Junior bench
record makes 197.5 kg the first standard record option and adds 198, 198.5,
199, and 199.5 kg to the bench-three sweep, with
estimated make probabilities of 13.8–18.2%. The 350 kg national deadlift
record sits outside the sweep. A provincial pursuit uses standard loading
at Nationals, so a B.C. record gives no off-grid route to the winning total.
[CanPL record list](https://www.powerlifting.ca/national-records/classic/men/junior) · [IPF loading rule](https://www.powerlifting.sport/fileadmin/ipf/data/rules/technical-rules/english/2026_IPF_Technical_Rulebook__effective_01_March_2026__v3.pdf#page=33) · [Provincial federation guidance](https://sites.google.com/view/novascotiapowerlifting/getting-started/competition-basics)

## Complete load comparisons

The tables below show every scored weight. Bold marks the weight actually
called in that state, including each opener evaluated before lifting. A dash
marks a load outside that state's sweep. Standard loads follow the rules for
the previous recorded make or miss. Bench record chips are marked explicitly.

<!-- BEGIN NATS LOAD TABLES -->

<details>
<summary>Squat load grid</summary>

| Load (kg) | Opener before lifting | Opener at platform | Second | Third |
| ---: | ---: | ---: | ---: | ---: |
| 225 | 95.1% | 95.1% | — | — |
| 227.5 | 95.1% | 95.1% | — | — |
| 230 | 95.1% | 95.1% | — | — |
| 232.5 | 95.1% | 95.1% | — | — |
| 235 | 94.8% | 94.8% | — | — |
| 237.5 | 94.5% | 94.5% | — | — |
| 240 | **94.4%** | **94.4%** | — | — |
| 242.5 | 94.1% | 94.1% | 88.5% | — |
| 245 | 93.5% | 93.5% | 88.5% | — |
| 247.5 | 93.1% | 93.1% | 87.9% | — |
| 250 | 91.7% | 91.7% | 87.1% | — |
| 252.5 | 91.6% | 91.6% | **87.0%** | — |
| 255 | 90.6% | 90.6% | 86.9% | 68.1% |
| 257.5 | — | — | 86.2% | 68.1% |
| 260 | — | — | 83.6% | **68.1%** |
| 262.5 | — | — | 79.6% | 68.1% |
| 265 | — | — | 79.1% | 66.6% |
| 267.5 | — | — | 75.2% | 65.3% |
| 270 | — | — | — | 63.8% |
| 272.5 | — | — | — | 55.3% |
| 275 | — | — | — | 43.4% |

</details>

<details>
<summary>Bench load grid</summary>

| Load (kg) | Opener before lifting | Opener at platform | Second | Third |
| ---: | ---: | ---: | ---: | ---: |
| 160 | 95.5% | 97.6% | — | — |
| 162.5 | 95.5% | 97.6% | — | — |
| 165 | 95.1% | 97.1% | — | — |
| 167.5 | 94.5% | 97.0% | — | — |
| 170 | 94.4% | 96.3% | — | — |
| 172.5 | 93.1% | 95.8% | — | — |
| 175 | **91.6%** | **95.1%** | — | — |
| 177.5 | 90.5% | 94.5% | 84.7% | — |
| 180 | 89.3% | 93.1% | **83.6%** | — |
| 182.5 | 89.3% | 92.5% | 83.5% | 58.7% |
| 185 | 87.9% | 92.5% | 81.6% | **58.4%** |
| 187.5 | 87.0% | 91.7% | 79.3% | 53.6% |
| 190 | 85.7% | 90.6% | 70.4% | 51.4% |
| 192.5 | — | — | 62.0% | 45.8% |
| 195 | — | — | 55.3% | 36.7% |
| 197.5 | — | — | — | 20.1% |
| 198 (record chip) | — | — | — | 18.2% |
| 198.5 (record chip) | — | — | — | 16.2% |
| 199 (record chip) | — | — | — | 16.0% |
| 199.5 (record chip) | — | — | — | 13.8% |
| 200 | — | — | — | 13.8% |

</details>

<details>
<summary>Deadlift load grid</summary>

| Load (kg) | Opener before lifting | Opener at platform | Second | Third |
| ---: | ---: | ---: | ---: | ---: |
| 265 | 91.7% | 96.3% | — | — |
| 267.5 | 91.7% | 96.3% | — | — |
| 270 | 91.7% | 96.0% | — | — |
| 272.5 | 91.6% | 96.0% | — | — |
| 275 | 90.6% | 95.8% | — | — |
| 277.5 | 90.5% | 95.5% | — | — |
| 280 | **89.3%** | **95.1%** | — | — |
| 282.5 | 89.3% | 94.4% | 85.8% | — |
| 285 | 89.3% | 93.8% | 85.8% | — |
| 287.5 | 86.1% | 92.5% | 84.7% | — |
| 290 | 85.8% | 92.5% | 84.7% | — |
| 292.5 | 84.7% | 91.7% | 83.6% | — |
| 295 | 84.7% | 91.6% | **83.6%** | — |
| 297.5 | — | — | 81.9% | 57.0% |
| 300 | — | — | 80.3% | 57.0% |
| 302.5 | — | — | 77.5% | 57.0% |
| 305 | — | — | 74.5% | 54.6% |
| 307.5 | — | — | 70.4% | 53.6% |
| 310 | — | — | 69.3% | 51.7% |
| 312.5 | — | — | — | 43.2% |
| 315 | — | — | — | **36.7%** |
| 317.5 | — | — | — | 27.0% |
| 320 | — | — | — | 22.3% |
| 322.5 | — | — | — | 18.2% |
| 325 | — | — | — | 13.8% |
| 327.5 | — | — | — | 12.1% |
| 330 | — | — | — | 11.0% |

</details>

<!-- END NATS LOAD TABLES -->

## Reproduction

```sh
mkdir -p .local/case-studies
uv run --locked --extra modeling python -m attempt_lab.analysis.meet_case_study \
  --name 'Qiming Fan' --date 2026-03-14 \
  --record squat 295 --record bench 197 --record deadlift 350 \
  --output .local/case-studies/qiming-fan-2026-nationals.json
uv run --locked python -m attempt_lab.analysis.meet_case_study_figures \
  --report .local/case-studies/qiming-fan-2026-nationals.json
```

The runner checks model and snapshot hashes, uses the case’s six earlier
meets for personal history, and checks the make probabilities are
non-increasing across every candidate grid. All nine replay states and all
three pre-meet opener grids passed. The full local report is
`.local/case-studies/qiming-fan-2026-nationals.json` with SHA-256
`2e3e1cb65a4cee303aa7a58755e5bcd772ed79bddb3ec9f2c94f0442d3858ae0`.
