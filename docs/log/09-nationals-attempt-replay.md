# Qiming Fan at the 2026 CanPL Nationals

The latest meet in the public results is CanPL Nationals in St. John’s. The
OpenPowerlifting snapshot dates the entry March 14, 2026. Qiming weighed in
at 82.61 kg, made seven attempts, and totaled 735 kg in the 83 kg Junior
class. The six earlier meets include a 725 kg total at 82.40 kg, 90 days
before Nationals. [OpenPowerlifting profile](https://www.openpowerlifting.org/u/qimingfan) · [Official meet results](https://data.powerlifting.ca/results/2026/1511-canpl-nationals-2026)

## Before lifting

The Stage 1 v2 strength prior combines earlier meet results and the current
weigh-in. Its forecast targets the best successful competition lift. The
central 80% prediction range comes from the saved lognormal distribution.

| Lift | Last meet best | Forecast best, mean | 80% range | Nationals best |
| --- | ---: | ---: | ---: | ---: |
| Squat | 252.5 | 256.0 | 236.7–275.9 | 260 |
| Bench | 177.5 | 177.3 | 166.9–188.0 | 180 |
| Deadlift | 295 | 293.7 | 271.4–316.7 | 295 |

The best-lift forecasts sum to 727.0 kg and the recorded bests sum to
735 kg. Before any attempts, the model gave the 240 kg squat opener a 94.4%
make forecast, the 175 kg bench opener 91.6%, and the 280 kg deadlift opener
89.3%. The bench and deadlift forecasts for those same weights rose to 95.1%
when the preceding lifts were complete. The pre-meet bench and deadlift
scores set the completed-lift inputs to missing.

## Attempt-by-attempt load checks

This uses the frozen `strength_relative_attempts` LightGBM and its pooled 2024
calibration. Each row holds the logged attempts up to that point fixed and
changes only the candidate load. Future attempts follow the actual meet path
in the next row. The table shows example alternatives from the full replay.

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

Loads are in kg and probabilities are model estimates. Small differences
between nearby calls deserve limited weight. The model gives 260 and
262.5 kg on squat three the same probability and moves just 0.3 percentage
points between 182.5 and 185 kg on bench three. Attempt results carry no bar
speed or RPE information. Those flat spots are a limitation for fine decisions.

## The third-deadlift trade-off

With 440 kg banked before deadlift and 295 kg already made, 310 kg would
have put 750 kg on the board. It maximized expected added kilos in the replay
at 7.8 kg, versus 7.3 kg for 315. Against the final results, 312.5 kg would
have tied Laurent Marsolais at 752.5 kg, with Marsolais ahead on the
bodyweight tiebreak (82.08 vs. 82.61 kg). The 315 kg call was the lightest
standard load that would have passed his final total. It carried a 36.7%
make forecast, versus 51.7% for 310 kg. [Official results](https://data.powerlifting.ca/results/2026/1511-canpl-nationals-2026) · [IPF tiebreak rule](https://www.powerlifting.sport/fileadmin/ipf/data/rules/technical-rules/english/2026_IPF_Technical_Rulebook__effective_01_March_2026__v3.pdf#page=4)

The candidate sweep uses standard 2.5 kg loads plus off-grid lifts that
would clear verified eligible national records. The 197 kg Junior bench
record makes 197.5 kg the first standard record option and adds 198, 198.5,
199, and 199.5 kg to the bench-three sweep, with
estimated make probabilities of 13.8–18.2%. The 350 kg national deadlift
record sits outside the sweep. A provincial pursuit uses standard loading
at Nationals, so a B.C. record gives no off-grid route to the winning total.
[CanPL record list](https://www.powerlifting.ca/national-records/classic/men/junior) · [IPF loading rule](https://www.powerlifting.sport/fileadmin/ipf/data/rules/technical-rules/english/2026_IPF_Technical_Rulebook__effective_01_March_2026__v3.pdf#page=33) · [Provincial federation guidance](https://sites.google.com/view/novascotiapowerlifting/getting-started/competition-basics)

## Reproduction

```sh
uv run --locked --extra modeling python -m attempt_lab.analysis.meet_case_study \
  --name 'Qiming Fan' --date 2026-03-14 \
  --record squat 295 --record bench 197 --record deadlift 350
```

The runner checks model and snapshot hashes, uses the case’s six earlier
meets for personal history, and checks the make probabilities are
non-increasing across every candidate grid. All nine replay states and all
three pre-meet opener grids passed. The full local report is
`.local/case-studies/qiming-fan-2026-nationals.json` with SHA-256
`2e3e1cb65a4cee303aa7a58755e5bcd772ed79bddb3ec9f2c94f0442d3858ae0`.
