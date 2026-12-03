# Austin Perkins at Sheffield V

The second case for the technical article uses the same frozen pooled LightGBM
and Stage 1 v2 priors as the [Nationals replay](09-nationals-attempt-replay.md).
Sheffield V took place on November 21, 2026, inside the archived benchmark
window. Perkins weighed 73.74 kg and went nine for nine for 928.5 kg. The
model used 19 earlier meet entries and only the outcomes available before each
call. [IPF results](https://ipf.powerlifting.sport/results/view/MTAxNg%3D%3D)

## Pre-meet forecasts and attempt scores

| Lift | Latest prior best (kg) | Mean (kg) | Central 80% range (kg) | Actual (kg) |
| --- | ---: | ---: | ---: | ---: |
| Squat | 340 | 316.3 | 290.5–342.9 | 355 |
| Bench | 207.5 | 196.3 | 182.5–210.6 | 218 |
| Deadlift | 344 | 317.2 | 287.3–348.3 | 355.5 |

All three bests exceeded their pre-meet intervals. The recorded deadlift opener
moved from 85.3% before any lifting to 93.6% after all squats and benches.

| Lift | Opener | Second | Third |
| --- | ---: | ---: | ---: |
| Squat | 317.5 kg · 91.4% | 337.5 kg · 76.4% | 355 kg · 36.7% |
| Bench | 207.5 kg · 94.4% | 216.5 kg · 81.9% | 218 kg · 63.8% |
| Deadlift | 327.5 kg · 93.6% | 346.5 kg · 76.4% | 355.5 kg · 47.4% |

## Record chips and the last deadlift

The pre-event individual records were 341 kg squat, 216 kg bench, and
344 kg deadlift. The replay updates each threshold after a successful
record. Once Perkins made 346.5 kg, 347 kg was the smallest record-chip
option. [IPF record progression](https://ipf.powerlifting.sport/members/view/MTQ2MQ%3D%3D)
· [2026 IPF Worlds records](https://www.powerlifting.sport/fileadmin/ipf/data/results/2026/classic/Men_Results_03.pdf#page=7)

| Third deadlift | Make probability | Total if made | Expected kilos added |
| ---: | ---: | ---: | ---: |
| 350 kg | 49.2% | 923 kg | 1.7 kg |
| 355 kg | 47.4% | 928 kg | 4.0 kg |
| 355.5 kg (called) | 47.4% | 928.5 kg | 4.3 kg |
| 356 kg | 47.4% | 929 kg | 4.5 kg |

Perkins had 919.5 kg banked after his second deadlift, which was 103.14% of
the pre-event 74 kg record of 891.5 kg. Rondel Hunte finished at 102.60%.
If Hunte had made his recorded 406 kg third, he would have totaled 1042 kg
against his class baseline of 1000 kg, for 104.20%. With the other calls held
fixed, 356 kg is the smallest load that would give Perkins the higher
percentage in that scenario. The card gives final calls and outcomes.
It does not timestamp when rivals submitted or changed a call.
[IPF results](https://ipf.powerlifting.sport/results/view/MTAxNg%3D%3D)
· [Sheffield scoring](https://sbdapparel.com/pages/sheffield-scoring)

The frozen model scored 355, 355.5, and 356 kg identically, illustrating
the fine-scale plateaus checked in [Lab Log 13](13-sparse-correction-and-fast-solver.md).

## Reproduction

```sh
mkdir -p .local/case-studies
uv run --locked --extra modeling python -m attempt_lab.analysis.meet_case_study \
  --name 'Austin Perkins #1' --date 2026-11-21 \
  --record squat 341 --record bench 216 --record deadlift 344 \
  --output .local/case-studies/austin-perkins-sheffield-v.json
```

The runner checked the model and input hashes. All nine attempt grids and
the three pre-meet opener grids were non-increasing. Report SHA-256
`88194f26f7fcf21147bdb89f4d9fe4d77583c2cfdfec43a99b65dd915a11fb8b`.
