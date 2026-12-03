# Will Ball at the 2026 Open Worlds

Will Ball won the men's 93 kg class at the 2026 IPF Open World Classic
Powerlifting Championships with nine makes and a 927.5 kg total. He lifted
on June 17 at 91.40 kg bodyweight. The archived OpenPowerlifting entry uses
June 13, the first day of the championship. [IPF results](https://www.powerlifting.sport/fileadmin/ipf/data/results/2026/classic/Men_Results.pdf#page=3)
· [OpenPowerlifting entry](https://www.openpowerlifting.org/dist/openipf/u/williamball2)

The article now pairs this replay with the [CanPL Nationals case](09-nationals-attempt-replay.md).
Both meetings rank lifters within a class by total. Sheffield's percentage
of the class world record is a separate scoring objective, recorded in the
[Sheffield V replay](14-sheffield-v-attempt-replay.md). Ball's final call
shows the trade-off between a higher chance to break a total record and
more expected kilos with first place already secured against the final results.

## Forecasts

The replay uses the same frozen, pooled-calibrated LightGBM and Stage 1 v2
strength estimates as Nationals. It uses Ball's ten earlier meet entries
and reveals the recorded make or miss after each call. The sweep compares
standard 2.5 kg loads.

| Lift | Latest prior best (kg) | Mean (kg) | Central 80% range (kg) | Actual (kg) |
| --- | ---: | ---: | ---: | ---: |
| Squat | 330 | 318.9 | 290.8–348.1 | 335 |
| Bench | 220 | 213.6 | 197.7–230.0 | 217.5 |
| Deadlift | 380 | 362.5 | 332.0–394.1 | 375 |

The three means sum to 895.1 kg before rounding. All three actual bests
fell inside their individual forecast ranges. The 345 kg deadlift opener
moved from 93.8% before lifting to 97.9% with squat and bench entered.

| Lift | Opener | Second | Third |
| --- | ---: | ---: | ---: |
| Squat | 312.5 kg · 88.6% | 330 kg · 79.3% | 335 kg · 58.7% |
| Bench | 210 kg · 97.0% | 215 kg · 91.4% | 217.5 kg · 75.2% |
| Deadlift | 345 kg · 97.9% | 367.5 kg · 89.5% | 375 kg · 58.7% |

## Third deadlift

Ball had a 920 kg total after his second deadlift. Christian Ayandokun
finished at 900 kg, so a miss on Ball's third would have preserved first
against the recorded final standings. The previous Open world record was
920 kg. A 370 kg third was the smallest standard load that could exceed
it. [IPF results](https://www.powerlifting.sport/fileadmin/ipf/data/results/2026/classic/Men_Results.pdf#page=3)
· [IPF record history](https://ipf.powerlifting.sport/record/data/MzU3OA%3D%3D)

| Third deadlift | Make probability | Total if made | Expected kilos added |
| ---: | ---: | ---: | ---: |
| 370 kg | 63.8% | 922.5 kg | 1.6 kg |
| 375 kg (called) | 58.7% | 927.5 kg | 4.4 kg |
| 380 kg | 58.4% | 932.5 kg | 7.3 kg |
| 387.5 kg | 45.8% | 940 kg | 9.2 kg |

The highest expected gain among the scored loads was at 387.5 kg. The
highest modeled chance of breaking the record was at 370 kg. Ball made
his recorded 375 kg third.

## Reproduction

```sh
uv run --locked --extra modeling python -m attempt_lab.analysis.meet_case_study \
  --name 'William Ball #2' --date 2026-06-13 \
  --output .local/case-studies/will-ball-2026-worlds.json
```

The runner checked the input and model hashes. All nine attempt grids and
the three pre-meet opener grids were non-increasing. Report SHA-256
`3ddc9dcf039ad2049f7ebac4cb77dd9733a867ce68bd8b7fb26fc02be0a1372c`.
