# Fresh chronological attempt holdout

Registered on 2026-12-02 against benchmark commit `67466a6`. The existing
OpenPowerlifting snapshot is revision `8f6b8c6a`. Its last canonical meet date
is 2026-11-22. The first weekly bulk export with canonical meet entries dated
2026-11-23 or later provides the first prospective readout. Record its snapshot
hash, observed date range, and sample sizes. A small first release may leave
the comparison inconclusive, particularly after a second-attempt miss. Keep
the existing model in service while collecting independent evidence.

## Models

- Reference `strength_relative_attempts` from `attempt_effort_models.json`.
- Targeted refit from `training_small_jump_models.json`, with 2× relative
  training weight for third deadlifts that increase by up to 2.5%.
- Fixed blend from `training_blend_models.json`, averaging the separately
  pooled-calibrated probabilities of the reference and shared meet-readiness
  models, with equal weight. The recency fit stays outside this comparison.

The accompanying [manifest](07-fresh-attempt-holdout.json) fixes the serialized
boosters, calibrators, upstream strength bundle, and historical CSV. Retain
the archived rows through the cutoff and append only later meet dates from the
new export. This preserves the population estimates behind all three models
when an export backfills or corrects old results. Apply the saved Stage 1 v2
model and validation choices. Allow prior meet results strictly before each
meet and earlier attempts within the same meet to update the model inputs.
Use reported age on the day. Use the frozen models and calibration maps for
every readout.

## Paired readout

Score the exact same valid attempts with strictly earlier same-lift successful
history for all three models, using the benchmark ETL and attempt eligibility
rules. Include guest performances and one entry per physical performance.

- The weighted model's primary comparison is pooled-calibrated log loss on
  third deadlifts with a positive jump of at most 2.5%. Also report log loss
  and signed bias (mean predicted make rate minus observed make rate) after
  a second-attempt make and after a miss, plus overall log loss.
- The blend's primary comparison is pooled-calibrated log loss on all eligible
  attempts. Report the same small-jump breakdown to see whether the after-miss
  cost from the earlier benchmark repeats.
- Report counts and challenger-minus-reference differences. Run the existing
  standard-load monotonicity check on all three sets of pooled predictions.
  The sweep probes planner behavior. Observed attempts, including valid record
  increments, determine the forecast scores.

## Source check

On 2026-12-02 the [OpenPowerlifting bulk listing](https://openpowerlifting.gitlab.io/opl-csv/bulk-csv.html)
still showed revision `8f6b8c6a`, dated 2026-11-27. The archived copy has zero
canonical entries beyond the cutoff. The fresh readout is pending a new export.

## Run the frozen comparison

The local `.local/fresh-holdout/` archive holds the historical CSV and the four
serialized model bundles under their original filenames. The runner verifies the
registered hashes before any scoring and builds combined features in a temporary
directory. Give it the CSV from the new bulk export and an output path for the
paired report.

```sh
uv run --locked --extra modeling python -m attempt_lab.eval.fresh_holdout \
  --fresh-csv path/to/new-openpowerlifting.csv \
  --output .local/fresh-holdout/fresh-evaluation.json
```

## Runner verification

The published snapshot returned `no_fresh_meets`. In a separate replay of
November 16–22 from the benchmark archive, the runner reproduced the original
pipeline's overall and small-jump log losses for all three models to within
`1e-12` on 4,971 eligible attempts from 774 meet entries. All 47,277 adjacent
load pairs passed per model. The replay verifies the scoring pipeline. The
prospective holdout begins November 23.
