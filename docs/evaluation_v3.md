# V3: date alignment and source consistency

This is a separate validation-hardening protocol. It does not modify the dashboard,
frozen v1/v2 studies, notebooks, or manuscript files, and does not promote the
Holt-Winters v2 optimizer experiment. It keeps the four v1 strategy definitions,
tuning candidates, clipping bounds, fallback policy, issuance schedule, and metrics.
Using a newer input snapshot changes the study data, not evidence of a model improvement.

## Forecast dates

All v3 targets require complete, timezone-aware Saturday week-end dates at UTC
midnight. Equivalent timezone representations are converted to UTC, not guessed
for naive dates. Every dated prediction must match the expected future calendar
before clipping or scoring. Shifted, reversed, duplicate, missing, or extra dates
are rejected, even when their numeric values equal the observations.

The existing persistence, seasonal-naive, and Holt-Winters functions return
zero-based positional Series. Explicit adapters attach the known next-week
calendar to these named outputs only. This is a declared positional contract,
not independent evidence that the underlying model predicted the correct dates.
Unexpected index types are rejected. Prophet must supply its own matching dates;
an undated Prophet result is never silently repaired. The frozen Prophet function
explicitly removes UTC before fitting, so its adapter localizes those returned
naive dates back to UTC and verifies them, recording `verified_utc_naive_prophet`.
It does not replace model dates with expected dates. The same checks apply during
inner model selection, outer evaluation, and seasonal-peak scoring. Metric formulas
are unchanged after validation; no retrospective date shift is used to improve scores.

## Count/positivity audit

When tests and detections are available, a separate audit compares the published
positivity with `100 * detections / tests`. The tolerance is half of the smallest
decimal unit in the preserved `percent_pos_raw` string. For `4.10`, that is
0.005 percentage points. Both exact rounding-boundary conventions are accepted.
The check assumes rounding to the stated decimal resolution, not truncation;
discrepancies require source review, not automatic correction.

The audit retains all source values, raw strings, source states, and row identifiers.
Suppressed/unavailable counts, zero tests, unusable positivity, and unknown legacy
precision receive explicit unscored statuses. Decimal precision is not inferred
from a numeric-only legacy value or scientific notation. Decimal cross-products
avoid binary floating-point errors when testing exact rounding boundaries.
Agreement with the ratio does not establish stable laboratory participation,
population representativeness, or clinical validity. Count-derived values are
diagnostics, never replacements for published positivity.

## Local commands

Read-only audit, without fitting or writing results:

```bash
python scripts/evaluate_forecasts_v3.py --audit-only
```

Create a new, write-once study:

```bash
python scripts/evaluate_forecasts_v3.py --output-dir reports/evaluation_v3
```

Use `--snapshot` to name a different national source CSV. The exact input CSV,
per-row audit, forecasts, scores, implementation, software versions, and hashes
are archived in the new study. Existing destinations and paths inside protected
data, notebook, manuscript, or prior-study directories are refused. Unresolved
count/positivity discrepancies stop study generation before fitting. Unknown
precision is disclosed, not counted as a successful consistency check.

The manifest is written last, after all fits and source-integrity checks succeed.
Use the Python interpreter and package versions recorded in that manifest when
reproducing numerical results; changing numerical libraries may alter fitted values.
To run the archived implementation later, pass an explicit archived snapshot and
a new output path; the script's default input belongs to a live checkout:

```bash
python reports/evaluation_v3/source_code/scripts/evaluate_forecasts_v3.py \
  --snapshot reports/evaluation_v3/snapshot.csv \
  --output-dir reports/evaluation_v3-reproduction
```

## Interpretation boundary

These guardrails do not prove that older stored results were wrong. Raw model dates
discarded by older pipelines cannot be reconstructed from their stored forecasts.
V3 is post-hoc software validation on revised surveillance observations, not an
independent holdout, a real-time reporting-vintage study, or clinical validation.
The existing small-season and forecast-uncertainty limitations still apply.

Source definition: [CDC NREVSS dataset](https://data.cdc.gov/Laboratory-Surveillance/Percent-positivity-of-respiratory-viruses-by-nucle/rgnm-fkqb).
