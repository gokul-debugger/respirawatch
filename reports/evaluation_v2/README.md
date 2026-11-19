# Holt-Winters v2: optimizer-budget sensitivity analysis

This is a separate retrospective experiment, not a replacement for v1 or the dashboard's default results.
The exact v1 reference package is retained under `reference/`. Its four strategies are reused unchanged;
only `Tuned Holt-Winters v2` is fitted anew on the same frozen snapshot, cutoffs, and seasonal issue dates.

## Fixed method

Every inner and final v2 fit uses explicit L-BFGS-B with maxfun=100000 and maxiter=4000.
The damping candidates, two inner 12-week holdouts, 156-week initial history, 13-week cutoff spacing,
4/8/12-week horizons, and 0-100% prediction bounds match v1. Failed, nonconverged, or non-finite fits
still use seasonal naive; warnings, optimizer messages, function evaluations, and clipping are recorded
for every candidate and final fit in `fit_diagnostics.csv`. Elapsed times are diagnostic, not reproducible outputs.
This runs one explicitly budgeted fit, rather than repeating a failed default fit before restarting.

## Paired short-horizon results

MAE is in percentage points. These are point estimates, not evidence of universal superiority.

| Pathogen | Weeks | V1 MAE | V2 MAE | V1 final fallbacks | V2 final fallbacks |
|---|---:|---:|---:|---:|---:|
| HMPV | 4 | 0.579 | 0.595 | 0 | 0 |
| HMPV | 8 | 1.068 | 1.112 | 0 | 0 |
| HMPV | 12 | 1.581 | 1.660 | 0 | 0 |
| RSV | 4 | 1.790 | 0.752 | 14 | 0 |
| RSV | 8 | 1.797 | 1.264 | 14 | 0 |
| RSV | 12 | 2.096 | 1.862 | 14 | 0 |

## Complete-season peak results

These are distinct from short-window maxima. Lower errors are better; four model rows are not four new seasons.

| Pathogen | Strategy | Seasons | Timing error (weeks) | Intensity error (pp) | Remaining-window MAE (pp) | Fallbacks |
|---|---|---:|---:|---:|---:|---:|
| HMPV | Tuned Holt-Winters | 4 | 10.000 | 5.950 | 3.556 | 0 |
| HMPV | Tuned Holt-Winters v2 | 4 | 10.000 | 5.950 | 3.556 | 0 |
| RSV | Tuned Holt-Winters | 4 | 4.500 | 5.466 | 2.765 | 3 |
| RSV | Tuned Holt-Winters v2 | 4 | 13.250 | 5.300 | 3.677 | 0 |

The paired delta is v2 minus v1 MAE. `comparison_v1_v2.csv` includes moving-block bootstrap intervals
and peak-timing errors; `summary.csv` also compares every strategy against seasonal naive.
Complete-season peaks are evaluated separately in `seasonal_peaks.csv`; strategy rows are not independent seasons.

## Reproduce without overwriting

Use the recorded Python version and `requirements.txt`. From the repository root:

```bash
python scripts/evaluate_forecasts_v2.py --output-dir reports/evaluation_v2-reproduction
```

For the archived implementation, including after the working code changes:

```bash
python reports/evaluation_v2/source_code/scripts/evaluate_forecasts_v2.py \
  --reference-dir reports/evaluation_v2/reference \
  --output-dir reports/evaluation_v2-archived-reproduction
```

Existing destinations and paths inside existing studies, paper files, notebooks, or data are refused.
All fits finish before a new output directory is reserved; `manifest.json` is written last.

## Interpretation boundary

The budget was chosen after investigating failures in the existing backtest. This is post-hoc numerical
sensitivity analysis on reused historical data, not preregistered or independent prospective validation.
Better convergence does not imply better forecast accuracy. Only a small number of independent cutoffs and
complete seasons are available. Revised surveillance data do not recreate reporting delays, prevalence, or clinical utility.
Paper files, notebook outputs, the v1 package, and the dashboard's selected evaluation are not modified.

References: [statsmodels optimizer interface](https://www.statsmodels.org/stable/generated/statsmodels.tsa.holtwinters.ExponentialSmoothing.fit.html),
[SciPy L-BFGS-B budget and convergence criteria](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-lbfgsb.html).
