# Forecast Evaluation Summary

**Data basis:** frozen national CDC NREVSS snapshot through 10 October 2026. The source file, predictions, evaluation protocol, software versions, and SHA-256 hashes are preserved in [the evaluation package](evaluation/README.md).

## Protocol

Persistence, seasonal naive, tuned Holt-Winters, and tuned Prophet were evaluated at the same 17 historical cutoffs per pathogen, using 4-, 8-, and 12-week horizons. Training starts with 156 weeks; cutoffs are 13 weeks apart. Tuning uses two 12-week holdouts inside the training history, and all predictions are bounded to 0-100 percent.

Training and testing both use revised historical observations from one later snapshot. This prevents chronological target leakage but does not recreate data availability or reporting delays at the historical dates.

## Short-horizon Results

The table shows mean absolute error in percentage points. Lower is better.

| Pathogen | Strategy | 4 weeks | 8 weeks | 12 weeks | Final-fit fallbacks / 17 |
|---|---|---:|---:|---:|---:|
| RSV | Persistence | 1.146 | 2.040 | 2.535 | 0 |
| RSV | Seasonal naive | 2.544 | 2.736 | 2.588 | 0 |
| RSV | Tuned Holt-Winters | 1.790 | 1.797 | 2.096 | 14 |
| RSV | Tuned Prophet | 3.102 | 3.330 | 3.254 | 0 |
| HMPV | Persistence | 0.708 | 1.147 | 1.655 | 0 |
| HMPV | Seasonal naive | 1.072 | 1.165 | 1.376 | 0 |
| HMPV | Tuned Holt-Winters | 0.579 | 1.068 | 1.581 | 0 |
| HMPV | Tuned Prophet | 1.412 | 1.519 | 1.652 | 0 |

MAE variation across cutoffs, seasonal breakdowns, and 95% moving-block bootstrap intervals are saved in `evaluation/summary.csv` and `evaluation/by_season.csv`. These descriptive intervals concern evaluation uncertainty; they are not prediction intervals for future observations.

## Interpretation

The lowest MAE depends on the pathogen and horizon. Persistence leads for four-week RSV forecasts; the Holt-Winters strategy leads for eight- and twelve-week RSV forecasts, but used seasonal-naive fallback at 14 of 17 final fits. Its twelve-week paired MAE-difference interval versus seasonal naive spans zero (-1.349 to 0.064 percentage points), so its lower average error is not decisive evidence of superiority.

For HMPV, Holt-Winters leads at four and eight weeks, while seasonal naive leads at twelve weeks. Prophet does not have the lowest MAE in these comparisons. The evaluation is exploratory and based on a small number of historical cutoffs.

## Seasonal Peaks

Window maxima and complete-season maxima are evaluated separately. A fixed-date protocol forecasts the remainder of complete July-June seasons: RSV from 1 September and HMPV from 1 December. Four eligible seasons per pathogen are included, producing 32 strategy-season rows in `evaluation/seasonal_peaks.csv`. Any seasonal maximum that preceded issuance is flagged and left unscored for seasonal-peak error.

These results support retrospective surveillance exploration. They do not establish clinical usefulness, causal relationships, or prospective forecasting performance. Weekly dashboard refreshes do not overwrite the frozen evaluation snapshot.
