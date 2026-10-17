# Forecast Evaluation Summary

**Data basis:** versioned national CDC NREVSS snapshot generated on 17 October 2026, covering reporting weeks through 10 October 2026.

## Protocol

RSV and human metapneumovirus (HMPV) were evaluated with 12-week rolling-origin backtests. Each test point trains only on data that would have been available at that historical date. Lower values are better for every reported metric.

| Pathogen | Model | MAE | RMSE | Peak-week error (weeks) | Peak-intensity error (percentage points) |
|---|---|---:|---:|---:|---:|
| RSV | Seasonal naive | 3.215 | 3.510 | 3.381 | 4.191 |
| RSV | Exponential smoothing | 2.866 | 3.281 | 3.190 | 3.542 |
| RSV | Prophet | 3.633 | 3.900 | 4.619 | 3.984 |
| HMPV | Seasonal naive | 1.726 | 1.954 | 2.762 | 2.505 |
| HMPV | Exponential smoothing | 1.785 | 2.090 | 3.143 | 2.112 |
| HMPV | Prophet | 2.000 | 2.156 | 2.619 | 2.122 |

## Interpretation

Exponential smoothing is the preferred baseline for RSV in this evaluation because it improves average level error, RMSE, peak timing, and peak intensity relative to seasonal naive forecasting. For HMPV, seasonal naive has the lowest MAE and RMSE, while the more complex models provide no consistent improvement. Prophet is retained as a documented research comparator but is not presented as an operational forecasting model.

These values support surveillance exploration only. They are not clinical forecasts and should be re-evaluated whenever the source snapshot changes.
