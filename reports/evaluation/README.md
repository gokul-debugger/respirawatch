# Frozen forecast evaluation

This directory contains a reproducible evaluation of **four forecasting strategies**, not a manuscript.
The weekly dashboard refresh does not replace this study snapshot.

## Reproduce

From the repository root, install the project dependencies and run:

```bash
python scripts/evaluate_forecasts.py
```

The first run copies `data/app/national_weekly_series.csv` into `snapshot.csv`, together with its
source manifest. Later runs reuse the frozen copy. To evaluate a different snapshot without
overwriting this study, supply a new directory:

```bash
python scripts/evaluate_forecasts.py --output-dir reports/evaluation-new-snapshot
```

`manifest.json` records the input/output SHA-256 hashes, relevant source-code hashes, Python version,
exact numerical/model-library versions, random seed, and evaluation protocol. Match the recorded
environment for numerical reproduction; changing library versions or operating systems can change
optimization results. The saved forecasts remain inspectable without rerunning any model.
The recorded numerical/model dependencies are also listed in `requirements.txt`; install them in a
separate environment using the interpreter recorded in `manifest.json` when reproducing these results.

## Short-horizon protocol

- Targets: national RSV and HMPV percent positivity.
- Strategies: persistence, seasonal naive, tuned additive Holt-Winters, and tuned Prophet.
- Initial outer training history: 156 weeks. Historical cutoffs are 13 weeks apart.
- Horizons: 4, 8, and 12 weeks, evaluated at the same cutoffs with no overlapping outer windows.
- Tuning: two consecutive 12-week holdouts wholly inside each outer training history.
- Holt-Winters candidates: additive seasonality and additive trend, with or without trend damping.
- Prophet candidates: changepoint prior scale 0.01 or 0.05; yearly seasonality enabled, daily and weekly
  seasonality disabled. Other model settings use the recorded library version's defaults.
- The configuration with the lowest inner mean absolute error is refitted on the complete outer
  training history. One fitted 12-week forecast supplies all three evaluation horizons.
- Missing or non-finite targets, duplicate dates, and calendar gaps are rejected. No target imputation
  is performed. Predictions are bounded to 0-100 percent before tuning or evaluation scoring.
- Final-fit failures in Holt-Winters produce an explicitly recorded seasonal-naive fallback.
  Counts for the selected configuration's inner fits and for outer final fits are kept separately.
  Prophet execution failures stop generation rather than silently substituting a different model.

Mean MAE and mean window RMSE are unweighted means across historical cutoffs. Peak timing and intensity
in `summary.csv` refer to the maximum **within the specified forecast window**, with ties assigned to
the earliest week. MAE standard deviation and season-level tables show variation hidden by one mean.
Seasons in `by_season.csv` are assigned by the first forecasted reporting week, using July-June years.

Intervals are 95% circular moving-block bootstrap percentile intervals with 2,000 draws, blocks of four
consecutive origins, and seed 2026. The paired difference is model MAE minus seasonal-naive MAE at
matching origins. Negative differences favor the model. These are descriptive uncertainty estimates
from a small number of historical origins, not future-observation prediction intervals or a claim of
statistical superiority. No multiple-comparison correction or stationarity guarantee is asserted.

## Seasonal-peak protocol

`seasonal_peaks.csv` evaluates complete July 1-June 30 seasons separately. RSV forecasts are issued on
September 1 and HMPV forecasts on December 1. Only observations strictly before issuance are used for
training and tuning. The forecast extends through the rest of the season. Incomplete seasons and
seasons with less than 156 weeks of preceding training data are excluded.

The predicted maximum in the remaining season is compared with the full observed seasonal maximum.
If the observed seasonal maximum preceded issuance, that season is explicitly flagged and its
seasonal-peak error is unscored. Its remaining-window MAE is still reported. This distinction avoids
claiming to predict a peak that had already happened. The protocol is an exploratory, retrospective
design chosen after initial data exploration, not a preregistered prospective experiment.

## Interpretation boundary

All training and testing values come from **one revised surveillance snapshot**. Historical cutoffs
prevent temporal target leakage but do not reproduce the publication delays and revisions that
would have been present in real time. The analysis is not clinical validation or an estimate of
infection prevalence. A ranking of strategies in this snapshot does not establish universal model
superiority. External validation, reporting-vintage archives, calibrated prediction intervals, and
independent scientific review remain future work.

References: [forecast evaluation and chronological validation](https://otexts.com/fpp3/toolbox.html),
[Prophet diagnostics](https://facebook.github.io/prophet/docs/diagnostics.html),
[CDC source dataset](https://data.cdc.gov/Laboratory-Surveillance/Percent-positivity-of-respiratory-viruses-by-nucle/rgnm-fkqb).
