# RespiraWatch

Case study and project notes: [debuggerpaco.pages.dev/respirawatch](https://debuggerpaco.pages.dev/respirawatch/)

RespiraWatch is a reproducible public-health surveillance project for analyzing weekly U.S. respiratory-virus laboratory data. It studies circulation patterns for respiratory syncytial virus (RSV), human metapneumovirus (HMPV), rhinovirus/enterovirus (RV/EV), SARS-CoV-2, adenovirus, parainfluenza, and common human coronaviruses.

It is a population-level surveillance and analytics tool. It does not diagnose infection, estimate individual risk, or provide medical advice.

Source: CDC NREVSS. This independent project is not affiliated with or endorsed by CDC, HHS, or the U.S. Government.

<p>
  <a href="https://respirawatch.streamlit.app/"><img src="https://img.shields.io/badge/Live_Dashboard-Open_RespiraWatch-167D8D?style=for-the-badge&logo=streamlit&logoColor=white" alt="Open the hosted RespiraWatch dashboard"></a>
  <a href="#run-locally"><img src="https://img.shields.io/badge/Setup-Run_Locally-455A64?style=for-the-badge&logo=python&logoColor=white" alt="Set up and run RespiraWatch locally"></a>
  <a href="https://github.com/gokul-debugger/respirawatch/actions"><img src="https://img.shields.io/badge/Checks-GitHub_Actions-2457A7?style=for-the-badge&logo=githubactions&logoColor=white" alt="View RespiraWatch workflow runs"></a>
  <a href="CITATION.cff"><img src="https://img.shields.io/badge/Research-Citation-8B6508?style=for-the-badge&logo=readthedocs&logoColor=white" alt="Read the RespiraWatch citation information"></a>
  <a href="https://doi.org/10.5281/zenodo.25127503"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25127503-1682D4?style=for-the-badge&logo=zenodo&logoColor=white" alt="Cite the RespiraWatch software archive"></a>
</p>

Viewer access is controlled through Streamlit's sharing settings; deployment does not make the source repository public. The checks button opens the repository's workflow runs and is not a public build-status badge.

## Research objectives

1. Measure peak positivity, timing, activity area, and active duration for each pathogen during a selected reporting window.
2. Compare the first 40 reporting weeks of RV/EV and SARS-CoV-2 activity across calendar years.
3. Describe co-circulation and lead-lag patterns without claiming biological causation.
4. Evaluate RSV and HMPV seasonal-peak forecasting through historical rolling-origin backtests.
5. Rank pathogen activity with transparent descriptive metrics rather than a black-box score.

## Data source

The project uses the CDC National Respiratory and Enteric Virus Surveillance System (NREVSS) percent-positivity dataset. It contains aggregate weekly NAAT testing and detection data from participating U.S. laboratories. This first release analyzes the national series. These voluntary surveillance data are not infection prevalence or incidence estimates.

- Dataset: https://data.cdc.gov/Laboratory-Surveillance/Percent-positivity-of-respiratory-viruses-by-nucle/rgnm-fkqb
- API endpoint: https://data.cdc.gov/resource/rgnm-fkqb.json
- Source documentation: https://www.cdc.gov/surveillance/nrevss/index.html

## Analysis protocol

### Pathogen definitions

The first release tracks the seven groups supplied by the source endpoint: RSV, HMPV, RV/EV, SARS-CoV-2, adenovirus, parainfluenza, and common human coronaviruses. Influenza will only be added through a separately documented FluView integration, rather than mixing sources with incompatible methods.

### Dominance and duration

Each pathogen is summarized by observed maximum weekly percent positivity, peak week, mean positivity, the observed weekly positivity sum (percentage-point weeks), and total weeks at or above a clearly displayed descriptive activity threshold.

Coverage is measured against every Saturday in the requested window, including leading, interior, and trailing weeks without reports. Reported rows without usable positivity are counted separately; valid measured zeros remain usable. Observed sums, active-week counts, and peaks can be incomplete when coverage is below 100% and are not estimates of missing activity.

The optional shared observation period trims to the overlap of each selected pathogen's first and last usable week within the requested dates. It retains interior gaps rather than deleting or imputing them. Composite activity rankings require complete coverage on the same calendar and threshold; incomplete series remain visible but unscored and do not affect normalization. Matching weeks does not harmonize testing populations across pathogens or turn positivity into prevalence.

Continuous duration is the longest observed run of consecutive Saturday weeks at or above the threshold, distinct from the total number of active weeks. Missing, suppressed, unavailable, and zero-test positivity break observed runs without being interpreted as measured inactivity. A run touching a window edge or an adjacent unknown week is flagged as potentially extending beyond its observed boundaries. Tied longest runs and peaks use the earliest occurrence. No usable observations produce an unscored duration, not a measured zero.

### Trend and co-circulation analysis

The project retains raw Pearson and Spearman associations and an exploratory lagged-correlation screen. The co-circulation dashboard also compares raw Pearson correlations with Pearson correlations after removing a fixed linear trend and two annual sine/cosine harmonics using elapsed calendar time (365.2425 days per year). Both series are fitted on the same matched weeks for each pair. This is an exploratory residual association, not an ARIMA model, a forecasting fit, or proof that seasonal and other confounding has been eliminated.

Raw estimates require at least 20 paired weeks; adjusted estimates require at least 104, a full-rank nuisance design, and measurable residual variation. Every pair remains visible with support counts, paired date range, coverage, and explicit unscored states. Diagnostics include variation explained by the nuisance fit and each residual series' lag-one correlation, using adjacent calendar weeks only; these do not certify stationarity. Interior missing weeks are preserved on the calendar. Raw notebook helpers and saved notebook outputs are unchanged.

Adjusted-correlation intervals use 1,000 paired circular-block residual bootstrap replicates with seed 2026. Blocks sample both pathogens and their joint missingness together on the complete weekly calendar, including standard end-to-start wraps. The same nuisance terms are refitted in each resample. Eight-week blocks are primary; fixed four-, thirteen-, twenty-six-, and fifty-two-week block sensitivities are reported separately, never selected for the strongest result. A practical support safeguard requires at least the larger of 104 paired observations or four block lengths of paired observations in the original data and at least 90% of resamples, with a full-rank design and nondegenerate residuals. Otherwise the interval is withheld and the support status and valid-replicate count are disclosed. This safeguard is not a guarantee of independent blocks or valid nominal coverage.

Intervals are pointwise descriptive estimates conditional on the adjustment specification and resampling assumptions, not simultaneous intervals, corrected significance tests, or predictive uncertainty. All pathogen pairs are reported alphabetically. Residual lag-one absolute correlations above 0.8 trigger a cautionary display warning, not a hypothesis test or automatic certification below that threshold. The method assumes sufficiently stable residual dependence and reporting patterns; pandemic disruptions, nonrandom missingness, changing laboratory participation, and inadequate seasonal adjustment can violate those assumptions. Neither raw nor adjusted associations establish biological competition, replacement, or causation. Lag scans remain exploratory and do not select a confirmatory "best" lag. This specification was developed after exploratory data inspection, not prospectively preregistered.

Method references: [Fourier seasonality and autocorrelated errors](https://otexts.com/fpp3/dynamic-regression.html), [circular-block resampling](https://bashtage.github.io/arch/bootstrap/generated/arch.bootstrap.CircularBlockBootstrap.html). NumPy least-squares/QR/SVD routines perform the nuisance fits; no forecasting dependencies or additional dashboard packages are required.

### Forecast evaluation

Persistence and seasonal-naive baselines are compared with Holt-Winters and Prophet strategies whose settings are chosen using validation windows inside each training history. The four strategies use matching historical cutoffs and 4-, 8-, and 12-week horizons. Results include error variation across seasons, bootstrap uncertainty, paired comparisons, and explicit smoothing fallback counts.

Short-window maximum errors are reported separately from a fixed-date seasonal-peak protocol for complete July-June seasons. All evaluations are retrospective and use one revised source snapshot. See the [frozen evaluation protocol and artifacts](reports/evaluation/README.md).

## Data-quality policy

- Preserve every local CDC snapshot and its retrieval manifest.
- Select national combined-parent rows only, preventing subtype double counting.
- Derive continuous and calendar-year reporting-week positions from Saturday dates, retaining gaps and partial-year offsets.
- Preserve source metric values in `*_raw` columns and distinguish suppressed (`*`), unavailable (`.`), missing, and zero-test states.
  Older numeric snapshots cannot recover source markers that were already discarded.
- Treat positivity as undefined when no tests were performed. Retain valid published positivity when only its counts are suppressed.
- Report internal and trailing reporting gaps separately; never fill absent weeks with zero or compress their calendar positions.
- Never impute target values in forecast evaluation.
- Allow descriptive chart interpolation only when justified and labeled.
- Flag recent surveillance observations as provisional because reporting can be revised.

## Live refresh design

`scripts/refresh_data.py` retrieves the official Socrata API data, records provenance, and saves a dated local source snapshot. `scripts/build_processed_data.py` regenerates derived national analysis tables from that named snapshot.

The Streamlit dashboard loads a versioned national CDC snapshot, shows its reporting and generation timestamps, and does not collect patient data. A scheduled GitHub Actions workflow refreshes that snapshot weekly and commits it only when the source has changed.

## Project structure

```text
respirawatch/
├── .github/workflows/validate.yml
├── app/app.py
├── data/
│   ├── app/                         # Versioned national dashboard snapshot
│   ├── raw/                         # Local source snapshots, ignored by Git
│   └── processed/                   # Regenerated analysis tables, ignored by Git
├── notebooks/
│   ├── 01_data_audit_and_preparation.ipynb
│   ├── 02_dominance_and_trends.ipynb
│   ├── 03_forecast_backtesting.ipynb
│   └── 04_cocirculation_and_anomalies.ipynb
├── scripts/
│   ├── build_processed_data.py
│   ├── build_dashboard_snapshot.py
│   ├── refresh_dashboard_snapshot.py
│   └── refresh_data.py
├── src/respirawatch/
│   ├── analysis.py
│   ├── cdc_data.py
│   ├── features.py
│   └── forecasting.py
├── tests/
├── CITATION.cff
├── CONTRIBUTING.md
├── LICENSE
└── pyproject.toml
```

## Run locally

Python 3.12 is recommended for the most predictable Prophet installation.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python scripts/refresh_data.py
python scripts/build_processed_data.py
python scripts/build_dashboard_snapshot.py
```

Open the research notebooks in sequence:

```bash
jupyter lab
```

Then run the dashboard:

```bash
streamlit run app/app.py
```

## Deploy the dashboard

On Streamlit Community Cloud, select repository `gokul-debugger/respirawatch`, branch `main`, and entrypoint `app/app.py`. Choose Python 3.12 in Advanced settings. No secrets or patient data are required.

The entrypoint's `app/requirements.txt` installs only dashboard dependencies. Forecast evaluation is loaded from versioned results rather than trained during app startup. For a dashboard-only local installation, use `python -m pip install -r app/requirements.txt` and then `streamlit run app/app.py`; source-data retrieval and notebook execution require the full research environment above.

## Dashboard views

1. **Activity overview**: weekly positivity, peak timing, active duration, and descriptive activity summaries.
2. **Co-circulation**: association screening with an explicit non-causal interpretation boundary.
3. **Forecast evaluation**: matched-cutoff comparisons of four strategies, uncertainty estimates, historical forecast plots, and a separate seasonal-peak protocol.
4. **Methods and limits**: source, transformations, and responsible-use guidance.

Forecast rankings depend on the pathogen, horizon, and historical period. Smoothing failures are explicitly recorded as seasonal-naive fallbacks, so the result represents the complete strategy. See [the current forecast evaluation summary](reports/forecast_evaluation.md).

## Limitations and responsible use

NREVSS is a voluntary sentinel laboratory system. Testing availability, participating laboratories, healthcare-seeking behavior, and source revisions can influence the signals. The project cannot estimate infection prevalence, determine individual infection status, or establish a causal relationship between pathogens.

Forecasts are experimental surveillance-support outputs. They must not guide clinical care or replace public-health expertise.

## Citation

If you build on RespiraWatch, cite the software version used and the CDC NREVSS
data source separately. The archived source snapshot
[0.1.0+git.8f98fbb](https://doi.org/10.5281/zenodo.25127503) is available on
Zenodo. Software citation metadata, including the author ORCID, is available in
[CITATION.cff](CITATION.cff).

## Author

Gokul Krishna  
GitHub: [gokul-debugger](https://github.com/gokul-debugger)
