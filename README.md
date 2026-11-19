# RespiraWatch

RespiraWatch is a reproducible public-health surveillance project for analyzing weekly U.S. respiratory-virus laboratory data. It studies circulation patterns for respiratory syncytial virus (RSV), human metapneumovirus (HMPV), rhinovirus/enterovirus (RV/EV), SARS-CoV-2, adenovirus, parainfluenza, and common human coronaviruses.

It is a population-level surveillance and analytics tool. It does not diagnose infection, estimate individual risk, or provide medical advice.

[Open the hosted dashboard](https://respirawatch.streamlit.app/). Viewer access is controlled through Streamlit's sharing settings; deployment does not make the source repository public.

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

The project uses weekly positivity, testing volume, rolling averages, Pearson and Spearman association, and lagged correlation. Results are described as association or temporal displacement only. Surveillance data alone cannot establish viral competition, replacement, or causation.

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

If you build on RespiraWatch, cite the project and the CDC NREVSS data source. See [CITATION.cff](CITATION.cff).

## Author

Gokul Krishna  
GitHub: [gokul-debugger](https://github.com/gokul-debugger)
