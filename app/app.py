"""Streamlit interface for public respiratory-virus surveillance exploration."""

from __future__ import annotations

from pathlib import Path
import sys
import json

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from respirawatch.analysis import activity_summary, audit_weekly_completeness  # noqa: E402
from respirawatch.features import pairwise_correlations, weekly_positivity_matrix  # noqa: E402
from respirawatch.forecasting import (  # noqa: E402
    exponential_smoothing_forecast,
    rolling_origin_backtest,
    seasonal_naive_forecast,
)


st.set_page_config(page_title="RespiraWatch", page_icon="RW", layout="wide")


@st.cache_data(show_spinner=False)
def load_dashboard_snapshot() -> tuple[pd.DataFrame, dict[str, object]]:
    """Load the versioned official CDC snapshot shipped with the dashboard."""
    data_dir = PROJECT_ROOT / "data" / "app"
    frame = pd.read_csv(data_dir / "national_weekly_series.csv", parse_dates=["mmwrweek_end"])
    frame["mmwrweek_end"] = pd.to_datetime(frame["mmwrweek_end"], utc=True)
    manifest = json.loads((data_dir / "national_weekly_series_manifest.json").read_text(encoding="utf-8"))
    return frame, manifest


def format_timestamp(value: pd.Timestamp) -> str:
    return value.tz_convert("UTC").strftime("%d %b %Y") if value.tzinfo else value.strftime("%d %b %Y")


@st.cache_data(show_spinner=False)
def evaluate_forecast_models(target: pd.Series, horizon: int) -> pd.DataFrame:
    """Run reproducible rolling-origin checks for the dashboard forecast baselines."""
    models = {
        "Seasonal naive": seasonal_naive_forecast,
        "Exponential smoothing": exponential_smoothing_forecast,
    }
    rows = []
    for model_name, forecaster in models.items():
        # Quarterly cutoffs keep the dashboard responsive while sampling each season.
        scores = rolling_origin_backtest(target, forecaster, horizon=horizon, step_weeks=13)
        rows.append(
            {
                "model": model_name,
                **scores[["mae", "rmse", "peak_week_error", "peak_intensity_error"]].mean().to_dict(),
            }
        )
    return pd.DataFrame(rows).sort_values("mae").reset_index(drop=True)


st.title("RespiraWatch")
st.caption("Public respiratory-virus surveillance analytics from CDC NREVSS laboratory data")
st.info(
    "For population-level surveillance only. This dashboard does not diagnose infection, estimate individual risk, "
    "or provide medical advice."
)

try:
    series, manifest = load_dashboard_snapshot()
except FileNotFoundError:
    st.error("The packaged surveillance snapshot is unavailable. Run scripts/build_dashboard_snapshot.py first.")
    st.stop()

latest_week = series["mmwrweek_end"].max()
earliest_week = series["mmwrweek_end"].min()
pathogen_options = sorted(series["pathogen"].unique())

with st.sidebar:
    st.header("Analysis controls")
    selected_pathogens = st.multiselect("Pathogens", pathogen_options, default=pathogen_options)
    dates = st.date_input(
        "Reporting window",
        value=(earliest_week.date(), latest_week.date()),
        min_value=earliest_week.date(),
        max_value=latest_week.date(),
    )
    threshold = st.slider("Activity threshold (% positive)", 0.5, 10.0, 3.0, 0.5)
    st.caption(f"Latest reporting week: {format_timestamp(latest_week)}")
    st.caption(f"Snapshot generated: {pd.Timestamp(manifest['generated_at_utc']).strftime('%d %b %Y %H:%M UTC')}")

if not isinstance(dates, (tuple, list)) or len(dates) != 2 or not selected_pathogens:
    st.warning("Select at least one pathogen and a complete reporting window.")
    st.stop()

start_date, end_date = (pd.Timestamp(value, tz="UTC") for value in dates)
window = series.loc[
    series["pathogen"].isin(selected_pathogens)
    & series["mmwrweek_end"].between(start_date, end_date)
].copy()

overview_tab, association_tab, forecast_tab, methods_tab = st.tabs(
    ["Activity overview", "Co-circulation", "Forecast evaluation", "Methods and limits"]
)

with overview_tab:
    summary = activity_summary(series, start=start_date, end=end_date, activity_threshold=threshold)
    summary = summary.loc[summary["pathogen"].isin(selected_pathogens)]
    first, second, third, fourth = st.columns(4)
    first.metric("Pathogens selected", len(selected_pathogens))
    second.metric("Weeks analysed", window["mmwrweek_end"].nunique())
    if not summary.empty:
        leader = summary.iloc[0]
        third.metric("Highest observed peak", f"{leader['peak_percent_positive']:.1f}%", leader["pathogen_label"])
        fourth.metric("Latest week", format_timestamp(latest_week))

    chart = px.line(
        window,
        x="mmwrweek_end",
        y="percent_pos",
        color="pathogen_label",
        labels={"mmwrweek_end": "Reporting week", "percent_pos": "Percent positive", "pathogen_label": "Pathogen"},
        title="Weekly laboratory test positivity",
    )
    chart.update_layout(legend_title_text="Pathogen", hovermode="x unified")
    st.plotly_chart(chart, use_container_width=True)

    st.subheader("Peak and duration summary")
    st.dataframe(
        summary[
            [
                "pathogen_label",
                "peak_percent_positive",
                "peak_week",
                "mean_percent_positive",
                "activity_area",
                "weeks_at_or_above_threshold",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

with association_tab:
    matrix = weekly_positivity_matrix(window)
    association = pairwise_correlations(matrix)
    if association.empty:
        st.warning("The chosen period has too few overlapping observations for association analysis.")
    else:
        correlation_matrix = matrix.corr(method="spearman", min_periods=20)
        heatmap = px.imshow(
            correlation_matrix,
            text_auto=".2f",
            color_continuous_scale="RdBu",
            zmin=-1,
            zmax=1,
            title="Spearman association between weekly positivity series",
        )
        st.plotly_chart(heatmap, use_container_width=True)
        st.dataframe(association, use_container_width=True, hide_index=True)
    st.caption(
        "Associations describe co-circulation patterns in a shared surveillance system. They do not establish "
        "biological competition, replacement, or causation."
    )

with forecast_tab:
    st.subheader("Backtested forecast baselines")
    st.write("Choose a pathogen and horizon, then evaluate models at historical cutoffs. Lower values are better.")
    forecast_pathogen = st.selectbox("Pathogen for backtesting", ["RSV", "HMPV"], key="forecast_pathogen")
    target = (
        series.loc[series["pathogen"].eq(forecast_pathogen)]
        .set_index("mmwrweek_end")["percent_pos"]
        .sort_index()
    )
    horizon = st.select_slider("Forecast horizon (weeks)", options=[4, 8, 12], value=12)

    if st.button("Evaluate forecast baselines", type="primary"):
        try:
            with st.spinner("Running rolling-origin backtests at historical cutoffs..."):
                results = evaluate_forecast_models(target, horizon)
            st.session_state["forecast_results"] = {
                "pathogen": forecast_pathogen,
                "horizon": horizon,
                "results": results,
            }
        except Exception as error:
            st.error(f"The forecast evaluation could not be completed: {error}")

    evaluation = st.session_state.get("forecast_results")
    if evaluation and evaluation["pathogen"] == forecast_pathogen and evaluation["horizon"] == horizon:
        results = evaluation["results"]
        winner = results.iloc[0]
        first, second, third = st.columns(3)
        first.metric("Best average error", winner["model"], f"MAE {winner['mae']:.2f}")
        second.metric("Peak timing error", f"{winner['peak_week_error']:.1f} weeks")
        third.metric("Peak intensity error", f"{winner['peak_intensity_error']:.2f} points")
        st.success(
            f"For {forecast_pathogen} at a {horizon}-week horizon, {winner['model']} has the lowest average error "
            "on the tested historical cutoffs."
        )
        st.dataframe(results, use_container_width=True, hide_index=True)
    else:
        st.info("No evaluation has been run for this pathogen and horizon yet.")

    st.caption(
        "Prophet is evaluated in the research notebook alongside these baselines. It is not displayed here as an "
        "operational forecast until its backtest is comparable or better for the selected target and horizon."
    )

with methods_tab:
    st.subheader("Snapshot audit")
    source_week = pd.Timestamp(manifest["source_max_reporting_week"])
    audit = audit_weekly_completeness(series)
    first, second, third, fourth = st.columns(4)
    first.metric("Snapshot rows", f"{int(manifest['rows']):,}")
    second.metric("National pathogens", series["pathogen"].nunique())
    third.metric("Reporting through", format_timestamp(source_week))
    fourth.metric("Unexplained weekly gaps", int(audit["missing_reporting_weeks_within_observation_window"].sum()))
    st.caption(
        f"Source: {manifest['source']} | Source snapshot: {manifest['source_snapshot']} | "
        f"Generated: {pd.Timestamp(manifest['generated_at_utc']).strftime('%d %b %Y %H:%M UTC')}"
    )
    st.subheader("Reporting completeness by pathogen")
    st.dataframe(
        audit[
            [
                "pathogen_label",
                "observed_weeks",
                "first_week",
                "last_week",
                "missing_reporting_weeks_within_observation_window",
                "missing_percent_positive",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )
    st.subheader("Interpretation rules")
    st.markdown(
        """
### Scope
The CDC NREVSS source is a voluntary sentinel laboratory surveillance dataset. Positivity is a monitoring signal,
not community prevalence or clinical severity. Recent values can be revised. The dashboard presents a versioned weekly CDC snapshot for reproducibility.

### Data treatment
- National combined-series rows are used to prevent subtype double counting.
- Missing, zero-test, and unavailable observations are treated as different states.
- No target values are imputed for model evaluation.
- The dashboard ships a versioned national snapshot, refreshed from the official public CDC API on a scheduled workflow.
  It does not process patient-level data.

### Forecast evaluation
Seasonal-naive and exponential-smoothing models are evaluated with rolling-origin backtests. Metrics include MAE,
RMSE, peak-week error, and peak-intensity error. Forecasts are experimental surveillance support, not clinical guidance.
"""
    )
