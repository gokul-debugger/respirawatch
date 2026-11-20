"""Streamlit interface for public respiratory-virus surveillance exploration."""

from __future__ import annotations

from pathlib import Path
import hashlib
import sys
import json

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from respirawatch.analysis import activity_summary, audit_weekly_completeness, load_snapshot  # noqa: E402
from respirawatch.cocirculation import AssociationProtocol, cocirculation_summary  # noqa: E402
from respirawatch.features import weekly_positivity_matrix  # noqa: E402


st.set_page_config(page_title="RespiraWatch", page_icon="RW", layout="wide")


@st.cache_data(show_spinner=False)
def load_dashboard_snapshot() -> tuple[pd.DataFrame, dict[str, object]]:
    """Load the versioned official CDC snapshot shipped with the dashboard."""
    data_dir = PROJECT_ROOT / "data" / "app"
    frame = load_snapshot(data_dir / "national_weekly_series.csv")
    manifest = json.loads((data_dir / "national_weekly_series_manifest.json").read_text(encoding="utf-8"))
    return frame, manifest


def format_timestamp(value: pd.Timestamp) -> str:
    return value.tz_convert("UTC").strftime("%d %b %Y") if value.tzinfo else value.strftime("%d %b %Y")


@st.cache_data(show_spinner=False, max_entries=16)
def load_cocirculation(matrix: pd.DataFrame, protocol: AssociationProtocol) -> tuple[pd.DataFrame, pd.DataFrame]:
    return cocirculation_summary(matrix, protocol)


def render_cocirculation(window: pd.DataFrame) -> None:
    """Compare matched raw and nuisance-adjusted associations without fitting forecasts."""
    matrix = weekly_positivity_matrix(window)
    protocol = AssociationProtocol()
    with st.spinner("Calculating paired associations..."):
        association, sensitivity = load_cocirculation(matrix, protocol)
    if association.empty:
        st.warning("The chosen period has too few overlapping observations for association analysis.")
        return
    st.subheader("Co-circulation associations")
    first, second, third = st.columns(3)
    first.metric("Pathogen pairs", len(association))
    second.metric("Adjusted pairs", int(association.adjusted_status.eq("ok").sum()))
    third.metric("Paired weeks", f"{association.overlapping_weeks.min()}-{association.overlapping_weeks.max()}")
    if association[["residual_lag1_a", "residual_lag1_b"]].abs().gt(.8).any().any():
        st.warning("High residual serial dependence remains (lag-one correlation above 0.8). Short-block intervals "
                   "may be too narrow. Longer-block sensitivities are retained; none of these diagnostics certifies stationarity.")
    view = st.radio("Association view", ["Adjusted Pearson", "Raw Pearson", "Raw Spearman"],
                    horizontal=True, key="association_view")
    column = {"Adjusted Pearson": "adjusted_pearson_r", "Raw Pearson": "raw_pearson_r",
              "Raw Spearman": "raw_spearman_r"}[view]
    if association[column].notna().any():
        heatmap_values = pd.DataFrame(index=sorted(matrix.columns), columns=sorted(matrix.columns), dtype=float)
        for row in association.itertuples():
            heatmap_values.loc[row.pathogen_a, row.pathogen_b] = getattr(row, column)
            heatmap_values.loc[row.pathogen_b, row.pathogen_a] = getattr(row, column)
        st.plotly_chart(
            px.imshow(heatmap_values, text_auto=".2f", color_continuous_scale="RdBu", zmin=-1, zmax=1,
                      aspect="auto", title=f"{view}: contemporaneous pairwise associations",
                      labels={"color": "Correlation", "x": "Pathogen", "y": "Pathogen"}),
            use_container_width=True,
        )
    elif view == "Adjusted Pearson":
        st.warning("Adjusted estimates require at least 104 paired weeks and measurable residual variation. "
                   "Unsupported pairs remain unscored; raw estimates and diagnostics are retained.")
    else:
        st.warning("Raw estimates require at least 20 paired weeks and variation in both series.")
    st.dataframe(
        association[["pathogen_a", "pathogen_b", "raw_pearson_r", "adjusted_pearson_r", "interval_low", "interval_high",
                     "overlapping_weeks", "adjusted_status"]],
        column_config={
            "pathogen_a": "Pathogen A", "pathogen_b": "Pathogen B",
            "raw_pearson_r": st.column_config.NumberColumn("Raw r", format="%.3f"),
            "adjusted_pearson_r": st.column_config.NumberColumn("Adjusted r", format="%.3f"),
            "interval_low": st.column_config.NumberColumn("Adjusted interval: lower", format="%.3f"),
            "interval_high": st.column_config.NumberColumn("Adjusted interval: upper", format="%.3f"),
            "overlapping_weeks": "Paired weeks", "adjusted_status": "Adjustment status",
        }, use_container_width=True, hide_index=True,
    )
    st.caption(f"Raw and adjusted estimates use identical matched weeks per pair. Adjustment removes a fitted linear trend "
               f"and two annual Fourier harmonics, not all confounding. Intervals are pointwise 95% paired circular-block "
               f"residual bootstrap estimates: {protocol.bootstrap_samples:,} replicates with {protocol.primary_block_weeks}-week "
               "primary blocks. The nuisance model is refitted in each resample; calendar gaps are retained, with end-to-start wraps.")
    with st.expander("Pair coverage and diagnostics"):
        st.dataframe(
            association[["pathogen_a", "pathogen_b", "first_overlap_week", "last_overlap_week", "span_weeks",
                         "overlapping_weeks", "paired_coverage_percent", "raw_spearman_r", "raw_status",
                         "trend_season_r2_a", "trend_season_r2_b", "residual_lag1_a", "residual_lag1_b",
                         "bootstrap_valid", "bootstrap_samples", "interval_status"]],
            use_container_width=True, hide_index=True,
        )
    with st.expander("Block-length sensitivity"):
        st.dataframe(sensitivity, use_container_width=True, hide_index=True)
    st.download_button("Download association results", association.to_csv(index=False).encode("utf-8"),
                       file_name="cocirculation_associations.csv", mime="text/csv")
    st.caption("All pairs are reported in alphabetical order, not selected by the largest correlation. "
               "Four-, thirteen-, twenty-six-, and fifty-two-week block sensitivities are shown separately; "
               "no narrowest-interval selection is performed. Intervals require at least four block lengths of usable observations. "
               "These are not simultaneous intervals or multiplicity-adjusted hypothesis tests. Residual nonstationarity, "
               "changing laboratory participation, and nonrandom reporting gaps can invalidate uncertainty estimates. "
               "Associations do not establish biological competition, replacement, or causation.")


def render_activity_overview(series: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, threshold: float) -> None:
    """Present observed activity with explicit calendar coverage and run boundaries."""
    period = st.radio("Activity comparison period", ["Requested window", "Shared observation period"],
                      horizontal=True, key="activity_period")
    try:
        summary = activity_summary(
            series, start=start, end=end, activity_threshold=threshold,
            comparison_mode="common" if period == "Shared observation period" else "available",
        )
    except ValueError as error:
        st.warning(str(error))
        return

    first, second, third, fourth = st.columns(4)
    first.metric("Pathogens", len(summary))
    second.metric("Expected weeks", int(summary.expected_weeks.iloc[0]))
    valid_peaks = summary.dropna(subset=["peak_percent_positive"])
    if not valid_peaks.empty:
        leader = valid_peaks.iloc[0]
        third.metric("Observed peak", f"{leader['peak_percent_positive']:.1f}%")
    else:
        third.metric("Observed peak", "Unavailable")
        st.warning("No valid positivity measurements are available for the selected pathogens and dates.")
    fourth.metric("Measurements", int(summary.weeks_observed.sum()))
    st.caption(f"Reporting period: {summary.window_start.iloc[0]} to {summary.window_end.iloc[0]}.")
    if not summary.coverage_complete.all():
        st.warning("Incomplete coverage: activity sums and active-week counts are observed-only totals, "
                   "and observed peaks can miss unreported activity. Incomplete series are ineligible for composite ranking.")

    calendar = pd.date_range(summary.window_start.iloc[0], summary.window_end.iloc[0], freq="W-SAT", tz="UTC")
    matrix = weekly_positivity_matrix(series).reindex(calendar)
    plotted = matrix.rename_axis(index="mmwrweek_end").reset_index().melt(
        id_vars="mmwrweek_end", var_name="pathogen", value_name="percent_pos",
    )
    labels = series.drop_duplicates("pathogen").set_index("pathogen").pathogen_label
    plotted["pathogen_label"] = plotted.pathogen.map(labels)
    chart = px.line(
        plotted, x="mmwrweek_end", y="percent_pos", color="pathogen_label",
        labels={"mmwrweek_end": "Reporting week", "percent_pos": "Percent positive", "pathogen_label": "Pathogen"},
        title="Weekly laboratory test positivity",
    )
    chart.update_traces(connectgaps=False)
    chart.update_layout(legend_title_text="Pathogen", hovermode="x unified")
    st.plotly_chart(chart, use_container_width=True)

    st.subheader("Coverage by pathogen")
    st.dataframe(
        summary[["pathogen_label", "coverage_percent", "weeks_observed", "expected_weeks", "weeks_reported",
                 "weeks_without_reports", "weeks_with_unusable_positivity"]],
        column_config={
            "pathogen_label": "Pathogen", "expected_weeks": "Expected weeks", "weeks_reported": "Reported weeks",
            "weeks_observed": "Usable weeks", "coverage_percent": st.column_config.NumberColumn("Coverage (%)", format="%.1f"),
            "weeks_without_reports": "Weeks without rows", "weeks_with_unusable_positivity": "Rows without usable positivity",
        }, use_container_width=True, hide_index=True,
    )
    st.subheader("Peak and duration summary")
    st.dataframe(
        summary[["pathogen_label", "weeks_at_or_above_threshold", "longest_active_run_weeks",
                 "peak_percent_positive", "peak_week", "mean_percent_positive", "activity_area"]],
        column_config={
            "pathogen_label": "Pathogen", "peak_percent_positive": "Observed peak (%)", "peak_week": "Peak week",
            "mean_percent_positive": "Observed mean (%)", "activity_area": "Observed positivity sum (pp-weeks)",
            "weeks_at_or_above_threshold": "Active weeks", "longest_active_run_weeks": "Longest spell (weeks)",
        }, use_container_width=True, hide_index=True,
    )
    with st.expander("Observed activity spells"):
        st.dataframe(
            summary[["pathogen_label", "active_spell_count", "longest_active_run_start", "longest_active_run_end",
                     "longest_run_left_censored", "longest_run_right_censored"]],
            column_config={
                "pathogen_label": "Pathogen", "active_spell_count": "Observed spells",
                "longest_active_run_start": "Longest spell: first week", "longest_active_run_end": "Longest spell: last week",
                "longest_run_left_censored": "May extend earlier", "longest_run_right_censored": "May extend later",
            }, use_container_width=True, hide_index=True,
        )
    st.caption("Active means measured positivity at or above the selected descriptive threshold. Missing or unusable weeks "
               "break observed spells; a window edge or adjacent missing week leaves the spell boundary uncertain. "
               "Shared periods trim first/last valid weeks only, retaining interior gaps. Earliest weeks break peak and spell ties.")


def render_forecast_evaluation() -> None:
    """Present reproducible, precomputed evaluation without fitting on every visit."""
    directory = PROJECT_ROOT / "reports/evaluation"
    try:
        evaluation_manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        for name, expected in evaluation_manifest["files_sha256"].items():
            if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
                st.error("The evaluation package failed its integrity check.")
                return
        summary = pd.read_csv(directory / "summary.csv")
        seasonal = pd.read_csv(directory / "seasonal_peaks.csv")
    except (FileNotFoundError, KeyError, ValueError):
        st.warning("Verified forecast evaluation results are not available in this checkout.")
        return

    through = pd.Timestamp(evaluation_manifest["source_reporting_through"])
    st.subheader("Forecast evaluation")
    st.caption(
        f"Frozen evaluation snapshot through {format_timestamp(through)}. Historical revised data; "
        "these results do not simulate the original reporting delays. Activity filters do not change this evaluation."
    )
    pathogen = st.selectbox("Forecast target", ["RSV", "HMPV"], key="forecast_target")
    view = st.radio("Evaluation protocol", ["Short horizons", "Seasonal peaks"], horizontal=True, key="forecast_protocol")
    if view == "Short horizons":
        horizon = st.select_slider("Forecast horizon (weeks)", options=[4, 8, 12], value=12)
        results = summary.loc[summary.pathogen.eq(pathogen) & summary.horizon.eq(horizon)].sort_values("mae")
        winner = results.iloc[0]
        first, second, third, fourth = st.columns(4)
        first.metric("Lowest MAE", f"{winner.mae:.2f} pp")
        second.metric("Window-peak timing error", f"{winner.peak_week_error:.1f} weeks")
        third.metric("Historical cutoffs", int(winner.origins))
        fourth.metric("Winning strategy fallbacks", int(winner.fallbacks))
        st.info(f"{winner['model']} has the lowest mean absolute error at this horizon.")
        if int(winner.fallbacks):
            st.warning(
                f"This strategy used seasonal-naive fallback for {int(winner.fallbacks)} of {int(winner.origins)} "
                "final fits. Its result describes a fallback strategy, not uninterrupted successful smoothing fits."
            )
        if winner["model"] != "Seasonal naive" and winner.difference_interval_low <= 0 <= winner.difference_interval_high:
            st.warning("Its paired error-difference interval includes zero: the apparent advantage over seasonal naive is uncertain.")

        st.dataframe(
            results[["model", "mae", "rmse", "mae_sd", "mae_interval_low", "mae_interval_high",
                     "mae_difference_vs_seasonal_naive", "difference_interval_low", "difference_interval_high",
                     "peak_week_error", "peak_intensity_error", "fallbacks", "inner_fallbacks"]],
            column_config={
                "model": "Strategy", "mae": st.column_config.NumberColumn("MAE (pp)", format="%.3f"),
                "rmse": st.column_config.NumberColumn("Mean-window RMSE (pp)", format="%.3f"),
                "mae_sd": st.column_config.NumberColumn("MAE variation (SD)", format="%.3f"),
                "mae_interval_low": st.column_config.NumberColumn("MAE interval: lower", format="%.3f"),
                "mae_interval_high": st.column_config.NumberColumn("MAE interval: upper", format="%.3f"),
                "mae_difference_vs_seasonal_naive": st.column_config.NumberColumn("MAE difference vs seasonal naive", format="%.3f"),
                "difference_interval_low": st.column_config.NumberColumn("Difference interval: lower", format="%.3f"),
                "difference_interval_high": st.column_config.NumberColumn("Difference interval: upper", format="%.3f"),
                "peak_week_error": st.column_config.NumberColumn("Window-peak timing (weeks)", format="%.2f"),
                "peak_intensity_error": st.column_config.NumberColumn("Window-peak intensity (pp)", format="%.3f"),
                "fallbacks": "Final-fit fallbacks", "inner_fallbacks": "Selected configuration's tuning fallbacks",
            },
            use_container_width=True, hide_index=True,
        )
        st.caption(
            "Intervals are 95% moving-block bootstrap estimates over historical cutoffs, using four consecutive cutoffs "
            "per block. They describe evaluation uncertainty, not future forecast prediction intervals. Negative paired "
            "MAE differences favor the named strategy over seasonal naive."
        )
        by_season = pd.read_csv(directory / "by_season.csv")
        by_season = by_season.loc[by_season.pathogen.eq(pathogen) & by_season.horizon.eq(horizon)]
        st.plotly_chart(px.line(by_season, x="evaluation_season", y="mae", color="model", markers=True,
                               labels={"evaluation_season": "Season of first forecast week", "mae": "MAE (percentage points)", "model": "Strategy"},
                               title="Accuracy varies across evaluation seasons"), use_container_width=True)
        st.dataframe(by_season.rename(columns={"evaluation_season": "Season", "origins": "Cutoffs", "fallbacks": "Fallbacks"}),
                     use_container_width=True, hide_index=True)

        predictions = pd.read_csv(directory / "predictions.csv", parse_dates=["cutoff_week", "target_week"])
        predictions = predictions.loc[predictions.pathogen.eq(pathogen) & predictions.lead_week.le(horizon)]
        cutoffs = sorted(predictions.cutoff_week.unique())
        cutoff = st.selectbox("Historical forecast issued after", cutoffs, index=len(cutoffs) - 1,
                              format_func=lambda value: pd.Timestamp(value).strftime("%d %b %Y"))
        sample = predictions.loc[predictions.cutoff_week.eq(cutoff)]
        observed = sample[["target_week", "actual"]].drop_duplicates().rename(columns={"actual": "positivity"})
        observed["Series"] = "Observed"
        plotted = sample[["target_week", "prediction", "model"]].rename(columns={"prediction": "positivity", "model": "Series"})
        st.plotly_chart(px.line(pd.concat([observed, plotted], ignore_index=True), x="target_week", y="positivity", color="Series",
                               markers=True, labels={"target_week": "Reporting week", "positivity": "Test positivity (%)"},
                               title="Historical forecasts versus observed positivity"), use_container_width=True)
        st.download_button("Download horizon results", results.to_csv(index=False).encode("utf-8"),
                           file_name=f"{pathogen.lower()}_{horizon}_week_evaluation.csv", mime="text/csv")
    else:
        data = seasonal.loc[seasonal.pathogen.eq(pathogen)].copy()
        issue = "1 September" if pathogen == "RSV" else "1 December"
        st.caption(f"Complete July-June seasons. Fixed issue date: {issue}; forecasts cover the remaining season.")
        st.dataframe(
            data[["season", "model", "issue_date", "actual_peak_week", "predicted_peak_week", "actual_peak_percent",
                  "predicted_peak_percent", "season_peak_timing_error", "season_peak_intensity_error", "peak_already_passed", "fallback_used"]],
            column_config={
                "season": "Season", "model": "Strategy", "issue_date": "Issue date",
                "actual_peak_week": "Observed seasonal peak", "predicted_peak_week": "Predicted peak",
                "actual_peak_percent": st.column_config.NumberColumn("Observed peak (%)", format="%.2f"),
                "predicted_peak_percent": st.column_config.NumberColumn("Predicted peak (%)", format="%.2f"),
                "season_peak_timing_error": st.column_config.NumberColumn("Seasonal-peak timing error (weeks)", format="%.2f"),
                "season_peak_intensity_error": st.column_config.NumberColumn("Seasonal-peak intensity error (pp)", format="%.2f"),
                "peak_already_passed": "Peak before issue date", "fallback_used": "Fallback used",
            }, use_container_width=True, hide_index=True,
        )
        st.info("Incomplete seasons are excluded. If the observed seasonal maximum occurred before issuance, seasonal-peak errors are left unscored and explicitly flagged.")
        st.download_button("Download seasonal results", data.to_csv(index=False).encode("utf-8"),
                           file_name=f"{pathogen.lower()}_seasonal_peaks.csv", mime="text/csv")
    with st.expander("Evaluation methods and metric definitions"):
        st.markdown(
            "MAE is the mean absolute error in percentage points; RMSE weights large errors more heavily. "
            "Window-peak timing measures the location of the maximum inside a 4-, 8-, or 12-week window. "
            "Seasonal-peak timing is evaluated separately against a complete July-June season.\n\n"
            "Outer testing begins after 156 weeks of training, with cutoffs 13 weeks apart. All horizons share "
            "the same cutoffs. Each tuned strategy selects between two predefined configurations using two "
            "12-week validation windows entirely inside its training history. Final-fit and tuning fallback "
            "counts are reported separately. Model predictions are bounded to 0-100 percent."
        )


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

if window.empty:
    st.warning("No observations match these pathogens and dates. Choose a wider reporting window.")
    st.stop()

overview_tab, association_tab, forecast_tab, methods_tab = st.tabs(
    ["Activity overview", "Co-circulation", "Forecast evaluation", "Methods and limits"]
)

with overview_tab:
    render_activity_overview(series.loc[series.pathogen.isin(selected_pathogens)], start_date, end_date, threshold)

with association_tab:
    render_cocirculation(window)

with forecast_tab:
    render_forecast_evaluation()

with methods_tab:
    st.subheader("Snapshot audit")
    source_week = pd.Timestamp(manifest["source_max_reporting_week"])
    audit = audit_weekly_completeness(series)
    first, second, third, fourth = st.columns(4)
    first.metric("Snapshot rows", f"{int(manifest['rows']):,}")
    second.metric("National pathogens", series["pathogen"].nunique())
    third.metric("Reporting through", format_timestamp(source_week))
    fourth.metric("Unexplained weekly gaps", int(audit["missing_reporting_weeks_since_first_observation"].sum()))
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
                "weeks_after_last_observation",
                "missing_percent_positive",
                "zero_test_weeks",
                "suppressed_tests",
                "unavailable_tests",
                "unspecified_missing_tests",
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
- New imports retain raw source markers and distinguish suppressed, unavailable, missing, and zero-test observations.
  Older snapshots cannot recover source markers that were previously discarded.
- Positivity is undefined when no tests were performed; valid source positivity is retained when only its counts are suppressed.
- Missing reporting weeks remain gaps. They are not compressed into adjacent weeks or filled with zero.
- No target values are imputed for model evaluation.
- The dashboard ships a versioned national snapshot, refreshed from the official public CDC API on a scheduled workflow.
  It does not process patient-level data.

### Co-circulation
Raw and trend/season-adjusted Pearson estimates use identical paired weeks for each pathogen pair. Raw Spearman
associations remain available. The adjustment is a fixed linear trend plus two annual Fourier harmonics; at least
104 paired observations are required. Pointwise circular-block residual bootstrap intervals include refitting,
valid-replicate counts, and fixed block-length sensitivity checks. Calendar gaps are retained, not imputed.
All pairs are shown, including unsupported pairs. These exploratory intervals are not simultaneous tests or causal
evidence, and unstable residual dependence or reporting processes can invalidate them.

### Forecast evaluation
Persistence, seasonal naive, tuned Holt-Winters, and tuned Prophet use identical historical cutoffs. Model settings
are selected using earlier validation windows inside each training history. Error dispersion, moving-block bootstrap
intervals, and fallback counts are reported. A fixed-date protocol evaluates complete July-June seasonal peaks separately.
Evaluation uses an independently frozen, hashed source snapshot with recorded software versions. It uses revised
historical observations and does not recreate data available at the time. Forecasts are experimental surveillance support.
"""
    )
