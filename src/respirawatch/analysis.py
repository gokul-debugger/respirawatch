"""Preparation and descriptive-analysis helpers for CDC NREVSS snapshots."""

from __future__ import annotations

import math
from numbers import Real
from pathlib import Path

import pandas as pd

from respirawatch.cdc_data import normalize_nrevss_metrics


PATHOGEN_LABELS = {
    "Adenovirus": "Adenovirus",
    "HCOV": "Common human coronavirus",
    "HMPV": "Human metapneumovirus",
    "PIV": "Parainfluenza",
    "RSV": "RSV",
    "RV/EV": "Rhinovirus / enterovirus",
    "SARS-COV-2": "SARS-CoV-2",
}


def _as_utc_timestamp(value: str | pd.Timestamp) -> pd.Timestamp:
    """Normalize date-like values to a timezone-aware UTC timestamp."""
    timestamp = pd.Timestamp(value)
    return timestamp.tz_localize("UTC") if timestamp.tzinfo is None else timestamp.tz_convert("UTC")


def latest_snapshot(raw_dir: Path) -> Path:
    """Return the most recently saved source CSV snapshot."""
    snapshots = sorted(raw_dir.glob("nrevss_*.csv"))
    if not snapshots:
        raise FileNotFoundError(
            f"No NREVSS CSV snapshots found in {raw_dir}. Run scripts/refresh_data.py first."
        )
    return snapshots[-1]


def load_snapshot(path: Path) -> pd.DataFrame:
    """Load a saved source snapshot with a normalized reporting-week timestamp."""
    metric_types = {
        name: "string"
        for column in ("tests", "detections", "percent_pos")
        for name in (column, f"{column}_raw")
    }
    frame = pd.read_csv(path, keep_default_na=False, dtype=metric_types)
    frame["mmwrweek_end"] = pd.to_datetime(frame["mmwrweek_end"], errors="raise", utc=True)
    if frame["mmwrweek_end"].isna().any():
        raise ValueError("NREVSS reporting dates cannot be missing.")
    if "subtype" in frame:
        frame["subtype"] = frame["subtype"].mask(frame["subtype"].str.strip().eq(""))
    return normalize_nrevss_metrics(frame)


def prepare_national_series(frame: pd.DataFrame) -> pd.DataFrame:
    """Select one weekly combined national series per supported pathogen.

    NREVSS publishes both parent combined series and subtype rows for some
    pathogens. This function retains only the parent series so subtype rows are
    never summed into their parent a second time.
    """
    national = frame.loc[frame["level"].eq("National")].copy()
    combined = national["subtype"].eq("Combined Type")
    sars_cov_2 = national["pathogen"].eq("SARS-COV-2") & national["subtype"].isna()
    series = normalize_nrevss_metrics(
        national.loc[(combined | sars_cov_2) & national["pathogen"].isin(PATHOGEN_LABELS)]
    )
    if series.empty:
        raise ValueError("No supported combined national observations were found.")
    dates = pd.to_datetime(series["mmwrweek_end"], errors="raise", utc=True)
    if dates.isna().any() or dates.dt.dayofweek.ne(5).any() or dates.ne(dates.dt.normalize()).any():
        raise ValueError("NREVSS reporting dates must be Saturday week-end dates at midnight.")
    series["mmwrweek_end"] = dates

    duplicated = series.duplicated(["mmwrweek_end", "pathogen"], keep=False)
    if duplicated.any():
        examples = series.loc[duplicated, ["mmwrweek_end", "pathogen"]].head().to_dict("records")
        raise ValueError(f"Expected one combined national row per pathogen-week; found duplicates: {examples}")

    series["pathogen_label"] = series["pathogen"].map(PATHOGEN_LABELS)
    series["calendar_year"] = series["mmwrweek_end"].dt.year
    series["calendar_week_order"] = dates.dt.dayofyear.sub(1).floordiv(7).add(1).astype("int64")
    series["continuous_week"] = (dates - dates.min()).dt.days.floordiv(7).add(1).astype("int64")
    return series.sort_values(["mmwrweek_end", "pathogen"]).reset_index(drop=True)


def audit_weekly_completeness(series: pd.DataFrame) -> pd.DataFrame:
    """Summarize available weekly coverage and metric missingness by pathogen."""
    series = normalize_nrevss_metrics(series)
    source_first_week = series["mmwrweek_end"].min()
    source_last_week = series["mmwrweek_end"].max()
    audit = (
        series.groupby(["pathogen", "pathogen_label"], as_index=False)
        .agg(
            observed_weeks=("mmwrweek_end", "nunique"),
            missing_percent_positive=("percent_pos", lambda values: int(values.isna().sum())),
            missing_tests=("tests", lambda values: int(values.isna().sum())),
            suppressed_tests=("tests_status", lambda values: int(values.eq("suppressed").sum())),
            unavailable_tests=("tests_status", lambda values: int(values.eq("unavailable").sum())),
            unspecified_missing_tests=("tests_status", lambda values: int(values.eq("missing").sum())),
            zero_test_weeks=("tests", lambda values: int(values.eq(0).sum())),
            first_week=("mmwrweek_end", "min"),
            last_week=("mmwrweek_end", "max"),
        )
    )
    audit["expected_weeks_within_observation_window"] = (
        (audit["last_week"] - audit["first_week"]).dt.days.floordiv(7).add(1)
    )
    audit["missing_reporting_weeks_within_observation_window"] = (
        audit["expected_weeks_within_observation_window"] - audit["observed_weeks"]
    )
    audit["weeks_before_first_observation"] = (
        (audit["first_week"] - source_first_week).dt.days.floordiv(7)
    )
    audit["weeks_after_last_observation"] = (
        (source_last_week - audit["last_week"]).dt.days.floordiv(7)
    )
    audit["missing_reporting_weeks_since_first_observation"] = (
        audit["missing_reporting_weeks_within_observation_window"] + audit["weeks_after_last_observation"]
    )
    audit["source_last_week"] = source_last_week
    return audit.sort_values("pathogen_label").reset_index(drop=True)


def _activity_spells(values: pd.Series, threshold: float) -> dict[str, object]:
    """Describe observed runs; unknown weeks split runs rather than imply inactivity."""
    measured = values.notna().any()
    result = {
        "active_spell_count": 0 if measured else pd.NA,
        "longest_active_run_weeks": 0 if measured else pd.NA,
        "longest_active_run_start": None,
        "longest_active_run_end": None,
        "longest_run_left_censored": pd.NA,
        "longest_run_right_censored": pd.NA,
    }
    active = values.ge(threshold)
    if not active.any():
        return result
    starts = active & ~active.shift(fill_value=False)
    groups = active.ne(active.shift(fill_value=False)).cumsum()
    longest_group = active.groupby(groups).sum().idxmax()
    run = values.index[groups.eq(longest_group) & active]
    first, last = values.index.get_loc(run[0]), values.index.get_loc(run[-1])
    result.update(
        active_spell_count=int(starts.sum()),
        longest_active_run_weeks=len(run),
        longest_active_run_start=run[0].date().isoformat(),
        longest_active_run_end=run[-1].date().isoformat(),
        longest_run_left_censored=first == 0 or pd.isna(values.iloc[first - 1]),
        longest_run_right_censored=last == len(values) - 1 or pd.isna(values.iloc[last + 1]),
    )
    return result


def activity_summary(
    series: pd.DataFrame,
    *,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    activity_threshold: float = 3.0,
    comparison_mode: str = "available",
) -> pd.DataFrame:
    """Summarize observed activity against an inclusive Saturday reporting calendar.

    Totals use observed values only and are incomplete when coverage is below
    100%. ``common`` trims to the overlap of first/last valid weeks for every
    supplied pathogen; it never removes interior gaps. Longest-run ties use
    the earliest run. Missing weeks break runs and censor adjacent run edges.
    """
    if (isinstance(activity_threshold, bool) or not isinstance(activity_threshold, Real)
            or not math.isfinite(activity_threshold) or not 0 <= activity_threshold <= 100):
        raise ValueError("Activity threshold must be a finite number between 0 and 100.")
    if comparison_mode not in {"available", "common"}:
        raise ValueError("Comparison mode must be 'available' or 'common'.")
    requested_start = _as_utc_timestamp(start)
    requested_end = _as_utc_timestamp(end)
    if pd.isna(requested_start) or pd.isna(requested_end) or requested_start > requested_end:
        raise ValueError("Reporting-window dates must be valid and ordered.")
    requested_start, requested_end = requested_start.normalize(), requested_end.normalize()
    calendar = pd.date_range(requested_start, requested_end, freq="W-SAT")
    if calendar.empty:
        raise ValueError("The requested reporting window contains no Saturday reporting weeks.")
    dates = pd.to_datetime(series["mmwrweek_end"], errors="raise", utc=True)
    if dates.isna().any() or dates.dt.dayofweek.ne(5).any() or dates.ne(dates.dt.normalize()).any():
        raise ValueError("Reporting dates must be Saturday week-end dates at midnight.")
    source = series.assign(mmwrweek_end=dates)
    if source.pathogen.isna().any() or source.duplicated(["pathogen", "mmwrweek_end"]).any():
        raise ValueError("Activity summaries require unique, non-missing pathogen-week keys.")
    window = normalize_nrevss_metrics(
        source.loc[dates.between(requested_start, requested_end)]
    )
    if window.empty:
        raise ValueError("The requested reporting window contains no observations.")
    if comparison_mode == "common":
        bounds = window.dropna(subset=["percent_pos"]).groupby("pathogen").mmwrweek_end.agg(["min", "max"])
        if len(bounds) != source.pathogen.nunique() or bounds["min"].max() > bounds["max"].min():
            raise ValueError("No shared observation period has valid positivity for every selected pathogen.")
        calendar = pd.date_range(bounds["min"].max(), bounds["max"].min(), freq="W-SAT")
        window = window.loc[window.mmwrweek_end.between(calendar[0], calendar[-1])]

    rows: list[dict[str, object]] = []
    for pathogen, source_group in source.groupby("pathogen", sort=True):
        group = window.loc[window.pathogen.eq(pathogen)].sort_values("mmwrweek_end")
        values = group.set_index("mmwrweek_end").percent_pos.reindex(calendar)
        valid = group.dropna(subset=["percent_pos"])
        peak_week = values.idxmax() if values.notna().any() else None
        rows.append(
            {
                "pathogen": pathogen,
                "pathogen_label": source_group["pathogen_label"].iloc[0],
                "requested_start": requested_start.date().isoformat(),
                "requested_end": requested_end.date().isoformat(),
                "window_start": calendar[0].date().isoformat(),
                "window_end": calendar[-1].date().isoformat(),
                "comparison_mode": comparison_mode,
                "expected_weeks": len(calendar),
                "weeks_reported": len(group),
                "weeks_observed": len(valid),
                "weeks_without_reports": len(calendar) - len(group),
                "weeks_with_unusable_positivity": len(group) - len(valid),
                "coverage_percent": 100 * len(valid) / len(calendar),
                "coverage_complete": len(valid) == len(calendar),
                "peak_percent_positive": float(values.max()),
                "peak_week": peak_week.date().isoformat() if peak_week is not None else None,
                "mean_percent_positive": float(valid["percent_pos"].mean()),
                "activity_area": float(valid["percent_pos"].sum(min_count=1)),
                "weeks_at_or_above_threshold": (
                    int((valid["percent_pos"] >= activity_threshold).sum()) if not valid.empty else pd.NA
                ),
                "threshold_percent": activity_threshold,
                **_activity_spells(values, activity_threshold),
            }
        )
    result = pd.DataFrame(rows)
    for column in ("weeks_at_or_above_threshold", "active_spell_count", "longest_active_run_weeks"):
        result[column] = result[column].astype("Int64")
    for column in ("longest_run_left_censored", "longest_run_right_censored"):
        result[column] = result[column].astype("boolean")
    return result.sort_values("peak_percent_positive", ascending=False).reset_index(drop=True)


def first_n_calendar_weeks(series: pd.DataFrame, year: int, weeks: int = 40) -> pd.DataFrame:
    """Return the first N reporting weeks of a calendar year for every pathogen."""
    return series.loc[
        series["calendar_year"].eq(year) & series["calendar_week_order"].le(weeks)
    ].copy()
