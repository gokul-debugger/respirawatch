"""Preparation and descriptive-analysis helpers for CDC NREVSS snapshots."""

from __future__ import annotations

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


def activity_summary(
    series: pd.DataFrame,
    *,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    activity_threshold: float = 3.0,
) -> pd.DataFrame:
    """Calculate transparent peak and duration metrics for a reporting window."""
    window = normalize_nrevss_metrics(
        series.loc[series["mmwrweek_end"].between(_as_utc_timestamp(start), _as_utc_timestamp(end))]
    )
    if window.empty:
        raise ValueError("The requested reporting window contains no observations.")

    rows: list[dict[str, object]] = []
    for pathogen, group in window.groupby("pathogen", sort=True):
        valid = group.dropna(subset=["percent_pos"])
        peak_row = valid.loc[valid["percent_pos"].idxmax()] if not valid.empty else None
        rows.append(
            {
                "pathogen": pathogen,
                "pathogen_label": group["pathogen_label"].iloc[0],
                "weeks_observed": int(valid["mmwrweek_end"].nunique()),
                "peak_percent_positive": float(peak_row["percent_pos"]) if peak_row is not None else float("nan"),
                "peak_week": peak_row["mmwrweek_end"].date().isoformat() if peak_row is not None else None,
                "mean_percent_positive": float(valid["percent_pos"].mean()),
                "activity_area": float(valid["percent_pos"].sum(min_count=1)),
                "weeks_at_or_above_threshold": (
                    int((valid["percent_pos"] >= activity_threshold).sum()) if not valid.empty else pd.NA
                ),
                "threshold_percent": activity_threshold,
            }
        )
    result = pd.DataFrame(rows)
    result["weeks_at_or_above_threshold"] = result["weeks_at_or_above_threshold"].astype("Int64")
    return result.sort_values("peak_percent_positive", ascending=False).reset_index(drop=True)


def first_n_calendar_weeks(series: pd.DataFrame, year: int, weeks: int = 40) -> pd.DataFrame:
    """Return the first N reporting weeks of a calendar year for every pathogen."""
    return series.loc[
        series["calendar_year"].eq(year) & series["calendar_week_order"].le(weeks)
    ].copy()
