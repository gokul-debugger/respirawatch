"""Preparation and descriptive-analysis helpers for CDC NREVSS snapshots."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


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
    frame = pd.read_csv(path)
    frame["mmwrweek_end"] = pd.to_datetime(frame["mmwrweek_end"], errors="coerce", utc=True)
    for column in ("tests", "detections", "percent_pos"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def prepare_national_series(frame: pd.DataFrame) -> pd.DataFrame:
    """Select one weekly combined national series per supported pathogen.

    NREVSS publishes both parent combined series and subtype rows for some
    pathogens. This function retains only the parent series so subtype rows are
    never summed into their parent a second time.
    """
    national = frame.loc[frame["level"].eq("National")].copy()
    combined = national["subtype"].eq("Combined Type")
    sars_cov_2 = national["pathogen"].eq("SARS-COV-2") & national["subtype"].isna()
    series = national.loc[(combined | sars_cov_2) & national["pathogen"].isin(PATHOGEN_LABELS)].copy()

    duplicated = series.duplicated(["mmwrweek_end", "pathogen"], keep=False)
    if duplicated.any():
        examples = series.loc[duplicated, ["mmwrweek_end", "pathogen"]].head().to_dict("records")
        raise ValueError(f"Expected one combined national row per pathogen-week; found duplicates: {examples}")

    series["pathogen_label"] = series["pathogen"].map(PATHOGEN_LABELS)
    series["calendar_year"] = series["mmwrweek_end"].dt.year
    week_lookup = (
        series[["mmwrweek_end", "calendar_year"]]
        .drop_duplicates()
        .sort_values("mmwrweek_end")
        .assign(
            calendar_week_order=lambda frame: frame.groupby("calendar_year").cumcount().add(1),
            continuous_week=lambda frame: range(1, len(frame) + 1),
        )
    )
    series = series.merge(week_lookup, on=["mmwrweek_end", "calendar_year"], validate="many_to_one")
    series["calendar_week_order"] = series["calendar_week_order"].astype("int64")
    series["continuous_week"] = series["continuous_week"].astype("int64")
    return series.sort_values(["mmwrweek_end", "pathogen"]).reset_index(drop=True)


def audit_weekly_completeness(series: pd.DataFrame) -> pd.DataFrame:
    """Summarize available weekly coverage and metric missingness by pathogen."""
    source_first_week = series["mmwrweek_end"].min()
    source_last_week = series["mmwrweek_end"].max()
    audit = (
        series.groupby(["pathogen", "pathogen_label"], as_index=False)
        .agg(
            observed_weeks=("mmwrweek_end", "nunique"),
            missing_percent_positive=("percent_pos", lambda values: int(values.isna().sum())),
            missing_tests=("tests", lambda values: int(values.isna().sum())),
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
    window = series.loc[
        series["mmwrweek_end"].between(_as_utc_timestamp(start), _as_utc_timestamp(end))
    ].copy()
    if window.empty:
        raise ValueError("The requested reporting window contains no observations.")

    rows: list[dict[str, object]] = []
    for pathogen, group in window.groupby("pathogen", sort=True):
        valid = group.dropna(subset=["percent_pos"])
        peak_row = valid.loc[valid["percent_pos"].idxmax()]
        rows.append(
            {
                "pathogen": pathogen,
                "pathogen_label": peak_row["pathogen_label"],
                "weeks_observed": int(valid["mmwrweek_end"].nunique()),
                "peak_percent_positive": float(peak_row["percent_pos"]),
                "peak_week": peak_row["mmwrweek_end"].date().isoformat(),
                "mean_percent_positive": float(valid["percent_pos"].mean()),
                "activity_area": float(valid["percent_pos"].sum()),
                "weeks_at_or_above_threshold": int((valid["percent_pos"] >= activity_threshold).sum()),
                "threshold_percent": activity_threshold,
            }
        )
    return pd.DataFrame(rows).sort_values("peak_percent_positive", ascending=False).reset_index(drop=True)


def first_n_calendar_weeks(series: pd.DataFrame, year: int, weeks: int = 40) -> pd.DataFrame:
    """Return the first N reporting weeks of a calendar year for every pathogen."""
    return series.loc[
        series["calendar_year"].eq(year) & series["calendar_week_order"].le(weeks)
    ].copy()
