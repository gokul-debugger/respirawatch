from pathlib import Path

from respirawatch.analysis import (
    activity_summary,
    PATHOGEN_LABELS,
    audit_weekly_completeness,
    latest_snapshot,
    load_snapshot,
    prepare_national_series,
)


def test_prepared_national_series_has_one_row_per_pathogen_week() -> None:
    raw = load_snapshot(latest_snapshot(Path("data/raw")))
    series = prepare_national_series(raw)

    assert not series.duplicated(["mmwrweek_end", "pathogen"]).any()
    assert set(series["pathogen"]).issubset(PATHOGEN_LABELS)
    assert series["continuous_week"].notna().all()
    assert series["continuous_week"].min() == 1
    assert series.loc[series["calendar_year"].eq(2026), "calendar_week_order"].max() >= 40


def test_completeness_audit_has_no_gaps_after_each_pathogen_first_appears() -> None:
    raw = load_snapshot(latest_snapshot(Path("data/raw")))
    series = prepare_national_series(raw)
    audit = audit_weekly_completeness(series)

    assert (audit["missing_reporting_weeks_within_observation_window"] == 0).all()
    assert audit.loc[audit["pathogen"].eq("SARS-COV-2"), "weeks_before_first_observation"].item() > 0


def test_activity_summary_accepts_utc_aware_boundaries() -> None:
    raw = load_snapshot(latest_snapshot(Path("data/raw")))
    series = prepare_national_series(raw)
    summary = activity_summary(
        series,
        start=series["mmwrweek_end"].min(),
        end=series["mmwrweek_end"].max(),
    )

    assert len(summary) == 7
