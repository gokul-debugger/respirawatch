import pandas as pd

from respirawatch.analysis import (
    activity_summary,
    PATHOGEN_LABELS,
    audit_weekly_completeness,
    prepare_national_series,
)


def test_prepare_national_series_uses_combined_rows_without_subtype_double_counting() -> None:
    raw = pd.DataFrame(
        {
            "level": ["National", "National", "National", "National"],
            "pathogen": ["RSV", "RSV", "SARS-COV-2", "RSV"],
            "subtype": ["Combined Type", "RSV A", None, "Combined Type"],
            "mmwrweek_end": pd.to_datetime(
                ["2025-01-04", "2025-01-04", "2025-01-04", "2025-01-11"], utc=True
            ),
        }
    )
    series = prepare_national_series(raw)

    assert not series.duplicated(["mmwrweek_end", "pathogen"]).any()
    assert series["pathogen"].tolist() == ["RSV", "SARS-COV-2", "RSV"]
    assert series["continuous_week"].tolist() == [1, 1, 2]


def test_versioned_snapshot_has_one_row_per_pathogen_week(national_series: pd.DataFrame) -> None:
    assert not national_series.duplicated(["mmwrweek_end", "pathogen"]).any()
    assert set(national_series["pathogen"]) == set(PATHOGEN_LABELS)
    assert national_series["continuous_week"].notna().all()
    assert national_series["continuous_week"].min() == 1


def test_completeness_audit_has_no_gaps_after_each_pathogen_first_appears(national_series: pd.DataFrame) -> None:
    audit = audit_weekly_completeness(national_series)

    assert (audit["missing_reporting_weeks_within_observation_window"] == 0).all()
    assert audit.loc[audit["pathogen"].eq("SARS-COV-2"), "weeks_before_first_observation"].item() > 0


def test_activity_summary_accepts_utc_aware_boundaries(national_series: pd.DataFrame) -> None:
    summary = activity_summary(
        national_series,
        start=national_series["mmwrweek_end"].min(),
        end=national_series["mmwrweek_end"].max(),
    )

    assert len(summary) == 7
