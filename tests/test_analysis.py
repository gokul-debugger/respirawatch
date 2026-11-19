import pandas as pd
import pytest

from respirawatch.analysis import (
    activity_summary,
    PATHOGEN_LABELS,
    audit_weekly_completeness,
    first_n_calendar_weeks,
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


def test_calendar_positions_keep_missing_weeks_and_partial_year_offsets():
    raw = pd.DataFrame({
        "level": ["National"] * 4, "pathogen": ["RSV"] * 4, "subtype": ["Combined Type"] * 4,
        "mmwrweek_end": pd.to_datetime(["2024-07-06", "2024-07-20", "2025-01-11", "2025-01-25"], utc=True),
    })

    result = prepare_national_series(raw)

    assert result.calendar_week_order.tolist() == [27, 29, 2, 4]
    assert result.continuous_week.tolist() == [1, 3, 28, 30]
    assert first_n_calendar_weeks(result, 2025, weeks=2).mmwrweek_end.tolist() == [pd.Timestamp("2025-01-11", tz="UTC")]


def test_calendar_order_handles_a_year_with_53_reporting_saturdays():
    raw = pd.DataFrame({
        "level": ["National"] * 3, "pathogen": ["RSV"] * 3, "subtype": ["Combined Type"] * 3,
        "mmwrweek_end": pd.to_datetime(["2022-01-01", "2022-12-31", "2023-01-07"], utc=True),
    })

    result = prepare_national_series(raw)

    assert result.calendar_week_order.tolist() == [1, 53, 1]
    assert result.continuous_week.tolist() == [1, 53, 54]


@pytest.mark.parametrize("date", [None, "2025-01-05", "2025-01-04T12:00:00Z"])
def test_invalid_reporting_dates_are_not_assigned_week_numbers(date):
    raw = pd.DataFrame({"level": ["National"], "pathogen": ["RSV"], "subtype": ["Combined Type"],
                        "mmwrweek_end": pd.to_datetime([date], utc=True)})
    with pytest.raises(ValueError, match="Saturday"):
        prepare_national_series(raw)


def test_completeness_includes_trailing_omissions_but_not_pre_surveillance_weeks(national_series):
    source = national_series.loc[national_series.mmwrweek_end.between("2025-01-04", "2025-01-25")].copy()
    source = source.loc[~(source.pathogen.eq("HMPV") & source.mmwrweek_end.eq(pd.Timestamp("2025-01-25", tz="UTC")))]
    source = source.loc[~(source.pathogen.eq("RSV") & source.mmwrweek_end.eq(pd.Timestamp("2025-01-04", tz="UTC")))]

    audit = audit_weekly_completeness(source).set_index("pathogen")

    assert audit.loc["HMPV", "missing_reporting_weeks_within_observation_window"] == 0
    assert audit.loc["HMPV", "weeks_after_last_observation"] == 1
    assert audit.loc["HMPV", "missing_reporting_weeks_since_first_observation"] == 1
    assert audit.loc["RSV", "weeks_before_first_observation"] == 1
    assert audit.loc["RSV", "missing_reporting_weeks_since_first_observation"] == 0


def test_zero_test_weeks_are_not_measured_zero_positivity(national_series):
    original = national_series.copy(deep=True)
    summary = activity_summary(national_series, start="2020-01-04", end="2020-01-25").set_index("pathogen")
    sars = summary.loc["SARS-COV-2"]

    assert sars.weeks_observed == 0
    assert pd.isna(sars.peak_percent_positive)
    assert pd.isna(sars.peak_week)
    assert pd.isna(sars.activity_area)
    assert pd.isna(sars.weeks_at_or_above_threshold)
    assert summary.loc["RSV", "weeks_observed"] == 4
    audit = audit_weekly_completeness(national_series).set_index("pathogen")
    assert audit.loc["SARS-COV-2", "zero_test_weeks"] == 4
    assert audit.loc["SARS-COV-2", "missing_percent_positive"] == 4
    pd.testing.assert_frame_equal(national_series, original)


def test_all_missing_group_remains_explicitly_unscored(national_series):
    source = national_series.loc[national_series.pathogen.eq("RSV")].iloc[:4].copy()
    source[["percent_pos", "percent_pos_raw"]] = float("nan")

    result = activity_summary(source, start="2019-07-01", end="2019-08-01").iloc[0]

    assert result.pathogen == "RSV"
    assert result.weeks_observed == 0
    assert pd.isna(result.peak_percent_positive)
    assert pd.isna(result.mean_percent_positive)
    assert pd.isna(result.activity_area)
    assert pd.isna(result.weeks_at_or_above_threshold)


def test_measured_zero_positivity_is_still_a_valid_observation(national_series):
    source = national_series.loc[national_series.pathogen.eq("RSV")].iloc[:1].copy()
    source[["tests", "tests_raw"]] = 100
    source[["detections", "detections_raw"]] = 0
    source[["percent_pos", "percent_pos_raw"]] = 0.0

    result = activity_summary(source, start="2019-07-01", end="2019-08-01").iloc[0]

    assert result.weeks_observed == 1
    assert result.peak_percent_positive == 0.0
    assert result.mean_percent_positive == 0.0
    assert result.activity_area == 0.0
    assert result.weeks_at_or_above_threshold == 0
