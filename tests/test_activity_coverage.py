import pandas as pd
import pytest

from respirawatch.analysis import activity_summary
from respirawatch.features import activity_ranking


def source(values, *, pathogen="RSV", dates=None):
    dates = pd.date_range("2025-01-04", periods=len(values), freq="W-SAT", tz="UTC") if dates is None else pd.to_datetime(dates, utc=True)
    return pd.DataFrame({"pathogen": pathogen, "pathogen_label": pathogen,
                         "mmwrweek_end": dates, "percent_pos": values})


def summarize(frame, **kwargs):
    return activity_summary(frame, start="2025-01-01", end="2025-01-31", **kwargs).set_index("pathogen")


def test_coverage_uses_the_requested_calendar_not_each_pathogens_available_rows():
    frame = pd.concat([source([5., 5., 5., 5.]), source([5., 5.], pathogen="HMPV",
                      dates=["2025-01-04", "2025-01-25"])], ignore_index=True)
    original = frame.copy(deep=True)

    summary = summarize(frame)
    ranking = activity_ranking(summary.reset_index()).set_index("pathogen")

    assert summary.expected_weeks.to_dict() == {"HMPV": 4, "RSV": 4}
    assert summary.weeks_reported.to_dict() == {"HMPV": 2, "RSV": 4}
    assert summary.coverage_percent.to_dict() == {"HMPV": 50., "RSV": 100.}
    assert summary.loc["HMPV", "weeks_without_reports"] == 2
    assert summary.loc["HMPV", "weeks_with_unusable_positivity"] == 0
    assert not ranking.loc["HMPV", "ranking_eligible"]
    assert pd.isna(ranking.loc["HMPV", "descriptive_activity_score"])
    assert ranking.loc["RSV", "descriptive_activity_score"] == 1.
    pd.testing.assert_frame_equal(frame, original)


def test_absent_pathogen_stays_visible_with_zero_coverage():
    frame = pd.concat([source([5.] * 4), source([4.], pathogen="HMPV", dates=["2024-12-28"])])

    row = summarize(frame).loc["HMPV"]

    assert row.expected_weeks == 4 and row.weeks_reported == row.weeks_observed == 0
    assert row.weeks_without_reports == 4 and row.coverage_percent == 0
    assert pd.isna(row.activity_area) and pd.isna(row.longest_active_run_weeks)


def test_reported_but_unusable_values_are_distinct_from_absent_weeks():
    frame = source(["5", "*", "."])

    row = summarize(frame).iloc[0]

    assert row.weeks_reported == 3 and row.weeks_observed == 1
    assert row.weeks_without_reports == 1 and row.weeks_with_unusable_positivity == 2
    assert row.coverage_percent == 25.


def test_zero_tests_break_a_spell_but_measured_zero_is_usable():
    frame = source([5., 5., 0., 5.])
    frame["tests"] = [100, 0, 100, 100]
    frame["detections"] = [5, 0, 0, 5]

    row = summarize(frame).iloc[0]

    assert row.weeks_observed == 3 and row.coverage_percent == 75.
    assert row.weeks_with_unusable_positivity == 1
    assert row.weeks_at_or_above_threshold == 2 and row.longest_active_run_weeks == 1
    assert row.active_spell_count == 2
    assert row.longest_run_right_censored


def test_common_period_makes_identical_activity_comparable_on_shared_boundaries():
    frame = pd.concat([source([5.] * 4), source([5., 5.], pathogen="HMPV",
                      dates=["2025-01-11", "2025-01-18"])])

    summary = summarize(frame, comparison_mode="common")
    ranking = activity_ranking(summary.reset_index())

    assert summary.window_start.eq("2025-01-11").all() and summary.window_end.eq("2025-01-18").all()
    assert summary.requested_start.eq("2025-01-01").all() and summary.requested_end.eq("2025-01-31").all()
    assert summary.expected_weeks.eq(2).all() and summary.coverage_complete.all()
    assert ranking.descriptive_activity_score.eq(1.).all()


def test_common_period_never_drops_interior_calendar_gaps():
    frame = pd.concat([source([5.] * 4), source([5., 5.], pathogen="HMPV",
                      dates=["2025-01-04", "2025-01-25"])])

    summary = summarize(frame, comparison_mode="common")

    assert summary.expected_weeks.eq(4).all()
    assert summary.loc["HMPV", "longest_active_run_weeks"] == 1
    assert not summary.loc["HMPV", "coverage_complete"]


@pytest.mark.parametrize("other", [source([float("nan")] * 4, pathogen="HMPV"),
                                   source([5.], pathogen="HMPV", dates=["2025-01-25"])])
def test_common_period_rejects_no_valid_overlap(other):
    frame = pd.concat([source([5.], dates=["2025-01-04"]), other])
    with pytest.raises(ValueError, match="No shared observation period"):
        summarize(frame, comparison_mode="common")


@pytest.mark.parametrize("values, expected_spells, expected_length, first, last, left, right", [
    ([0., 3., 4., 0.], 1, 2, "2025-01-11", "2025-01-18", False, False),
    ([3., 4., 0., 5.], 2, 2, "2025-01-04", "2025-01-11", True, False),
    ([0., 5., 5., 5.], 1, 3, "2025-01-11", "2025-01-25", False, True),
    ([5., float("nan"), 5., 5.], 2, 2, "2025-01-18", "2025-01-25", True, True),
    ([0., 5., float("nan"), 0.], 1, 1, "2025-01-11", "2025-01-11", False, True),
    ([5., 0., 5., 0.], 2, 1, "2025-01-04", "2025-01-04", True, False),
])
def test_continuous_spells_distinguish_total_activity_gaps_ties_and_censoring(
    values, expected_spells, expected_length, first, last, left, right,
):
    row = summarize(source(values)).iloc[0]

    assert row.active_spell_count == expected_spells and row.longest_active_run_weeks == expected_length
    assert row.longest_active_run_start == first and row.longest_active_run_end == last
    assert row.longest_run_left_censored == left and row.longest_run_right_censored == right
    assert row.weeks_at_or_above_threshold == sum(pd.notna(v) and v >= 3 for v in values)


def test_spells_follow_calendar_dates_and_ignore_input_order_and_duplicate_dataframe_indices():
    frame = source([4., 5., 0., 4.], dates=["2024-12-28", "2025-01-04", "2025-01-11", "2025-01-25"])
    frame = frame.iloc[[3, 1, 0, 2]]
    frame.index = [0] * 4

    row = activity_summary(frame, start="2024-12-28", end="2025-01-25").iloc[0]

    assert row.expected_weeks == 5 and row.longest_active_run_weeks == 2
    assert row.longest_active_run_start == "2024-12-28" and row.longest_active_run_end == "2025-01-04"


@pytest.mark.parametrize("values, length", [([0.] * 4, 0), ([float("nan")] * 4, None)])
def test_inactive_observations_are_not_confused_with_no_valid_observations(values, length):
    row = summarize(source(values)).iloc[0]

    if length is None:
        assert pd.isna(row.longest_active_run_weeks) and pd.isna(row.active_spell_count)
    else:
        assert row.longest_active_run_weeks == row.active_spell_count == 0
        assert row.coverage_percent == 100.
    assert row.longest_active_run_start is None and row.longest_active_run_end is None
    assert pd.isna(row.longest_run_left_censored) and pd.isna(row.longest_run_right_censored)


def test_threshold_is_inclusive_and_total_weeks_differ_from_continuous_duration():
    row = summarize(source([3., 0., 3., 0.])).iloc[0]
    assert row.weeks_at_or_above_threshold == 2 and row.longest_active_run_weeks == 1
    zero = summarize(source([0.] * 4), activity_threshold=0).iloc[0]
    assert zero.longest_active_run_weeks == 4


def test_incomplete_high_values_do_not_distort_eligible_score_normalization():
    frame = pd.concat([source([5.] * 4), source([99.], pathogen="HMPV")])
    ranking = activity_ranking(summarize(frame).reset_index()).set_index("pathogen")
    assert ranking.loc["RSV", "descriptive_activity_score"] == 1.
    assert pd.isna(ranking.loc["HMPV", "descriptive_activity_score"])
    assert pd.isna(ranking.loc["HMPV", "normalized_peak_percent_positive"])


def test_ranking_rejects_missing_coverage_metadata_and_mismatched_comparisons():
    summary = summarize(source([5.] * 4)).reset_index()
    with pytest.raises(ValueError, match="Coverage-aware"):
        activity_ranking(summary.drop(columns="coverage_complete"))
    for column, value in (("window_start", "2025-01-11"), ("threshold_percent", 5), ("expected_weeks", 3)):
        other = summary.copy()
        other[column] = value
        with pytest.raises(ValueError, match="shared reporting calendar and threshold"):
            activity_ranking(pd.concat([summary, other]))


@pytest.mark.parametrize("threshold", [-1, 101, float("nan"), float("inf"), True, "3"])
def test_invalid_thresholds_are_rejected(threshold):
    with pytest.raises(ValueError, match="Activity threshold"):
        summarize(source([5.] * 4), activity_threshold=threshold)


@pytest.mark.parametrize("dates", [["2025-01-04", "2025-01-04"], ["2025-01-04", None],
                                   ["2025-01-04", "2025-01-05"], ["2025-01-04", "2025-01-11T12:00:00Z"]])
def test_invalid_pathogen_week_keys_are_rejected(dates):
    frame = source([5., 5.])
    frame["mmwrweek_end"] = pd.to_datetime(dates, utc=True, format="mixed")
    with pytest.raises(ValueError, match="Saturday|unique"):
        summarize(frame)


@pytest.mark.parametrize("start, end", [("2025-01-25", "2025-01-04"), (None, "2025-01-25"),
                                       ("2025-01-05", "2025-01-06")])
def test_invalid_or_nonreporting_windows_are_rejected(start, end):
    with pytest.raises(ValueError, match="dates|Saturday"):
        activity_summary(source([5.] * 4), start=start, end=end)


def test_empty_windows_and_unknown_modes_are_explicit():
    frame = source([5.] * 4)
    with pytest.raises(ValueError, match="no observations"):
        activity_summary(frame, start="2026-01-01", end="2026-01-31")
    with pytest.raises(ValueError, match="Comparison mode"):
        summarize(frame, comparison_mode="intersection")
