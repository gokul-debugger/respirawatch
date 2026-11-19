import pandas as pd
import pytest

from respirawatch.features import activity_ranking, lagged_correlations, pairwise_correlations, weekly_positivity_matrix


def test_weekly_matrix_has_one_column_per_supported_pathogen(national_series: pd.DataFrame) -> None:
    matrix = weekly_positivity_matrix(national_series)

    assert matrix.shape[1] == 7
    assert matrix.index.is_monotonic_increasing


def test_association_outputs_are_nonempty_for_complete_source_snapshot(national_series: pd.DataFrame) -> None:
    matrix = weekly_positivity_matrix(national_series)

    assert not pairwise_correlations(matrix).empty
    assert not lagged_correlations(matrix, max_lag_weeks=4).empty


@pytest.mark.parametrize("columns, periods", [([], 0), (["RSV"], 30), (["RSV", "HMPV"], 3)])
def test_associations_preserve_schema_when_no_pairs_qualify(columns: list[str], periods: int) -> None:
    matrix = pd.DataFrame({name: range(periods) for name in columns},
                          index=pd.date_range("2025-01-04", periods=periods, freq="W-SAT", tz="UTC"))

    pairwise = pairwise_correlations(matrix)
    lagged = lagged_correlations(matrix)

    assert pairwise.empty
    assert list(pairwise.columns) == ["pathogen_a", "pathogen_b", "overlapping_weeks", "pearson_r", "spearman_r"]
    assert lagged.empty
    assert list(lagged.columns) == ["pathogen_a", "pathogen_b", "lag_weeks", "overlapping_weeks", "pearson_r"]


def test_weekly_matrix_exposes_missing_weeks_without_imputing_values():
    source = pd.DataFrame({"mmwrweek_end": pd.to_datetime(["2025-01-04", "2025-01-18"], utc=True),
                           "pathogen": ["RSV", "RSV"], "percent_pos": [1.0, 3.0]})

    matrix = weekly_positivity_matrix(source)

    assert len(matrix) == 3
    assert pd.isna(matrix.loc["2025-01-11", "RSV"])
    assert matrix.RSV.dropna().tolist() == [1.0, 3.0]


def test_weekly_matrix_excludes_zero_test_positivity(national_series):
    matrix = weekly_positivity_matrix(national_series)

    assert pd.isna(matrix.loc["2020-01-04", "SARS-COV-2"])
    assert matrix.loc["2020-02-01", "SARS-COV-2"] == national_series.loc[
        national_series.pathogen.eq("SARS-COV-2") & national_series.mmwrweek_end.eq(pd.Timestamp("2020-02-01", tz="UTC")),
        "percent_pos",
    ].item()


@pytest.mark.parametrize("lag", [-1, 1])
def test_lag_correlations_use_calendar_weeks_across_gaps(lag):
    matrix = pd.DataFrame({"A": [1., 2., 5., 3., 7.], "B": [7., 1., 4., 2., 6.]},
                          index=pd.to_datetime(["2025-01-04", "2025-01-11", "2025-01-25", "2025-02-01", "2025-02-08"], utc=True))
    expected = pd.concat([matrix.A.shift(lag, freq="7D"), matrix.B], axis=1).dropna()

    result = lagged_correlations(matrix, max_lag_weeks=1, min_periods=2).set_index("lag_weeks").loc[lag]

    assert result.overlapping_weeks == len(expected) == 3
    assert result.pearson_r == pytest.approx(expected.A.corr(expected.B))


@pytest.mark.parametrize("index", [
    pd.RangeIndex(4),
    pd.to_datetime(["2025-01-04", "2025-01-05", "2025-01-11", "2025-01-18"]),
    pd.to_datetime(["2025-01-04", "2025-01-04", "2025-01-11", "2025-01-18"]),
    pd.to_datetime(["2025-01-04", None, "2025-01-11", "2025-01-18"]),
])
def test_lag_correlations_reject_nonweekly_timelines(index):
    matrix = pd.DataFrame({"A": [1, 2, 3, 4], "B": [4, 3, 2, 1]}, index=index)
    with pytest.raises(ValueError, match="reporting dates|weekly calendar"):
        lagged_correlations(matrix, min_periods=2)


def test_ranking_keeps_missing_activity_unscored_but_measured_zero_valid(national_series):
    from respirawatch.analysis import activity_summary

    source = national_series.loc[national_series.pathogen.eq("SARS-COV-2")].iloc[:4]
    summary = activity_summary(source, start="2020-01-04", end="2020-01-25")
    assert activity_ranking(summary).descriptive_activity_score.isna().all()
    measured_zero = source.copy()
    measured_zero["pathogen"] = "RSV"
    measured_zero["pathogen_label"] = "RSV"
    measured_zero[["tests", "tests_raw"]] = 100
    measured_zero[["detections", "detections_raw"]] = 0
    measured_zero[["percent_pos", "percent_pos_raw"]] = 0.0
    measured_summary = activity_summary(measured_zero, start="2020-01-04", end="2020-01-25")

    ranking = activity_ranking(pd.concat([summary, measured_summary], ignore_index=True)).set_index("pathogen")

    assert ranking.loc["RSV", "descriptive_activity_score"] == 0.0
    assert pd.isna(ranking.loc["SARS-COV-2", "descriptive_activity_score"])
