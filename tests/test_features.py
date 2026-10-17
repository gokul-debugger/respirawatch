import pandas as pd

from respirawatch.features import lagged_correlations, pairwise_correlations, weekly_positivity_matrix


def test_weekly_matrix_has_one_column_per_supported_pathogen(national_series: pd.DataFrame) -> None:
    matrix = weekly_positivity_matrix(national_series)

    assert matrix.shape[1] == 7
    assert matrix.index.is_monotonic_increasing


def test_association_outputs_are_nonempty_for_complete_source_snapshot(national_series: pd.DataFrame) -> None:
    matrix = weekly_positivity_matrix(national_series)

    assert not pairwise_correlations(matrix).empty
    assert not lagged_correlations(matrix, max_lag_weeks=4).empty
