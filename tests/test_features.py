import pandas as pd
import pytest

from respirawatch.features import lagged_correlations, pairwise_correlations, weekly_positivity_matrix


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
    matrix = pd.DataFrame({name: range(periods) for name in columns})

    pairwise = pairwise_correlations(matrix)
    lagged = lagged_correlations(matrix)

    assert pairwise.empty
    assert list(pairwise.columns) == ["pathogen_a", "pathogen_b", "overlapping_weeks", "pearson_r", "spearman_r"]
    assert lagged.empty
    assert list(lagged.columns) == ["pathogen_a", "pathogen_b", "lag_weeks", "overlapping_weeks", "pearson_r"]
