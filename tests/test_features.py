from pathlib import Path

from respirawatch.analysis import latest_snapshot, load_snapshot, prepare_national_series
from respirawatch.features import lagged_correlations, pairwise_correlations, weekly_positivity_matrix


def test_weekly_matrix_has_one_column_per_supported_pathogen() -> None:
    raw = load_snapshot(latest_snapshot(Path("data/raw")))
    matrix = weekly_positivity_matrix(prepare_national_series(raw))

    assert matrix.shape[1] == 7
    assert matrix.index.is_monotonic_increasing


def test_association_outputs_are_nonempty_for_complete_source_snapshot() -> None:
    raw = load_snapshot(latest_snapshot(Path("data/raw")))
    matrix = weekly_positivity_matrix(prepare_national_series(raw))

    assert not pairwise_correlations(matrix).empty
    assert not lagged_correlations(matrix, max_lag_weeks=4).empty
