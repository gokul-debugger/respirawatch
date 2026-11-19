"""Descriptive surveillance and co-circulation analysis helpers."""

from __future__ import annotations

from itertools import combinations

import pandas as pd

from respirawatch.cdc_data import normalize_nrevss_metrics


def _complete_weekly_matrix(matrix: pd.DataFrame) -> pd.DataFrame:
    """Expose absent dates as missing rows, never as observed zero values."""
    if matrix.empty:
        return matrix
    if not isinstance(matrix.index, pd.DatetimeIndex) or matrix.index.hasnans or matrix.index.has_duplicates:
        raise ValueError("Weekly associations require unique, non-missing reporting dates.")
    matrix = matrix.sort_index()
    calendar = pd.date_range(matrix.index.min(), matrix.index.max(), freq="7D", name=matrix.index.name)
    if not matrix.index.isin(calendar).all():
        raise ValueError("Reporting dates must lie on a consistent weekly calendar.")
    return matrix.reindex(calendar)


def weekly_positivity_matrix(series: pd.DataFrame) -> pd.DataFrame:
    """Return a pathogen-by-week positivity matrix without imputation."""
    series = normalize_nrevss_metrics(series)
    return _complete_weekly_matrix(
        series.pivot(index="mmwrweek_end", columns="pathogen", values="percent_pos")
        .sort_index()
        .rename_axis(index="week_end", columns="pathogen")
    )


def activity_ranking(summary: pd.DataFrame) -> pd.DataFrame:
    """Rank descriptive pathogen activity with transparent equal-weight components.

    Only complete summaries on one shared calendar and threshold are eligible.
    Incomplete rows remain visible but cannot affect component normalization.
    The score is a communication aid, not a clinical severity or risk score.
    """
    ranking = summary.copy()
    metadata = ["window_start", "window_end", "expected_weeks", "threshold_percent"]
    if not set(["coverage_complete", *metadata]).issubset(ranking.columns):
        raise ValueError("Coverage-aware ranking requires summaries from activity_summary.")
    if len(ranking[metadata].drop_duplicates()) > 1:
        raise ValueError("Activity ranking requires one shared reporting calendar and threshold.")
    ranking["ranking_eligible"] = ranking["coverage_complete"].fillna(False).astype(bool)
    components = ["peak_percent_positive", "activity_area", "weeks_at_or_above_threshold"]
    for column in components:
        values = ranking[column].astype(float).where(ranking["ranking_eligible"])
        maximum = values.max()
        ranking[f"normalized_{column}"] = values / maximum if pd.notna(maximum) and maximum > 0 else values * 0
    ranking["descriptive_activity_score"] = ranking[
        [f"normalized_{column}" for column in components]
    ].mean(axis=1, skipna=False)
    return ranking.sort_values("descriptive_activity_score", ascending=False).reset_index(drop=True)


def pairwise_correlations(matrix: pd.DataFrame, min_periods: int = 20) -> pd.DataFrame:
    """Calculate pairwise Pearson and Spearman association for complete week pairs."""
    results: list[dict[str, float | int | str]] = []
    for left, right in combinations(matrix.columns, 2):
        paired = matrix[[left, right]].dropna()
        if len(paired) < min_periods:
            continue
        results.append(
            {
                "pathogen_a": left,
                "pathogen_b": right,
                "overlapping_weeks": len(paired),
                "pearson_r": paired[left].corr(paired[right], method="pearson"),
                "spearman_r": paired[left].corr(paired[right], method="spearman"),
            }
        )
    columns = ["pathogen_a", "pathogen_b", "overlapping_weeks", "pearson_r", "spearman_r"]
    return pd.DataFrame(results, columns=columns).sort_values(
        "pearson_r", key=lambda values: values.abs(), ascending=False
    )


def lagged_correlations(matrix: pd.DataFrame, max_lag_weeks: int = 12, min_periods: int = 20) -> pd.DataFrame:
    """Calculate descriptive lead-lag associations for every pathogen pair.

    A positive lag means pathogen A is shifted forward before comparison with
    pathogen B. These estimates show temporal alignment, never causality.
    """
    matrix = _complete_weekly_matrix(matrix)
    rows: list[dict[str, float | int | str]] = []
    for left, right in combinations(matrix.columns, 2):
        for lag in range(-max_lag_weeks, max_lag_weeks + 1):
            paired = pd.concat([matrix[left].shift(lag, freq="7D"), matrix[right]], axis=1).dropna()
            if len(paired) < min_periods:
                continue
            rows.append(
                {
                    "pathogen_a": left,
                    "pathogen_b": right,
                    "lag_weeks": lag,
                    "overlapping_weeks": len(paired),
                    "pearson_r": paired.iloc[:, 0].corr(paired.iloc[:, 1]),
                }
            )
    columns = ["pathogen_a", "pathogen_b", "lag_weeks", "overlapping_weeks", "pearson_r"]
    return pd.DataFrame(rows, columns=columns).sort_values(
        "pearson_r", key=lambda values: values.abs(), ascending=False
    )
