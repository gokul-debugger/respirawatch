"""Descriptive surveillance and co-circulation analysis helpers."""

from __future__ import annotations

from itertools import combinations

import pandas as pd


def weekly_positivity_matrix(series: pd.DataFrame) -> pd.DataFrame:
    """Return a pathogen-by-week positivity matrix without imputation."""
    return (
        series.pivot(index="mmwrweek_end", columns="pathogen", values="percent_pos")
        .sort_index()
        .rename_axis(index="week_end", columns="pathogen")
    )


def activity_ranking(summary: pd.DataFrame) -> pd.DataFrame:
    """Rank descriptive pathogen activity with transparent equal-weight components.

    The score is a communication aid, not a clinical severity or risk score.
    """
    ranking = summary.copy()
    components = ["peak_percent_positive", "activity_area", "weeks_at_or_above_threshold"]
    for column in components:
        maximum = ranking[column].max()
        ranking[f"normalized_{column}"] = ranking[column] / maximum if maximum else 0.0
    ranking["descriptive_activity_score"] = ranking[
        [f"normalized_{column}" for column in components]
    ].mean(axis=1)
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
    rows: list[dict[str, float | int | str]] = []
    for left, right in combinations(matrix.columns, 2):
        for lag in range(-max_lag_weeks, max_lag_weeks + 1):
            paired = pd.concat([matrix[left].shift(lag), matrix[right]], axis=1).dropna()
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
