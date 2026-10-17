import numpy as np
import pandas as pd
import pytest

import respirawatch.evaluation as evaluation
from respirawatch.evaluation import (
    EvaluationProtocol, block_bootstrap_mean_interval, evaluate_seasonal_peaks,
    evaluate_short_horizons, select_parameters, summarize_origins,
)
from respirawatch.forecasting import persistence_forecast, score_forecast, validate_weekly_series


def weekly_values(periods=210):
    index = pd.date_range("2019-07-06", periods=periods, freq="W-SAT", tz="UTC")
    return pd.Series(5 + 2 * np.sin(np.arange(periods) * 2 * np.pi / 52), index=index)


def test_persistence_repeats_last_value():
    assert persistence_forecast(weekly_values(10), 4).tolist() == [weekly_values(10).iloc[-1]] * 4


@pytest.mark.parametrize("fault", ["gap", "nan", "duplicate", "unsorted"])
def test_forecast_input_rejects_calendar_and_missingness_faults(fault):
    values = weekly_values(10)
    if fault == "gap":
        values = values.drop(values.index[3])
    elif fault == "nan":
        values.iloc[3] = np.nan
    elif fault == "duplicate":
        values = pd.concat([values.iloc[:3], values.iloc[2:]])
    else:
        values = values.iloc[::-1]
    with pytest.raises(ValueError):
        validate_weekly_series(values)


@pytest.mark.parametrize("actual,predicted", [([], []), ([1, np.nan], [1, 2]), ([1, 2], [np.inf, 2])])
def test_nonfinite_or_empty_forecasts_cannot_receive_a_score(actual, predicted):
    with pytest.raises(ValueError):
        score_forecast(pd.Series(actual), pd.Series(predicted))


def test_tuning_only_uses_history_and_has_two_chronological_holdouts(monkeypatch):
    history = weekly_values(156)
    seen = []

    def candidate(training, horizon, model, parameters):
        seen.append((training.index.max(), horizon))
        return pd.Series([float(parameters["damped_trend"])] * horizon)

    monkeypatch.setattr(evaluation, "_candidate_prediction", candidate)
    selected, error, _ = select_parameters(history, "Tuned Holt-Winters", EvaluationProtocol())
    assert selected == {"damped_trend": True}
    assert len(seen) == 4
    assert {date for date, _ in seen} == {history.index[-25], history.index[-13]}
    assert all(date < history.index[-1] for date, _ in seen)
    assert np.isfinite(error)


def test_all_horizons_share_origins_and_fit_without_outer_targets(monkeypatch):
    target = weekly_values()
    seen = []

    def strategy(history, horizon, model, protocol):
        seen.append(history.index[-1])
        result = persistence_forecast(history, horizon)
        result.attrs.update(selected_parameters="{}", inner_mae=np.nan, inner_fallbacks=0)
        return result

    monkeypatch.setattr(evaluation, "fit_strategy", strategy)
    scores, predictions = evaluate_short_horizons(target, models=("Persistence", "Seasonal naive"))
    origins = [set(group.cutoff_week) for _, group in scores.groupby("horizon")]
    assert origins[0] == origins[1] == origins[2]
    assert len(seen) == scores.cutoff_week.nunique() * 2
    assert (predictions["target_week"] > predictions["cutoff_week"]).all()
    assert predictions.lead_week.max() == 12
    scores.insert(0, "pathogen", "RSV")
    summary, seasons = summarize_origins(scores, EvaluationProtocol(bootstrap_samples=100))
    assert summary.mae_difference_vs_seasonal_naive.eq(0).all()
    assert not seasons.empty


def test_bootstrap_is_reproducible_and_paired_zero_error_has_zero_interval():
    kwargs = {"samples": 200, "block_size": 4, "seed": 2026}
    assert block_bootstrap_mean_interval(np.zeros(10), **kwargs) == (0, 0)
    assert block_bootstrap_mean_interval(np.arange(10), **kwargs) == block_bootstrap_mean_interval(np.arange(10), **kwargs)


def test_seasonal_peak_protocol_excludes_incomplete_seasons_and_flags_early_peak(monkeypatch):
    target = weekly_values(380)
    target.loc["2023-07-08"] = 90

    def strategy(history, horizon, model, protocol):
        result = persistence_forecast(history, horizon)
        result.attrs["selected_parameters"] = "{}"
        return result

    monkeypatch.setattr(evaluation, "fit_strategy", strategy)
    scores = evaluate_seasonal_peaks(target, "RSV", models=("Persistence",))
    assert "2026/27" not in scores.season.tolist()
    assert scores.season.tolist() == ["2022/23", "2023/24", "2024/25", "2025/26"]
    early = scores.loc[scores.season.eq("2023/24")].iloc[0]
    assert early.peak_already_passed
    assert np.isnan(early.season_peak_timing_error)
    assert np.isfinite(early.remaining_window_mae)
    assert scores.issue_date.dt.month.eq(9).all()


def test_invalid_protocols_are_rejected():
    with pytest.raises(ValueError, match="not overlap"):
        EvaluationProtocol(step_weeks=2)
    with pytest.raises(ValueError, match="106"):
        EvaluationProtocol(min_train_weeks=110)
    with pytest.raises(ValueError, match="distinct"):
        EvaluationProtocol(horizons=(4, 4))
