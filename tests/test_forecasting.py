import pandas as pd

from respirawatch.forecasting import (
    exponential_smoothing_forecast,
    rolling_origin_backtest,
    score_forecast,
    seasonal_naive_forecast,
)


def test_seasonal_naive_reuses_last_season() -> None:
    history = pd.Series(range(104), index=pd.date_range("2020-01-04", periods=104, freq="W-SAT"))
    forecast = seasonal_naive_forecast(history, horizon=3)

    assert forecast.tolist() == [52.0, 53.0, 54.0]


def test_rolling_origin_backtest_returns_peak_and_value_metrics() -> None:
    values = pd.Series(range(140), index=pd.date_range("2020-01-04", periods=140, freq="W-SAT"))
    scores = rolling_origin_backtest(values, seasonal_naive_forecast, horizon=8, min_train_weeks=104)

    assert {"mae", "rmse", "peak_week_error", "peak_intensity_error"}.issubset(scores.columns)
    assert not scores.empty


def test_exponential_smoothing_returns_a_nonnegative_horizon() -> None:
    values = pd.Series(range(140), index=pd.date_range("2020-01-04", periods=140, freq="W-SAT"))
    forecast = exponential_smoothing_forecast(values, horizon=4)

    assert len(forecast) == 4
    assert (forecast >= 0).all()


def test_score_forecast_uses_equal_length_horizons() -> None:
    scores = score_forecast(pd.Series([1.0, 2.0]), pd.Series([1.0, 3.0]))

    assert scores["mae"] == 0.5
