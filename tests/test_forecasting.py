import pandas as pd
import pytest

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


def test_smoothing_discloses_fit_failure_and_preserves_fallback_values(monkeypatch: pytest.MonkeyPatch) -> None:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    def fail_fit(self, *args, **kwargs):
        raise ValueError("Synthetic optimization failure")

    monkeypatch.setattr(ExponentialSmoothing, "fit", fail_fit)
    values = pd.Series(range(140), index=pd.date_range("2020-01-04", periods=140, freq="W-SAT"))
    prediction = exponential_smoothing_forecast(values, horizon=4)

    assert prediction.tolist() == seasonal_naive_forecast(values, 4).tolist()
    assert prediction.attrs == {"fallback_used": True, "fallback_reason": "ValueError"}
