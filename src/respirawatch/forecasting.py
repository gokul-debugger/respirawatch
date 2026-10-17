"""Backtesting utilities for weekly respiratory-virus positivity forecasts."""

from __future__ import annotations

from collections.abc import Callable
import warnings

import numpy as np
import pandas as pd


ForecastFunction = Callable[[pd.Series, int], pd.Series]


def seasonal_naive_forecast(history: pd.Series, horizon: int, season_length: int = 52) -> pd.Series:
    """Forecast each week from its value one seasonal cycle earlier when available."""
    history = history.dropna().astype(float)
    if history.empty:
        raise ValueError("Cannot forecast an empty history.")
    source = history.iloc[-season_length:] if len(history) >= season_length else history.iloc[-1:]
    values = [source.iloc[index % len(source)] for index in range(horizon)]
    return pd.Series(values, dtype=float)


def exponential_smoothing_forecast(history: pd.Series, horizon: int, seasonal_periods: int = 52) -> pd.Series:
    """Fit an ETS baseline, falling back to seasonal naive for short histories."""
    history = history.dropna().astype(float)
    if len(history) < seasonal_periods * 2:
        return seasonal_naive_forecast(history, horizon, season_length=seasonal_periods)

    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    from statsmodels.tools.sm_exceptions import ConvergenceWarning

    if isinstance(history.index, pd.DatetimeIndex):
        index = history.index.tz_convert("UTC").tz_localize(None) if history.index.tz else history.index
        history = history.copy()
        history.index = index
        history = history.asfreq("W-SAT")

    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("error", category=ConvergenceWarning)
            model = ExponentialSmoothing(
                history,
                trend="add",
                seasonal="add",
                seasonal_periods=seasonal_periods,
                initialization_method="estimated",
            ).fit(optimized=True)
    except (ConvergenceWarning, ValueError, np.linalg.LinAlgError):
        return seasonal_naive_forecast(history, horizon, season_length=seasonal_periods)

    if not model.mle_retvals.get("success", False):
        return seasonal_naive_forecast(history, horizon, season_length=seasonal_periods)
    return pd.Series(model.forecast(horizon), dtype=float).clip(lower=0)


def prophet_forecast(history: pd.Series, horizon: int) -> pd.Series:
    """Fit Prophet to a dated weekly series and return a non-negative forecast."""
    try:
        from prophet import Prophet
    except ImportError as error:
        raise ImportError("Install the project forecasting dependencies to use Prophet.") from error

    history = history.dropna().astype(float)
    if not isinstance(history.index, pd.DatetimeIndex):
        raise ValueError("Prophet forecasts require a DatetimeIndex.")
    training = pd.DataFrame({"ds": history.index.tz_localize(None), "y": history.to_numpy()})
    model = Prophet(weekly_seasonality=False, yearly_seasonality=True, daily_seasonality=False)
    model.fit(training)
    future = model.make_future_dataframe(periods=horizon, freq="W-SAT", include_history=False)
    return pd.Series(model.predict(future)["yhat"].clip(lower=0).to_numpy(), index=future["ds"])


def score_forecast(actual: pd.Series, predicted: pd.Series) -> dict[str, float]:
    """Score values and peak properties for a single forecast horizon."""
    actual = actual.astype(float).reset_index(drop=True)
    predicted = predicted.astype(float).reset_index(drop=True)
    if len(actual) != len(predicted):
        raise ValueError("Actual and predicted horizons must have equal length.")
    errors = actual - predicted
    actual_peak = int(actual.idxmax())
    predicted_peak = int(predicted.idxmax())
    return {
        "mae": float(errors.abs().mean()),
        "rmse": float(np.sqrt((errors.pow(2)).mean())),
        "peak_week_error": float(abs(actual_peak - predicted_peak)),
        "peak_intensity_error": float(abs(actual.max() - predicted.max())),
    }


def rolling_origin_backtest(
    values: pd.Series,
    forecast: ForecastFunction,
    *,
    horizon: int = 12,
    min_train_weeks: int = 104,
    step_weeks: int = 4,
) -> pd.DataFrame:
    """Evaluate a forecasting function at successive historical cutoffs.

    The caller supplies a dated, single-pathogen positivity series. Rows with
    missing values are excluded rather than imputed into the evaluation target.
    """
    clean = values.dropna().astype(float)
    rows: list[dict[str, float | int | pd.Timestamp]] = []
    for cutoff in range(min_train_weeks, len(clean) - horizon + 1, step_weeks):
        history = clean.iloc[:cutoff]
        actual = clean.iloc[cutoff : cutoff + horizon]
        predicted = forecast(history, horizon)
        metrics = score_forecast(actual, predicted)
        rows.append({"cutoff_week": clean.index[cutoff - 1], **metrics})
    return pd.DataFrame(rows)
