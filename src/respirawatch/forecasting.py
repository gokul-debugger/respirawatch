"""Backtesting utilities for weekly respiratory-virus positivity forecasts."""

from __future__ import annotations

from collections.abc import Callable
import warnings

import numpy as np
import pandas as pd


ForecastFunction = Callable[[pd.Series, int], pd.Series]


def validate_weekly_series(values: pd.Series) -> pd.Series:
    """Reject missing targets or compressed calendars instead of dropping weeks."""
    clean = values.astype(float)
    if clean.empty or not np.isfinite(clean.to_numpy()).all():
        raise ValueError("Forecast series must contain finite observations without missing targets.")
    if clean.index.has_duplicates or not clean.index.is_monotonic_increasing:
        raise ValueError("Forecast observations must have unique, increasing indices.")
    if isinstance(clean.index, pd.DatetimeIndex):
        dates = clean.index.to_pydatetime()
        if any((right - left).total_seconds() != 604800 for left, right in zip(dates[:-1], dates[1:])):
            raise ValueError("Forecast series must have a complete weekly calendar; imputation is not automatic.")
    return clean


def _validate_horizon(horizon: int) -> None:
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("Forecast horizon must be a positive integer.")


def persistence_forecast(history: pd.Series, horizon: int) -> pd.Series:
    """Repeat the last observed value as a short-horizon benchmark."""
    _validate_horizon(horizon)
    history = validate_weekly_series(history)
    return pd.Series(np.repeat(history.iloc[-1], horizon), dtype=float)


def seasonal_naive_forecast(history: pd.Series, horizon: int, season_length: int = 52) -> pd.Series:
    """Forecast each week from its value one seasonal cycle earlier when available."""
    _validate_horizon(horizon)
    _validate_horizon(season_length)
    history = validate_weekly_series(history)
    source = history.iloc[-season_length:] if len(history) >= season_length else history.iloc[-1:]
    values = [source.iloc[index % len(source)] for index in range(horizon)]
    return pd.Series(values, dtype=float)


def exponential_smoothing_forecast(
    history: pd.Series, horizon: int, seasonal_periods: int = 52, *, damped_trend: bool = False
) -> pd.Series:
    """Fit an ETS baseline, falling back to seasonal naive for short histories."""
    _validate_horizon(horizon)
    _validate_horizon(seasonal_periods)
    history = validate_weekly_series(history)

    def seasonal_fallback(reason: str) -> pd.Series:
        prediction = seasonal_naive_forecast(history, horizon, season_length=seasonal_periods)
        prediction.attrs.update(fallback_used=True, fallback_reason=reason)
        return prediction

    if len(history) < seasonal_periods * 2:
        return seasonal_fallback("insufficient_history")

    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    from statsmodels.tools.sm_exceptions import ConvergenceWarning

    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("error", category=ConvergenceWarning)
            model = ExponentialSmoothing(
                history.to_numpy(),
                trend="add",
                damped_trend=damped_trend,
                seasonal="add",
                seasonal_periods=seasonal_periods,
                initialization_method="estimated",
            ).fit(optimized=True)
    except (ConvergenceWarning, ValueError, np.linalg.LinAlgError) as error:
        return seasonal_fallback(type(error).__name__)

    if not model.mle_retvals.get("success", False):
        return seasonal_fallback("optimizer_unsuccessful")
    prediction = pd.Series(model.forecast(horizon), dtype=float).clip(lower=0)
    prediction.attrs.update(fallback_used=False, fallback_reason="")
    return prediction


def prophet_forecast(history: pd.Series, horizon: int, *, changepoint_prior_scale: float = 0.05) -> pd.Series:
    """Fit Prophet to a dated weekly series and return a non-negative forecast."""
    try:
        from prophet import Prophet
    except ImportError as error:
        raise ImportError("Install the project forecasting dependencies to use Prophet.") from error

    _validate_horizon(horizon)
    history = validate_weekly_series(history)
    if not isinstance(history.index, pd.DatetimeIndex):
        raise ValueError("Prophet forecasts require a DatetimeIndex.")
    training = pd.DataFrame({"ds": history.index.tz_localize(None), "y": history.to_numpy()})
    model = Prophet(
        weekly_seasonality=False, yearly_seasonality=True, daily_seasonality=False,
        changepoint_prior_scale=changepoint_prior_scale,
    )
    model.fit(training, seed=2026)
    future = pd.DataFrame({"ds": pd.date_range(training["ds"].iloc[-1] + pd.Timedelta(days=7), periods=horizon, freq="7D")})
    return pd.Series(model.predict(future)["yhat"].clip(lower=0).to_numpy(), index=future["ds"])


def score_forecast(actual: pd.Series, predicted: pd.Series) -> dict[str, float]:
    """Score values and peak properties for a single forecast horizon."""
    actual = actual.astype(float).reset_index(drop=True)
    predicted = predicted.astype(float).reset_index(drop=True)
    if len(actual) != len(predicted):
        raise ValueError("Actual and predicted horizons must have equal length.")
    if actual.empty or not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Forecast scores require nonempty, finite actual and predicted values.")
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

    The caller supplies a single-pathogen series with a complete weekly calendar.
    Missing targets are rejected rather than compressing or imputing the calendar.
    """
    _validate_horizon(horizon)
    _validate_horizon(step_weeks)
    _validate_horizon(min_train_weeks)
    clean = validate_weekly_series(values)
    if len(clean) < min_train_weeks + horizon:
        raise ValueError("Insufficient observations for the requested training window and horizon.")
    rows: list[dict[str, float | int | pd.Timestamp]] = []
    for cutoff in range(min_train_weeks, len(clean) - horizon + 1, step_weeks):
        history = clean.iloc[:cutoff]
        actual = clean.iloc[cutoff : cutoff + horizon]
        predicted = forecast(history, horizon)
        metrics = score_forecast(actual, predicted)
        rows.append({
            "cutoff_week": clean.index[cutoff - 1],
            "fallback_used": bool(predicted.attrs.get("fallback_used", False)),
            "fallback_reason": predicted.attrs.get("fallback_reason", ""),
            **metrics,
        })
    return pd.DataFrame(rows)
