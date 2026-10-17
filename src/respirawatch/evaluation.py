"""Chronological model selection and reproducible surveillance forecast evaluation."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math

import numpy as np
import pandas as pd

from respirawatch.forecasting import (
    exponential_smoothing_forecast,
    persistence_forecast,
    prophet_forecast,
    score_forecast,
    seasonal_naive_forecast,
    validate_weekly_series,
)

MODELS = ("Persistence", "Seasonal naive", "Tuned Holt-Winters", "Tuned Prophet")
METRICS = ["mae", "rmse", "peak_week_error", "peak_intensity_error"]
CANDIDATES = {
    "Tuned Holt-Winters": ({"damped_trend": False}, {"damped_trend": True}),
    "Tuned Prophet": ({"changepoint_prior_scale": 0.01}, {"changepoint_prior_scale": 0.05}),
}


@dataclass(frozen=True)
class EvaluationProtocol:
    horizons: tuple[int, ...] = (4, 8, 12)
    min_train_weeks: int = 156
    step_weeks: int = 13
    tuning_horizon: int = 12
    tuning_folds: int = 2
    bootstrap_samples: int = 2000
    bootstrap_block_origins: int = 4
    seed: int = 2026

    def __post_init__(self) -> None:
        numbers = (*self.horizons, self.min_train_weeks, self.step_weeks, self.tuning_horizon,
                   self.tuning_folds, self.bootstrap_samples, self.bootstrap_block_origins)
        if not self.horizons or any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in numbers):
            raise ValueError("Evaluation protocol counts must be positive integers.")
        if len(set(self.horizons)) != len(self.horizons):
            raise ValueError("Forecast horizons must be distinct.")
        if self.step_weeks < max(self.horizons):
            raise ValueError("Outer forecast windows must not overlap under this protocol.")
        if self.min_train_weeks - self.tuning_horizon * self.tuning_folds < 106:
            raise ValueError("Every inner training window must contain at least 106 weeks.")


def _bounded_prediction(values: pd.Series, horizon: int) -> pd.Series:
    if len(values) != horizon or not np.isfinite(values.to_numpy()).all():
        raise ValueError("A forecaster returned an incomplete or non-finite prediction.")
    result = values.reset_index(drop=True).clip(0, 100)
    result.attrs.update(values.attrs)
    result.attrs["clipped_values"] = int(((values < 0) | (values > 100)).sum())
    return result


def _candidate_prediction(history: pd.Series, horizon: int, model: str, parameters: dict) -> pd.Series:
    if model == "Tuned Holt-Winters":
        result = exponential_smoothing_forecast(history, horizon, **parameters)
    elif model == "Tuned Prophet":
        result = prophet_forecast(history, horizon, **parameters)
    else:
        raise ValueError(f"Unknown tuned strategy: {model}")
    return _bounded_prediction(result, horizon)


def select_parameters(history: pd.Series, model: str, protocol: EvaluationProtocol) -> tuple[dict, float, int]:
    """Choose a configuration using only two held-out windows inside training."""
    best_parameters = None
    best_error = math.inf
    best_fallbacks = 0
    for parameters in CANDIDATES[model]:
        errors = []
        fallbacks = 0
        for fold in range(protocol.tuning_folds, 0, -1):
            cutoff = len(history) - fold * protocol.tuning_horizon
            if cutoff < 106:
                raise ValueError("Insufficient inner training data for model selection.")
            prediction = _candidate_prediction(history.iloc[:cutoff], protocol.tuning_horizon, model, parameters)
            actual = history.iloc[cutoff:cutoff + protocol.tuning_horizon]
            errors.append(score_forecast(actual, prediction)["mae"])
            fallbacks += int(prediction.attrs.get("fallback_used", False))
        error = float(np.mean(errors))
        if error < best_error:
            best_parameters, best_error, best_fallbacks = parameters, error, fallbacks
    if best_parameters is None:
        raise ValueError(f"No valid configuration for {model}.")
    return best_parameters, best_error, best_fallbacks


def fit_strategy(history: pd.Series, horizon: int, model: str, protocol: EvaluationProtocol) -> pd.Series:
    """Fit one named strategy without seeing any outer evaluation targets."""
    if model == "Persistence":
        result = _bounded_prediction(persistence_forecast(history, horizon), horizon)
        parameters, inner_mae, inner_fallbacks = {}, math.nan, 0
    elif model == "Seasonal naive":
        result = _bounded_prediction(seasonal_naive_forecast(history, horizon), horizon)
        parameters, inner_mae, inner_fallbacks = {}, math.nan, 0
    elif model in CANDIDATES:
        parameters, inner_mae, inner_fallbacks = select_parameters(history, model, protocol)
        result = _candidate_prediction(history, horizon, model, parameters)
    else:
        raise ValueError(f"Unknown forecast strategy: {model}")
    result.attrs.update(
        selected_parameters=json.dumps(parameters, sort_keys=True),
        inner_mae=inner_mae, inner_fallbacks=inner_fallbacks,
    )
    return result


def surveillance_target(values: pd.Series) -> pd.Series:
    clean = validate_weekly_series(values)
    if not isinstance(clean.index, pd.DatetimeIndex) or not clean.between(0, 100).all():
        raise ValueError("Surveillance evaluation requires dated positivity values between 0 and 100.")
    return clean


def season_label(date: pd.Timestamp) -> str:
    year = date.year if date.month >= 7 else date.year - 1
    return f"{year}/{str(year + 1)[-2:]}"


def evaluate_short_horizons(
    values: pd.Series, protocol: EvaluationProtocol = EvaluationProtocol(), *, models: tuple[str, ...] = MODELS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate every strategy at identical origins; reuse one fit across horizons."""
    values = surveillance_target(values)
    maximum = max(protocol.horizons)
    cutoffs = range(protocol.min_train_weeks, len(values) - maximum + 1, protocol.step_weeks)
    origins, predictions = [], []
    for cutoff in cutoffs:
        history, actual = values.iloc[:cutoff], values.iloc[cutoff:cutoff + maximum]
        for model in models:
            prediction = fit_strategy(history, maximum, model, protocol)
            metadata = {
                "model": model, "cutoff_week": history.index[-1],
                "first_target_week": actual.index[0], "evaluation_season": season_label(actual.index[0]),
                "fallback_used": bool(prediction.attrs.get("fallback_used", False)),
                "fallback_reason": prediction.attrs.get("fallback_reason", ""),
                "selected_parameters": prediction.attrs["selected_parameters"],
                "inner_mae": prediction.attrs["inner_mae"], "inner_fallbacks": prediction.attrs["inner_fallbacks"],
            }
            for horizon in sorted(protocol.horizons):
                origins.append({**metadata, "horizon": horizon, **score_forecast(actual.iloc[:horizon], prediction.iloc[:horizon])})
            for offset, (date, observed) in enumerate(actual.items()):
                predictions.append({**metadata, "target_week": date, "lead_week": offset + 1,
                                    "actual": observed, "prediction": float(prediction.iloc[offset])})
    if not origins:
        raise ValueError("Insufficient complete observations for an outer evaluation window.")
    return pd.DataFrame(origins), pd.DataFrame(predictions)


def block_bootstrap_mean_interval(
    values: np.ndarray, *, samples: int, block_size: int, seed: int
) -> tuple[float, float]:
    """Circular moving-block percentile interval for a chronological error series."""
    values = np.asarray(values, dtype=float)
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Bootstrap intervals need at least two finite chronological errors.")
    if samples < 1 or block_size < 1:
        raise ValueError("Bootstrap sample and block sizes must be positive.")
    block_size = min(block_size, len(values))
    random = np.random.default_rng(seed)
    starts = random.integers(0, len(values), size=(samples, math.ceil(len(values) / block_size)))
    indices = ((starts[..., None] + np.arange(block_size)) % len(values)).reshape(samples, -1)[:, :len(values)]
    low, high = np.quantile(values[indices].mean(axis=1), [0.025, 0.975])
    return float(low), float(high)


def summarize_origins(origins: pd.DataFrame, protocol: EvaluationProtocol) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate paired strategies and error dispersion without pooling cutoffs."""
    rows = []
    for (pathogen, horizon), group in origins.groupby(["pathogen", "horizon"]):
        reference = group.loc[group["model"].eq("Seasonal naive")].set_index("cutoff_week")["mae"]
        for model, scored in group.groupby("model"):
            scored = scored.sort_values("cutoff_week")
            paired = scored.set_index("cutoff_week")["mae"].to_frame("model_mae").join(reference.rename("reference_mae"), how="inner")
            if len(paired) != len(scored):
                raise ValueError("Every strategy must have a matching seasonal-naive reference origin.")
            lower, upper = block_bootstrap_mean_interval(
                scored["mae"].to_numpy(), samples=protocol.bootstrap_samples,
                block_size=protocol.bootstrap_block_origins, seed=protocol.seed,
            )
            delta = paired["model_mae"] - paired["reference_mae"]
            delta_lower, delta_upper = block_bootstrap_mean_interval(
                delta.to_numpy(), samples=protocol.bootstrap_samples,
                block_size=protocol.bootstrap_block_origins, seed=protocol.seed,
            )
            rows.append({
                "pathogen": pathogen, "horizon": horizon, "model": model,
                **scored[METRICS].mean().to_dict(), "origins": len(scored),
                "mae_sd": scored["mae"].std(ddof=1), "mae_interval_low": lower, "mae_interval_high": upper,
                "mae_difference_vs_seasonal_naive": delta.mean(), "difference_interval_low": delta_lower,
                "difference_interval_high": delta_upper,
                "fallbacks": int(scored["fallback_used"].sum()),
                "inner_fallbacks": int(scored["inner_fallbacks"].sum()),
            })
    by_season = origins.groupby(["pathogen", "horizon", "evaluation_season", "model"], as_index=False).agg(
        mae=("mae", "mean"), rmse=("rmse", "mean"), origins=("mae", "size"), fallbacks=("fallback_used", "sum")
    )
    return pd.DataFrame(rows), by_season


def evaluate_seasonal_peaks(
    values: pd.Series, pathogen: str, protocol: EvaluationProtocol = EvaluationProtocol(),
    *, models: tuple[str, ...] = MODELS,
) -> pd.DataFrame:
    """Forecast the remaining July--June season from a fixed, pathogen-specific date.

    RSV issues on September 1; HMPV on December 1. Incomplete seasons are excluded.
    Full-season peak errors are unavailable when the true peak preceded issuance.
    """
    values = surveillance_target(values)
    if pathogen not in {"RSV", "HMPV"}:
        raise ValueError("The seasonal protocol is defined only for RSV and HMPV.")
    rows = []
    for year in range(values.index.min().year, values.index.max().year):
        start = pd.Timestamp(year=year, month=7, day=1, tz=values.index.tz)
        end = pd.Timestamp(year=year + 1, month=6, day=30, tz=values.index.tz)
        expected = pd.date_range(start, end, freq=f"W-{values.index[0].strftime('%a').upper()}")
        season = values.loc[values.index.to_series().between(start, end).to_numpy()]
        if not season.index.equals(expected):
            continue
        issue = pd.Timestamp(year=year, month=9 if pathogen == "RSV" else 12, day=1, tz=values.index.tz)
        history = values.loc[values.index < issue]
        if len(history) < protocol.min_train_weeks:
            continue
        future = season.loc[season.index >= issue]
        actual_peak = season.idxmax()
        already_peaked = actual_peak < issue
        for model in models:
            prediction = fit_strategy(history, len(future), model, protocol)
            peak_date = future.index[int(prediction.to_numpy().argmax())]
            rows.append({
                "pathogen": pathogen, "season": season_label(start), "issue_date": issue,
                "model": model, "forecast_weeks": len(future), "actual_peak_week": actual_peak,
                "actual_peak_percent": float(season.max()), "predicted_peak_week": peak_date,
                "predicted_peak_percent": float(prediction.max()), "peak_already_passed": already_peaked,
                "season_peak_timing_error": math.nan if already_peaked else abs((peak_date - actual_peak).days) / 7,
                "season_peak_intensity_error": math.nan if already_peaked else abs(float(prediction.max() - season.max())),
                "remaining_window_mae": score_forecast(future, prediction)["mae"],
                "fallback_used": bool(prediction.attrs.get("fallback_used", False)),
                "fallback_reason": prediction.attrs.get("fallback_reason", ""),
                "selected_parameters": prediction.attrs["selected_parameters"],
            })
    return pd.DataFrame(rows)
