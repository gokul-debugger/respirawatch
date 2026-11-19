"""Versioned optimizer-budget experiment, independent of the frozen v1 code."""

from dataclasses import dataclass
import json
from time import perf_counter
import warnings

import numpy as np
import pandas as pd

from respirawatch.evaluation import CANDIDATES, EvaluationProtocol, surveillance_target
from respirawatch.forecasting import score_forecast, seasonal_naive_forecast


MODEL = "Tuned Holt-Winters v2"


@dataclass(frozen=True)
class OptimizerBudget:
    """Fixed for every inner and final fit, never selected using test errors."""

    maxfun: int = 100_000
    maxiter: int = 4_000

    def __post_init__(self):
        for value in (self.maxfun, self.maxiter):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("Optimizer budgets must be positive integers.")


def smoothing_forecast_v2(
    history: pd.Series,
    horizon: int,
    *,
    damped_trend: bool = False,
    budget: OptimizerBudget = OptimizerBudget(),
) -> pd.Series:
    """Require successful, finite fits and retain diagnostics even on fallback."""
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("Forecast horizon must be a positive integer.")
    history = surveillance_target(history)
    diagnostic = {
        "history_weeks": len(history), "last_training_week": history.index[-1].isoformat(),
        "horizon": horizon, "damped_trend": damped_trend, "method": "L-BFGS-B",
        "maxfun": budget.maxfun, "maxiter": budget.maxiter,
        "optimizer_success": False, "optimizer_status": None, "optimizer_message": "",
        "nfev": None, "nit": None, "warnings": "[]", "exception_type": "",
        "exception_message": "", "clipped_values": 0,
    }
    start = perf_counter()

    def finish(prediction, reason=""):
        diagnostic.update(
            fallback_used=bool(reason), fallback_reason=reason,
            elapsed_seconds=perf_counter() - start,
        )
        prediction.attrs.update(
            fallback_used=bool(reason), fallback_reason=reason, diagnostic=diagnostic,
        )
        return prediction

    def fallback(reason):
        return finish(seasonal_naive_forecast(history, horizon).clip(0, 100), reason)

    if len(history) < 104:
        return fallback("insufficient_history")

    from statsmodels.tools.sm_exceptions import ConvergenceWarning
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    caught = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit = ExponentialSmoothing(
                history.to_numpy(), trend="add", damped_trend=damped_trend,
                seasonal="add", seasonal_periods=52, initialization_method="estimated",
            ).fit(
                optimized=True, method="L-BFGS-B",
                minimize_kwargs={"options": {"maxfun": budget.maxfun, "maxiter": budget.maxiter}},
            )
        status = fit.mle_retvals
        diagnostic.update(
            optimizer_success=bool(status.get("success", False)),
            optimizer_status=int(status["status"]) if status.get("status") is not None else None,
            optimizer_message=str(status.get("message", "")),
            nfev=int(status["nfev"]) if status.get("nfev") is not None else None,
            nit=int(status["nit"]) if status.get("nit") is not None else None,
        )
        if not diagnostic["optimizer_success"]:
            return fallback("optimizer_unsuccessful")
        if any(issubclass(item.category, ConvergenceWarning) for item in caught):
            return fallback("convergence_warning")
        if not np.isfinite(fit.sse):
            return fallback("nonfinite_objective")
        values = np.asarray(fit.forecast(horizon), dtype=float)
        if values.shape != (horizon,) or not np.isfinite(values).all():
            return fallback("invalid_prediction")
        diagnostic["clipped_values"] = int(((values < 0) | (values > 100)).sum())
        return finish(pd.Series(values, dtype=float).clip(0, 100))
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
        diagnostic.update(exception_type=type(error).__name__, exception_message=str(error))
        return fallback(type(error).__name__)
    finally:
        diagnostic["warnings"] = json.dumps([
            {"category": item.category.__name__, "message": str(item.message)} for item in caught
        ])


def fit_strategy_v2(
    history: pd.Series,
    horizon: int,
    protocol: EvaluationProtocol = EvaluationProtocol(),
    *,
    budget: OptimizerBudget = OptimizerBudget(),
) -> pd.Series:
    """Use the v1 damping candidates and chronological folds with the v2 fitter."""
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("Forecast horizon must be a positive integer.")
    history = surveillance_target(history)
    best_parameters, best_error, best_fallbacks = None, float("inf"), 0
    diagnostics = []
    for parameters in CANDIDATES["Tuned Holt-Winters"]:
        errors, fallbacks = [], 0
        for fold in range(protocol.tuning_folds, 0, -1):
            cutoff = len(history) - fold * protocol.tuning_horizon
            if cutoff < 106:
                raise ValueError("Insufficient inner training data for model selection.")
            predicted = smoothing_forecast_v2(
                history.iloc[:cutoff], protocol.tuning_horizon, budget=budget, **parameters,
            )
            actual = history.iloc[cutoff:cutoff + protocol.tuning_horizon]
            errors.append(score_forecast(actual, predicted)["mae"])
            fallbacks += int(predicted.attrs["fallback_used"])
            diagnostics.append({**predicted.attrs["diagnostic"], "stage": "inner", "fold": fold})
        error = float(np.mean(errors))
        if error < best_error:
            best_parameters, best_error, best_fallbacks = parameters, error, fallbacks
    if best_parameters is None:
        raise ValueError("No valid Holt-Winters v2 configuration.")
    predicted = smoothing_forecast_v2(history, horizon, budget=budget, **best_parameters)
    diagnostics.append({**predicted.attrs["diagnostic"], "stage": "final", "fold": None})
    predicted.attrs.update(
        selected_parameters=json.dumps(best_parameters, sort_keys=True),
        inner_mae=best_error, inner_fallbacks=best_fallbacks, diagnostics=diagnostics,
    )
    return predicted
