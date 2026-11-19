import json
from types import SimpleNamespace
import warnings

import numpy as np
import pandas as pd
import pytest

from respirawatch.evaluation import EvaluationProtocol
import respirawatch.holt_winters_v2 as v2
from respirawatch.forecasting import seasonal_naive_forecast


def history(periods=156):
    return pd.Series(5 + np.sin(np.arange(periods) * 2 * np.pi / 52),
                     index=pd.date_range("2019-07-06", periods=periods, freq="W-SAT", tz="UTC"))


def fake_fit(*, success=True, values=None, objective=1.0):
    return SimpleNamespace(
        mle_retvals={"success": success, "status": 0 if success else 1,
                     "message": "converged" if success else "evaluation limit reached", "nfev": 25_000, "nit": 400},
        sse=objective,
        forecast=lambda horizon: np.repeat(2.0, horizon) if values is None else np.array(values),
    )


def test_fixed_optimizer_budget_is_passed_to_statsmodels(monkeypatch):
    calls = []

    def fit(self, **kwargs):
        calls.append(kwargs)
        return fake_fit()

    monkeypatch.setattr("statsmodels.tsa.holtwinters.ExponentialSmoothing.fit", fit)
    result = v2.smoothing_forecast_v2(history(), 4)

    assert calls == [{"optimized": True, "method": "L-BFGS-B",
                      "minimize_kwargs": {"options": {"maxfun": 100_000, "maxiter": 4_000}}}]
    assert not result.attrs["fallback_used"]
    assert result.attrs["diagnostic"]["nfev"] == 25_000
    assert result.attrs["diagnostic"]["optimizer_success"] is True


def test_failed_optimization_keeps_message_and_uses_the_real_fallback(monkeypatch):
    monkeypatch.setattr("statsmodels.tsa.holtwinters.ExponentialSmoothing.fit", lambda *a, **k: fake_fit(success=False))
    result = v2.smoothing_forecast_v2(history(), 4)

    pd.testing.assert_series_equal(result, seasonal_naive_forecast(history(), 4))
    assert result.attrs["fallback_used"]
    assert result.attrs["fallback_reason"] == "optimizer_unsuccessful"
    assert result.attrs["diagnostic"]["optimizer_message"] == "evaluation limit reached"


def test_convergence_warnings_are_recorded_and_not_used_as_success(monkeypatch):
    from statsmodels.tools.sm_exceptions import ConvergenceWarning

    def fit(*args, **kwargs):
        warnings.warn("Synthetic convergence problem", ConvergenceWarning)
        return fake_fit()

    monkeypatch.setattr("statsmodels.tsa.holtwinters.ExponentialSmoothing.fit", fit)
    result = v2.smoothing_forecast_v2(history(), 4)

    assert result.attrs["fallback_reason"] == "convergence_warning"
    assert json.loads(result.attrs["diagnostic"]["warnings"]) == [
        {"category": "ConvergenceWarning", "message": "Synthetic convergence problem"}
    ]


@pytest.mark.parametrize("values", [[1, 2], [1, np.nan, 2, 3], [1, np.inf, 2, 3]])
def test_incomplete_or_nonfinite_predictions_cannot_be_hidden_by_clipping(monkeypatch, values):
    monkeypatch.setattr("statsmodels.tsa.holtwinters.ExponentialSmoothing.fit", lambda *a, **k: fake_fit(values=values))
    result = v2.smoothing_forecast_v2(history(), 4)
    assert result.attrs["fallback_reason"] == "invalid_prediction"
    assert np.isfinite(result).all()


def test_nonfinite_objective_causes_fallback(monkeypatch):
    monkeypatch.setattr("statsmodels.tsa.holtwinters.ExponentialSmoothing.fit", lambda *a, **k: fake_fit(objective=np.inf))
    assert v2.smoothing_forecast_v2(history(), 4).attrs["fallback_reason"] == "nonfinite_objective"


def test_bounds_are_applied_once_and_counted(monkeypatch):
    monkeypatch.setattr("statsmodels.tsa.holtwinters.ExponentialSmoothing.fit",
                        lambda *a, **k: fake_fit(values=[-1, 0, 3, 101]))
    result = v2.smoothing_forecast_v2(history(), 4)
    assert result.tolist() == [0, 0, 3, 100]
    assert result.attrs["diagnostic"]["clipped_values"] == 2


def test_expected_exception_preserves_its_message_but_unexpected_errors_propagate(monkeypatch):
    def invalid(*args, **kwargs):
        raise ValueError("Synthetic invalid fit")

    monkeypatch.setattr("statsmodels.tsa.holtwinters.ExponentialSmoothing.fit", invalid)
    result = v2.smoothing_forecast_v2(history(), 4)
    assert result.attrs["fallback_reason"] == "ValueError"
    assert result.attrs["diagnostic"]["exception_message"] == "Synthetic invalid fit"

    def unexpected(*args, **kwargs):
        raise RuntimeError("Unexpected failure")

    monkeypatch.setattr("statsmodels.tsa.holtwinters.ExponentialSmoothing.fit", unexpected)
    with pytest.raises(RuntimeError, match="Unexpected"):
        v2.smoothing_forecast_v2(history(), 4)


def test_short_history_fallback_is_disclosed_without_fitting(monkeypatch):
    def no_fit(*args, **kwargs):
        pytest.fail("Insufficient histories must not be fitted.")

    monkeypatch.setattr("statsmodels.tsa.holtwinters.ExponentialSmoothing.fit", no_fit)
    assert v2.smoothing_forecast_v2(history(52), 4).attrs["fallback_reason"] == "insufficient_history"


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_budgets_are_rejected(value):
    with pytest.raises(ValueError, match="positive integers"):
        v2.OptimizerBudget(maxfun=value)


def test_tuning_uses_only_chronological_inner_windows_and_keeps_all_fit_diagnostics(monkeypatch):
    seen = []

    def prediction(training, horizon, *, damped_trend, budget):
        seen.append((training.index[-1], horizon, budget, damped_trend))
        result = pd.Series(np.repeat(5.0 if damped_trend else 0.0, horizon))
        result.attrs.update(fallback_used=not damped_trend, fallback_reason="synthetic" if not damped_trend else "",
                            diagnostic={"last_training_week": training.index[-1].isoformat()})
        return result

    monkeypatch.setattr(v2, "smoothing_forecast_v2", prediction)
    training = history()
    result = v2.fit_strategy_v2(training, 12, EvaluationProtocol())

    assert len(seen) == 5
    assert {row[0] for row in seen[:4]} == {training.index[-25], training.index[-13]}
    assert seen[-1][0] == training.index[-1]
    assert all(row[2] == v2.OptimizerBudget() for row in seen)
    assert result.attrs["selected_parameters"] == '{"damped_trend": true}'
    assert result.attrs["inner_fallbacks"] == 0
    assert len(result.attrs["diagnostics"]) == 5
    assert [row["stage"] for row in result.attrs["diagnostics"]] == ["inner"] * 4 + ["final"]
