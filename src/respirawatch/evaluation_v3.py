"""Date-safe v3 validation protocol; frozen v1/v2 methods remain unchanged."""

from dataclasses import asdict
from datetime import UTC, datetime, timedelta
import hashlib
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd

from respirawatch.analysis import prepare_national_series
from respirawatch.evaluation import (
    CANDIDATES, MODELS, EvaluationProtocol, season_label, summarize_origins, surveillance_target,
)
from respirawatch.evaluation_v2 import validate_destination
from respirawatch.forecasting import (
    exponential_smoothing_forecast, persistence_forecast, prophet_forecast,
    score_forecast, seasonal_naive_forecast,
)
from respirawatch.source_audit import audit_positivity_consistency


SOURCE_PATHS = (
    "src/respirawatch/__init__.py", "src/respirawatch/analysis.py", "src/respirawatch/cdc_data.py",
    "src/respirawatch/forecasting.py", "src/respirawatch/evaluation.py",
    "src/respirawatch/evaluation_v2.py", "src/respirawatch/holt_winters_v2.py",
    "src/respirawatch/source_audit.py", "src/respirawatch/evaluation_v3.py",
    "scripts/evaluate_forecasts_v3.py", "docs/evaluation_v3.md",
)
PACKAGES = ("numpy", "pandas", "scipy", "statsmodels", "prophet")


def _weekly_calendar(index: pd.Index) -> pd.DatetimeIndex:
    if not isinstance(index, pd.DatetimeIndex) or index.tz is None:
        raise ValueError("V3 requires timezone-aware reporting dates, not positional or naive target dates.")
    dates = index.tz_convert("UTC")
    if (dates.empty or dates.hasnans or dates.has_duplicates or not dates.is_monotonic_increasing
            or (dates.dayofweek != 5).any() or not dates.equals(dates.normalize())
            or not dates.equals(pd.date_range(dates[0], periods=len(dates), freq="7D"))):
        raise ValueError("V3 requires a complete, increasing Saturday reporting calendar at UTC midnight.")
    return dates


def _target(values: pd.Series) -> pd.Series:
    clean = surveillance_target(values).copy()
    clean.index = _weekly_calendar(clean.index)
    return clean


def forecast_dates(history: pd.Series, horizon: int) -> pd.DatetimeIndex:
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("Forecast horizon must be a positive integer.")
    history = _target(history)
    return pd.date_range(history.index[-1] + timedelta(weeks=1), periods=horizon, freq="7D")


def align_prediction(
    prediction: pd.Series, expected: pd.DatetimeIndex, *, allow_positional: bool = False,
) -> pd.Series:
    """Check dated outputs before clipping; only named legacy adapters allow positions."""
    expected = _weekly_calendar(expected)
    if not isinstance(prediction, pd.Series) or len(prediction) != len(expected):
        raise ValueError("A v3 prediction must be a Series covering every expected target week.")
    if isinstance(prediction.index, pd.DatetimeIndex):
        if not _weekly_calendar(prediction.index).equals(expected):
            raise ValueError("Forecast dates do not match the expected target weeks.")
        alignment = "verified_datetime"
    elif allow_positional and isinstance(prediction.index, pd.RangeIndex) and prediction.index.equals(pd.RangeIndex(len(expected))):
        alignment = "declared_positional"
    else:
        raise ValueError("Undated forecasts require an explicit zero-based positional model adapter.")
    result = prediction.astype(float).copy()
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("A v3 prediction must contain only finite values.")
    clipped = int(((result < 0) | (result > 100)).sum())
    result.index = expected
    result = result.clip(0, 100)
    result.attrs.update(prediction.attrs)
    result.attrs.update(date_alignment=alignment, clipped_values=clipped)
    return result


def score_forecast_v3(actual: pd.Series, prediction: pd.Series) -> dict[str, float]:
    """Require identical weekly dates before delegating the unchanged metric formulas."""
    actual, prediction = _target(actual), _target(prediction)
    if not actual.index.equals(prediction.index):
        raise ValueError("Actual and predicted target dates must match exactly before scoring.")
    return score_forecast(actual, prediction)


def _candidate(history: pd.Series, horizon: int, model: str, parameters: dict) -> pd.Series:
    expected = forecast_dates(history, horizon)
    if model == "Tuned Holt-Winters":
        raw = exponential_smoothing_forecast(history, horizon, **parameters)
        return align_prediction(raw, expected, allow_positional=True)
    if model == "Tuned Prophet":
        raw = prophet_forecast(history, horizon, **parameters)
        # The frozen Prophet adapter strips UTC before fitting and returns those same naive dates.
        naive_utc = isinstance(raw.index, pd.DatetimeIndex) and raw.index.tz is None
        if naive_utc:
            raw = raw.copy()
            raw.index = raw.index.tz_localize("UTC")
        result = align_prediction(raw, expected)
        if naive_utc:
            result.attrs["date_alignment"] = "verified_utc_naive_prophet"
        return result
    raise ValueError(f"Unknown tuned strategy: {model}")


def fit_strategy_v3(
    history: pd.Series, horizon: int, model: str, protocol: EvaluationProtocol = EvaluationProtocol(),
) -> pd.Series:
    """Keep v1 configurations and fallbacks, checking every inner and final output."""
    history = _target(history)
    expected = forecast_dates(history, horizon)
    if model in {"Persistence", "Seasonal naive"}:
        forecaster = persistence_forecast if model == "Persistence" else seasonal_naive_forecast
        result = align_prediction(forecaster(history, horizon), expected, allow_positional=True)
        parameters, inner_mae, inner_fallbacks = {}, float("nan"), 0
    elif model in CANDIDATES:
        parameters, inner_mae, inner_fallbacks = None, float("inf"), 0
        for candidate in CANDIDATES[model]:
            errors, fallbacks = [], 0
            for fold in range(protocol.tuning_folds, 0, -1):
                cutoff = len(history) - fold * protocol.tuning_horizon
                if cutoff < 106:
                    raise ValueError("Insufficient inner training data for model selection.")
                prediction = _candidate(history.iloc[:cutoff], protocol.tuning_horizon, model, candidate)
                actual = history.iloc[cutoff:cutoff + protocol.tuning_horizon]
                errors.append(score_forecast_v3(actual, prediction)["mae"])
                fallbacks += int(prediction.attrs.get("fallback_used", False))
            error = float(np.mean(errors))
            if error < inner_mae:
                parameters, inner_mae, inner_fallbacks = candidate, error, fallbacks
        if parameters is None:
            raise ValueError(f"No valid configuration for {model}.")
        result = _candidate(history, horizon, model, parameters)
    else:
        raise ValueError(f"Unknown forecast strategy: {model}")
    result.attrs.update(selected_parameters=json.dumps(parameters, sort_keys=True),
                        inner_mae=inner_mae, inner_fallbacks=inner_fallbacks)
    return result


def evaluate_short_horizons_v3(
    values: pd.Series, protocol: EvaluationProtocol = EvaluationProtocol(), *, models: tuple[str, ...] = MODELS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    values = _target(values)
    maximum = max(protocol.horizons)
    origins, predictions = [], []
    for cutoff in range(protocol.min_train_weeks, len(values) - maximum + 1, protocol.step_weeks):
        history, actual = values.iloc[:cutoff], values.iloc[cutoff:cutoff + maximum]
        for model in models:
            prediction = fit_strategy_v3(history, maximum, model, protocol)
            # Check again at the evaluator boundary, including injected/custom fitters.
            score_forecast_v3(actual, prediction)
            metadata = {
                "model": model, "cutoff_week": history.index[-1], "first_target_week": actual.index[0],
                "evaluation_season": season_label(actual.index[0]),
                "fallback_used": bool(prediction.attrs.get("fallback_used", False)),
                "fallback_reason": prediction.attrs.get("fallback_reason", ""),
                **{name: prediction.attrs[name] for name in ("selected_parameters", "inner_mae", "inner_fallbacks", "date_alignment")},
            }
            for horizon in sorted(protocol.horizons):
                origins.append({**metadata, "horizon": horizon,
                                **score_forecast_v3(actual.iloc[:horizon], prediction.iloc[:horizon])})
            for offset, (date, observed) in enumerate(actual.items()):
                predictions.append({**metadata, "target_week": date, "lead_week": offset + 1,
                                    "actual": observed, "prediction": float(prediction.iloc[offset])})
    if not origins:
        raise ValueError("Insufficient complete observations for an outer evaluation window.")
    return pd.DataFrame(origins), pd.DataFrame(predictions)


def evaluate_seasonal_peaks_v3(
    values: pd.Series, pathogen: str, protocol: EvaluationProtocol = EvaluationProtocol(),
    *, models: tuple[str, ...] = MODELS,
) -> pd.DataFrame:
    """Retain the v1 July-June/issuance protocol, with checked future-week dates."""
    values = _target(values)
    if pathogen not in {"RSV", "HMPV"}:
        raise ValueError("The seasonal protocol is defined only for RSV and HMPV.")
    rows = []
    for year in range(values.index.min().year, values.index.max().year):
        start = pd.Timestamp(year=year, month=7, day=1, tz="UTC")
        end = pd.Timestamp(year=year + 1, month=6, day=30, tz="UTC")
        season = values.loc[start:end]
        if not season.index.equals(pd.date_range(start, end, freq="W-SAT")):
            continue
        issue = pd.Timestamp(year=year, month=9 if pathogen == "RSV" else 12, day=1, tz="UTC")
        history, future = values.loc[values.index < issue], season.loc[season.index >= issue]
        if len(history) < protocol.min_train_weeks:
            continue
        actual_peak = season.idxmax()
        already_peaked = actual_peak < issue
        for model in models:
            prediction = fit_strategy_v3(history, len(future), model, protocol)
            metrics = score_forecast_v3(future, prediction)
            peak_date = prediction.idxmax()
            rows.append({
                "pathogen": pathogen, "season": season_label(start), "issue_date": issue,
                "model": model, "forecast_weeks": len(future), "actual_peak_week": actual_peak,
                "actual_peak_percent": float(season.max()), "predicted_peak_week": peak_date,
                "predicted_peak_percent": float(prediction.max()), "peak_already_passed": already_peaked,
                "season_peak_timing_error": np.nan if already_peaked else abs((peak_date - actual_peak).days) / 7,
                "season_peak_intensity_error": np.nan if already_peaked else abs(float(prediction.max() - season.max())),
                "remaining_window_mae": metrics["mae"],
                "fallback_used": bool(prediction.attrs.get("fallback_used", False)),
                "fallback_reason": prediction.attrs.get("fallback_reason", ""),
                "selected_parameters": prediction.attrs["selected_parameters"],
                "date_alignment": prediction.attrs["date_alignment"],
            })
    return pd.DataFrame(rows)


def _parse_source(content: bytes) -> pd.DataFrame:
    types = {name: "string" for metric in ("tests", "detections", "percent_pos")
             for name in (metric, f"{metric}_raw")}
    source = pd.read_csv(BytesIO(content), keep_default_na=False, dtype=types)
    source["mmwrweek_end"] = pd.to_datetime(source["mmwrweek_end"], utc=True, errors="raise")
    if "subtype" in source:
        source["subtype"] = source.subtype.mask(source.subtype.astype("string").str.strip().eq(""))
    return source


def read_source(snapshot: Path) -> pd.DataFrame:
    """Preserve CSV decimal text without fabricating legacy raw precision columns."""
    return _parse_source(snapshot.read_bytes())


def build_evaluation_v3(snapshot: Path, output: Path, project_root: Path) -> Path:
    """Build a new write-once study, never changing a reference or the dashboard."""
    snapshot, output, project_root = snapshot.resolve(), output.resolve(), project_root.resolve()
    validate_destination(output, snapshot.parent, project_root)
    snapshot_bytes = snapshot.read_bytes()
    source = _parse_source(snapshot_bytes)
    manifest_candidates = (snapshot.with_name(f"{snapshot.stem}_manifest.json"), snapshot.parent / "source_manifest.json")
    input_manifest = next((path for path in manifest_candidates if path.is_file()), None)
    input_manifest_bytes = input_manifest.read_bytes() if input_manifest else None
    audit = audit_positivity_consistency(source)
    inconsistent = audit.loc[audit.consistency_status.eq("inconsistent")]
    if not inconsistent.empty:
        raise ValueError(f"Source review required: {len(inconsistent)} count/positivity discrepancies; "
                         f"source rows {inconsistent.source_row.head().tolist()}. No evaluation was written.")
    if "level" not in source or not source.level.eq("National").all():
        raise ValueError("V3 currently accepts national NREVSS snapshots only.")
    series = prepare_national_series(source)
    protocol = EvaluationProtocol()
    source_bytes = {name: (project_root / name).read_bytes() for name in SOURCE_PATHS}
    packages = {name: version(name) for name in PACKAGES}
    scores, predictions, seasonal = [], [], []
    for pathogen in ("RSV", "HMPV"):
        print(f"V3 date-checked evaluation: {pathogen}...", flush=True)
        target = series.loc[series.pathogen.eq(pathogen)].set_index("mmwrweek_end").percent_pos.sort_index()
        scored, fitted = evaluate_short_horizons_v3(target, protocol)
        scored.insert(0, "pathogen", pathogen)
        fitted.insert(0, "pathogen", pathogen)
        scores.append(scored)
        predictions.append(fitted)
        seasonal.append(evaluate_seasonal_peaks_v3(target, pathogen, protocol))
    origins = pd.concat(scores, ignore_index=True)
    summary, by_season = summarize_origins(origins, protocol)
    artifacts = {
        "source_audit.csv": audit, "origins.csv": origins, "summary.csv": summary,
        "by_season.csv": by_season, "predictions.csv": pd.concat(predictions, ignore_index=True),
        "seasonal_peaks.csv": pd.concat(seasonal, ignore_index=True),
    }
    if (snapshot.read_bytes() != snapshot_bytes
            or (input_manifest and input_manifest.read_bytes() != input_manifest_bytes) or any(
        (project_root / name).read_bytes() != data for name, data in source_bytes.items()
    )):
        raise ValueError("Source data or implementation changed during evaluation; no results were written.")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    (output / "snapshot.csv").write_bytes(snapshot_bytes)
    if input_manifest_bytes is not None:
        (output / "source_manifest.json").write_bytes(input_manifest_bytes)
    for name, frame in artifacts.items():
        frame.to_csv(output / name, index=False, float_format="%.10g")
    for name, data in source_bytes.items():
        destination = output / "source_code" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
    (output / "README.md").write_bytes(source_bytes["docs/evaluation_v3.md"])
    (output / "requirements.txt").write_text(
        "\n".join(f"{name}=={value}" for name, value in packages.items()) + "\n", encoding="utf-8",
    )
    manifest = {
        "evaluation_version": 3, "generated_at_utc": datetime.now(UTC).isoformat(),
        "protocol": asdict(protocol), "models": list(MODELS),
        "source_reporting_through": series.mmwrweek_end.max().isoformat(),
        "snapshot_sha256": hashlib.sha256(snapshot_bytes).hexdigest(),
        "source_audit_status_counts": audit.consistency_status.value_counts().to_dict(),
        "python": platform.python_version(), "platform": platform.platform(), "packages": packages,
        "source_code_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in source_bytes.items()},
        "interpretation": "Post-hoc validation hardening of the v1 strategies on a revised snapshot; "
                          "not independent prospective validation or a replacement for frozen v1/v2 results.",
        "precision_policy": "Half of the last explicitly preserved raw decimal unit; legacy precision is unscored.",
        "date_policy": "Dated outputs must match expected weeks; only named undated legacy adapters receive dates.",
        "files_sha256": {str(path.relative_to(output)): hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in sorted(output.rglob("*")) if path.is_file()},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return output
