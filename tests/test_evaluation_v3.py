import hashlib
import json
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import respirawatch.evaluation as legacy
import respirawatch.evaluation_v3 as evaluation
from respirawatch.evaluation import EvaluationProtocol
from respirawatch.forecasting import persistence_forecast


ROOT = Path(__file__).resolve().parents[1]


def weekly_values(periods=210):
    index = pd.date_range("2019-07-06", periods=periods, freq="W-SAT", tz="UTC")
    return pd.Series(5 + 2 * np.sin(np.arange(periods) * 2 * np.pi / 52), index=index)


def fake_strategy(history, horizon, model, protocol):
    expected = evaluation.forecast_dates(history, horizon)
    result = evaluation.align_prediction(persistence_forecast(history, horizon), expected, allow_positional=True)
    result.attrs.update(selected_parameters="{}", inner_mae=np.nan, inner_fallbacks=0,
                        fallback_used=False, fallback_reason="")
    return result


def test_shifted_forecast_with_identical_values_is_not_allowed_a_perfect_score():
    actual = weekly_values(3)
    prediction = pd.Series(actual.to_numpy(), index=actual.index + timedelta(weeks=1))
    assert legacy.score_forecast(actual, prediction)["mae"] == 0
    with pytest.raises(ValueError, match="dates must match"):
        evaluation.score_forecast_v3(actual, prediction)
    with pytest.raises(ValueError, match="expected target"):
        evaluation.align_prediction(prediction, actual.index)


@pytest.mark.parametrize("fault", ["reverse", "duplicate", "gap", "extra", "naive", "weekday", "time", "nat"])
def test_invalid_prediction_calendars_are_rejected(fault):
    actual = weekly_values(4)
    prediction = actual.copy()
    if fault == "reverse":
        prediction = prediction.iloc[::-1]
    elif fault == "duplicate":
        prediction.index = pd.DatetimeIndex([actual.index[0], *actual.index[:3]])
    elif fault == "gap":
        prediction = prediction.drop(prediction.index[1])
    elif fault == "extra":
        prediction = pd.concat([prediction, pd.Series([1.], index=[actual.index[-1] + timedelta(weeks=1)])])
    elif fault == "naive":
        prediction.index = prediction.index.tz_localize(None)
    elif fault == "weekday":
        prediction.index += timedelta(days=1)
    elif fault == "time":
        prediction.index += timedelta(hours=1)
    else:
        prediction.index = pd.DatetimeIndex([*actual.index[:3], pd.NaT])
    with pytest.raises(ValueError):
        evaluation.align_prediction(prediction, actual.index)
    with pytest.raises(ValueError):
        evaluation.score_forecast_v3(actual, prediction)


def test_equivalent_timezones_are_aligned_without_mutating_input_or_attributes():
    actual = weekly_values(3)
    prediction = actual.copy()
    prediction.index = prediction.index.tz_convert("Asia/Kolkata")
    prediction.attrs["fallback_reason"] = "example"
    before = prediction.copy(deep=True)
    result = evaluation.align_prediction(prediction, actual.index)
    assert result.index.equals(actual.index)
    assert evaluation.score_forecast_v3(actual, prediction)["mae"] == 0
    assert result.attrs == {"fallback_reason": "example", "date_alignment": "verified_datetime", "clipped_values": 0}
    pd.testing.assert_series_equal(prediction, before)


def test_only_declared_zero_based_positional_outputs_get_target_dates_and_clipping():
    expected = weekly_values(3).index
    prediction = pd.Series([-1., 5., 101.])
    prediction.attrs.update(fallback_used=True, fallback_reason="optimizer_unsuccessful")
    result = evaluation.align_prediction(prediction, expected, allow_positional=True)
    assert result.tolist() == [0, 5, 100]
    assert result.index.equals(expected)
    assert result.attrs["clipped_values"] == 2
    assert result.attrs["date_alignment"] == "declared_positional"
    assert result.attrs["fallback_used"] and result.attrs["fallback_reason"] == "optimizer_unsuccessful"
    assert prediction.tolist() == [-1, 5, 101]
    for invalid in (prediction, prediction.set_axis(["a", "b", "c"]), prediction.set_axis(pd.RangeIndex(1, 4))):
        with pytest.raises(ValueError, match="positional"):
            evaluation.align_prediction(invalid, expected)
    with pytest.raises(ValueError, match="positional"):
        evaluation.align_prediction(prediction.set_axis(["a", "b", "c"]), expected, allow_positional=True)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_outputs_are_never_clipped_into_valid_predictions(value):
    with pytest.raises(ValueError, match="finite"):
        evaluation.align_prediction(pd.Series([value] * 3), weekly_values(3).index, allow_positional=True)


@pytest.mark.parametrize("horizon", [0, -1, True, 1.5])
def test_invalid_horizons_are_rejected(horizon):
    with pytest.raises(ValueError, match="positive integer"):
        evaluation.forecast_dates(weekly_values(), horizon)


def test_forecast_calendar_starts_after_history_and_crosses_year_boundary():
    history = weekly_values(3)
    history.index = pd.date_range("2025-12-13", periods=3, freq="W-SAT", tz="UTC")
    assert evaluation.forecast_dates(history, 2).tolist() == list(pd.to_datetime(["2026-01-03", "2026-01-10"], utc=True))


@pytest.mark.parametrize("model", legacy.MODELS)
def test_v3_keeps_v1_point_values_tuning_choices_and_fallback_metadata(monkeypatch, model):
    history = weekly_values()

    def smoothing(training, horizon, **parameters):
        result = persistence_forecast(training, horizon)
        result.attrs.update(fallback_used=True, fallback_reason="fixture_fallback")
        return result

    def prophet(training, horizon, **parameters):
        result = persistence_forecast(training, horizon)
        result.index = evaluation.forecast_dates(training, horizon).tz_localize(None)
        return result

    for module in (legacy, evaluation):
        monkeypatch.setattr(module, "exponential_smoothing_forecast", smoothing)
        monkeypatch.setattr(module, "prophet_forecast", prophet)
    original = legacy.fit_strategy(history, 12, model, EvaluationProtocol())
    checked = evaluation.fit_strategy_v3(history, 12, model)
    np.testing.assert_array_equal(checked.to_numpy(), original.to_numpy())
    assert checked.index.equals(evaluation.forecast_dates(history, 12))
    assert checked.attrs["selected_parameters"] == original.attrs["selected_parameters"]
    assert checked.attrs["inner_fallbacks"] == original.attrs["inner_fallbacks"]
    if model == "Tuned Holt-Winters":
        assert checked.attrs["fallback_used"]
        assert checked.attrs["fallback_reason"] == "fixture_fallback"
        assert checked.attrs["inner_fallbacks"] == 2
    if model == "Tuned Prophet":
        assert checked.attrs["date_alignment"] == "verified_utc_naive_prophet"


@pytest.mark.parametrize("stage", ["inner", "final"])
def test_prophet_date_shifts_fail_in_tuning_and_final_fits(monkeypatch, stage):
    history = weekly_values(156)
    seen = []

    def prophet(training, horizon, **parameters):
        seen.append(len(training))
        index = evaluation.forecast_dates(training, horizon).tz_localize(None)
        if (stage == "inner" and len(training) < len(history)) or (stage == "final" and len(training) == len(history)):
            index += timedelta(weeks=1)
        return pd.Series([1.] * horizon, index=index)

    monkeypatch.setattr(evaluation, "prophet_forecast", prophet)
    with pytest.raises(ValueError, match="expected target"):
        evaluation.fit_strategy_v3(history, 12, "Tuned Prophet")
    assert len(seen) == (1 if stage == "inner" else 5)


def test_prophet_positional_output_is_not_silently_given_dates(monkeypatch):
    monkeypatch.setattr(evaluation, "prophet_forecast", lambda history, horizon, **kw: pd.Series([1.] * horizon))
    with pytest.raises(ValueError, match="positional"):
        evaluation.fit_strategy_v3(weekly_values(), 12, "Tuned Prophet")


def test_all_horizons_have_matched_origins_and_no_future_training_values(monkeypatch):
    seen = []

    def spy(history, horizon, model, protocol):
        seen.append(history.index[-1])
        return fake_strategy(history, horizon, model, protocol)

    monkeypatch.setattr(evaluation, "fit_strategy_v3", spy)
    scores, predictions = evaluation.evaluate_short_horizons_v3(weekly_values())
    origins = [set(group.cutoff_week) for _, group in scores.groupby("horizon")]
    assert origins[0] == origins[1] == origins[2]
    assert len(seen) == scores.cutoff_week.nunique() * 4
    assert predictions.target_week.gt(predictions.cutoff_week).all()
    assert set(predictions.date_alignment) == {"declared_positional"}


@pytest.mark.parametrize("kind", ["short", "seasonal"])
def test_evaluator_boundaries_reject_a_custom_fitter_with_shifted_dates(monkeypatch, kind):
    def shifted(*args):
        result = fake_strategy(*args)
        result.index += timedelta(weeks=1)
        return result

    monkeypatch.setattr(evaluation, "fit_strategy_v3", shifted)
    with pytest.raises(ValueError, match="dates must match"):
        if kind == "short":
            evaluation.evaluate_short_horizons_v3(weekly_values())
        else:
            evaluation.evaluate_seasonal_peaks_v3(weekly_values(380), "RSV")


def test_seasonal_and_short_baselines_match_v1_metrics_and_issue_dates():
    target = weekly_values(380)
    target.loc["2023-07-08"] = 90
    models = ("Persistence", "Seasonal naive")
    old, _ = legacy.evaluate_short_horizons(target, models=models)
    new, _ = evaluation.evaluate_short_horizons_v3(target, models=models)
    pd.testing.assert_frame_equal(new[old.columns], old)
    old_seasons = legacy.evaluate_seasonal_peaks(target, "RSV", models=models)
    new_seasons = evaluation.evaluate_seasonal_peaks_v3(target, "RSV", models=models)
    pd.testing.assert_frame_equal(new_seasons[old_seasons.columns], old_seasons)
    assert new_seasons.season.nunique() == 4
    early = new_seasons.loc[new_seasons.season.eq("2023/24")]
    assert early.peak_already_passed.all()
    assert early.season_peak_timing_error.isna().all()


def test_empty_outer_schedule_fails_instead_of_writing_empty_results():
    with pytest.raises(ValueError, match="Insufficient complete"):
        evaluation.evaluate_short_horizons_v3(weekly_values(100))


@pytest.fixture
def source_snapshot(tmp_path):
    directory = tmp_path / "input"
    directory.mkdir()
    path = directory / "national_weekly_series.csv"
    path.write_bytes((ROOT / "data/app/national_weekly_series.csv").read_bytes())
    path.with_name("national_weekly_series_manifest.json").write_bytes(
        (ROOT / "data/app/national_weekly_series_manifest.json").read_bytes()
    )
    return path


def test_write_once_v3_archives_input_and_source_hashes_without_touching_existing_files(monkeypatch, tmp_path, source_snapshot):
    monkeypatch.setattr(evaluation, "fit_strategy_v3", fake_strategy)
    before = {path: path.read_bytes() for path in source_snapshot.parent.iterdir()}
    output = tmp_path / "v3"

    evaluation.build_evaluation_v3(source_snapshot, output, ROOT)

    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["evaluation_version"] == 3
    assert manifest["protocol"] == {**asdict(EvaluationProtocol()), "horizons": [4, 8, 12]}
    assert manifest["models"] == list(legacy.MODELS)
    assert (output / "snapshot.csv").read_bytes() == before[source_snapshot]
    assert (output / "source_manifest.json").read_bytes() == before[source_snapshot.with_name("national_weekly_series_manifest.json")]
    for name, digest in manifest["files_sha256"].items():
        assert hashlib.sha256((output / name).read_bytes()).hexdigest() == digest
    for name, digest in manifest["source_code_sha256"].items():
        assert hashlib.sha256((output / "source_code" / name).read_bytes()).hexdigest() == digest
    result = subprocess.run(
        [sys.executable, "-B", str(output / "source_code/scripts/evaluate_forecasts_v3.py"),
         "--snapshot", str(output / "snapshot.csv"), "--audit-only"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    assert "consistent" in result.stdout
    assert sum(manifest["source_audit_status_counts"].values()) == len(evaluation.read_source(source_snapshot))
    assert before == {path: path.read_bytes() for path in source_snapshot.parent.iterdir()}
    with pytest.raises(FileExistsError):
        evaluation.build_evaluation_v3(source_snapshot, output, ROOT)


@pytest.mark.parametrize("relative", ["paper/v3", "notebooks/v3", "data/v3", "reports/evaluation/v3", "reports/evaluation_v2/v3"])
def test_protected_destinations_are_rejected_before_fitting(relative):
    with pytest.raises(ValueError, match="separate"):
        evaluation.build_evaluation_v3(ROOT / "data/app/national_weekly_series.csv", ROOT / relative, ROOT)


def test_discrepancy_blocks_fitting_and_creates_no_output(monkeypatch, tmp_path, source_snapshot):
    source = evaluation.read_source(source_snapshot)
    source.loc[source.index[0], "percent_pos_raw"] = "80.00"
    source.to_csv(source_snapshot, index=False)
    monkeypatch.setattr(evaluation, "fit_strategy_v3", lambda *args: pytest.fail("Must reject before fitting"))
    with pytest.raises(ValueError, match="Source review required"):
        evaluation.build_evaluation_v3(source_snapshot, tmp_path / "never-created", ROOT)
    assert not (tmp_path / "never-created").exists()


def test_unexpected_fit_failure_does_not_create_an_evaluation(monkeypatch, tmp_path, source_snapshot):
    def fail(*args):
        raise RuntimeError("unexpected fit failure")

    monkeypatch.setattr(evaluation, "fit_strategy_v3", fail)
    with pytest.raises(RuntimeError, match="unexpected fit"):
        evaluation.build_evaluation_v3(source_snapshot, tmp_path / "never-created", ROOT)
    assert not (tmp_path / "never-created").exists()


def test_non_national_source_is_refused_before_fitting(monkeypatch, tmp_path, source_snapshot):
    source = evaluation.read_source(source_snapshot)
    source["level"] = "Regional"
    source.to_csv(source_snapshot, index=False)
    monkeypatch.setattr(evaluation, "fit_strategy_v3", lambda *args: pytest.fail("Must reject before fitting"))
    with pytest.raises(ValueError, match="national"):
        evaluation.build_evaluation_v3(source_snapshot, tmp_path / "never-created", ROOT)
    assert not (tmp_path / "never-created").exists()


def test_source_revision_during_fitting_prevents_package_creation(monkeypatch, tmp_path, source_snapshot):
    changed = False

    def revise(*args):
        nonlocal changed
        if not changed:
            source_snapshot.write_bytes(source_snapshot.read_bytes() + b"\n")
            changed = True
        return fake_strategy(*args)

    monkeypatch.setattr(evaluation, "fit_strategy_v3", revise)
    with pytest.raises(ValueError, match="changed during evaluation"):
        evaluation.build_evaluation_v3(source_snapshot, tmp_path / "never-created", ROOT)
    assert not (tmp_path / "never-created").exists()


def test_audit_only_cli_does_not_generate_a_study(tmp_path, source_snapshot):
    output = tmp_path / "not-written"
    result = subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts/evaluate_forecasts_v3.py"), "--snapshot", str(source_snapshot),
         "--output-dir", str(output), "--audit-only"], cwd=ROOT, capture_output=True, text=True, check=True,
    )
    assert "consistent" in result.stdout and "unscored_zero_tests" in result.stdout
    assert not output.exists()
