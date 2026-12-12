import ast
import hashlib
import json
from pathlib import Path
import shutil

import pandas as pd
import pytest

import respirawatch.evaluation as evaluation


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/03_forecast_backtesting.ipynb"
PACKAGE = ROOT / "reports/evaluation"
LEGACY_OUTPUT_SHA256 = "3622f935b7a9d048bd71c577dca647c39c5b0dc4777c6ff88c3854c79be313a0"


def run_notebook(monkeypatch, *, recompute=False, overrides=None):
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    namespace = {"__name__": "__notebook_test__"}
    displayed = []
    monkeypatch.syspath_prepend(str(ROOT / "src"))
    monkeypatch.setattr("IPython.display.display", lambda *values: displayed.extend(values))
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code" or "skip-execution" in cell["metadata"].get("tags", []):
            continue
        if cell["id"] == "recompute-in-memory":
            namespace["RUN_RECOMPUTATION"] = recompute
            namespace.update(overrides or {})
        exec(compile("".join(cell["source"]), f"{NOTEBOOK}:{cell['id']}", "exec"), namespace)
    return namespace, displayed


@pytest.fixture
def copied_study(tmp_path):
    root = tmp_path / "checkout"
    (root / "notebooks").mkdir(parents=True)
    shutil.copyfile(ROOT / "pyproject.toml", root / "pyproject.toml")
    shutil.copytree(PACKAGE, root / "reports/evaluation")
    manifest = json.loads((PACKAGE / "manifest.json").read_text())
    for relative in manifest["source_code_sha256"]:
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, destination)
    return root


def fail_if_called(*args, **kwargs):
    raise AssertionError("Default notebook execution must not fit models or fetch live data.")


@pytest.mark.parametrize("directory", [ROOT, ROOT / "notebooks"])
def test_default_execution_displays_the_verified_frozen_study(monkeypatch, directory):
    monkeypatch.chdir(directory)
    monkeypatch.setattr(evaluation, "evaluate_short_horizons", fail_if_called)
    monkeypatch.setattr(evaluation, "evaluate_seasonal_peaks", fail_if_called)
    monkeypatch.setattr("respirawatch.cdc_data.fetch_nrevss", fail_if_called)

    namespace, displayed = run_notebook(monkeypatch)

    assert namespace["PROJECT_ROOT"] == ROOT
    assert namespace["RUN_RECOMPUTATION"] is False
    assert "recomputed_origins" not in namespace
    assert namespace["protocol"].min_train_weeks == 156
    assert namespace["protocol"].horizons == (4, 8, 12)
    assert namespace["protocol"].step_weeks == 13
    assert namespace["protocol"].tuning_folds == 2
    assert namespace["protocol"].tuning_horizon == 12
    assert set(namespace["summary"].model) == set(evaluation.MODELS)
    pd.testing.assert_frame_equal(namespace["summary"], pd.read_csv(PACKAGE / "summary.csv"))
    assert len(namespace["predictions"]) == 1632
    assert namespace["seasonal_peaks"].groupby("pathogen").season.nunique().to_dict() == {"HMPV": 4, "RSV": 4}
    assert len(displayed) == 8


@pytest.mark.parametrize("filename", ["snapshot.csv", "origins.csv"])
def test_notebook_rejects_a_changed_frozen_artifact(monkeypatch, copied_study, filename):
    path = copied_study / "reports/evaluation" / filename
    path.write_bytes(path.read_bytes() + b"\n")
    monkeypatch.chdir(copied_study)

    with pytest.raises(ValueError, match=filename):
        run_notebook(monkeypatch)


@pytest.mark.parametrize("override", [{"source_matches": {"forecasting.py": False}}, {"environment_matches": False}])
def test_recomputation_is_blocked_for_source_or_environment_mismatches(monkeypatch, override):
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(evaluation, "evaluate_short_horizons", fail_if_called)
    with pytest.raises(RuntimeError, match="recorded environment"):
        run_notebook(monkeypatch, recompute=True, overrides=override)


def test_opt_in_uses_canonical_functions_and_never_writes_results(monkeypatch, copied_study):
    """Check recomputation wiring with saved outputs standing in for costly fits."""
    monkeypatch.chdir(copied_study)
    saved = pd.read_csv(PACKAGE / "snapshot.csv")
    saved["mmwrweek_end"] = pd.to_datetime(saved.mmwrweek_end, utc=True)
    calls = []
    targets = ("RSV", "HMPV")

    def short_horizons(target, protocol, *, models):
        pathogen = targets[len(calls) // 2]
        expected = saved.loc[saved.pathogen.eq(pathogen)].set_index("mmwrweek_end").percent_pos
        pd.testing.assert_series_equal(target, expected)
        assert protocol == evaluation.EvaluationProtocol()
        assert models == evaluation.MODELS
        calls.append(("short", pathogen))
        scores = pd.read_csv(PACKAGE / "origins.csv", parse_dates=["cutoff_week", "first_target_week"])
        predictions = pd.read_csv(PACKAGE / "predictions.csv", parse_dates=["cutoff_week", "target_week"])
        return (scores.loc[scores.pathogen.eq(pathogen)].drop(columns="pathogen").copy(),
                predictions.loc[predictions.pathogen.eq(pathogen)].drop(columns="pathogen").copy())

    def seasonal_peaks(target, pathogen, protocol, *, models):
        expected = saved.loc[saved.pathogen.eq(pathogen)].set_index("mmwrweek_end").percent_pos
        pd.testing.assert_series_equal(target, expected)
        assert protocol == evaluation.EvaluationProtocol()
        assert models == evaluation.MODELS
        calls.append(("seasonal", pathogen))
        frame = pd.read_csv(PACKAGE / "seasonal_peaks.csv")
        return frame.loc[frame.pathogen.eq(pathogen)].copy()

    monkeypatch.setattr(evaluation, "evaluate_short_horizons", short_horizons)
    monkeypatch.setattr(evaluation, "evaluate_seasonal_peaks", seasonal_peaks)
    before = {path: path.read_bytes() for path in copied_study.rglob("*") if path.is_file()}

    namespace, _ = run_notebook(monkeypatch, recompute=True, overrides={"environment_matches": True})

    assert calls == [("short", "RSV"), ("seasonal", "RSV"), ("short", "HMPV"), ("seasonal", "HMPV")]
    keys = ["pathogen", "horizon", "model"]
    actual = namespace["recomputed_summary"].sort_values(keys).reset_index(drop=True)
    expected = pd.read_csv(PACKAGE / "summary.csv").sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(actual, expected, rtol=1e-8, atol=1e-8)
    assert before == {path: path.read_bytes() for path in copied_study.rglob("*") if path.is_file()}


def test_legacy_outputs_are_preserved_but_the_old_experiment_cannot_run():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    legacy = next(cell for cell in notebook["cells"] if cell["id"] == "79f3fdb2")

    assert {"skip-execution", "legacy-output"}.issubset(legacy["metadata"]["tags"])
    assert len(legacy["outputs"]) == 87
    assert hashlib.sha256(json.dumps(legacy["outputs"], sort_keys=True).encode()).hexdigest() == LEGACY_OUTPUT_SHA256
    assert ast.parse("".join(legacy["source"])).body == []
    assert legacy["execution_count"] == 2
