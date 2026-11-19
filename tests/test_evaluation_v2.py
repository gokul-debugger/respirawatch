from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest

from respirawatch.evaluation import EvaluationProtocol
import respirawatch.evaluation_v2 as evaluation
from respirawatch.holt_winters_v2 import MODEL, OptimizerBudget


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "reports/evaluation"


@pytest.fixture
def recorded_environment(monkeypatch):
    manifest = json.loads((REFERENCE / "manifest.json").read_text())
    monkeypatch.setattr(evaluation.platform, "python_version", lambda: manifest["python"])
    monkeypatch.setattr(evaluation, "version", lambda name: manifest["packages"][name])


def fake_strategy(training, horizon, protocol, *, budget):
    assert protocol == EvaluationProtocol()
    assert budget == OptimizerBudget()
    result = pd.Series(np.repeat(training.iloc[-1], horizon), dtype=float)
    result.attrs.update(
        fallback_used=False, fallback_reason="", selected_parameters='{"damped_trend": false}',
        inner_mae=1.0, inner_fallbacks=0,
        diagnostics=[{"stage": "final", "fold": None, "last_training_week": training.index[-1].isoformat(),
                      "fallback_used": False, "optimizer_success": True}],
    )
    return result


def test_matched_evaluation_uses_only_history_and_retains_reference_schedule(monkeypatch, recorded_environment):
    manifest, reference = evaluation.load_reference(REFERENCE, ROOT)
    calls = []

    def spy(training, horizon, protocol, *, budget):
        calls.append((training.index[-1], len(training), horizon))
        return fake_strategy(training, horizon, protocol, budget=budget)

    monkeypatch.setattr(evaluation, "fit_strategy_v2", spy)
    scores, predictions, seasonal, diagnostics = evaluation.evaluate_v2(reference, EvaluationProtocol(), OptimizerBudget())

    assert len(calls) == 42
    assert len(scores) == 102
    assert len(predictions) == 408
    assert len(seasonal) == 8
    assert len(diagnostics) == 42
    assert predictions.target_week.gt(predictions.cutoff_week).all()
    old = reference["origins"].loc[lambda f: f.model.eq("Tuned Holt-Winters")]
    keys = ["pathogen", "horizon", "cutoff_week"]
    pd.testing.assert_frame_equal(scores[keys].reset_index(drop=True), old[keys].reset_index(drop=True))
    assert seasonal.predicted_peak_week.ge(seasonal.issue_date).all()
    assert set(scores.model) == {MODEL}


def test_write_once_package_is_self_contained_and_reference_is_unchanged(monkeypatch, tmp_path, recorded_environment):
    monkeypatch.setattr(evaluation, "fit_strategy_v2", fake_strategy)
    before = {path: path.read_bytes() for path in REFERENCE.iterdir() if path.is_file()}
    output = tmp_path / "new-study"

    evaluation.build_evaluation_v2(REFERENCE, output, ROOT)

    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["evaluation_version"] == 2
    assert manifest["optimizer"] == {"method": "L-BFGS-B", "maxfun": 100000, "maxiter": 4000}
    for name, expected in manifest["files_sha256"].items():
        assert evaluation.digest(output / name) == expected
    for name, expected in manifest["source_code_sha256"].items():
        assert evaluation.digest(output / "source_code" / name) == expected
    assert before == {path: path.read_bytes() for path in REFERENCE.iterdir() if path.is_file()}
    assert evaluation.digest(output / "reference/manifest.json") == evaluation.digest(REFERENCE / "manifest.json")
    assert len(pd.read_csv(output / "origins.csv")) == 510
    with pytest.raises(FileExistsError):
        evaluation.build_evaluation_v2(REFERENCE, output, ROOT)


@pytest.mark.parametrize("relative", ["paper/v2", "notebooks/v2", "data/v2", "reports/evaluation/v2", "paper"])
def test_protected_destinations_are_rejected_before_fitting(relative):
    with pytest.raises(ValueError, match="separate"):
        evaluation.validate_destination(ROOT / relative, REFERENCE, ROOT)


def test_existing_destination_is_rejected_without_modifying_it(tmp_path):
    output = tmp_path / "existing"
    output.mkdir()
    sentinel = output / "keep.txt"
    sentinel.write_text("keep this")
    with pytest.raises(FileExistsError):
        evaluation.validate_destination(output, REFERENCE, ROOT)
    assert sentinel.read_text() == "keep this"


def test_archived_runner_also_protects_the_checkout_paper_and_existing_study(tmp_path):
    root = tmp_path / "checkout"
    archive = root / "reports/old-study/source_code"
    archive.mkdir(parents=True)
    (root / "pyproject.toml").write_text("")
    (archive.parent / "manifest.json").write_text("{}")
    reference = archive.parent / "reference"
    for output in (root / "paper/new-study", archive.parent / "nested-study"):
        with pytest.raises(ValueError, match="separate"):
            evaluation.validate_destination(output, reference, archive)


def test_reference_environment_mismatch_is_explicit(monkeypatch, recorded_environment):
    monkeypatch.setattr(evaluation, "version", lambda name: "different")
    with pytest.raises(ValueError, match="isolate the optimizer"):
        evaluation.load_reference(REFERENCE, ROOT)


def test_unexpected_fit_failure_creates_no_evaluation_directory(monkeypatch, tmp_path, recorded_environment):
    def fail(*args, **kwargs):
        raise RuntimeError("unexpected failure")

    monkeypatch.setattr(evaluation, "fit_strategy_v2", fail)
    output = tmp_path / "never-created"
    with pytest.raises(RuntimeError, match="unexpected failure"):
        evaluation.build_evaluation_v2(REFERENCE, output, ROOT)
    assert not output.exists()


def test_paired_comparisons_reject_different_or_duplicate_cutoffs(recorded_environment):
    _, reference = evaluation.load_reference(REFERENCE, ROOT)
    old = reference["origins"].loc[lambda f: f.model.eq("Tuned Holt-Winters")].copy()
    new = old.copy()
    new["model"] = MODEL
    matching = pd.concat([old, new], ignore_index=True)
    comparison = evaluation.paired_comparison(matching, EvaluationProtocol())
    assert comparison.mae_difference_v2_minus_v1.eq(0).all()
    assert comparison.difference_interval_low.eq(0).all()
    assert comparison.difference_interval_high.eq(0).all()
    with pytest.raises(ValueError, match="identical unique cutoffs"):
        evaluation.paired_comparison(pd.concat([old, new.iloc[1:]], ignore_index=True), EvaluationProtocol())
