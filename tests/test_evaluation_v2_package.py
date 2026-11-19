import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from respirawatch.evaluation_v2 import digest
from respirawatch.holt_winters_v2 import MODEL


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "reports/evaluation_v2"
REFERENCE = ROOT / "reports/evaluation"


def test_frozen_v2_files_archived_sources_and_reference_copies_match_their_hashes():
    manifest = json.loads((PACKAGE / "manifest.json").read_text())
    assert manifest["snapshot_sha256"] == digest(REFERENCE / "snapshot.csv")
    assert manifest["reference_manifest_sha256"] == digest(REFERENCE / "manifest.json")
    for name, expected in manifest["files_sha256"].items():
        assert digest(PACKAGE / name) == expected
    for name, expected in manifest["source_code_sha256"].items():
        assert digest(PACKAGE / "source_code" / name) == expected
    reference_manifest = json.loads((REFERENCE / "manifest.json").read_text())
    for name, expected in reference_manifest["files_sha256"].items():
        assert digest(PACKAGE / "reference" / name) == expected


def test_all_original_strategy_rows_are_reused_without_numerical_changes():
    for filename, keys in (
        ("origins.csv", ["pathogen", "model", "cutoff_week", "horizon"]),
        ("predictions.csv", ["pathogen", "model", "cutoff_week", "lead_week"]),
        ("seasonal_peaks.csv", ["pathogen", "model", "season"]),
    ):
        reference = pd.read_csv(REFERENCE / filename).sort_values(keys).reset_index(drop=True)
        current = pd.read_csv(PACKAGE / filename)
        current = current.loc[current.model.ne(MODEL), reference.columns].sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(current, reference, rtol=1e-9, atol=1e-9)


def test_new_forecast_scores_match_the_saved_values_and_frozen_targets():
    predictions = pd.read_csv(PACKAGE / "predictions.csv", parse_dates=["cutoff_week", "target_week"])
    predictions = predictions.loc[predictions.model.eq(MODEL)]
    scores = pd.read_csv(PACKAGE / "origins.csv", parse_dates=["cutoff_week"])
    scores = scores.loc[scores.model.eq(MODEL)]
    snapshot = pd.read_csv(PACKAGE / "snapshot.csv", parse_dates=["mmwrweek_end"])
    assert len(predictions) == 408 and len(scores) == 102
    for (pathogen, cutoff), group in predictions.groupby(["pathogen", "cutoff_week"]):
        group = group.sort_values("lead_week")
        target = snapshot.loc[snapshot.pathogen.eq(pathogen)].set_index("mmwrweek_end").percent_pos
        np.testing.assert_allclose(group.actual, target.reindex(group.target_week))
        assert group.target_week.gt(cutoff).all()
        assert np.isfinite(group.prediction).all() and group.prediction.between(0, 100).all()
        for horizon in (4, 8, 12):
            actual = group.actual.iloc[:horizon].to_numpy()
            predicted = group.prediction.iloc[:horizon].to_numpy()
            row = scores.loc[scores.pathogen.eq(pathogen) & scores.cutoff_week.eq(cutoff) & scores.horizon.eq(horizon)].iloc[0]
            expected = [np.abs(actual - predicted).mean(), np.sqrt(((actual - predicted) ** 2).mean()),
                        abs(actual.argmax() - predicted.argmax()), abs(actual.max() - predicted.max())]
            np.testing.assert_allclose(row[["mae", "rmse", "peak_week_error", "peak_intensity_error"]].astype(float),
                                       expected, rtol=1e-8, atol=1e-8)


def test_every_new_fit_has_diagnostics_and_final_fallback_counts_agree():
    diagnostics = pd.read_csv(PACKAGE / "fit_diagnostics.csv")
    scores = pd.read_csv(PACKAGE / "origins.csv")
    assert len(diagnostics) == 210
    assert diagnostics.maxfun.eq(100000).all() and diagnostics.maxiter.eq(4000).all()
    assert diagnostics.method.eq("L-BFGS-B").all()
    for _, group in diagnostics.groupby(["pathogen", "protocol", "cutoff_week", "season"], dropna=False):
        assert group.stage.value_counts().to_dict() == {"inner": 4, "final": 1}
    for pathogen in ("RSV", "HMPV"):
        final = diagnostics.loc[diagnostics.pathogen.eq(pathogen) & diagnostics.protocol.eq("short_horizons")
                                & diagnostics.stage.eq("final")]
        scored = scores.loc[scores.pathogen.eq(pathogen) & scores.model.eq(MODEL) & scores.horizon.eq(12)]
        assert len(final) == len(scored) == 17
        assert final.fallback_used.sum() == scored.fallback_used.sum()
    assert diagnostics.loc[~diagnostics.fallback_used, "optimizer_success"].all()
    assert (diagnostics.clipped_values >= 0).all()
    assert (diagnostics.clipped_values <= diagnostics.horizon).all()


def test_archived_runner_imports_successfully_without_running_or_replacing_a_study():
    result = subprocess.run(
        [sys.executable, "-B", str(PACKAGE / "source_code/scripts/evaluate_forecasts_v2.py"), "--help"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    assert "--reference-dir" in result.stdout and "--output-dir" in result.stdout
