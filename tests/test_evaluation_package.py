import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "reports/evaluation"


def test_evaluation_files_match_frozen_manifest():
    manifest = json.loads((PACKAGE / "manifest.json").read_text())
    for filename, expected in manifest["files_sha256"].items():
        assert hashlib.sha256((PACKAGE / filename).read_bytes()).hexdigest() == expected
    for filename, expected in manifest["source_code_sha256"].items():
        assert hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() == expected


def test_packaged_results_are_paired_and_summary_matches_origin_errors():
    scores = pd.read_csv(PACKAGE / "origins.csv", parse_dates=["cutoff_week", "first_target_week"])
    summary = pd.read_csv(PACKAGE / "summary.csv")
    grouped = scores.groupby(["pathogen", "horizon", "model"])
    assert scores["first_target_week"].gt(scores["cutoff_week"]).all()
    for _, group in scores.groupby(["pathogen", "horizon"]):
        counts = group.groupby("cutoff_week")["model"].nunique()
        assert counts.eq(4).all()
    for row in summary.itertuples():
        actual = grouped.get_group((row.pathogen, row.horizon, row.model))
        assert row.origins == len(actual)
        assert np.isclose(row.mae, actual.mae.mean())
        assert row.fallbacks == actual.fallback_used.sum()


def test_dashboard_handles_target_and_protocol_changes():
    app = AppTest.from_file(ROOT / "app/app.py").run(timeout=30)
    assert not app.exception
    app.selectbox(key="forecast_target").select("HMPV").run()
    assert not app.exception
    app.radio(key="forecast_protocol").set_value("Seasonal peaks").run()
    assert not app.exception
    assert any("Incomplete seasons are excluded" in message.value for message in app.info)
