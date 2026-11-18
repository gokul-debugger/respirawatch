import io
import json

import pandas as pd
import pytest

from respirawatch.analysis import load_snapshot, prepare_national_series
from respirawatch.cdc_data import fetch_nrevss, normalize_nrevss_metrics, save_snapshot


@pytest.mark.parametrize("column", ["tests", "detections", "percent_pos"])
def test_source_states_are_preserved_without_guessing_legacy_missingness(column):
    frame = pd.DataFrame({column: ["*", ".", None, "", " 2 ", 0]})

    result = normalize_nrevss_metrics(frame)

    assert result[f"{column}_status"].tolist() == [
        "suppressed", "unavailable", "missing", "missing", "observed", "observed"
    ]
    assert result[column].iloc[:4].isna().all()
    assert result[column].iloc[4:].tolist() == [2.0, 0.0]
    assert result[f"{column}_raw"].iloc[0] == "*"
    assert result[f"{column}_raw"].iloc[4] == " 2 "
    assert list(frame.columns) == [column]
    pd.testing.assert_frame_equal(normalize_nrevss_metrics(result), result)


def test_undefined_positivity_does_not_erase_the_original_report():
    result = normalize_nrevss_metrics(pd.DataFrame({
        "tests": ["0", "*", ".", "100"],
        "detections": ["0", "*", ".", "0"],
        "percent_pos": ["0.00", "1.75", "2.00", "0.00"],
    }))

    assert pd.isna(result.percent_pos.iloc[0])
    assert result.percent_pos_status.tolist() == ["zero_tests", "observed", "observed", "observed"]
    assert result.percent_pos_raw.iloc[0] == "0.00"
    assert result.percent_pos.iloc[1:].tolist() == [1.75, 2.0, 0.0]


@pytest.mark.parametrize("column,value", [
    ("tests", "unknown"), ("tests", "-1"), ("tests", "1.5"),
    ("detections", "inf"), ("detections", "-inf"),
    ("percent_pos", "nan"), ("percent_pos", "101"), ("percent_pos", "-0.1"),
])
def test_unrecognized_or_invalid_metrics_fail_explicitly(column, value):
    with pytest.raises(ValueError, match=column):
        normalize_nrevss_metrics(pd.DataFrame({column: [value]}))


def test_detections_cannot_exceed_tests():
    with pytest.raises(ValueError, match="cannot exceed"):
        normalize_nrevss_metrics(pd.DataFrame({"tests": [0], "detections": [1]}))


def test_fetch_save_load_roundtrip_retains_markers_and_sars_rows(monkeypatch, tmp_path):
    payload = [
        {"mmwrweek_end": "2025-01-04", "level": "National", "pathogen": "HMPV",
         "subtype": "Combined Type", "tests": "*", "detections": "*", "percent_pos": "0.08"},
        {"mmwrweek_end": "2025-01-04", "level": "National", "pathogen": "RSV",
         "subtype": "Combined Type", "tests": ".", "detections": ".", "percent_pos": "."},
        {"mmwrweek_end": "2025-01-04", "level": "National", "pathogen": "SARS-COV-2",
         "tests": "0", "detections": "0", "percent_pos": "0.00"},
    ]
    monkeypatch.setattr("respirawatch.cdc_data.urlopen", lambda *a, **k: io.StringIO(json.dumps(payload)))

    fetched = fetch_nrevss()
    path, manifest_path = save_snapshot(fetched, tmp_path)
    loaded = load_snapshot(path)
    prepared = prepare_national_series(loaded)

    assert prepared.pathogen.tolist() == ["HMPV", "RSV", "SARS-COV-2"]
    assert prepared.tests_status.tolist() == ["suppressed", "unavailable", "observed"]
    assert prepared.percent_pos_status.tolist() == ["observed", "unavailable", "zero_tests"]
    assert prepared.percent_pos.iloc[0] == 0.08
    assert prepared.percent_pos.iloc[1:].isna().all()
    assert prepared.tests_raw.tolist() == ["*", ".", "0"]
    assert json.loads(manifest_path.read_text())["rows"] == 3
    pd.testing.assert_frame_equal(normalize_nrevss_metrics(loaded), loaded)


def test_load_legacy_snapshot_labels_lost_markers_as_missing(tmp_path):
    path = tmp_path / "legacy.csv"
    pd.DataFrame({"mmwrweek_end": ["2025-01-04"], "tests": [None], "detections": [None],
                  "percent_pos": [0.08], "subtype": [None]}).to_csv(path, index=False)

    result = load_snapshot(path)

    assert result.tests_status.item() == "missing"
    assert result.percent_pos.item() == 0.08
    assert result.subtype.isna().all()


def test_numeric_only_raw_values_retain_source_precision_on_reload(tmp_path):
    source = pd.DataFrame({"mmwrweek_end": ["2025-01-04"], "tests": ["00100"],
                           "detections": ["00002"], "percent_pos": ["2.00"]})
    path, _ = save_snapshot(normalize_nrevss_metrics(source), tmp_path)

    result = load_snapshot(path)

    assert result.tests_raw.item() == "00100"
    assert result.detections_raw.item() == "00002"
    assert result.percent_pos_raw.item() == "2.00"
    assert result.tests.item() == 100.0
    assert result.percent_pos.item() == 2.0


def test_fetch_all_null_subtypes_keeps_the_sars_series(monkeypatch):
    payload = [{"mmwrweek_end": "2025-01-04", "level": "National", "pathogen": "SARS-COV-2",
                "tests": "100", "detections": "5", "percent_pos": "5.00"}]
    monkeypatch.setattr("respirawatch.cdc_data.urlopen", lambda *a, **k: io.StringIO(json.dumps(payload)))

    result = prepare_national_series(fetch_nrevss())

    assert result.pathogen.tolist() == ["SARS-COV-2"]
    assert result.percent_pos.item() == 5.0
