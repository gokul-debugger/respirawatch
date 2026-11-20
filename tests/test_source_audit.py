from pathlib import Path

import pandas as pd
import pytest

from respirawatch.evaluation_v3 import read_source
from respirawatch.source_audit import audit_positivity_consistency


def source_row(tests="100", detections="5", positivity="5.00"):
    return pd.DataFrame({"tests": [tests], "detections": [detections], "percent_pos": [positivity],
                         "percent_pos_raw": [positivity]})


@pytest.mark.parametrize("tests,detections,published,status,tolerance", [
    ("100", "5", "5.00", "consistent", .005),
    ("100", "5", "80.0", "inconsistent", .05),
    ("3", "1", "33.33", "consistent", .005),
    ("3", "1", "33.34", "inconsistent", .005),
    ("20000", "2469", "12.34", "consistent", .005),
    ("20000", "2469", "12.35", "consistent", .005),
    ("10000", "1249", "12", "consistent", .5),
    ("10000", "1251", "12", "inconsistent", .5),
    ("10000", "29", "0.29", "consistent", .005),
    ("100", "0", "0.00", "consistent", .005),
    ("100", "100", "100.00", "consistent", .005),
])
def test_count_ratio_and_source_precision(tests, detections, published, status, tolerance):
    frame = source_row(tests, detections, published)
    before = frame.copy(deep=True)

    report = audit_positivity_consistency(frame)

    assert report.consistency_status.item() == status
    assert report.rounding_tolerance_pp.item() == tolerance
    assert report.count_derived_percent.item() == pytest.approx(100 * int(detections) / int(tests))
    assert report.percent_pos_raw.item() == published
    assert report.percent_pos.item() == float(published)
    pd.testing.assert_frame_equal(frame, before)


@pytest.mark.parametrize("tests,detections", [("*", "5"), ("100", "*"), (".", "."), ("", ""), (None, None)])
def test_unknown_counts_are_not_reconstructed(tests, detections):
    report = audit_positivity_consistency(source_row(tests, detections, "5.00"))
    assert report.consistency_status.item() == "unscored_counts"
    assert report.count_derived_percent.isna().all()
    assert report.absolute_difference_pp.isna().all()
    assert report.percent_pos.item() == 5


@pytest.mark.parametrize("detections", ["0", "*", "."])
def test_zero_test_value_is_undefined_and_retains_published_raw_text(detections):
    report = audit_positivity_consistency(source_row("0", detections, "0.00"))
    assert report.consistency_status.item() == "unscored_zero_tests"
    assert report.percent_pos_status.item() == "zero_tests"
    assert pd.isna(report.percent_pos.item())
    assert report.percent_pos_raw.item() == "0.00"


@pytest.mark.parametrize("published", ["*", ".", "", None])
def test_unusable_positivity_is_unscored_not_replaced_with_ratio(published):
    report = audit_positivity_consistency(source_row(positivity=published))
    assert report.consistency_status.item() == "unscored_positivity"
    assert report.count_derived_percent.item() == 5
    assert pd.isna(report.percent_pos.item())


@pytest.mark.parametrize("published", [5.0, "5e0", "5.00e0"])
def test_unsupported_precision_is_not_guessed(published):
    report = audit_positivity_consistency(source_row(positivity=published))
    assert report.consistency_status.item() == "unscored_precision_unknown"
    assert pd.isna(report.rounding_tolerance_pp.item())
    assert report.count_derived_percent.item() == 5


def test_numeric_legacy_column_does_not_create_false_source_precision():
    frame = source_row(positivity=80.0).drop(columns="percent_pos_raw")
    report = audit_positivity_consistency(frame)
    assert report.consistency_status.item() == "unscored_precision_unknown"
    assert report.absolute_difference_pp.item() == 75
    assert "percent_pos_raw" not in frame


def test_raw_columns_remain_authoritative_and_duplicate_indices_preserve_rows():
    frame = pd.concat([source_row(), source_row(positivity="80.0")])
    frame["percent_pos"] = 99.0
    frame["pathogen"] = ["RSV", "HMPV"]
    frame["posted"] = ["2026-11-13", "2026-11-13"]
    report = audit_positivity_consistency(frame)
    assert report.index.tolist() == [0, 0]
    assert report.source_row.tolist() == [0, 1]
    assert report.consistency_status.tolist() == ["consistent", "inconsistent"]
    assert report.percent_pos.tolist() == [5, 80]
    assert report.pathogen.tolist() == ["RSV", "HMPV"]
    assert report.posted.tolist() == frame.posted.tolist()


def test_empty_source_has_a_stable_report_schema():
    report = audit_positivity_consistency(source_row().iloc[:0])
    assert report.empty
    assert {"source_row", "consistency_status", "rounding_tolerance_pp", "percent_pos_raw"}.issubset(report)


@pytest.mark.parametrize("tests,detections,published", [("100", "101", "5"), ("-1", "0", "0"), ("100", "5", "101")])
def test_invalid_source_values_still_fail_explicitly(tests, detections, published):
    with pytest.raises(ValueError):
        audit_positivity_consistency(source_row(tests, detections, published))


def test_missing_metrics_are_rejected():
    with pytest.raises(ValueError, match="requires"):
        audit_positivity_consistency(pd.DataFrame({"percent_pos": [5]}))


def test_source_reader_retains_raw_decimal_text_and_does_not_invent_it_for_legacy(tmp_path):
    path = tmp_path / "source.csv"
    frame = source_row(positivity="5.00")
    frame["mmwrweek_end"] = "2025-01-04"
    frame.to_csv(path, index=False)
    assert read_source(path).percent_pos_raw.item() == "5.00"
    assert audit_positivity_consistency(read_source(path)).consistency_status.item() == "consistent"
    frame.drop(columns="percent_pos_raw").to_csv(path, index=False)
    assert "percent_pos_raw" not in read_source(path)
    assert audit_positivity_consistency(read_source(path)).consistency_status.item() == "unscored_precision_unknown"


def test_committed_snapshot_is_read_only_and_audit_preserves_all_rows():
    path = Path(__file__).resolve().parents[1] / "data/app/national_weekly_series.csv"
    before = path.read_bytes()
    source = read_source(path)
    report = audit_positivity_consistency(source)
    assert len(report) == len(source)
    assert not report.consistency_status.eq("inconsistent").any()
    assert report.consistency_status.eq("consistent").any()
    assert path.read_bytes() == before
