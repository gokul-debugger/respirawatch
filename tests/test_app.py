from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


APP = Path(__file__).resolve().parents[1] / "app/app.py"


@pytest.mark.parametrize("pathogen", ["RSV", "HMPV"])
@pytest.mark.parametrize("protocol", ["Short horizons", "Seasonal peaks"])
def test_dashboard_renders_forecast_protocols(pathogen: str, protocol: str) -> None:
    app = AppTest.from_file(str(APP), default_timeout=30).run()

    app.selectbox(key="forecast_target").set_value(pathogen)
    app.radio(key="forecast_protocol").set_value(protocol).run()

    assert not app.exception
    assert app.dataframe
    assert any(heading.value == "Forecast evaluation" for heading in app.subheader)


def test_dashboard_handles_single_pathogen() -> None:
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception

    app.multiselect[0].set_value(["RSV"]).run()

    assert not app.exception
    assert any("too few overlapping observations" in warning.value for warning in app.warning)


def test_dashboard_handles_window_without_reporting_weeks() -> None:
    app = AppTest.from_file(str(APP), default_timeout=30).run()

    app.date_input[0].set_value(("2026-10-04", "2026-10-05")).run()

    assert not app.exception
    assert any("No observations match" in warning.value for warning in app.warning)


def test_dashboard_distinguishes_no_testing_from_measured_zero_positivity() -> None:
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    app.multiselect[0].set_value(["SARS-COV-2"])
    app.date_input[0].set_value(("2020-01-04", "2020-01-25")).run()

    assert not app.exception
    assert any(metric.label == "Observed peak" and metric.value == "Unavailable" for metric in app.metric)
    assert any("No valid positivity measurements" in message.value for message in app.warning)


def test_dashboard_exposes_coverage_and_continuous_duration() -> None:
    app = AppTest.from_file(str(APP), default_timeout=30).run()

    assert not app.exception
    coverage = next(table.value for table in app.dataframe if "coverage_percent" in table.value)
    sars = coverage.loc[coverage.pathogen_label.eq("SARS-CoV-2")].iloc[0]
    assert sars.coverage_percent < 100 and sars.weeks_observed < sars.expected_weeks
    assert any("Incomplete coverage" in message.value for message in app.warning)
    assert any("longest_active_run_weeks" in table.value for table in app.dataframe)


def test_shared_activity_period_uses_selected_pathogens_and_preserves_forecast_default() -> None:
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    app.multiselect[0].set_value(["RSV", "HMPV"])
    app.radio(key="activity_period").set_value("Shared observation period").run()

    assert not app.exception
    coverage = next(table.value for table in app.dataframe if "coverage_percent" in table.value)
    assert len(coverage) == 2 and coverage.coverage_percent.eq(100).all()
    assert app.radio(key="forecast_protocol").value == "Short horizons"
    results = next(table.value for table in app.dataframe if "mae_difference_vs_seasonal_naive" in table.value)
    assert "Tuned Holt-Winters v2" not in results.model.tolist()


def test_no_shared_activity_period_does_not_hide_forecast_evaluation() -> None:
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    app.multiselect[0].set_value(["SARS-COV-2"])
    app.date_input[0].set_value(("2020-01-04", "2020-01-25"))
    app.radio(key="activity_period").set_value("Shared observation period").run()

    assert not app.exception
    assert any("No shared observation period" in message.value for message in app.warning)
    assert any(heading.value == "Forecast evaluation" for heading in app.subheader)


@pytest.mark.parametrize("view", ["Adjusted Pearson", "Raw Pearson", "Raw Spearman"])
def test_dashboard_retains_raw_and_adjusted_associations_without_changing_forecasts(view: str) -> None:
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    app.radio(key="association_view").set_value(view).run()

    assert not app.exception
    results = next(table.value for table in app.dataframe if "adjusted_pearson_r" in table.value)
    sensitivity = next(table.value for table in app.dataframe if "block_weeks" in table.value)
    assert len(results) == 21 and results.adjusted_status.eq("ok").all()
    assert set(sensitivity.block_weeks) == {4, 8, 13, 26, 52} and len(sensitivity) == 105
    assert any("High residual serial dependence" in message.value for message in app.warning)
    assert app.radio(key="forecast_protocol").value == "Short horizons"
    assert app.radio(key="activity_period").value == "Requested window"


def test_short_association_windows_keep_raw_estimates_and_explicit_adjusted_support_warnings() -> None:
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    app.date_input[0].set_value(("2025-01-04", "2025-12-27")).run()

    assert not app.exception
    results = next(table.value for table in app.dataframe if "adjusted_pearson_r" in table.value)
    assert results.raw_pearson_r.notna().all()
    assert results.adjusted_pearson_r.isna().all()
    assert results.adjusted_status.eq("insufficient_overlap").all()
    assert any("at least 104 paired weeks" in message.value for message in app.warning)
    app.radio(key="association_view").set_value("Raw Spearman").run()
    assert not app.exception
    assert any(heading.value == "Forecast evaluation" for heading in app.subheader)
