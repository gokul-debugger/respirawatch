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
    assert any(metric.label == "Highest observed peak" and metric.value == "Unavailable" for metric in app.metric)
    assert any("No valid positivity measurements" in message.value for message in app.warning)
