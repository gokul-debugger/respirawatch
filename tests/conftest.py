from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture(scope="session")
def national_series() -> pd.DataFrame:
    """Load the committed national snapshot used by the dashboard and CI."""
    snapshot = Path("data/app/national_weekly_series.csv")
    series = pd.read_csv(snapshot, parse_dates=["mmwrweek_end"])
    series["mmwrweek_end"] = pd.to_datetime(series["mmwrweek_end"], utc=True)
    return series
