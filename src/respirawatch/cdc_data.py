"""CDC NREVSS data retrieval utilities."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import json

import numpy as np
import pandas as pd


NREVSS_API_BASE_URL = "https://data.cdc.gov/resource/rgnm-fkqb.json"
NREVSS_FIELDS = "mmwrweek_end,level,tests,detections,percent_pos,subtype,pathogen,posted"
REQUIRED_COLUMNS = {
    "mmwrweek_end",
    "level",
    "pathogen",
    "tests",
    "detections",
    "percent_pos",
    "subtype",
}


def normalize_nrevss_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    """Parse available metrics while retaining raw values and source states.

    Existing ``*_raw`` columns remain authoritative on repeated imports. A
    missing value in an older numeric snapshot cannot recover a lost marker.
    Reported positivity remains usable when only its counts are suppressed,
    but is undefined when the reported number of tests is zero.
    """
    result = frame.copy()
    for column in ("tests", "detections", "percent_pos"):
        if column not in result:
            continue
        raw_column = f"{column}_raw"
        raw = result[raw_column] if raw_column in result else result[column]
        result[raw_column] = raw.astype("string")
        text = result[raw_column].str.strip()
        status = pd.Series("observed", index=result.index, dtype="string")
        status.loc[text.isna() | text.eq("").fillna(False)] = "missing"
        status.loc[text.eq("*").fillna(False)] = "suppressed"
        status.loc[text.eq(".").fillna(False)] = "unavailable"
        numeric = pd.to_numeric(text, errors="coerce").astype(float)
        if (status.eq("observed") & ~np.isfinite(numeric)).any():
            raise ValueError(f"Unexpected non-numeric or non-finite {column} values in NREVSS data.")
        observed = numeric.dropna()
        if column == "percent_pos":
            invalid = ~observed.between(0, 100)
        else:
            invalid = observed.lt(0) | observed.mod(1).ne(0)
        if invalid.any():
            raise ValueError(f"Invalid {column} values in NREVSS data.")
        result[column] = numeric
        result[f"{column}_status"] = status

    if {"tests", "detections"}.issubset(result.columns):
        if result["detections"].gt(result["tests"]).any():
            raise ValueError("NREVSS detections cannot exceed the number of tests.")
    if {"tests", "percent_pos"}.issubset(result.columns):
        zero_tests = result["tests"].eq(0)
        result.loc[zero_tests, "percent_pos"] = np.nan
        result.loc[zero_tests, "percent_pos_status"] = "zero_tests"
    return result


def fetch_nrevss(geographic_level: str = "National") -> pd.DataFrame:
    """Fetch a public CDC NREVSS weekly NAAT surveillance dataset slice.

    RespiraWatch starts with the national series, both to match its analysis
    scope and to keep the live dashboard responsive. Geographic-level filters
    are applied at the official API rather than after downloading unused rows.
    """
    query = urlencode(
        {
            "$select": NREVSS_FIELDS,
            "$where": f"level='{geographic_level}'",
            "$limit": 100000,
        }
    )
    source_url = f"{NREVSS_API_BASE_URL}?{query}"
    request = Request(source_url, headers={"User-Agent": "RespiraWatch/0.1"})
    with urlopen(request, timeout=60) as response:
        payload = json.load(response)

    frame = pd.DataFrame(payload)
    # Socrata omits a nullable field when every returned value is null.
    if "subtype" not in frame:
        frame["subtype"] = pd.NA
    missing = REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"CDC response is missing required fields: {sorted(missing)}")

    frame["mmwrweek_end"] = pd.to_datetime(frame["mmwrweek_end"], errors="raise", utc=True)
    if frame["mmwrweek_end"].isna().any():
        raise ValueError("NREVSS reporting dates cannot be missing.")
    frame = normalize_nrevss_metrics(frame)

    return frame.sort_values(["mmwrweek_end", "level", "pathogen"]).reset_index(drop=True)


def save_snapshot(frame: pd.DataFrame, raw_dir: Path) -> tuple[Path, Path]:
    """Save a dated CSV and a provenance manifest for a CDC API refresh."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    retrieved_at = datetime.now(UTC)
    stamp = retrieved_at.strftime("%Y-%m-%dT%H%M%SZ")
    csv_path = raw_dir / f"nrevss_{stamp}.csv"
    manifest_path = raw_dir / f"nrevss_{stamp}.json"

    frame.to_csv(csv_path, index=False)
    manifest_path.write_text(
        json.dumps(
            {
                "source": NREVSS_API_BASE_URL,
                "retrieved_at_utc": retrieved_at.isoformat(),
                "rows": len(frame),
                "columns": list(frame.columns),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return csv_path, manifest_path
