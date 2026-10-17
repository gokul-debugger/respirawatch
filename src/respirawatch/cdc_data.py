"""CDC NREVSS data retrieval utilities."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import json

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
}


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
    missing = REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"CDC response is missing required fields: {sorted(missing)}")

    frame["mmwrweek_end"] = pd.to_datetime(frame["mmwrweek_end"], errors="coerce", utc=True)
    for column in ("tests", "detections", "percent_pos"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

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
