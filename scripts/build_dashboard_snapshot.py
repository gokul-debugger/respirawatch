"""Create the versioned national dashboard snapshot from a raw CDC source file."""

from __future__ import annotations

from datetime import UTC, datetime
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from respirawatch.analysis import latest_snapshot, load_snapshot, prepare_national_series  # noqa: E402
from respirawatch.cdc_data import NREVSS_API_BASE_URL  # noqa: E402


def main() -> None:
    raw_path = latest_snapshot(PROJECT_ROOT / "data" / "raw")
    series = prepare_national_series(load_snapshot(raw_path))
    dashboard_dir = PROJECT_ROOT / "data" / "app"
    dashboard_dir.mkdir(parents=True, exist_ok=True)
    csv_path = dashboard_dir / "national_weekly_series.csv"
    manifest_path = dashboard_dir / "national_weekly_series_manifest.json"
    series.to_csv(csv_path, index=False)
    manifest_path.write_text(
        json.dumps(
            {
                "source": NREVSS_API_BASE_URL,
                "geographic_level": "National",
                "source_snapshot": raw_path.name,
                "source_max_reporting_week": series["mmwrweek_end"].max().isoformat(),
                "generated_at_utc": datetime.now(UTC).isoformat(),
                "rows": len(series),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Built versioned dashboard snapshot: {csv_path}")
    print(f"Built dashboard manifest: {manifest_path}")


if __name__ == "__main__":
    main()
