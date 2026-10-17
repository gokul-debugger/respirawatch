"""Refresh the raw CDC source locally, then regenerate the committed app snapshot."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from respirawatch.cdc_data import fetch_nrevss, save_snapshot  # noqa: E402


def main() -> None:
    frame = fetch_nrevss()
    save_snapshot(frame, PROJECT_ROOT / "data" / "raw")
    from build_dashboard_snapshot import main as build_dashboard_snapshot

    build_dashboard_snapshot()


if __name__ == "__main__":
    main()
