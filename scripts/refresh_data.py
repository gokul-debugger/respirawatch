"""Download the current CDC NREVSS dataset and save a local source snapshot."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from respirawatch.cdc_data import fetch_nrevss, save_snapshot  # noqa: E402


def main() -> None:
    frame = fetch_nrevss()
    csv_path, manifest_path = save_snapshot(frame, PROJECT_ROOT / "data" / "raw")
    print(f"Saved {len(frame):,} rows to {csv_path}")
    print(f"Recorded provenance in {manifest_path}")


if __name__ == "__main__":
    main()
