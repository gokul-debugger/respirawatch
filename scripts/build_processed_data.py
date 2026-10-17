"""Build reproducible national-level analysis tables from the newest CDC snapshot."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from respirawatch.analysis import latest_snapshot, load_snapshot, prepare_national_series  # noqa: E402
from respirawatch.features import weekly_positivity_matrix  # noqa: E402


def main() -> None:
    raw_path = latest_snapshot(PROJECT_ROOT / "data" / "raw")
    series = prepare_national_series(load_snapshot(raw_path))
    processed_dir = PROJECT_ROOT / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    series_path = processed_dir / "national_weekly_series.csv"
    matrix_path = processed_dir / "national_weekly_positivity_matrix.csv"
    series.to_csv(series_path, index=False)
    weekly_positivity_matrix(series).to_csv(matrix_path)
    print(f"Built {series_path}")
    print(f"Built {matrix_path}")


if __name__ == "__main__":
    main()
