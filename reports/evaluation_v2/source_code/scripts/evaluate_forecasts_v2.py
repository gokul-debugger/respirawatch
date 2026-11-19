"""Build a separate, write-once Holt-Winters optimizer-budget comparison."""

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from respirawatch.evaluation_v2 import build_evaluation_v2  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, default=PROJECT_ROOT / "reports/evaluation")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports/evaluation_v2")
    args = parser.parse_args()
    output = build_evaluation_v2(args.reference_dir, args.output_dir, PROJECT_ROOT)
    print(f"New evaluation saved to {output}")


if __name__ == "__main__":
    main()
