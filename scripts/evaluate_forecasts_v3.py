"""Audit source consistency or build a separate date-checked v3 evaluation."""

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from respirawatch.evaluation_v3 import build_evaluation_v3, read_source  # noqa: E402
from respirawatch.source_audit import audit_positivity_consistency  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=PROJECT_ROOT / "data/app/national_weekly_series.csv")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports/evaluation_v3")
    parser.add_argument("--audit-only", action="store_true", help="Print consistency counts without fitting or writing files.")
    args = parser.parse_args()
    if args.audit_only:
        audit = audit_positivity_consistency(read_source(args.snapshot))
        print(audit.consistency_status.value_counts().to_string())
        inconsistent = audit.loc[audit.consistency_status.eq("inconsistent")]
        if not inconsistent.empty:
            print(inconsistent.to_string(index=False))
            raise SystemExit(1)
        return
    output = build_evaluation_v3(args.snapshot, args.output_dir, PROJECT_ROOT)
    print(f"New v3 study saved to {output}")


if __name__ == "__main__":
    main()
