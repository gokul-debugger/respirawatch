"""Build a frozen, audited evaluation package independently of dashboard refreshes."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import UTC, datetime
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shutil
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from respirawatch.evaluation import (  # noqa: E402
    EvaluationProtocol, evaluate_seasonal_peaks, evaluate_short_horizons, summarize_origins,
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports/evaluation")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    snapshot = output / "snapshot.csv"
    source_manifest = output / "source_manifest.json"
    if not snapshot.exists():
        shutil.copyfile(PROJECT_ROOT / "data/app/national_weekly_series.csv", snapshot)
        shutil.copyfile(PROJECT_ROOT / "data/app/national_weekly_series_manifest.json", source_manifest)
    if not source_manifest.exists():
        raise ValueError("The frozen source snapshot is missing its provenance manifest.")
    source = pd.read_csv(snapshot)
    source["mmwrweek_end"] = pd.to_datetime(source["mmwrweek_end"], utc=True)
    if source.duplicated(["pathogen", "mmwrweek_end"]).any():
        raise ValueError("The evaluation snapshot has duplicate pathogen-weeks.")
    protocol = EvaluationProtocol()
    origins, predictions, seasons = [], [], []
    for pathogen in ("RSV", "HMPV"):
        print(f"Evaluating {pathogen}: nested chronological model selection...", flush=True)
        target = source.loc[source["pathogen"].eq(pathogen)].set_index("mmwrweek_end")["percent_pos"].sort_index()
        scores, fitted = evaluate_short_horizons(target, protocol)
        scores.insert(0, "pathogen", pathogen)
        fitted.insert(0, "pathogen", pathogen)
        origins.append(scores)
        predictions.append(fitted)
        print(f"Evaluating {pathogen}: complete seasonal-peak protocol...", flush=True)
        seasons.append(evaluate_seasonal_peaks(target, pathogen, protocol))
    origins = pd.concat(origins, ignore_index=True)
    summary, by_season = summarize_origins(origins, protocol)
    artifacts = {
        "origins.csv": origins,
        "predictions.csv": pd.concat(predictions, ignore_index=True),
        "summary.csv": summary,
        "by_season.csv": by_season,
        "seasonal_peaks.csv": pd.concat(seasons, ignore_index=True),
    }
    for name, frame in artifacts.items():
        frame.to_csv(output / name, index=False, float_format="%.10g")
    source_paths = ["src/respirawatch/forecasting.py", "src/respirawatch/evaluation.py", "scripts/evaluate_forecasts.py"]
    manifest = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "protocol": asdict(protocol),
        "source_reporting_through": source["mmwrweek_end"].max().isoformat(),
        "snapshot_sha256": digest(snapshot),
        "files_sha256": {name: digest(output / name) for name in ["snapshot.csv", "source_manifest.json", *artifacts]},
        "source_code_sha256": {name: digest(PROJECT_ROOT / name) for name in source_paths},
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ["numpy", "pandas", "scipy", "statsmodels", "prophet"]},
        "interpretation": "Retrospective evaluation from one revised source snapshot, not historical reporting vintages.",
        "uncertainty": "95% circular moving-block percentile intervals over historical origins; not forecast prediction intervals.",
        "seasonal_protocol": {"season": "July 1 through June 30", "RSV_issue": "September 1", "HMPV_issue": "December 1"},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(summary[["pathogen", "horizon", "model", "mae", "fallbacks"]].round(3).to_string(index=False))
    print(f"Evaluation package saved to {output}")


if __name__ == "__main__":
    main()
