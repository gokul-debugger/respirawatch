"""Read-only v1 reference loading and matched Holt-Winters v2 evaluation."""

from dataclasses import asdict
from datetime import UTC, datetime
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd

from respirawatch.evaluation import (
    EvaluationProtocol, block_bootstrap_mean_interval, season_label, surveillance_target, summarize_origins,
)
from respirawatch.forecasting import score_forecast
from respirawatch.holt_winters_v2 import MODEL, OptimizerBudget, fit_strategy_v2


SOURCE_PATHS = (
    "src/respirawatch/__init__.py", "src/respirawatch/forecasting.py",
    "src/respirawatch/evaluation.py", "src/respirawatch/holt_winters_v2.py",
    "src/respirawatch/evaluation_v2.py", "scripts/evaluate_forecasts.py",
    "scripts/evaluate_forecasts_v2.py",
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_reference(directory: Path, project_root: Path) -> tuple[dict, dict[str, pd.DataFrame]]:
    """Require intact input/results, matching v1 sources, and matching software."""
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["files_sha256"].items():
        if digest(directory / name) != expected:
            raise ValueError(f"Reference integrity check failed: {name}")
    for name, expected in manifest["source_code_sha256"].items():
        if digest(project_root / name) != expected:
            raise ValueError(f"The frozen v1 source no longer matches: {name}")
    packages = {name: version(name) for name in manifest["packages"]}
    if platform.python_version() != manifest["python"] or packages != manifest["packages"]:
        raise ValueError("Match the reference Python and package versions to isolate the optimizer change.")
    tables = {
        name: pd.read_csv(directory / f"{name}.csv")
        for name in ("snapshot", "origins", "predictions", "seasonal_peaks")
    }
    dates = {
        "snapshot": ("mmwrweek_end",), "origins": ("cutoff_week", "first_target_week"),
        "predictions": ("cutoff_week", "first_target_week", "target_week"),
        "seasonal_peaks": ("issue_date", "actual_peak_week", "predicted_peak_week"),
    }
    for name, columns in dates.items():
        for column in columns:
            tables[name][column] = pd.to_datetime(tables[name][column], utc=True)
    if tables["snapshot"].duplicated(["pathogen", "mmwrweek_end"]).any():
        raise ValueError("The reference contains duplicate pathogen-weeks.")
    return manifest, tables


def evaluate_v2(reference: dict[str, pd.DataFrame], protocol: EvaluationProtocol, budget: OptimizerBudget):
    """Follow the frozen issuance schedule; no outer targets enter model tuning."""
    scores, predictions, seasonal, diagnostics = [], [], [], []
    for pathogen in ("RSV", "HMPV"):
        target = surveillance_target(
            reference["snapshot"].loc[lambda f: f.pathogen.eq(pathogen)]
            .set_index("mmwrweek_end").percent_pos.sort_index()
        )
        maximum = max(protocol.horizons)
        schedule = reference["origins"].loc[
            lambda f: f.pathogen.eq(pathogen) & f.model.eq("Tuned Holt-Winters") & f.horizon.eq(maximum)
        ].sort_values("cutoff_week")
        expected = [target.index[cutoff - 1] for cutoff in range(
            protocol.min_train_weeks, len(target) - maximum + 1, protocol.step_weeks
        )]
        if schedule.cutoff_week.tolist() != expected:
            raise ValueError("Reference cutoffs do not match the recorded evaluation protocol.")
        for row in schedule.itertuples():
            history = target.loc[:row.cutoff_week]
            actual = target.loc[target.index > row.cutoff_week].iloc[:maximum]
            if row.first_target_week != actual.index[0]:
                raise ValueError("Reference target weeks are not aligned with the frozen snapshot.")
            forecast = fit_strategy_v2(history, maximum, protocol, budget=budget)
            metadata = {
                "pathogen": pathogen, "model": MODEL, "cutoff_week": history.index[-1],
                "first_target_week": actual.index[0], "evaluation_season": season_label(actual.index[0]),
                **{key: forecast.attrs[key] for key in (
                    "fallback_used", "fallback_reason", "selected_parameters", "inner_mae", "inner_fallbacks"
                )},
            }
            for horizon in sorted(protocol.horizons):
                scores.append({**metadata, "horizon": horizon,
                               **score_forecast(actual.iloc[:horizon], forecast.iloc[:horizon])})
            for offset, (date, observed) in enumerate(actual.items()):
                predictions.append({**metadata, "target_week": date, "lead_week": offset + 1,
                                    "actual": observed, "prediction": float(forecast.iloc[offset])})
            diagnostics.extend({"pathogen": pathogen, "protocol": "short_horizons",
                                "cutoff_week": history.index[-1], "season": None, **item}
                               for item in forecast.attrs["diagnostics"])
            print(f"{pathogen} {row.cutoff_week.date()}: final fallback={forecast.attrs['fallback_used']}", flush=True)

        seasons = reference["seasonal_peaks"].loc[
            lambda f: f.pathogen.eq(pathogen) & f.model.eq("Tuned Holt-Winters")
        ].sort_values("season")
        if seasons.season.duplicated().any():
            raise ValueError("The reference has duplicate seasonal issuance records.")
        for row in seasons.itertuples():
            year = int(row.season.split("/")[0])
            start = pd.Timestamp(year=year, month=7, day=1, tz="UTC")
            end = pd.Timestamp(year=year + 1, month=6, day=30, tz="UTC")
            season = target.loc[start:end]
            issue = pd.Timestamp(year=year, month=9 if pathogen == "RSV" else 12, day=1, tz="UTC")
            if row.issue_date != issue or not season.index.equals(pd.date_range(start, end, freq="W-SAT")):
                raise ValueError("The reference seasonal calendar or issue date is invalid.")
            history, future = target.loc[target.index < issue], season.loc[season.index >= issue]
            if len(history) < protocol.min_train_weeks:
                raise ValueError("Insufficient training history for a reference season.")
            actual_peak = season.idxmax()
            if actual_peak != row.actual_peak_week or not np.isclose(season.max(), row.actual_peak_percent):
                raise ValueError("The reference seasonal target differs from the frozen snapshot.")
            forecast = fit_strategy_v2(history, len(future), protocol, budget=budget)
            peak_date = future.index[int(forecast.to_numpy().argmax())]
            already_peaked = actual_peak < issue
            seasonal.append({
                "pathogen": pathogen, "season": row.season, "issue_date": issue, "model": MODEL,
                "forecast_weeks": len(future), "actual_peak_week": actual_peak,
                "actual_peak_percent": float(season.max()), "predicted_peak_week": peak_date,
                "predicted_peak_percent": float(forecast.max()), "peak_already_passed": already_peaked,
                "season_peak_timing_error": np.nan if already_peaked else abs((peak_date - actual_peak).days) / 7,
                "season_peak_intensity_error": np.nan if already_peaked else abs(float(forecast.max() - season.max())),
                "remaining_window_mae": score_forecast(future, forecast)["mae"],
                **{key: forecast.attrs[key] for key in ("fallback_used", "fallback_reason", "selected_parameters")},
            })
            diagnostics.extend({"pathogen": pathogen, "protocol": "seasonal_peaks",
                                "cutoff_week": history.index[-1], "season": row.season, **item}
                               for item in forecast.attrs["diagnostics"])
            print(f"{pathogen} season {row.season}: final fallback={forecast.attrs['fallback_used']}", flush=True)
    return tuple(pd.DataFrame(rows) for rows in (scores, predictions, seasonal, diagnostics))


def paired_comparison(origins: pd.DataFrame, protocol: EvaluationProtocol) -> pd.DataFrame:
    """Compare v2 with the original smoothing strategy at matching cutoffs."""
    rows = []
    for (pathogen, horizon), group in origins.groupby(["pathogen", "horizon"]):
        old = group.loc[group.model.eq("Tuned Holt-Winters")].set_index("cutoff_week").sort_index()
        new = group.loc[group.model.eq(MODEL)].set_index("cutoff_week").sort_index()
        if old.index.has_duplicates or new.index.has_duplicates or not old.index.equals(new.index):
            raise ValueError("Paired smoothing comparisons require identical unique cutoffs.")
        delta = new.mae - old.mae
        low, high = block_bootstrap_mean_interval(
            delta.to_numpy(), samples=protocol.bootstrap_samples,
            block_size=protocol.bootstrap_block_origins, seed=protocol.seed,
        )
        rows.append({
            "pathogen": pathogen, "horizon": horizon, "origins": len(old),
            "v1_mae": old.mae.mean(), "v2_mae": new.mae.mean(), "mae_difference_v2_minus_v1": delta.mean(),
            "difference_interval_low": low, "difference_interval_high": high,
            "v1_fallbacks": int(old.fallback_used.sum()), "v2_fallbacks": int(new.fallback_used.sum()),
            "v1_inner_fallbacks": int(old.inner_fallbacks.sum()), "v2_inner_fallbacks": int(new.inner_fallbacks.sum()),
            "changed_damping_selections": int(old.selected_parameters.ne(new.selected_parameters).sum()),
            "v1_peak_week_error": old.peak_week_error.mean(), "v2_peak_week_error": new.peak_week_error.mean(),
        })
    return pd.DataFrame(rows)


def validate_destination(output: Path, reference: Path, project_root: Path) -> None:
    """Fail before fitting if a destination could alter protected research files."""
    output, reference, project_root = output.resolve(), reference.resolve(), project_root.resolve()
    # An archived runner's source root sits inside a study, not at the checkout root.
    roots = {project_root}
    for parent in (*project_root.parents, *reference.parents, *output.parents):
        if (parent / "pyproject.toml").is_file():
            roots.add(parent)
    protected = {reference}
    for root in roots:
        protected.update(root / name for name in ("paper", "notebooks", "data", "reports/evaluation"))
        protected.update(path.parent for path in (root / "reports").glob("*/manifest.json"))
    protected.update(parent for parent in reference.parents if (parent / "manifest.json").is_file())
    for directory in protected:
        directory = directory.resolve()
        if output == directory or directory in output.parents or output in directory.parents:
            raise ValueError("The v2 output must be separate from existing results, paper files, notebooks, and data.")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing evaluation directory: {output}")


def study_readme(comparison: pd.DataFrame, budget: OptimizerBudget, seasonal: pd.DataFrame) -> str:
    lines = [
        "# Holt-Winters v2: optimizer-budget sensitivity analysis", "",
        "This is a separate retrospective experiment, not a replacement for v1 or the dashboard's default results.",
        "The exact v1 reference package is retained under `reference/`. Its four strategies are reused unchanged;",
        "only `Tuned Holt-Winters v2` is fitted anew on the same frozen snapshot, cutoffs, and seasonal issue dates.", "",
        "## Fixed method", "",
        f"Every inner and final v2 fit uses explicit L-BFGS-B with maxfun={budget.maxfun} and maxiter={budget.maxiter}.",
        "The damping candidates, two inner 12-week holdouts, 156-week initial history, 13-week cutoff spacing,",
        "4/8/12-week horizons, and 0-100% prediction bounds match v1. Failed, nonconverged, or non-finite fits",
        "still use seasonal naive; warnings, optimizer messages, function evaluations, and clipping are recorded",
        "for every candidate and final fit in `fit_diagnostics.csv`. Elapsed times are diagnostic, not reproducible outputs.",
        "This runs one explicitly budgeted fit, rather than repeating a failed default fit before restarting.", "",
        "## Paired short-horizon results", "",
        "MAE is in percentage points. These are point estimates, not evidence of universal superiority.", "",
        "| Pathogen | Weeks | V1 MAE | V2 MAE | V1 final fallbacks | V2 final fallbacks |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in comparison.itertuples():
        lines.append(f"| {row.pathogen} | {row.horizon} | {row.v1_mae:.3f} | {row.v2_mae:.3f} "
                     f"| {row.v1_fallbacks} | {row.v2_fallbacks} |")
    lines.extend([
        "", "## Complete-season peak results", "",
        "These are distinct from short-window maxima. Lower errors are better; four model rows are not four new seasons.", "",
        "| Pathogen | Strategy | Seasons | Timing error (weeks) | Intensity error (pp) | Remaining-window MAE (pp) | Fallbacks |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    seasonal_summary = seasonal.loc[seasonal.model.isin(["Tuned Holt-Winters", MODEL])].groupby(
        ["pathogen", "model"], as_index=False
    ).agg(seasons=("season", "nunique"), timing=("season_peak_timing_error", "mean"),
          intensity=("season_peak_intensity_error", "mean"), mae=("remaining_window_mae", "mean"),
          fallbacks=("fallback_used", "sum"))
    for row in seasonal_summary.itertuples():
        lines.append(f"| {row.pathogen} | {row.model} | {row.seasons} | {row.timing:.3f} "
                     f"| {row.intensity:.3f} | {row.mae:.3f} | {row.fallbacks} |")
    lines.extend([
        "", "The paired delta is v2 minus v1 MAE. `comparison_v1_v2.csv` includes moving-block bootstrap intervals",
        "and peak-timing errors; `summary.csv` also compares every strategy against seasonal naive.",
        "Complete-season peaks are evaluated separately in `seasonal_peaks.csv`; strategy rows are not independent seasons.",
        "", "## Reproduce without overwriting", "",
        "Use the recorded Python version and `requirements.txt`. From the repository root:", "", "```bash",
        "python scripts/evaluate_forecasts_v2.py --output-dir reports/evaluation_v2-reproduction", "```", "",
        "For the archived implementation, including after the working code changes:", "", "```bash",
        "python reports/evaluation_v2/source_code/scripts/evaluate_forecasts_v2.py \\",
        "  --reference-dir reports/evaluation_v2/reference \\",
        "  --output-dir reports/evaluation_v2-archived-reproduction", "```", "",
        "Existing destinations and paths inside existing studies, paper files, notebooks, or data are refused.",
        "All fits finish before a new output directory is reserved; `manifest.json` is written last.", "",
        "## Interpretation boundary", "",
        "The budget was chosen after investigating failures in the existing backtest. This is post-hoc numerical",
        "sensitivity analysis on reused historical data, not preregistered or independent prospective validation.",
        "Better convergence does not imply better forecast accuracy. Only a small number of independent cutoffs and",
        "complete seasons are available. Revised surveillance data do not recreate reporting delays, prevalence, or clinical utility.",
        "Paper files, notebook outputs, the v1 package, and the dashboard's selected evaluation are not modified.", "",
        "References: [statsmodels optimizer interface](https://www.statsmodels.org/stable/generated/statsmodels.tsa.holtwinters.ExponentialSmoothing.fit.html),",
        "[SciPy L-BFGS-B budget and convergence criteria](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-lbfgsb.html).",
    ])
    return "\n".join(lines) + "\n"


def build_evaluation_v2(reference_dir: Path, output_dir: Path, project_root: Path) -> Path:
    """Create a new write-once comparison; never update the v1 package or app."""
    reference_dir, output_dir, project_root = reference_dir.resolve(), output_dir.resolve(), project_root.resolve()
    validate_destination(output_dir, reference_dir, project_root)
    reference_manifest, reference = load_reference(reference_dir, project_root)
    reference_bytes = {name: (reference_dir / name).read_bytes()
                       for name in ("manifest.json", *reference_manifest["files_sha256"])}
    source_bytes = {name: (project_root / name).read_bytes() for name in SOURCE_PATHS}
    protocol = EvaluationProtocol(**{**reference_manifest["protocol"],
                                    "horizons": tuple(reference_manifest["protocol"]["horizons"])})
    if protocol != EvaluationProtocol():
        raise ValueError("This optimizer experiment requires the canonical v1 temporal protocol.")
    budget = OptimizerBudget()
    scores, predictions, seasonal, diagnostics = evaluate_v2(reference, protocol, budget)
    origins = pd.concat([reference["origins"], scores], ignore_index=True)
    summary, by_season = summarize_origins(origins, protocol)
    artifacts = {
        "origins.csv": origins, "predictions.csv": pd.concat([reference["predictions"], predictions], ignore_index=True),
        "summary.csv": summary, "by_season.csv": by_season,
        "seasonal_peaks.csv": pd.concat([reference["seasonal_peaks"], seasonal], ignore_index=True),
        "fit_diagnostics.csv": diagnostics, "comparison_v1_v2.csv": paired_comparison(origins, protocol),
    }
    if any((reference_dir / name).read_bytes() != data for name, data in reference_bytes.items()):
        raise ValueError("The reference package changed during evaluation; no results were written.")
    if any((project_root / name).read_bytes() != data for name, data in source_bytes.items()):
        raise ValueError("The evaluation sources changed during fitting; no results were written.")
    # Fit everything before reserving a new destination. A failed fit cannot overwrite a prior study.
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(exist_ok=False)
    for name, frame in artifacts.items():
        frame.to_csv(output_dir / name, index=False, float_format="%.10g")
    (output_dir / "reference").mkdir()
    for name, data in reference_bytes.items():
        (output_dir / "reference" / name).write_bytes(data)
    for name in ("snapshot.csv", "source_manifest.json"):
        (output_dir / name).write_bytes(reference_bytes[name])
    for relative, data in source_bytes.items():
        destination = output_dir / "source_code" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
    (output_dir / "requirements.txt").write_text(
        "\n".join(f"{name}=={value}" for name, value in reference_manifest["packages"].items()) + "\n",
        encoding="utf-8",
    )
    (output_dir / "README.md").write_text(
        study_readme(artifacts["comparison_v1_v2.csv"], budget, artifacts["seasonal_peaks.csv"]), encoding="utf-8",
    )
    manifest = {
        "evaluation_version": 2, "generated_at_utc": datetime.now(UTC).isoformat(),
        "protocol": asdict(protocol), "optimizer": {"method": "L-BFGS-B", **asdict(budget)},
        "source_reporting_through": reference_manifest["source_reporting_through"],
        "snapshot_sha256": digest(output_dir / "snapshot.csv"),
        "reference_manifest_sha256": hashlib.sha256(reference_bytes["manifest.json"]).hexdigest(),
        "reused_models": sorted(reference["origins"].model.unique().tolist()), "new_model": MODEL,
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": {name: version(name) for name in reference_manifest["packages"]},
        "source_code_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in source_bytes.items()},
        "interpretation": "Post-hoc optimizer-budget sensitivity analysis on the same revised snapshot; not new independent validation.",
        "reference_policy": "V1 forecasts are reused unchanged; only Holt-Winters v2 is fitted anew.",
    }
    manifest["files_sha256"] = {
        str(path.relative_to(output_dir)): digest(path)
        for path in sorted(output_dir.rglob("*")) if path.is_file()
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return output_dir
