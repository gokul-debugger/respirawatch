"""Exploratory pairwise associations with fixed nuisance adjustment and block uncertainty."""

from dataclasses import dataclass
from itertools import combinations
import math

import numpy as np
import pandas as pd

from respirawatch.features import _complete_weekly_matrix


ADJUSTMENT = "Linear trend + 2 annual Fourier harmonics (365.2425 days)"
SUMMARY_COLUMNS = [
    "pathogen_a", "pathogen_b", "overlapping_weeks", "span_weeks", "paired_coverage_percent",
    "first_overlap_week", "last_overlap_week", "raw_pearson_r", "raw_spearman_r", "raw_status",
    "adjusted_pearson_r", "trend_season_r2_a", "trend_season_r2_b", "residual_lag1_a", "residual_lag1_b", "adjusted_status",
    "interval_low", "interval_high", "interval_status", "bootstrap_valid", "bootstrap_samples",
    "primary_block_weeks", "min_adjusted_weeks", "seed", "adjustment",
]
SENSITIVITY_COLUMNS = ["pathogen_a", "pathogen_b", "block_weeks", "interval_low", "interval_high",
                       "bootstrap_valid", "bootstrap_samples", "interval_status"]


@dataclass(frozen=True)
class AssociationProtocol:
    min_raw_weeks: int = 20
    min_adjusted_weeks: int = 104
    bootstrap_samples: int = 1000
    block_lengths: tuple[int, ...] = (4, 8, 13, 26, 52)
    primary_block_weeks: int = 8
    seed: int = 2026

    def __post_init__(self):
        if not isinstance(self.block_lengths, tuple) or not self.block_lengths:
            raise ValueError("Block lengths must be a nonempty tuple.")
        counts = (self.min_raw_weeks, self.min_adjusted_weeks, self.bootstrap_samples,
                  self.primary_block_weeks, *self.block_lengths)
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in counts):
            raise ValueError("Association protocol counts must be positive integers.")
        if self.min_raw_weeks < 3 or self.min_adjusted_weeks < 104 or self.min_raw_weeks > self.min_adjusted_weeks:
            raise ValueError("Require at least 3 raw and 104 adjusted paired observations.")
        if self.bootstrap_samples < 100:
            raise ValueError("At least 100 bootstrap replicates are required.")
        if (len(set(self.block_lengths)) != len(self.block_lengths)
                or self.primary_block_weeks not in self.block_lengths
                or max(self.block_lengths) >= self.min_adjusted_weeks):
            raise ValueError("Use distinct block lengths, including the primary length, smaller than minimum adjusted support.")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("The bootstrap seed must be a nonnegative integer.")


def _seasonal_design(index: pd.DatetimeIndex) -> np.ndarray:
    """Use elapsed calendar time, including gaps and 53-reporting-week years."""
    years = np.asarray((index - index[0]).total_seconds(), dtype=float) / (86400 * 365.2425)
    trend = (years - years.mean()) / max(float(np.ptp(years)), 1.)
    angle = 2 * np.pi * years
    return np.column_stack([np.ones(len(index)), trend, np.sin(angle), np.cos(angle),
                            np.sin(2 * angle), np.cos(2 * angle)])


def _has_variation(values: np.ndarray, *, scale: np.ndarray | None = None) -> bool:
    scale = values if scale is None else scale
    return bool((np.linalg.norm(values - values.mean(axis=0), axis=0)
                 > 1e-10 * np.maximum(1., np.linalg.norm(scale, axis=0))).all())


def _pearson(values: np.ndarray) -> float:
    centered = values - values.mean(axis=0)
    return float(np.clip(np.dot(centered[:, 0], centered[:, 1])
                         / np.prod(np.linalg.norm(centered, axis=0)), -1., 1.))


def _circular_indices(length: int, block_weeks: int, samples: int, seed: int) -> np.ndarray:
    random = np.random.default_rng(np.random.SeedSequence([seed, block_weeks]))
    starts = random.integers(0, length, size=(samples, math.ceil(length / block_weeks)))
    return ((starts[..., None] + np.arange(block_weeks)) % length).reshape(samples, -1)[:, :length]


def _bootstrap_interval(
    residuals: np.ndarray, design: np.ndarray, block_weeks: int, protocol: AssociationProtocol,
) -> dict[str, object]:
    """Resample joint residual/missingness blocks and refit the fixed nuisance model.

    Missing calendar positions travel with each block; they are never compressed
    into adjacent observed weeks. Circular resampling includes end-to-start wraps.
    """
    minimum = max(protocol.min_adjusted_weeks, 4 * block_weeks)
    empty = {"interval_low": np.nan, "interval_high": np.nan, "bootstrap_valid": 0,
             "bootstrap_samples": protocol.bootstrap_samples, "interval_status": "insufficient_block_support"}
    if np.isfinite(residuals).all(axis=1).sum() < minimum:
        return empty
    indices = _circular_indices(len(residuals), block_weeks, protocol.bootstrap_samples, protocol.seed)
    complete_basis, _ = np.linalg.qr(design, mode="reduced")
    correlations = []
    for first in range(0, protocol.bootstrap_samples, 64):
        sampled = residuals[indices[first:first + 64]]
        valid = np.isfinite(sampled).all(axis=2)
        filled = np.where(valid[..., None], sampled, 0.)
        if valid.all():
            # Complete resamples share one design; reuse its QR basis for exact refits.
            u = np.broadcast_to(complete_basis, (len(sampled), *complete_basis.shape))
            retained = np.ones((len(sampled), design.shape[1]), dtype=bool)
        else:
            weighted_design = design[None, :, :] * valid[..., None]
            u, singular, _ = np.linalg.svd(weighted_design, full_matrices=False)
            retained = singular > singular[:, :1] * 1e-12
        coefficients = np.einsum("sni,snj->sij", u, filled) * retained[..., None]
        projected = np.einsum("sni,sij->snj", u, coefficients)
        errors = np.where(valid[..., None], filled - projected, 0.)
        count = valid.sum(axis=1)
        means = errors.sum(axis=1) / np.maximum(count, 1)[:, None]
        centered = np.where(valid[..., None], errors - means[:, None, :], 0.)
        norms = np.linalg.norm(centered, axis=1)
        supported = ((count >= minimum) & (retained.sum(axis=1) == design.shape[1])
                     & (norms > 1e-10 * np.maximum(1., np.linalg.norm(filled, axis=1))).all(axis=1))
        numerator = np.sum(centered[:, :, 0] * centered[:, :, 1], axis=1)
        estimates = np.divide(numerator, np.prod(norms, axis=1), out=np.full(len(count), np.nan), where=supported)
        correlations.extend(np.clip(estimates[np.isfinite(estimates)], -1., 1.))
    enough = len(correlations) >= math.ceil(.9 * protocol.bootstrap_samples)
    low, high = np.quantile(correlations, [.025, .975]) if enough else (np.nan, np.nan)
    return {"interval_low": float(low), "interval_high": float(high), "bootstrap_valid": len(correlations),
            "bootstrap_samples": protocol.bootstrap_samples,
            "interval_status": "ok" if enough else "insufficient_bootstrap_support"}


def cocirculation_summary(
    matrix: pd.DataFrame, protocol: AssociationProtocol = AssociationProtocol(),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return all pairs and block-length sensitivity, without writing any results.

    Raw and adjusted statistics use exactly the same pair-complete weeks. Nuisance
    fits use the full selected descriptive period, not a predictive training split.
    Intervals are pointwise exploratory estimates, not simultaneous tests, causal
    evidence, or guarantees under nonstationarity or nonrandom reporting gaps.
    """
    if matrix.columns.has_duplicates or not all(isinstance(name, str) for name in matrix.columns):
        raise ValueError("Co-circulation requires unique string pathogen names.")
    matrix = _complete_weekly_matrix(matrix).astype(float)
    numeric = matrix.to_numpy()
    if np.isinf(numeric).any() or ((numeric < 0) | (numeric > 100)).any():
        raise ValueError("Co-circulation requires missing or finite positivity values between 0 and 100.")
    rows, sensitivity = [], []
    for left, right in combinations(sorted(matrix.columns), 2):
        pair = matrix[[left, right]]
        observed = pair.notna().all(axis=1)
        paired = pair.loc[observed].to_numpy()
        row = {name: np.nan for name in SUMMARY_COLUMNS}
        row.update(
            pathogen_a=left, pathogen_b=right, overlapping_weeks=len(paired), span_weeks=0,
            first_overlap_week=None, last_overlap_week=None,
            raw_status="insufficient_overlap", adjusted_status="insufficient_overlap", interval_status="not_estimated",
            bootstrap_valid=0, bootstrap_samples=protocol.bootstrap_samples, primary_block_weeks=protocol.primary_block_weeks,
            min_adjusted_weeks=protocol.min_adjusted_weeks, seed=protocol.seed, adjustment=ADJUSTMENT,
        )
        if len(paired):
            pair = pair.loc[observed[observed].index[0]:observed[observed].index[-1]]
            observed = pair.notna().all(axis=1)
            row.update(span_weeks=len(pair), paired_coverage_percent=100 * len(paired) / len(pair),
                       first_overlap_week=pair.index[0].date().isoformat(), last_overlap_week=pair.index[-1].date().isoformat())
        if len(paired) >= protocol.min_raw_weeks:
            row["raw_status"] = "ok" if _has_variation(paired) else "constant_input"
            if row["raw_status"] == "ok":
                row.update(raw_pearson_r=_pearson(paired), raw_spearman_r=_pearson(pd.DataFrame(paired).rank().to_numpy()))
        if len(paired) >= protocol.min_adjusted_weeks:
            design = _seasonal_design(pair.index)
            fitted, _, rank, _ = np.linalg.lstsq(design[observed], paired, rcond=1e-12)
            residuals = paired - design[observed] @ fitted
            if rank != design.shape[1]:
                row["adjusted_status"] = "rank_deficient_adjustment"
            elif not _has_variation(residuals, scale=paired):
                row["adjusted_status"] = "negligible_residual_variation"
            else:
                row.update(adjusted_status="ok", adjusted_pearson_r=_pearson(residuals))
                total = np.sum((paired - paired.mean(axis=0)) ** 2, axis=0)
                r_squared = 1 - np.sum(residuals ** 2, axis=0) / total
                row.update(trend_season_r2_a=float(r_squared[0]), trend_season_r2_b=float(r_squared[1]))
                calendar_residuals = np.full((len(pair), 2), np.nan)
                calendar_residuals[observed] = residuals
                for column, name in enumerate(("residual_lag1_a", "residual_lag1_b")):
                    adjacent = np.column_stack([calendar_residuals[:-1, column], calendar_residuals[1:, column]])
                    adjacent = adjacent[np.isfinite(adjacent).all(axis=1)]
                    if len(adjacent) >= protocol.min_raw_weeks and _has_variation(adjacent):
                        row[name] = _pearson(adjacent)
                for block in protocol.block_lengths:
                    interval = _bootstrap_interval(calendar_residuals, design, block, protocol)
                    sensitivity.append({"pathogen_a": left, "pathogen_b": right, "block_weeks": block, **interval})
                    if block == protocol.primary_block_weeks:
                        row.update(interval)
        rows.append(row)
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS), pd.DataFrame(sensitivity, columns=SENSITIVITY_COLUMNS)
