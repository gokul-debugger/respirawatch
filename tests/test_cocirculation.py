from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from respirawatch.cocirculation import (
    AssociationProtocol, SUMMARY_COLUMNS, SENSITIVITY_COLUMNS, _bootstrap_interval,
    _circular_indices, _seasonal_design, cocirculation_summary,
)
from respirawatch.features import pairwise_correlations


FAST = AssociationProtocol(bootstrap_samples=100, block_lengths=(8,))


def example(periods=260, *, shared_noise=False):
    random = np.random.default_rng(59)
    index = pd.date_range("2020-01-04", periods=periods, freq="W-SAT", tz="UTC")
    design = _seasonal_design(index)
    noise = random.normal(size=periods)
    other = .8 * noise + .3 * random.normal(size=periods) if shared_noise else random.normal(size=periods)
    return pd.DataFrame({"A": 30 + 10 * design[:, 2] + 4 * design[:, 1] + noise,
                         "B": 40 + 15 * design[:, 2] + 6 * design[:, 1] + other}, index=index)


def test_adjustment_removes_shared_seasonality_without_inventing_an_association():
    result, sensitivity = cocirculation_summary(example(), FAST)
    row = result.iloc[0]
    assert row.raw_pearson_r > .97
    assert abs(row.adjusted_pearson_r) < .2
    assert row.adjusted_status == row.interval_status == "ok"
    assert row.trend_season_r2_a > .95 and row.trend_season_r2_b > .95
    assert row.interval_low < 0 < row.interval_high
    assert row.bootstrap_valid == FAST.bootstrap_samples
    assert sensitivity.block_weeks.tolist() == [8]


def test_adjustment_retains_genuine_shared_residual_variation():
    result, _ = cocirculation_summary(example(shared_noise=True), FAST)
    assert result.iloc[0].adjusted_pearson_r > .85
    assert result.iloc[0].interval_low > .8


def test_raw_comparison_uses_the_same_complete_pairs_as_the_legacy_screen():
    frame = example()
    frame.loc[frame.index[[4, 17, 45]], "A"] = np.nan
    frame.loc[frame.index[[9, 12]], "B"] = np.nan
    old = pairwise_correlations(frame).iloc[0]
    result, _ = cocirculation_summary(frame, FAST)
    row = result.iloc[0]
    assert row.overlapping_weeks == old.overlapping_weeks == len(frame) - 5
    assert row.raw_pearson_r == pytest.approx(old.pearson_r)
    assert row.raw_spearman_r == pytest.approx(old.spearman_r)
    assert row.span_weeks == len(frame)
    assert row.paired_coverage_percent == pytest.approx(100 * (len(frame) - 5) / len(frame))


def test_dropped_calendar_rows_and_explicit_missing_weeks_give_identical_results():
    complete = example()
    gaps = complete.index[[20, 21, 75, 120]]
    missing = complete.copy()
    missing.loc[gaps] = np.nan
    sparse = complete.drop(gaps)
    original = sparse.copy(deep=True)

    actual = cocirculation_summary(sparse, FAST)
    expected = cocirculation_summary(missing, FAST)

    for left, right in zip(actual, expected):
        pd.testing.assert_frame_equal(left, right)
    pd.testing.assert_frame_equal(sparse, original)


def test_residual_lag_one_diagnostics_use_adjacent_calendar_weeks_not_compressed_pairs():
    frame = example()
    frame.iloc[[20, 21, 100]] = np.nan
    result, _ = cocirculation_summary(frame, FAST)
    valid = frame.notna().all(axis=1)
    design = _seasonal_design(frame.index)
    coefficients = np.linalg.lstsq(design[valid], frame.loc[valid].to_numpy(), rcond=1e-12)[0]
    residuals = pd.DataFrame(np.nan, index=frame.index, columns=frame.columns)
    residuals.loc[valid] = frame.loc[valid].to_numpy() - design[valid] @ coefficients
    for column, key in (("A", "residual_lag1_a"), ("B", "residual_lag1_b")):
        expected = residuals[column].corr(residuals[column].shift(1))
        assert result.iloc[0][key] == pytest.approx(expected)


def test_pair_period_trims_only_outside_the_first_and_last_matched_week():
    frame = example()
    frame.iloc[:10, 1] = np.nan
    frame.iloc[-5:, 0] = np.nan
    frame.iloc[70, 0] = np.nan
    result, _ = cocirculation_summary(frame, FAST)
    row = result.iloc[0]
    assert row.first_overlap_week == frame.index[10].date().isoformat()
    assert row.last_overlap_week == frame.index[-6].date().isoformat()
    assert row.span_weeks == len(frame) - 15
    assert row.overlapping_weeks == row.span_weeks - 1


@pytest.mark.parametrize("missing", [False, True])
def test_bootstrap_refits_match_an_independent_lstsq_reference(missing):
    frame = example(156)
    design = _seasonal_design(frame.index)
    values = frame.to_numpy()
    if missing:
        values[[14, 15, 60, 100]] = np.nan
    valid = np.isfinite(values).all(axis=1)
    fitted = np.linalg.lstsq(design[valid], values[valid], rcond=1e-12)[0]
    residuals = values - design @ fitted
    result = _bootstrap_interval(residuals, design, 8, FAST)

    estimates = []
    for indices in _circular_indices(len(frame), 8, FAST.bootstrap_samples, FAST.seed):
        sample = residuals[indices]
        mask = np.isfinite(sample).all(axis=1)
        if mask.sum() < FAST.min_adjusted_weeks:
            continue
        coefficients, _, rank, _ = np.linalg.lstsq(design[mask], sample[mask], rcond=1e-12)
        errors = sample[mask] - design[mask] @ coefficients
        if rank == design.shape[1] and (np.std(errors, axis=0) > 1e-10).all():
            estimates.append(np.corrcoef(errors.T)[0, 1])
    assert result["bootstrap_valid"] == len(estimates)
    np.testing.assert_allclose([result["interval_low"], result["interval_high"]],
                               np.quantile(estimates, [.025, .975]), atol=1e-12)


def test_circular_blocks_preserve_calendar_adjacency_and_pairing():
    indices = _circular_indices(107, 8, 100, 2026)
    assert indices.shape == (100, 107)
    assert indices.min() >= 0 and indices.max() < 107
    blocks = indices[:, :104].reshape(100, 13, 8)
    assert (np.diff(blocks, axis=2) % 107 == 1).all()
    np.testing.assert_array_equal(indices, _circular_indices(107, 8, 100, 2026))


def test_every_fixed_block_length_is_reported_without_selecting_the_narrowest():
    protocol = replace(FAST, block_lengths=(4, 8, 13))
    result, sensitivity = cocirculation_summary(example(), protocol)
    assert sensitivity.block_weeks.tolist() == [4, 8, 13]
    primary = sensitivity.loc[sensitivity.block_weeks.eq(8)].iloc[0]
    assert result.iloc[0].interval_low == primary.interval_low
    assert result.iloc[0].interval_high == primary.interval_high
    assert result.iloc[0].primary_block_weeks == 8


def test_long_block_intervals_are_withheld_when_fewer_than_four_block_lengths_are_observed():
    protocol = replace(FAST, block_lengths=(8, 52))
    result, sensitivity = cocirculation_summary(example(156), protocol)
    long = sensitivity.loc[sensitivity.block_weeks.eq(52)].iloc[0]
    assert result.iloc[0].interval_status == "ok"
    assert long.interval_status == "insufficient_block_support" and long.bootstrap_valid == 0
    assert pd.isna(long.interval_low) and pd.isna(long.interval_high)


def test_short_windows_retain_raw_estimates_but_do_not_fit_adjusted_models():
    result, sensitivity = cocirculation_summary(example(52), FAST)
    row = result.iloc[0]
    assert row.raw_status == "ok" and np.isfinite(row.raw_pearson_r)
    assert row.adjusted_status == "insufficient_overlap"
    assert pd.isna(row.adjusted_pearson_r) and pd.isna(row.interval_low)
    assert sensitivity.empty


@pytest.mark.parametrize("kind", ["constant", "pure_season", "linear_trend"])
def test_negligible_residual_variation_is_unscored_not_a_spurious_perfect_correlation(kind):
    frame = example()
    if kind == "constant":
        frame["A"] = 0.
    elif kind == "pure_season":
        frame["A"] = 20 + 5 * _seasonal_design(frame.index)[:, 2]
    else:
        frame["A"] = np.linspace(10, 30, len(frame))
    result, sensitivity = cocirculation_summary(frame, FAST)
    assert result.iloc[0].adjusted_status == "negligible_residual_variation"
    assert pd.isna(result.iloc[0].adjusted_pearson_r) and sensitivity.empty
    if kind == "constant":
        assert result.iloc[0].raw_status == "constant_input"
        assert pd.isna(result.iloc[0].raw_pearson_r)


def test_low_bootstrap_support_is_disclosed_and_intervals_are_not_reported():
    frame = example(156)
    frame.iloc[::3] = np.nan
    result, sensitivity = cocirculation_summary(frame, FAST)
    row = result.iloc[0]
    assert row.overlapping_weeks == 104 and row.adjusted_status == "ok"
    assert row.interval_status == "insufficient_bootstrap_support"
    assert row.bootstrap_valid < 90
    assert pd.isna(row.interval_low) and pd.isna(row.interval_high)
    assert len(sensitivity) == 1


def test_pair_order_and_unrelated_columns_do_not_change_existing_pair_results():
    frame = example()
    original = cocirculation_summary(frame, FAST)
    reordered = cocirculation_summary(frame[["B", "A"]], FAST)
    for left, right in zip(original, reordered):
        pd.testing.assert_frame_equal(left, right)
    frame["Z"] = 0.
    result, _ = cocirculation_summary(frame, FAST)
    pd.testing.assert_frame_equal(original[0], result.iloc[:1])


@pytest.mark.parametrize("columns, periods", [([], 0), (["A"], 30), (["A", "B"], 0)])
def test_empty_and_single_pathogen_inputs_keep_output_schemas(columns, periods):
    frame = pd.DataFrame({name: np.zeros(periods) for name in columns},
                         index=pd.date_range("2025-01-04", periods=periods, freq="W-SAT"))
    result, sensitivity = cocirculation_summary(frame, FAST)
    assert list(result.columns) == SUMMARY_COLUMNS and list(sensitivity.columns) == SENSITIVITY_COLUMNS
    assert sensitivity.empty
    if len(columns) < 2:
        assert result.empty
    else:
        assert result.iloc[0].overlapping_weeks == 0


@pytest.mark.parametrize("change", [
    {"min_raw_weeks": 2}, {"min_adjusted_weeks": 52}, {"bootstrap_samples": 99},
    {"bootstrap_samples": True}, {"primary_block_weeks": 7}, {"block_lengths": (8, 8)},
    {"block_lengths": (8, 104)}, {"block_lengths": ()}, {"block_lengths": [8]}, {"seed": -1}, {"seed": True},
])
def test_invalid_protocols_are_rejected(change):
    with pytest.raises(ValueError):
        AssociationProtocol(**change)


@pytest.mark.parametrize("value", [np.inf, -1., 101.])
def test_invalid_positivity_is_not_treated_as_missing(value):
    frame = example()
    frame.iloc[0, 0] = value
    with pytest.raises(ValueError, match="positivity"):
        cocirculation_summary(frame, FAST)


def test_invalid_calendars_and_duplicate_pathogen_names_are_rejected():
    frame = example()
    with pytest.raises(ValueError, match="reporting dates"):
        cocirculation_summary(frame.reset_index(drop=True), FAST)
    with pytest.raises(ValueError, match="reporting dates"):
        cocirculation_summary(pd.concat([frame, frame.iloc[:1]]), FAST)
    frame.columns = ["A", "A"]
    with pytest.raises(ValueError, match="unique string"):
        cocirculation_summary(frame, FAST)
