"""Non-mutating checks of reported national positivity against available counts."""

from decimal import Decimal, localcontext

import numpy as np
import pandas as pd

from respirawatch.cdc_data import normalize_nrevss_metrics


def audit_positivity_consistency(frame: pd.DataFrame) -> pd.DataFrame:
    """Flag count/positivity discrepancies without replacing published values.

    The half-unit rounding tolerance comes only from an explicitly preserved
    ``percent_pos_raw`` decimal string. Numeric-only legacy values cannot recover
    publication precision and remain unscored. Exact rounding-boundary ties are
    accepted in either direction; scientific notation has unknown precision.
    Suppressed counts are never reconstructed from positivity.
    """
    required = {"tests", "detections", "percent_pos"}
    if not required.issubset(frame.columns):
        raise ValueError("A consistency audit requires tests, detections, and percent_pos.")
    source_text = (frame["percent_pos_raw"].tolist() if "percent_pos_raw" in frame
                   else [None] * len(frame))
    source = normalize_nrevss_metrics(frame)
    columns = [name for name in ("mmwrweek_end", "level", "pathogen", "subtype", "posted") if name in source]
    columns += [name for metric in ("tests", "detections", "percent_pos")
                for name in (metric, f"{metric}_raw", f"{metric}_status")]
    report = source[columns].copy()
    report.insert(0, "source_row", np.arange(len(source)))
    checks = []
    for row, original in zip(source.itertuples(index=False), source_text):
        check = {"count_derived_percent": np.nan, "absolute_difference_pp": np.nan,
                 "rounding_tolerance_pp": np.nan, "consistency_status": "unscored_counts"}
        if row.tests_status == "observed" and row.tests == 0:
            check["consistency_status"] = "unscored_zero_tests"
        elif row.tests_status == "observed" and row.detections_status == "observed":
            with localcontext() as context:
                context.prec = max(50, sum(len(str(value)) for value in
                                           (row.tests_raw, row.detections_raw, row.percent_pos_raw)) + 10)
                tests, detections = Decimal(row.tests_raw), Decimal(row.detections_raw)
                derived = Decimal(100) * detections / tests
                check["count_derived_percent"] = float(derived)
                check["consistency_status"] = "unscored_positivity"
                if row.percent_pos_status == "observed":
                    published = Decimal(row.percent_pos_raw)
                    check["absolute_difference_pp"] = float(abs(derived - published))
                    check["consistency_status"] = "unscored_precision_unknown"
                    if isinstance(original, str) and "e" not in original.lower():
                        tolerance = Decimal(1).scaleb(published.as_tuple().exponent) / 2
                        # Compare cross-products so recurring ratios do not move exact ties.
                        discrepancy = abs(100 * detections - published * tests)
                        check.update(
                            rounding_tolerance_pp=float(tolerance),
                            consistency_status=("consistent" if discrepancy <= tolerance * tests
                                                else "inconsistent"),
                        )
        checks.append(check)
    for name in ("count_derived_percent", "absolute_difference_pp", "rounding_tolerance_pp", "consistency_status"):
        report[name] = [check[name] for check in checks]
    return report
