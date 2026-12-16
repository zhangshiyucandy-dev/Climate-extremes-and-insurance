from __future__ import annotations
from prepare import stars

import math
from distributions import chi2_sf
import numpy as np
import pandas as pd

PANELS = [
    ("Panel A", "Compound − None", "compound"),
    ("Panel B", "Single − None", "single"),
    ("Panel C", "Compound − Single", "incremental"),
]

def fit_pooled(base, data: pd.DataFrame, lines: list[str], definition: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    reference = lines[-1]
    nonreference = [line for line in lines if line != reference]
    work = data.copy()
    single_terms: dict[str, str] = {}
    compound_terms: dict[str, str] = {}
    for index, line in enumerate(nonreference):
        single = f"Single_x_line_{index}"
        compound = f"Compound_x_line_{index}"
        indicator = work["line"].eq(line).astype(float)
        work[single] = work["Single"] * indicator
        work[compound] = work["Compound"] * indicator
        single_terms[line] = single
        compound_terms[line] = compound
    xcols = [*single_terms.values(), *compound_terms.values()]
    needed = ["high_claim", "city_id", "city_line", "line_year", "city_year", *xcols]
    reg = work.dropna(subset=needed).copy().reset_index(drop=True)
    beta, covariance, y, residual, n, cities = base.line_fit(reg, xcols, pooled=True)
    tss = float(np.sum((y - y.mean()) ** 2))
    within_r2 = 1.0 - float(residual @ residual) / tss
    raw_y = reg["high_claim"].to_numpy(float)
    overall_tss = float(np.sum((raw_y - raw_y.mean()) ** 2))
    overall_r2 = 1.0 - float(residual @ residual) / overall_tss

    single_index = {line: xcols.index(term) for line, term in single_terms.items()}
    compound_index = {line: xcols.index(term) for line, term in compound_terms.items()}

    def response_weight(line: str, kind: str) -> np.ndarray:
        weight = np.zeros(len(xcols), dtype=float)
        if line == reference:
            return weight
        if kind in {"single", "incremental"}:
            weight[single_index[line]] += 1.0 if kind == "single" else -1.0
        if kind in {"compound", "incremental"}:
            weight[compound_index[line]] += 1.0
        return weight

    records: list[dict[str, object]] = []
    audit_rows: list[dict[str, object]] = []
    for panel, contrast, kind in PANELS:
        raw_weights = {line: response_weight(line, kind) for line in lines}
        mean_weight = sum(raw_weights.values()) / len(lines)
        centered_weights = {line: raw_weights[line] - mean_weight for line in lines}
        restriction = np.vstack([raw_weights[line] for line in nonreference])
        rb = restriction @ beta
        rv = restriction @ covariance @ restriction.T
        wald = float(rb.T @ np.linalg.pinv(rv) @ rb)
        wald_df = len(nonreference)
        wald_p = chi2_sf(wald, wald_df)
        for focal in lines:
            line_weight = centered_weights[focal]
            other_weight = sum(centered_weights[line] for line in lines if line != focal) / 9.0
            differential_weight = line_weight - other_weight
            line_response = float(line_weight @ beta)
            other_response = float(other_weight @ beta)
            estimate = float(differential_weight @ beta)
            standard_error = math.sqrt(max(float(differential_weight @ covariance @ differential_weight), 0.0))
            z_value = estimate / standard_error if standard_error > 0 else np.nan
            p_value = math.erfc(abs(z_value) / math.sqrt(2.0)) if np.isfinite(z_value) else np.nan
            records.append(
                {
                    "exposure_definition": definition,
                    "panel": panel,
                    "contrast": contrast,
                    "insurance_line": focal,
                    "line_response": 100.0 * line_response,
                    "mean_response_other_nine": 100.0 * other_response,
                    "differential_estimate": 100.0 * estimate,
                    "standard_error": 100.0 * standard_error,
                    "ci_lower": 100.0 * (estimate - 1.96 * standard_error),
                    "ci_upper": 100.0 * (estimate + 1.96 * standard_error),
                    "p_value": p_value,
                    "significance": stars(p_value),
                    "observations": int(n),
                    "cities": cities,
                    "within_r2": within_r2,
                    "overall_r2": overall_r2,
                    "joint_wald_statistic": wald,
                    "joint_wald_df": wald_df,
                    "joint_wald_p_value": wald_p,
                    "response_normalization": "equal-weight mean response across ten lines equals zero",
                }
            )
        audit_rows.append(
            {
                "exposure_definition": definition,
                "panel": panel,
                "contrast": contrast,
                "pooled_regressions": 1,
                "insurance_lines_jointly_estimated": 10,
                "single_and_compound_jointly_included": True,
                "fixed_effects": "city-line + line-year + city-year",
                "cluster": "city",
                "other_nine_weighting": "equal",
                "observations": int(n),
                "cities": cities,
                "within_r2": within_r2,
                "overall_r2": overall_r2,
                "joint_wald_statistic": wald,
                "joint_wald_df": wald_df,
                "joint_wald_p_value": wald_p,
            }
        )
    return pd.DataFrame(records), pd.DataFrame(audit_rows)
