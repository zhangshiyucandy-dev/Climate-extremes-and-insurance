from __future__ import annotations
from prepare import stars

import math
import numpy as np
import pandas as pd

def fit_line_model(base, data: pd.DataFrame, line: str, definition: str) -> dict[str, object]:
    xcols = ["Single", "Compound", "ln_pc_gdp", "ln_population"]
    needed = ["high_claim", "city_id", "year", *xcols]
    reg = data[data["line"].eq(line)].dropna(subset=needed).copy().reset_index(drop=True)
    beta, covariance, _, _, n, cities = base.line_fit(reg, xcols)

    def contrast(weights: np.ndarray) -> dict[str, float | str]:
        estimate = float(weights @ beta)
        standard_error = math.sqrt(max(float(weights @ covariance @ weights), 0.0))
        z_value = estimate / standard_error if standard_error > 0 else np.nan
        p_value = math.erfc(abs(z_value) / math.sqrt(2.0)) if np.isfinite(z_value) else np.nan
        return {
            "estimate_pp": 100.0 * estimate,
            "standard_error_pp": 100.0 * standard_error,
            "ci_low_pp": 100.0 * (estimate - 1.96 * standard_error),
            "ci_high_pp": 100.0 * (estimate + 1.96 * standard_error),
            "p_value": p_value,
            "significance": stars(p_value),
        }

    single_weights = np.zeros(len(xcols), dtype=float)
    single_weights[xcols.index("Single")] = 1.0
    compound_weights = np.zeros(len(xcols), dtype=float)
    compound_weights[xcols.index("Compound")] = 1.0
    incremental_weights = compound_weights - single_weights
    single = contrast(single_weights)
    compound = contrast(compound_weights)
    incremental = contrast(incremental_weights)
    return {
        "exposure_definition": definition,
        "insurance_line": line,
        "coefficient_pp": compound["estimate_pp"],
        "standard_error_pp": compound["standard_error_pp"],
        "ci_low_pp": compound["ci_low_pp"],
        "ci_high_pp": compound["ci_high_pp"],
        "p_value": compound["p_value"],
        "significance": compound["significance"],
        "single_minus_none_pp": single["estimate_pp"],
        "single_minus_none_se_pp": single["standard_error_pp"],
        "single_minus_none_ci_low_pp": single["ci_low_pp"],
        "single_minus_none_ci_high_pp": single["ci_high_pp"],
        "single_minus_none_p_value": single["p_value"],
        "single_minus_none_significance": single["significance"],
        "compound_minus_single_pp": incremental["estimate_pp"],
        "compound_minus_single_se_pp": incremental["standard_error_pp"],
        "compound_minus_single_ci_low_pp": incremental["ci_low_pp"],
        "compound_minus_single_ci_high_pp": incremental["ci_high_pp"],
        "compound_minus_single_p_value": incremental["p_value"],
        "compound_minus_single_significance": incremental["significance"],
        "observations": int(n),
        "cities": cities,
        "controls": "ln(per-capita GDP) + ln(population)",
    }
