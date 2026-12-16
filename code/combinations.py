from __future__ import annotations
from prepare import stars
from line_base import line_fit

import math
import numpy as np
import pandas as pd

def fit_model(fig4, data: pd.DataFrame, terms: list[str]) -> tuple[np.ndarray, np.ndarray, int, int]:
    xcols = [*terms, "ln_pc_gdp", "ln_population"]
    needed = ["high_claim", "city_id", "year", *xcols]
    reg = data.dropna(subset=needed).copy().reset_index(drop=True)
    beta, covariance, _, _, n, cities = line_fit(reg, xcols)
    return beta, covariance, int(n), cities

def estimate(fig4, data: pd.DataFrame, order: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    terms = [fig4.TERM[fig4.LONG_NAMES[label]] for label in fig4.COMBINATIONS]
    rows, audit = [], []
    for line_order, line in enumerate(order, start=1):
        beta, covariance, observations, cities = fit_model(fig4, data[data["line"].eq(line)], terms)
        for combination_order, label in enumerate(fig4.COMBINATIONS, start=1):
            index = combination_order - 1
            coefficient = float(beta[index])
            standard_error = math.sqrt(max(float(covariance[index, index]), 0.0))
            z_value = coefficient / standard_error if standard_error > 0 else np.nan
            p_value = math.erfc(abs(z_value) / math.sqrt(2.0)) if np.isfinite(z_value) else np.nan
            rows.append({
                "insurance_line": line,
                "exposure_combination": label,
                "coefficient": 100 * coefficient,
                "standard_error": 100 * standard_error,
                "ci_lower": 100 * (coefficient - 1.96 * standard_error),
                "ci_upper": 100 * (coefficient + 1.96 * standard_error),
                "p_value": p_value,
                "significance": stars(p_value),
                "observations": observations,
                "cities": cities,
                "high_claim_definition": "loss ratio > city-line-specific P80 over 2001–2023",
                "high_exposure_definition": "Main: 2001–2023 mean-based high-exposure definition",
                "controls": "ln(per-capita GDP) + ln(population)",
                "city_fe": True,
                "year_fe": True,
                "cluster_variable": "city",
                "reference_category": "None",
                "insurance_line_order": line_order,
                "combination_order": combination_order,
            })
        audit.append({
            "insurance_line": line,
            "fitted_regressions": 1,
            "jointly_entered_exposure_indicators": 7,
            "jointly_entered_controls": 2,
            "none_reference_category": True,
            "mutually_exclusive_and_exhaustive_states": True,
            "exposure_definition": "Main",
            "controls": "ln(per-capita GDP) + ln(population)",
            "fixed_effects": "city + year",
            "cluster": "city",
            "observations": observations,
            "cities": cities,
            "insurance_line_order": line_order,
        })
    return pd.DataFrame(rows), pd.DataFrame(audit)
