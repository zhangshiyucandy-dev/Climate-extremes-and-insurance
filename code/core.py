from __future__ import annotations
from prepare import stars
from state import contrast_fit as fit_twfe_cluster
import math
import numpy as np

CONTROL_TERMS = ["insurance_density", "insurance_depth_calc"]

def p_value_from_z(z_value: float) -> float:
    if not np.isfinite(z_value):
        return np.nan
    return float(math.erfc(abs(z_value) / math.sqrt(2.0)))

def lincom(beta: np.ndarray, cov: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    est = float(weights @ beta)
    se = float(np.sqrt(max(weights @ cov @ weights, 0.0)))
    z = est / se if se > 0 else np.nan
    p = p_value_from_z(z)
    return {
        "estimate": est,
        "estimate_pp": est * 100,
        "se": se,
        "se_pp": se * 100,
        "ci_low": est - 1.96 * se,
        "ci_high": est + 1.96 * se,
        "ci_low_pp": (est - 1.96 * se) * 100,
        "ci_high_pp": (est + 1.96 * se) * 100,
        "p_value": p,
        "stars": stars(p),
    }
