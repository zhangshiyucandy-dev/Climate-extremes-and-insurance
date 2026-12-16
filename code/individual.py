from __future__ import annotations
from prepare import stars
from state import state_fit as fit_twfe_cluster
import math
import numpy as np
import pandas as pd

CONTROL_TERMS = ["insurance_density", "insurance_depth_calc"]

HAZARDS = [
    ("Hot", "Z_TX35_excess", "Extreme heat", "#F4B6A6"),
    ("Wet", "Z_precip_50mm_excess", "Heavy precipitation", "#A9CFE8"),
    ("Wind", "Z_wind_10p8_excess", "Strong wind", "#A8DDB5"),
]

OUTCOMES = [
    ("C", "High-pressure", None),
    ("D", "Entry", 0),
    ("E", "Persistence", 1),
]

def p_value_from_z(z_value: float) -> float:
    if not np.isfinite(z_value):
        return np.nan
    return float(math.erfc(abs(z_value) / math.sqrt(2.0)))

from distributions import chi2_sf as p_value_from_chi2

def risk_sample(panel: pd.DataFrame, lag_state: int | None) -> pd.DataFrame:
    if lag_state is None:
        return panel.copy()
    return panel[panel["L1_HighClaim_city_p80"].eq(lag_state)].copy()

def coef_row(beta: np.ndarray, cov: np.ndarray, regressors: list[str], term: str) -> dict[str, float]:
    idx = regressors.index(term)
    est = float(beta[idx])
    se = float(np.sqrt(max(cov[idx, idx], 0.0)))
    z = est / se if se > 0 else np.nan
    p = p_value_from_z(z)
    return {
        "term": term,
        "estimate": est,
        "estimate_pp": est * 100,
        "se_cluster_city": se,
        "se_pp": se * 100,
        "ci_low": est - 1.96 * se,
        "ci_high": est + 1.96 * se,
        "ci_low_pp": (est - 1.96 * se) * 100,
        "ci_high_pp": (est + 1.96 * se) * 100,
        "z": z,
        "p_value": p,
        "stars": stars(p),
    }

def wald(beta: np.ndarray, cov: np.ndarray, regressors: list[str], terms: list[str], test_type: str) -> dict[str, float | str]:
    idx = {term: regressors.index(term) for term in terms}
    if test_type == "joint_zero":
        r = np.zeros((len(terms), len(regressors)))
        for row, term in enumerate(terms):
            r[row, idx[term]] = 1.0
        label = "H0: all three hazard coefficients = 0"
    elif test_type == "equal":
        r = np.zeros((2, len(regressors)))
        r[0, idx[terms[0]]] = 1.0
        r[0, idx[terms[1]]] = -1.0
        r[1, idx[terms[0]]] = 1.0
        r[1, idx[terms[2]]] = -1.0
        label = "H0: three hazard coefficients are equal"
    else:
        raise ValueError(test_type)
    rb = r @ beta
    rv = r @ cov @ r.T
    stat = float(rb.T @ np.linalg.pinv(rv) @ rb)
    df = int(r.shape[0])
    p = p_value_from_chi2(stat, df)
    return {"test": label, "wald_chi2": stat, "df": df, "p_value": p, "stars": stars(p)}

def fit_models(panel: pd.DataFrame, model_kind: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    if model_kind == "binary":
        term_map = [(hazard[0], hazard[2], hazard[3]) for hazard in HAZARDS]
        model_label = "binary high-exposure indicators jointly + controls + city FE + year FE"
    elif model_kind == "continuous":
        term_map = [(hazard[1], hazard[2], hazard[3]) for hazard in HAZARDS]
        model_label = "continuous excess burdens jointly + controls + city FE + year FE"
    else:
        raise ValueError(model_kind)

    rows = []
    tests = []
    regressors = [term for term, _label, _color in term_map] + CONTROL_TERMS
    hazard_terms = [term for term, _label, _color in term_map]
    for panel_id, outcome_label, lag_state in OUTCOMES:
        risk = risk_sample(panel, lag_state)
        beta, cov, meta = fit_twfe_cluster(risk, "HighClaim_city_p80", regressors)
        for term, hazard_label, color in term_map:
            rows.append(
                {
                    "model_kind": model_kind,
                    "panel": panel_id,
                    "outcome": outcome_label,
                    "hazard": hazard_label,
                    "color": color,
                    "model": model_label,
                    **coef_row(beta, cov, regressors, term),
                    **meta,
                }
            )
        for test_type in ["joint_zero", "equal"]:
            tests.append(
                {
                    "model_kind": model_kind,
                    "panel": panel_id,
                    "outcome": outcome_label,
                    "model": model_label,
                    **wald(beta, cov, regressors, hazard_terms, test_type),
                    **meta,
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(tests)
