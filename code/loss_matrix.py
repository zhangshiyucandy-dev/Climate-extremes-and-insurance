from __future__ import annotations
from prepare import stars

import math
import numpy as np
import pandas as pd

CONTROLS = ["ln_pc_gdp", "ln_population"]

HAZARD_COLORS = {
    "heat": "#FF7F7F",
    "precip": "#2E86C1",
    "wind": "#2D7A6B",
}

MATRIX_ROWS = [
    ("Absolute excess", "Cumulative\nexceedance"),
    ("Frequency", "Exceedance\nfrequency"),
    ("Intensity", "Annual top-5\nintensity"),
    ("Relative threshold", "Local P95\nexceedance"),
]

METRICS = [
    {
        "hazard": "heat",
        "hazard_label": "Extreme heat",
        "category": "Frequency",
        "label": "Frequency\nTX35 days",
        "variable": "TX35_days",
    },
    {
        "hazard": "heat",
        "hazard_label": "Extreme heat",
        "category": "Absolute excess",
        "label": "Excess\nTX35",
        "variable": "TX35_excess",
    },
    {
        "hazard": "heat",
        "hazard_label": "Extreme heat",
        "category": "Intensity",
        "label": "Intensity\nTop-5 hot days",
        "variable": "temp_top5_tmax_mean",
    },
    {
        "hazard": "heat",
        "hazard_label": "Extreme heat",
        "category": "Relative threshold",
        "label": "Relative\nLocal TX P95\nexcess",
        "variable": "TX95p_excess",
    },
    {
        "hazard": "precip",
        "hazard_label": "Heavy precipitation",
        "category": "Frequency",
        "label": "Frequency\n>50 mm days",
        "variable": "precip_50mm_days",
    },
    {
        "hazard": "precip",
        "hazard_label": "Heavy precipitation",
        "category": "Absolute excess",
        "label": "Excess\n>50 mm",
        "variable": "precip_50mm_excess",
    },
    {
        "hazard": "precip",
        "hazard_label": "Heavy precipitation",
        "category": "Intensity",
        "label": "Intensity\nTop-5 wet days",
        "variable": "precip_top5_wetday_mean",
    },
    {
        "hazard": "precip",
        "hazard_label": "Heavy precipitation",
        "category": "Relative threshold",
        "label": "Relative\nLocal wet-day\nP95 excess",
        "variable": "precip_95p_excess",
    },
    {
        "hazard": "wind",
        "hazard_label": "Strong wind",
        "category": "Frequency",
        "label": "Frequency\n$\\geq$10.8 days",
        "variable": "wind_10p8_days",
    },
    {
        "hazard": "wind",
        "hazard_label": "Strong wind",
        "category": "Absolute excess",
        "label": "Excess\n>10.8",
        "variable": "wind_10p8_excess",
    },
    {
        "hazard": "wind",
        "hazard_label": "Strong wind",
        "category": "Intensity",
        "label": "Intensity\nTop-5 windy days",
        "variable": "wind_city_top5_day_mean",
    },
    {
        "hazard": "wind",
        "hazard_label": "Strong wind",
        "category": "Relative threshold",
        "label": "Relative\nLocal wind P95\nexcess",
        "variable": "wind_p95_excess",
    },
]

def normal_pvalue(z: float) -> float:
    if not np.isfinite(z):
        return np.nan
    return math.erfc(abs(z) / math.sqrt(2.0))

def mean_city_sd_all(panel: pd.DataFrame, variable: str) -> float:
    sd = panel.groupby("city_name_norm")[variable].std()
    return float(sd.mean())

def build_design(df: pd.DataFrame, regressors: list[str]) -> tuple[np.ndarray, list[str]]:
    x_parts = [np.ones((len(df), 1), dtype=float), df[regressors].to_numpy(dtype=float)]
    names = ["const", *regressors]
    city_dummies = pd.get_dummies(df["city_name_norm"], prefix="city", drop_first=True, dtype=float)
    year_dummies = pd.get_dummies(df["year"].astype(int), prefix="year", drop_first=True, dtype=float)
    if not city_dummies.empty:
        x_parts.append(city_dummies.to_numpy(dtype=float))
        names.extend(city_dummies.columns.tolist())
    if not year_dummies.empty:
        x_parts.append(year_dummies.to_numpy(dtype=float))
        names.extend(year_dummies.columns.tolist())
    return np.column_stack(x_parts), names

def fit_ols_cluster(df: pd.DataFrame, outcome: str, regressors: list[str]) -> dict[str, object]:
    data = df.dropna(subset=[outcome, "city_name_norm", "year", *regressors]).copy()
    y = data[outcome].to_numpy(dtype=float)
    x, names = build_design(data, regressors)

    xtx_inv = np.linalg.pinv(x.T @ x)
    beta = xtx_inv @ x.T @ y
    resid = y - x @ beta

    meat = np.zeros((x.shape[1], x.shape[1]), dtype=float)
    groups = data["city_name_norm"].to_numpy()
    for city in np.unique(groups):
        mask = groups == city
        xu = x[mask].T @ resid[mask]
        meat += np.outer(xu, xu)

    nobs, n_params = x.shape
    if np.linalg.matrix_rank(x) != n_params:
        raise ValueError("Rank-deficient regression design")
    n_groups = len(np.unique(groups))
    correction = (n_groups / (n_groups - 1)) * ((nobs - 1) / max(nobs - n_params, 1))
    cov = correction * xtx_inv @ meat @ xtx_inv
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    return {"names": names, "beta": beta, "se": se, "nobs": int(nobs), "cities": int(n_groups)}

def estimate(panel: pd.DataFrame, outcome: str) -> pd.DataFrame:
    # Growth is already 100 times the log change; ratios are fractions.
    multiplier = 100.0 if outcome == "claim_ratio" else 1.0
    rows: list[dict[str, object]] = []
    for metric in METRICS:
        var = metric["variable"]
        scale = mean_city_sd_all(panel, var)
        model = fit_ols_cluster(panel, outcome, [var, *CONTROLS])
        idx = model["names"].index(var)
        coef = float(model["beta"][idx])
        se = float(model["se"][idx])
        effect = coef * scale * multiplier
        effect_se = se * scale * multiplier
        pvalue = normal_pvalue(coef / se if se > 0 else np.nan)
        rows.append(
            {
                **metric,
                "effect": effect,
                "ci_low": effect - 1.96 * effect_se,
                "ci_high": effect + 1.96 * effect_se,
                "pvalue": pvalue,
                "stars": stars(pvalue),
                "scale_sd_all_cities": scale,
                "nobs": model["nobs"],
                "cities": model["cities"],
            }
        )
    return pd.DataFrame(rows)
