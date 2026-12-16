from __future__ import annotations

import math
import numpy as np
import pandas as pd

HAZARDS = [
    ("TX35_excess", "Extreme heat"),
    ("precip_50mm_excess", "Heavy precipitation"),
    ("wind_10p8_excess", "Strong wind"),
]

CONTROLS = ["ln_pc_gdp", "ln_population"]

def normal_pvalue(z: float) -> float:
    if not np.isfinite(z):
        return np.nan
    return math.erfc(abs(z) / math.sqrt(2.0))

def build_design(df: pd.DataFrame, regressors: list[str], *, city_trends: bool = False) -> tuple[np.ndarray, list[str]]:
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
    if city_trends and not city_dummies.empty:
        trend_terms = city_dummies.mul(df["trend_year"].to_numpy(dtype=float), axis=0)
        trend_terms.columns = [f"trend_{col}" for col in city_dummies.columns]
        x_parts.append(trend_terms.to_numpy(dtype=float))
        names.extend(trend_terms.columns.tolist())
    return np.column_stack(x_parts), names

def residual_ss(df: pd.DataFrame, outcome: str, regressors: list[str], *, city_trends: bool) -> tuple[float, int]:
    y = df[outcome].to_numpy(dtype=float)
    x, _ = build_design(df, regressors, city_trends=city_trends)
    beta = np.linalg.pinv(x.T @ x) @ x.T @ y
    resid = y - x @ beta
    return float(np.sum(resid**2)), int(np.linalg.matrix_rank(x))

def fit_ols_cluster(
    df: pd.DataFrame,
    outcome: str,
    regressors: list[str],
    *,
    city_trends: bool = False,
) -> dict[str, object]:
    data = df.dropna(subset=[outcome, "city_name_norm", "year", *regressors]).copy()
    y = data[outcome].to_numpy(dtype=float)
    x, names = build_design(data, regressors, city_trends=city_trends)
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
    ssr = float(np.sum(resid**2))
    ssr_fe_only, rank_fe_only = residual_ss(data, outcome, [], city_trends=city_trends)
    rank_full = n_params
    within_r2 = 1.0 - ssr / ssr_fe_only if ssr_fe_only > 0 else np.nan
    df_full = max(nobs - rank_full, 1)
    df_fe_only = max(nobs - rank_fe_only, 1)
    adj_within_r2 = 1.0 - (ssr / df_full) / (ssr_fe_only / df_fe_only) if ssr_fe_only > 0 else np.nan
    return {
        "data": data,
        "names": names,
        "beta": beta,
        "cov": cov,
        "se": se,
        "within_r2": within_r2,
        "adj_within_r2": adj_within_r2,
        "r2": within_r2,
        "nobs": int(nobs),
        "cities": int(n_groups),
    }

def linear_combo(model: dict[str, object], terms: list[str]) -> tuple[float, float, float]:
    names = list(model["names"])
    idx = [names.index(term) for term in terms]
    weights = np.zeros(len(names), dtype=float)
    weights[idx] = 1.0
    beta = np.asarray(model["beta"], dtype=float)
    cov = np.asarray(model["cov"], dtype=float)
    coef = float(weights @ beta)
    se = float(math.sqrt(max(weights @ cov @ weights, 0.0)))
    pvalue = normal_pvalue(coef / se if se > 0 else np.nan)
    return coef, se, pvalue
