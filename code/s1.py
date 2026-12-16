from __future__ import annotations
from prepare import stars
import baseline
import math
import numpy as np
import pandas as pd

HAZARDS = [
    ("TX35_excess", "Extreme heat"),
    ("precip_50mm_excess", "Heavy precipitation"),
    ("wind_10p8_excess", "Strong wind"),
]

CONTROLS = ["ln_pc_gdp", "ln_population"]

OUTCOMES = [
    ("claim_ratio", "Loss ratio (p.p.)", 100.0),
    ("ln_claim_paid", "ln(Paid claims)", 1.0),
    ("ln_premium", "ln(Premium income)", 1.0),
    ("claim_growth_pct", "Paid-claims growth (p.p.)", 1.0),
]

def normal_pvalue(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0)) if np.isfinite(z) else np.nan

def build_design(data: pd.DataFrame, regressors: list[str]) -> tuple[np.ndarray, list[str]]:
    pieces = [np.ones((len(data), 1), dtype=float), data[regressors].to_numpy(dtype=float)]
    names = ["const", *regressors]
    city = pd.get_dummies(data["city_name_norm"], prefix="city", drop_first=True, dtype=float)
    year = pd.get_dummies(data["year"].astype(int), prefix="year", drop_first=True, dtype=float)
    if not city.empty:
        pieces.append(city.to_numpy(dtype=float))
        names.extend(city.columns.tolist())
    if not year.empty:
        pieces.append(year.to_numpy(dtype=float))
        names.extend(year.columns.tolist())
    return np.column_stack(pieces), names

def fit_clustered(data: pd.DataFrame, outcome: str, cluster: str) -> dict[str, object]:
    regressors = [v for v, _ in HAZARDS] + CONTROLS
    needed = [outcome, "city_name_norm", "year", cluster, *regressors]
    work = data.dropna(subset=needed).copy().reset_index(drop=True)
    y = work[outcome].to_numpy(dtype=float)
    x, names = build_design(work, regressors)
    inv = np.linalg.pinv(x.T @ x)
    beta = inv @ x.T @ y
    resid = y - x @ beta
    groups = work[cluster].astype(str).to_numpy()
    meat = np.zeros((x.shape[1], x.shape[1]), dtype=float)
    for group in np.unique(groups):
        mask = groups == group
        score = x[mask].T @ resid[mask]
        meat += np.outer(score, score)
    nobs = len(work)
    rank = int(np.linalg.matrix_rank(x))
    n_groups = len(np.unique(groups))
    correction = (n_groups / (n_groups - 1)) * ((nobs - 1) / max(nobs - rank, 1))
    covariance = correction * inv @ meat @ inv
    se = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    ssr = float(resid @ resid)
    x_fe, _ = build_design(work, [])
    beta_fe = np.linalg.pinv(x_fe.T @ x_fe) @ x_fe.T @ y
    resid_fe = y - x_fe @ beta_fe
    ssr_fe = float(resid_fe @ resid_fe)
    centered = y - y.mean()
    tss = float(centered @ centered)
    r2 = 1.0 - ssr / tss
    adjusted_r2 = 1.0 - (ssr / max(nobs - rank, 1)) / (tss / max(nobs - 1, 1))
    return {
        "data": work,
        "names": names,
        "beta": beta,
        "se": se,
        "nobs": nobs,
        "cities": int(work["city_name_norm"].nunique()),
        "clusters": n_groups,
        "r2": r2,
        "adjusted_r2": adjusted_r2,
        "within_r2": 1.0 - ssr / ssr_fe,
    }

def estimate(panel: pd.DataFrame, cluster: str, cluster_label: str) -> pd.DataFrame:
    scales = {var: float(panel.groupby("city_name_norm")[var].std().mean()) for var, _ in HAZARDS}
    rows: list[dict[str, object]] = []
    for outcome, outcome_label, outcome_multiplier in OUTCOMES:
        model = fit_clustered(panel, outcome, cluster)
        for variable, hazard in HAZARDS:
            idx = model["names"].index(variable)
            raw_coefficient = float(model["beta"][idx])
            raw_se = float(model["se"][idx])
            pvalue = normal_pvalue(raw_coefficient / raw_se if raw_se > 0 else np.nan)
            display_multiplier = scales[variable] * outcome_multiplier
            coefficient = raw_coefficient * display_multiplier
            standard_error = raw_se * display_multiplier
            rows.append(
                {
                    "cluster_level": cluster_label,
                    "outcome": outcome,
                    "outcome_label": outcome_label,
                    "hazard": hazard,
                    "hazard_variable": variable,
                    "within_city_sd": scales[variable],
                    "raw_coefficient": raw_coefficient,
                    "raw_standard_error": raw_se,
                    "coefficient": coefficient,
                    "standard_error": standard_error,
                    "ci_low": coefficient - 1.96 * standard_error,
                    "ci_high": coefficient + 1.96 * standard_error,
                    "pvalue": pvalue,
                    "stars": stars(pvalue),
                    "N": model["nobs"],
                    "cities": model["cities"],
                    "clusters": model["clusters"],
                    "R2": model["r2"],
                    "adjusted_R2": model["adjusted_r2"],
                    "within_R2": model["within_r2"],
                }
            )
    return pd.DataFrame(rows)

def estimate_loss_ratio_city_trends(panel: pd.DataFrame) -> pd.DataFrame:
    """Estimate the added Table S3 loss-ratio column with city-specific trends."""
    model_module = baseline
    variables = [variable for variable, _ in HAZARDS]
    model = model_module.fit_ols_cluster(
        panel,
        "claim_ratio",
        [*variables, *CONTROLS],
        city_trends=True,
    )
    scales = {variable: float(panel.groupby("city_name_norm")[variable].std().mean()) for variable, _ in HAZARDS}
    rows: list[dict[str, object]] = []
    for variable, hazard in HAZARDS:
        idx = model["names"].index(variable)
        raw_coefficient = float(model["beta"][idx])
        raw_se = float(model["se"][idx])
        pvalue = normal_pvalue(raw_coefficient / raw_se if raw_se > 0 else np.nan)
        multiplier = scales[variable] * 100.0
        rows.append(
            {
                "cluster_level": "City",
                "outcome": "claim_ratio_city_trends",
                "outcome_label": "Loss ratio (p.p.)",
                "hazard": hazard,
                "hazard_variable": variable,
                "within_city_sd": scales[variable],
                "raw_coefficient": raw_coefficient,
                "raw_standard_error": raw_se,
                "coefficient": raw_coefficient * multiplier,
                "standard_error": raw_se * multiplier,
                "ci_low": (raw_coefficient - 1.96 * raw_se) * multiplier,
                "ci_high": (raw_coefficient + 1.96 * raw_se) * multiplier,
                "pvalue": pvalue,
                "stars": stars(pvalue),
                "N": model["nobs"],
                "cities": model["cities"],
                "clusters": model["cities"],
                "R2": np.nan,
                "adjusted_R2": np.nan,
                "within_R2": model["within_r2"],
            }
        )
    return pd.DataFrame(rows)
