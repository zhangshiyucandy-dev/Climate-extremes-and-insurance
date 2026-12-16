from __future__ import annotations

import numpy as np
import pandas as pd

def annual_market_scale(df: pd.DataFrame) -> pd.DataFrame:
    out = (
        df.groupby("year", observed=True)
        .agg(
            premium_income_total=("premium_income", "sum"),
            claim_paid_total=("claim_paid", "sum"),
            observed_cities=("city_code", "nunique"),
        )
        .reset_index()
    )
    # Source monetary values are million current RMB; divide by 1,000,000 for trillion RMB.
    out["premium_income_trillion_rmb"] = out["premium_income_total"] / 1_000_000.0
    out["claim_paid_trillion_rmb"] = out["claim_paid_total"] / 1_000_000.0
    return out

def stable_city_codes(df: pd.DataFrame) -> pd.Index:
    work = df.copy()
    work["valid"] = (work["premium_income"] > 0) & (work["claim_paid"] > 0)
    coverage = work.groupby("city_code").agg(
        n_year=("year", "nunique"),
        n_valid=("valid", "sum"),
        first_year=("year", "min"),
        last_year=("year", "max"),
    )
    return coverage[
        (coverage["n_year"] == 23)
        & (coverage["n_valid"] == 23)
        & (coverage["first_year"] == 2001)
        & (coverage["last_year"] == 2023)
    ].index

def annual_growth_series(df: pd.DataFrame) -> pd.DataFrame:
    annual = annual_market_scale(df).sort_values("year").copy()
    annual["claim_log_growth_pct"] = np.log(annual["claim_paid_total"]).diff() * 100.0
    annual["premium_log_growth_pct"] = np.log(annual["premium_income_total"]).diff() * 100.0
    annual["growth_gap_log_pp"] = annual["claim_log_growth_pct"] - annual["premium_log_growth_pct"]
    return annual

def fit_city_growth_gap(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    work = df[(df["claim_paid"] > 0) & (df["premium_income"] > 0)].copy()
    for city_code, part in work.groupby("city_code", observed=True, sort=False):
        data = part.sort_values("year").dropna(subset=["claim_paid", "premium_income"])
        if data["year"].nunique() < 10:
            continue
        x = (data["year"] - 2001).to_numpy(dtype=float)
        claim_beta = float(np.polyfit(x, np.log(data["claim_paid"].to_numpy(dtype=float)), 1)[0])
        premium_beta = float(np.polyfit(x, np.log(data["premium_income"].to_numpy(dtype=float)), 1)[0])
        gap_beta = claim_beta - premium_beta
        loss_ratio_beta = float(
            np.polyfit(x, np.log((data["claim_paid"] / data["premium_income"]).to_numpy(dtype=float)), 1)[0]
        )
        rows.append(
            {
                "city_code": int(city_code),
                "city_name_norm": data["city_name_norm"].dropna().iloc[0] if data["city_name_norm"].notna().any() else "",
                "province_name": data["province_name"].dropna().iloc[0] if data["province_name"].notna().any() else "",
                "n_years": int(data["year"].nunique()),
                "first_year": int(data["year"].min()),
                "last_year": int(data["year"].max()),
                "claim_beta_log_points_per_year": claim_beta,
                "premium_beta_log_points_per_year": premium_beta,
                "beta_gap_log_points_per_year": gap_beta,
                "beta_gap_log_pp_per_year": gap_beta * 100.0,
                "relative_growth_gap_percent_per_year": 100.0 * (np.exp(gap_beta) - 1.0),
                "loss_ratio_beta_log_points_per_year": loss_ratio_beta,
                "complete_2001_2023_positive": bool(
                    data["year"].nunique() == 23 and data["year"].min() == 2001 and data["year"].max() == 2023
                ),
            }
        )
    return pd.DataFrame(rows)
