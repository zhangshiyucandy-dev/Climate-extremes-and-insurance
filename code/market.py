from __future__ import annotations
import math
from distributions import chi2_sf

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

RELATIVE_YEARS = [0, 1, 2, 3]

HAZARDS = ["hot", "wet", "wind"]

HAZARD_LABELS = {"hot": "Extreme heat", "wet": "Heavy rain", "wind": "Strong wind"}

RAW_COLUMNS = {
    "hot": "temp_TX35_excess",
    "wet": "precip_50mm_excess",
    "wind": "wind_10p8_excess",
}

RAW_UNITS = {
    "hot": "one TX35 excess unit (degree C-day)",
    "wet": "one 50-mm precipitation excess unit (mm)",
    "wind": "one 10.8-m/s hourly wind excess unit (m/s-hour)",
}

OUTCOME_LABELS = {
    "dln_premium_relative": "Premium growth relative to national trend",
    "dln_density": "Insurance density growth relative to national trend",
    "dln_depth": "Insurance depth growth relative to national trend",
}

def setup_style() -> None:
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 600,
        }
    )

def raw_scale_table(panel: pd.DataFrame, level: str) -> pd.DataFrame:
    rows = []
    for hazard in HAZARDS:
        values = panel[f"{hazard}_raw"].dropna()
        q25, q75 = values.quantile([0.25, 0.75])
        rows.append(
            {
                "level": level,
                "hazard": hazard,
                "source_column": RAW_COLUMNS[hazard],
                "raw_unit": RAW_UNITS[hazard],
                "N": len(values),
                "mean": values.mean(),
                "sd": values.std(ddof=1),
                "p25": q25,
                "median": values.median(),
                "p75": q75,
                "IQR": q75 - q25,
                "p95": values.quantile(0.95),
                "p99": values.quantile(0.99),
                "max": values.max(),
                "share_zero": values.eq(0).mean(),
            }
        )
    return pd.DataFrame(rows)

def city_mean_within_raw_sd(panel: pd.DataFrame) -> pd.DataFrame:
    """Mean city-specific temporal SD over the 2001-2023 analysis period."""
    rows = []
    for hazard in HAZARDS:
        column = f"{hazard}_raw"
        city_sds = panel.groupby("city_code", sort=False)[column].std(ddof=1)
        rows.append(
            {
                "hazard": hazard,
                "source_column": RAW_COLUMNS[hazard],
                "analysis_years": "2001-2023",
                "insurance_cities": city_sds.notna().sum(),
                "mean_within_city_sd": city_sds.mean(),
                "raw_unit": RAW_UNITS[hazard],
            }
        )
    return pd.DataFrame(rows)

def add_dynamic_regressors(panel: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    out = panel.sort_values(["entity", "year"]).copy()
    grouped = out.groupby("entity", observed=True)
    regressors: list[str] = []
    for hazard in HAZARDS:
        for relative_year in RELATIVE_YEARS:
            name = f"{hazard}_r{relative_year:+d}"
            out[name] = grouped[f"{hazard}_raw"].shift(relative_year)
            regressors.append(name)
    return out, regressors

def build_design(
    data: pd.DataFrame,
    regressors: list[str],
    *,
    entity_trends: bool,
) -> tuple[np.ndarray, list[str]]:
    parts = [np.ones((len(data), 1), dtype=float), data[regressors].to_numpy(float)]
    names = ["const", *regressors]
    entity_dummies = pd.get_dummies(data.entity, prefix="entity", drop_first=True, dtype=float)
    year_dummies = pd.get_dummies(data.year.astype(int), prefix="year", drop_first=True, dtype=float)
    if not entity_dummies.empty:
        parts.append(entity_dummies.to_numpy(float))
        names.extend(entity_dummies.columns.tolist())
    if not year_dummies.empty:
        parts.append(year_dummies.to_numpy(float))
        names.extend(year_dummies.columns.tolist())
    if entity_trends and not entity_dummies.empty:
        trend = data.year.to_numpy(float) - data.year.mean()
        trend_terms = entity_dummies.mul(trend, axis=0)
        trend_terms.columns = [f"trend_{x}" for x in entity_dummies.columns]
        parts.append(trend_terms.to_numpy(float))
        names.extend(trend_terms.columns.tolist())
    return np.column_stack(parts), names

def fit_cluster_ols(
    panel: pd.DataFrame,
    outcome: str,
    regressors: list[str],
    *,
    cluster_column: str = "entity",
    entity_trends: bool = False,
    year_min: int | None = None,
    year_max: int | None = None,
    exclude_years: set[int] | None = None,
    balanced_entities: set[str] | None = None,
) -> dict[str, object]:
    data = panel.copy()
    if year_min is not None:
        data = data.loc[data.year.ge(year_min)]
    if year_max is not None:
        data = data.loc[data.year.le(year_max)]
    if exclude_years:
        data = data.loc[~data.year.isin(exclude_years)]
    if balanced_entities is not None:
        data = data.loc[data.entity.isin(balanced_entities)]
    data = data.dropna(subset=[outcome, "entity", "year", cluster_column, *regressors]).copy()
    y = data[outcome].to_numpy(float)
    x, names = build_design(data, regressors, entity_trends=entity_trends)
    xtx_inv = np.linalg.pinv(x.T @ x)
    beta = xtx_inv @ x.T @ y
    resid = y - x @ beta
    groups = data[cluster_column].astype(str).to_numpy()
    unique_groups = np.unique(groups)
    meat = np.zeros((x.shape[1], x.shape[1]), dtype=float)
    for group in unique_groups:
        mask = groups == group
        score = x[mask].T @ resid[mask]
        meat += np.outer(score, score)
    nobs = len(data)
    rank = int(np.linalg.matrix_rank(x))
    n_groups = len(unique_groups)
    correction = (n_groups / (n_groups - 1)) * ((nobs - 1) / max(nobs - rank, 1))
    cov = correction * xtx_inv @ meat @ xtx_inv
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    x_fe, _ = build_design(data, [], entity_trends=entity_trends)
    b_fe = np.linalg.pinv(x_fe.T @ x_fe) @ x_fe.T @ y
    ssr = float(np.sum(resid**2))
    ssr_fe = float(np.sum((y - x_fe @ b_fe) ** 2))
    within_r2 = 1 - ssr / ssr_fe if ssr_fe > 0 else np.nan
    return {
        "data": data,
        "names": names,
        "beta": beta,
        "cov": cov,
        "se": se,
        "nobs": nobs,
        "entities": data.entity.nunique(),
        "n_groups": n_groups,
        "cluster_column": cluster_column,
        "within_r2": within_r2,
        "critical_95": 1.96,
    }

def normal_pvalue(z: float) -> float:
    return float(math.erfc(abs(z) / math.sqrt(2))) if np.isfinite(z) else np.nan

def linear_combo(model: dict[str, object], terms: list[str]) -> tuple[float, float, float, float, float]:
    names = list(model["names"])
    weights = np.zeros(len(names), dtype=float)
    for term in terms:
        weights[names.index(term)] = 1.0
    beta = np.asarray(model["beta"], dtype=float)
    cov = np.asarray(model["cov"], dtype=float)
    estimate = float(weights @ beta)
    se = float(math.sqrt(max(weights @ cov @ weights, 0.0)))
    critical = float(model["critical_95"])
    return estimate, se, estimate - critical * se, estimate + critical * se, normal_pvalue(estimate / se)

def joint_wald(model: dict[str, object], terms: list[str]) -> tuple[float, int, float]:
    names = list(model["names"])
    idx = [names.index(term) for term in terms]
    beta = np.asarray(model["beta"], dtype=float)[idx]
    cov = np.asarray(model["cov"], dtype=float)[np.ix_(idx, idx)]
    stat = float(beta @ np.linalg.pinv(cov) @ beta)
    return stat, len(terms), chi2_sf(stat, len(terms))

def extract_results(
    model: dict[str, object],
    *,
    level: str,
    specification: str,
    outcome: str,
    scale: pd.DataFrame,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    coefficient_rows = []
    cumulative_rows = []
    joint_rows = []
    iqr_map = scale.set_index("hazard").IQR.to_dict()
    for hazard in HAZARDS:
        iqr = float(iqr_map[hazard])
        for relative_year in RELATIVE_YEARS:
            term = f"{hazard}_r{relative_year:+d}"
            estimate, se, low, high, pvalue = linear_combo(model, [term])
            coefficient_rows.append(
                {
                    "level": level,
                    "specification": specification,
                    "outcome": outcome,
                    "outcome_label": OUTCOME_LABELS[outcome],
                    "hazard": hazard,
                    "hazard_label": HAZARD_LABELS[hazard],
                    "raw_source_column": RAW_COLUMNS[hazard],
                    "raw_unit": RAW_UNITS[hazard],
                    "relative_year": relative_year,
                    "coefficient_per_raw_unit": estimate,
                    "clustered_se_per_raw_unit": se,
                    "ci95_low_per_raw_unit": low,
                    "ci95_high_per_raw_unit": high,
                    "IQR_2001_2023": iqr,
                    "effect_per_IQR": estimate * iqr,
                    "ci95_low_per_IQR": low * iqr,
                    "ci95_high_per_IQR": high * iqr,
                    "normal_pvalue": pvalue,
                    "N": model["nobs"],
                    "entities": model["entities"],
                    "clusters": model["n_groups"],
                    "cluster_column": model["cluster_column"],
                    "within_R2": model["within_r2"],
                }
            )
        for window, start, horizons in [
            ("event_through_h", 0, [0, 1, 2, 3]),
            ("future_only", 1, [1, 2, 3]),
        ]:
            for horizon in horizons:
                terms = [f"{hazard}_r{r:+d}" for r in range(start, horizon + 1)]
                estimate, se, low, high, pvalue = linear_combo(model, terms)
                cumulative_rows.append(
                    {
                        "level": level,
                        "specification": specification,
                        "outcome": outcome,
                        "outcome_label": OUTCOME_LABELS[outcome],
                        "hazard": hazard,
                        "hazard_label": HAZARD_LABELS[hazard],
                        "raw_source_column": RAW_COLUMNS[hazard],
                        "raw_unit": RAW_UNITS[hazard],
                        "window": window,
                        "start_year": start,
                        "horizon": horizon,
                        "coefficient_per_raw_unit": estimate,
                        "clustered_se_per_raw_unit": se,
                        "ci95_low_per_raw_unit": low,
                        "ci95_high_per_raw_unit": high,
                        "IQR_2001_2023": iqr,
                        "effect_per_IQR": estimate * iqr,
                        "ci95_low_per_IQR": low * iqr,
                        "ci95_high_per_IQR": high * iqr,
                        "normal_pvalue": pvalue,
                        "N": model["nobs"],
                        "entities": model["entities"],
                        "clusters": model["n_groups"],
                        "cluster_column": model["cluster_column"],
                        "within_R2": model["within_r2"],
                    }
                )
        for test, rels in [
            ("contemporaneous_0", [0]),
            ("future_1_3", [1, 2, 3]),
        ]:
            terms = [f"{hazard}_r{r:+d}" for r in rels]
            stat, df, pvalue = joint_wald(model, terms)
            joint_rows.append(
                {
                    "level": level,
                    "specification": specification,
                    "outcome": outcome,
                    "hazard": hazard,
                    "test": test,
                    "chi2_stat": stat,
                    "df": df,
                    "pvalue": pvalue,
                    "N": model["nobs"],
                    "entities": model["entities"],
                    "clusters": model["n_groups"],
                    "cluster_column": model["cluster_column"],
                }
            )
    return coefficient_rows, cumulative_rows, joint_rows

def plot_city_appendix_yearly_3x3_per_sd(
    coefficients: pd.DataFrame,
    mean_within_sd: pd.DataFrame,
    out_dir: Path,
) -> None:
    data = coefficients.loc[
        coefficients.specification.eq("main_raw")
        & coefficients.relative_year.isin([0, 1, 2, 3])
    ].copy()
    sd_map = mean_within_sd.set_index("hazard").mean_within_city_sd.to_dict()
    data["effect_per_baseline_sd"] = data.coefficient_per_raw_unit * data.hazard.map(sd_map)
    data["ci95_low_per_baseline_sd"] = data.ci95_low_per_raw_unit * data.hazard.map(sd_map)
    data["ci95_high_per_baseline_sd"] = data.ci95_high_per_raw_unit * data.hazard.map(sd_map)
    colors = {"hot": "#E64B35", "wet": "#2C7FB8", "wind": "#2E8B57"}
    outcomes = list(OUTCOME_LABELS)
    row_labels = {
        "dln_premium_relative": "Premium growth",
        "dln_density": "Insurance density growth",
        "dln_depth": "Insurance depth growth",
    }
    appendix_hazard_titles = {
        "hot": "Extreme heat",
        "wet": "Heavy precipitation",
        "wind": "Strong wind",
    }
    fig, axes = plt.subplots(3, 3, figsize=(17.5, 14.0), sharex=False)
    for row, outcome in enumerate(outcomes):
        for col, hazard in enumerate(HAZARDS):
            ax = axes[row, col]
            d = data.loc[data.outcome.eq(outcome) & data.hazard.eq(hazard)].sort_values("relative_year")
            x = d.relative_year.to_numpy(float)
            y = d.effect_per_baseline_sd.to_numpy(float)
            low = d.ci95_low_per_baseline_sd.to_numpy(float)
            high = d.ci95_high_per_baseline_sd.to_numpy(float)
            ax.axhline(0, color="#65717A", lw=0.9)
            ax.errorbar(
                x, y, yerr=np.vstack([y - low, high - y]), fmt="o-", lw=2.6,
                ms=8.5, capsize=4.0, elinewidth=2.2, capthick=2.2,
                color=colors[hazard],
            )
            ax.set_xticks([0, 1, 2, 3])
            ax.set_xticklabels(["0", "1", "2", "3"], fontsize=19)
            ax.tick_params(axis="y", labelsize=18)
            ax.grid(axis="y", color="#E4E8EB", lw=0.7)
            if row == 0:
                ax.set_title(appendix_hazard_titles[hazard], fontsize=26, weight="normal", pad=14)
            if col == 0:
                ax.text(
                    -0.33, 0.5, row_labels[outcome], transform=ax.transAxes,
                    rotation=90, ha="center", va="center", fontsize=22,
                    weight="normal", color="#111111", clip_on=False,
                )
                ax.text(
                    -0.255, 0.5, "relative to national trend", transform=ax.transAxes,
                    rotation=90, ha="center", va="center", fontsize=22,
                    weight="normal", color="#4F5962", clip_on=False,
                )
                ax.text(
                    -0.18, 0.5, "(log points per SD)", transform=ax.transAxes,
                    rotation=90, ha="center", va="center", fontsize=22,
                    weight="normal", color="#4F5962", clip_on=False,
                )
            if row == 2:
                ax.set_xlabel(
                    "Years after exposure", fontsize=25, weight="normal", labelpad=10
                )
    fig.tight_layout(rect=[0.015, 0.015, 1, 0.995], h_pad=2.5, w_pad=2.2)
    fig.savefig(out_dir / "Appendix_city_raw_excess_yearly_3x3_per_baseline_sd.png", bbox_inches="tight")
    plt.close(fig)

def plot_city_appendix_cumulative_1x3_per_sd(
    cumulative: pd.DataFrame,
    mean_within_sd: pd.DataFrame,
    out_dir: Path,
) -> None:
    data = cumulative.loc[
        cumulative.specification.eq("main_raw")
        & cumulative.window.eq("future_only")
        & cumulative.horizon.eq(3)
    ].copy()
    sd_map = mean_within_sd.set_index("hazard").mean_within_city_sd.to_dict()
    data["effect_per_baseline_sd"] = data.coefficient_per_raw_unit * data.hazard.map(sd_map)
    data["ci95_low_per_baseline_sd"] = data.ci95_low_per_raw_unit * data.hazard.map(sd_map)
    data["ci95_high_per_baseline_sd"] = data.ci95_high_per_raw_unit * data.hazard.map(sd_map)
    colors = {"hot": "#E64B35", "wet": "#2C7FB8", "wind": "#2E8B57"}
    outcomes = list(OUTCOME_LABELS)
    labels = {
        "dln_premium_relative": "Premium growth",
        "dln_density": "Insurance density growth",
        "dln_depth": "Insurance depth growth",
    }
    hazard_titles = {
        "hot": "Extreme heat",
        "wet": "Heavy precipitation",
        "wind": "Strong wind",
    }
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 7.2), sharey=True)
    for col, (ax, hazard) in enumerate(zip(axes, HAZARDS)):
        d = data.loc[data.hazard.eq(hazard)].set_index("outcome").reindex(outcomes).reset_index()
        y_pos = np.arange(len(outcomes))[::-1]
        x = d.effect_per_baseline_sd.to_numpy(float)
        low = d.ci95_low_per_baseline_sd.to_numpy(float)
        high = d.ci95_high_per_baseline_sd.to_numpy(float)
        ax.axvline(0, color="#65717A", lw=0.9)
        ax.errorbar(
            x, y_pos, xerr=np.vstack([x - low, high - x]), fmt="o", ms=8.5,
            capsize=4.0, elinewidth=2.2, capthick=2.2, color=colors[hazard],
        )
        ax.set_yticks(y_pos)
        if col == 0:
            ax.set_yticklabels([])
            for y, outcome in zip(y_pos, outcomes):
                ax.text(
                    -0.055, y + 0.065, labels[outcome],
                    transform=ax.get_yaxis_transform(), ha="right", va="center",
                    fontsize=20, weight="normal", color="#111111", clip_on=False,
                )
                ax.text(
                    -0.055, y - 0.075, "relative to national trend",
                    transform=ax.get_yaxis_transform(), ha="right", va="center",
                    fontsize=18.5, weight="normal", color="#4F5962", clip_on=False,
                )
        else:
            ax.tick_params(axis="y", labelleft=False)
        ax.tick_params(axis="x", labelsize=18)
        ax.grid(axis="x", color="#E4E8EB", lw=0.7)
        ax.set_title(hazard_titles[hazard], fontsize=26, weight="normal", pad=15)
        ax.set_xlabel(
            "Cumulative response\nover years 1\N{EN DASH}3 after exposure\n(log points per SD)",
            fontsize=19, weight="normal", labelpad=14,
        )
    fig.tight_layout(rect=[0.015, 0.02, 1, 0.995], w_pad=3.0)
    fig.savefig(out_dir / "Appendix_city_raw_excess_cumulative_1x3_per_baseline_sd.png", bbox_inches="tight")
    plt.close(fig)
