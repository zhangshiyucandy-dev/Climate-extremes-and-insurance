from __future__ import annotations
from prepare import stars

import math
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

HAZARD_ORDER = ["H", "P", "W"]

HAZARDS = [
    ("H", "TX35_excess", "Extreme heat", "#FF7F7F"),
    ("P", "precip_50mm_excess", "Heavy precipitation", "#2E86C1"),
    ("W", "wind_10p8_excess", "Strong wind", "#2D7A6B"),
]

HAZARD_LABELS = {code: label for code, _, label, _ in HAZARDS}

HAZARD_COLORS = {code: color for code, _, _, color in HAZARDS}

CONTROLS = ["ln_pc_gdp", "ln_population"]

TIME_LABELS = ["0", "1", "2"]

PANEL_TITLE_SIZE = 14

AXIS_LABEL_SIZE = 13

TICK_SIZE = 12

ZERO_COLOR = "#B8C0C8"

SPINE_COLOR = "#4B5563"

ERRORBAR_WIDTH = 2.35

ERRORBAR_CAPSIZE = 4.2

DYNAMIC_LINE_WIDTH = 2.45

def setup_fonts() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42

def normal_pvalue(z: float) -> float:
    if not np.isfinite(z):
        return np.nan
    return math.erfc(abs(z) / math.sqrt(2.0))

def positive_city_sd(panel: pd.DataFrame, variable: str) -> float:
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
    return {"names": names, "beta": beta, "cov": cov, "se": se, "nobs": int(nobs), "cities": int(n_groups)}

def scale_effect(coef: float, se: float, scale: float, unit: str) -> tuple[float, float, float]:
    scaled = coef * scale
    scaled_se = se * scale
    if unit == "pp":
        effect = scaled * 100.0
        effect_se = scaled_se * 100.0
    else:
        effect = (math.exp(scaled) - 1.0) * 100.0
        effect_se = math.exp(scaled) * scaled_se * 100.0
    return effect, effect - 1.96 * effect_se, effect + 1.96 * effect_se

def estimate_current(panel: pd.DataFrame, scales: dict[str, float]) -> pd.DataFrame:
    hazard_vars = [var for _, var, _, _ in HAZARDS]
    outcomes = [
        ("claim_ratio", "Loss ratio", "pp"),
        ("ln_claim_paid", "Claim payments", "pct"),
        ("ln_premium", "Premium income", "pct"),
    ]
    rows: list[dict[str, object]] = []
    for outcome, outcome_label, unit in outcomes:
        model = fit_ols_cluster(panel, outcome, [*hazard_vars, *CONTROLS])
        for hazard, var, hazard_label, _ in HAZARDS:
            idx = model["names"].index(var)
            coef = float(model["beta"][idx])
            se = float(model["se"][idx])
            effect, lo, hi = scale_effect(coef, se, scales[var], unit)
            pvalue = normal_pvalue(coef / se if se > 0 else np.nan)
            rows.append(
                {
                    "panel": "A/B",
                    "outcome": outcome,
                    "outcome_label": outcome_label,
                    "hazard": hazard,
                    "hazard_var": var,
                    "hazard_label": hazard_label,
                    "effect": effect,
                    "ci_low": lo,
                    "ci_high": hi,
                    "unit": "percentage points" if unit == "pp" else "percent",
                    "pvalue": pvalue,
                    "stars": stars(pvalue),
                    "scale_sd_positive": scales[var],
                    "nobs": model["nobs"],
                    "cities": model["cities"],
                }
            )
    return pd.DataFrame(rows)

def estimate_lossratio_dynamics(panel: pd.DataFrame, scales: dict[str, float]) -> pd.DataFrame:
    lag_terms: list[str] = []
    term_map: dict[tuple[str, int], str] = {}
    for hazard, var, _, _ in HAZARDS:
        for horizon in [0, 1, 2]:
            term = var if horizon == 0 else f"L{horizon}_{var}"
            lag_terms.append(term)
            term_map[(hazard, horizon)] = term

    model = fit_ols_cluster(panel, "claim_ratio", [*lag_terms, *CONTROLS])
    names = model["names"]
    beta = model["beta"]
    cov = model["cov"]
    rows: list[dict[str, object]] = []

    for hazard, var, hazard_label, _ in HAZARDS:
        scale = scales[var]
        indices = [names.index(term_map[(hazard, horizon)]) for horizon in [0, 1, 2]]
        for horizon in [0, 1, 2]:
            term = term_map[(hazard, horizon)]
            idx = names.index(term)
            coef = float(beta[idx])
            se = float(math.sqrt(max(cov[idx, idx], 0.0)))
            effect, lo, hi = scale_effect(coef, se, scale, "pp")
            pvalue = normal_pvalue(coef / se if se > 0 else np.nan)
            rows.append(
                {
                    "panel": "C",
                    "outcome": "claim_ratio",
                    "outcome_label": "Loss ratio",
                    "hazard": hazard,
                    "hazard_var": var,
                    "hazard_label": hazard_label,
                    "effect_type": "single_period",
                    "horizon": horizon,
                    "effect": effect,
                    "ci_low": lo,
                    "ci_high": hi,
                    "unit": "percentage points",
                    "pvalue": pvalue,
                    "stars": stars(pvalue),
                    "scale_sd_positive": scale,
                    "nobs": model["nobs"],
                    "cities": model["cities"],
                }
            )
        for horizon in [0, 1, 2]:
            idxs = indices[: horizon + 1]
            weights = np.zeros(len(names), dtype=float)
            weights[idxs] = 1.0
            coef = float(weights @ beta)
            se = float(math.sqrt(max(weights @ cov @ weights, 0.0)))
            effect, lo, hi = scale_effect(coef, se, scale, "pp")
            pvalue = normal_pvalue(coef / se if se > 0 else np.nan)
            rows.append(
                {
                    "panel": "C",
                    "outcome": "claim_ratio",
                    "outcome_label": "Loss ratio",
                    "hazard": hazard,
                    "hazard_var": var,
                    "hazard_label": hazard_label,
                    "effect_type": "cumulative",
                    "horizon": horizon,
                    "effect": effect,
                    "ci_low": lo,
                    "ci_high": hi,
                    "unit": "percentage points",
                    "pvalue": pvalue,
                    "stars": stars(pvalue),
                    "scale_sd_positive": scale,
                    "nobs": model["nobs"],
                    "cities": model["cities"],
                }
            )
    return pd.DataFrame(rows)

def style_coef_axis(ax: plt.Axes) -> None:
    ax.axvline(0, color=ZERO_COLOR, linewidth=0.95, linestyle="--", zorder=1)
    ax.grid(False)
    for spine in ["top", "right", "left", "bottom"]:
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_color(SPINE_COLOR)
        ax.spines[spine].set_linewidth(0.9)
    ax.tick_params(axis="both", labelsize=TICK_SIZE, width=0.9, length=4.5, color="#111111")

def style_dynamic_axis(ax: plt.Axes) -> None:
    ax.axhline(0, color=ZERO_COLOR, linewidth=0.95, linestyle="--", zorder=1)
    ax.grid(False)
    for spine in ["top", "right", "left", "bottom"]:
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_color(SPINE_COLOR)
        ax.spines[spine].set_linewidth(0.9)
    ax.tick_params(axis="both", labelsize=TICK_SIZE, width=0.9, length=4.5, color="#111111")

def set_xlim_from_ci(ax: plt.Axes, data: pd.DataFrame, pad_left: float = 0.10, pad_right: float = 0.20) -> None:
    x_min = min(float(data["ci_low"].min()), 0.0)
    x_max = max(float(data["ci_high"].max()), 0.0)
    span = max(x_max - x_min, 0.1)
    ax.set_xlim(x_min - pad_left * span, x_max + pad_right * span)

def shared_ylim(data: pd.DataFrame, pad: float = 0.15) -> tuple[float, float]:
    y_min = min(float(data["ci_low"].min()), 0.0)
    y_max = max(float(data["ci_high"].max()), 0.0)
    span = max(y_max - y_min, 0.1)
    return y_min - pad * span, y_max + pad * span

def draw_horizontal_point(
    ax: plt.Axes,
    x: float,
    lo: float,
    hi: float,
    y: float,
    color: str,
    marker: str,
    label: str | None = None,
) -> None:
    ax.errorbar(
        x,
        y,
        xerr=np.array([[x - lo], [hi - x]]),
        fmt=marker,
        color=color,
        ecolor=color,
        elinewidth=ERRORBAR_WIDTH,
        capsize=ERRORBAR_CAPSIZE,
        capthick=ERRORBAR_WIDTH,
        markersize=7.8,
        label=label,
        zorder=3,
    )

def plot_dynamic_annual(ax: plt.Axes, single: pd.DataFrame, color: str, *, connect: bool = True) -> None:
    single = single.sort_values("horizon")
    x = single["horizon"].to_numpy(dtype=int)
    y = single["effect"].to_numpy(dtype=float)
    lo = single["ci_low"].to_numpy(dtype=float)
    hi = single["ci_high"].to_numpy(dtype=float)
    if connect:
        ax.plot(x, y, color=color, linestyle="-", linewidth=DYNAMIC_LINE_WIDTH, alpha=0.95, zorder=2)
    ax.errorbar(
        x,
        y,
        yerr=np.vstack([y - lo, hi - y]),
        fmt="o",
        color=color,
        ecolor=color,
        elinewidth=ERRORBAR_WIDTH,
        capsize=ERRORBAR_CAPSIZE,
        capthick=ERRORBAR_WIDTH,
        markersize=6.8,
        alpha=0.95,
        zorder=3,
    )

def plot_figure(current: pd.DataFrame, dynamics: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(15.0, 8.7))
    outer = fig.add_gridspec(2, 1, height_ratios=[0.88, 1.17], hspace=0.36)
    top = outer[0].subgridspec(1, 2, width_ratios=[0.45, 0.55], wspace=0.34)
    bottom = outer[1].subgridspec(1, 3, wspace=0.28)

    y_pos = np.arange(len(HAZARD_ORDER))
    ax_a = fig.add_subplot(top[0, 0])
    data_a = current[current["outcome"].eq("claim_ratio")].set_index("hazard").loc[HAZARD_ORDER].reset_index()
    for i, row in data_a.iterrows():
        draw_horizontal_point(
            ax_a,
            float(row["effect"]),
            float(row["ci_low"]),
            float(row["ci_high"]),
            y_pos[i],
            HAZARD_COLORS[row["hazard"]],
            "o",
        )
    set_xlim_from_ci(ax_a, data_a)
    style_coef_axis(ax_a)
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([HAZARD_LABELS[h].replace(" ", "\n") for h in HAZARD_ORDER], linespacing=1.05)
    ax_a.invert_yaxis()
    ax_a.text(0.5, 1.025, "Contemporaneous effects on loss ratio", transform=ax_a.transAxes, ha="center", va="bottom", fontsize=PANEL_TITLE_SIZE)
    ax_a.set_xlabel("Change (p.p. per SD)", fontsize=AXIS_LABEL_SIZE)

    ax_b = fig.add_subplot(top[0, 1])
    data_b = current[current["outcome"].isin(["ln_claim_paid", "ln_premium"])].copy()
    offsets = {"ln_claim_paid": -0.13, "ln_premium": 0.13}
    markers = {"ln_claim_paid": "o", "ln_premium": "s"}
    labels = {"ln_claim_paid": "Claim payments", "ln_premium": "Premium income"}
    for outcome in ["ln_claim_paid", "ln_premium"]:
        rows = data_b[data_b["outcome"].eq(outcome)].set_index("hazard").loc[HAZARD_ORDER].reset_index()
        for i, row in rows.iterrows():
            draw_horizontal_point(
                ax_b,
                float(row["effect"]),
                float(row["ci_low"]),
                float(row["ci_high"]),
                y_pos[i] + offsets[outcome],
                HAZARD_COLORS[row["hazard"]],
                markers[outcome],
                labels[outcome] if i == 0 else None,
            )
    set_xlim_from_ci(ax_b, data_b)
    style_coef_axis(ax_b)
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([HAZARD_LABELS[h].replace(" ", "\n") for h in HAZARD_ORDER], linespacing=1.05)
    ax_b.invert_yaxis()
    ax_b.set_xlim(-0.5, 2.0)
    ax_b.text(0.5, 1.025, "Effects on claim payments and premium income", transform=ax_b.transAxes, ha="center", va="bottom", fontsize=PANEL_TITLE_SIZE)
    ax_b.set_xlabel("Change (% per SD)", fontsize=AXIS_LABEL_SIZE)
    legend_handles = [
        Line2D([0], [0], marker="o", linestyle="None", markerfacecolor="#4B5563", markeredgecolor="#4B5563", markersize=9, label="Claim payments"),
        Line2D([0], [0], marker="s", linestyle="None", markerfacecolor="#4B5563", markeredgecolor="#4B5563", markersize=9, label="Premium income"),
    ]
    ax_b.legend(handles=legend_handles, frameon=False, loc="upper right", fontsize=12)

    dyn_lr = dynamics[
        dynamics["outcome"].eq("claim_ratio")
        & dynamics["effect_type"].eq("cumulative")
        & dynamics["horizon"].isin([0, 1, 2])
    ].copy()
    y_min, y_max = shared_ylim(dyn_lr, pad=0.10)
    ylim = (min(y_min, -0.85), max(y_max, 1.05))
    dyn_axes: list[plt.Axes] = []
    for hazard in HAZARD_ORDER:
        ax = fig.add_subplot(bottom[0, len(dyn_axes)], sharey=dyn_axes[0] if dyn_axes else None)
        dyn_axes.append(ax)
        h_single = dyn_lr[dyn_lr["hazard"].eq(hazard)]
        plot_dynamic_annual(ax, h_single, HAZARD_COLORS[hazard])
        ax.set_ylim(*ylim)
        ax.set_xlim(-0.22, 2.22)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(TIME_LABELS)
        ax.set_title("Cumulative effects on loss ratio", fontsize=PANEL_TITLE_SIZE, pad=8)
        ax.set_xlabel("Years after exposure", fontsize=AXIS_LABEL_SIZE)
        ax.set_ylabel("Cumulative effect (p.p. per SD)", fontsize=AXIS_LABEL_SIZE)
        style_dynamic_axis(ax)
        hazard_handle = Line2D(
            [0],
            [0],
            color=HAZARD_COLORS[hazard],
            marker="o",
            markerfacecolor=HAZARD_COLORS[hazard],
            markeredgecolor=HAZARD_COLORS[hazard],
            linewidth=DYNAMIC_LINE_WIDTH,
            markersize=6.8,
            label=HAZARD_LABELS[hazard],
        )
        ax.legend(
            handles=[hazard_handle],
            frameon=False,
            loc="lower right",
            fontsize=11.5,
            handlelength=1.45,
            handletextpad=0.5,
            borderaxespad=0.35,
        )
    fig.subplots_adjust(left=0.14, right=0.985, top=0.91, bottom=0.11)
    fig.savefig(OUT_PNG, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
