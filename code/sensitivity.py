from __future__ import annotations

import numpy as np
import pandas as pd
import core  # noqa: E402

Q_GRID = list(range(70, 91))

CONTROL_TERMS = core.CONTROL_TERMS

BASE_TERMS = ["Single", "Compound", *CONTROL_TERMS]

def add_threshold_state(panel: pd.DataFrame, q: int) -> pd.DataFrame:
    work = panel.copy()
    cutoff = work.groupby("city_name_norm")["LossRatio"].transform(lambda s: s.quantile(q / 100.0))
    outcome = f"HighPressure_p{q}"
    lag = f"HighPressure_p{q}_lag"
    work[outcome] = np.where(work["LossRatio"].notna() & cutoff.notna(), (work["LossRatio"] > cutoff).astype(float), np.nan)
    work[lag] = work.groupby("city_name_norm")[outcome].shift(1)
    work.loc[~work["is_consecutive_lag"], lag] = np.nan
    return work

def fit_adjacent_contrasts(
    data: pd.DataFrame,
    outcome_var: str,
    *,
    figure_id: str,
    panel_label: str,
    outcome_label: str,
    threshold_q: int | float | None,
    risk_set_n: int,
    scale: float,
    specification_note: str,
) -> list[dict[str, object]]:
    result, cov, fitted_terms, meta = core.fit_twfe_cluster(data, outcome_var, BASE_TERMS)
    beta = result["coef"].to_numpy(float)
    idx = {term: i for i, term in enumerate(fitted_terms)}
    vectors = {
        "Single − None": np.eye(len(fitted_terms))[idx["Single"]],
        "Compound − Single": (
            np.eye(len(fitted_terms))[idx["Compound"]]
            - np.eye(len(fitted_terms))[idx["Single"]]
        ),
    }
    rows = []
    for contrast, weights in vectors.items():
        stats = core.lincom(beta, cov, weights)
        rows.append(
            {
                "figure_id": figure_id,
                "panel": panel_label,
                "outcome": outcome_label,
                "threshold_q": threshold_q,
                "contrast": contrast,
                "estimate": stats["estimate"],
                "estimate_pp": stats["estimate"] * scale,
                "ci_low": stats["ci_low"],
                "ci_high": stats["ci_high"],
                "ci_low_pp": stats["ci_low"] * scale,
                "ci_high_pp": stats["ci_high"] * scale,
                "p_value": stats["p_value"],
                "N": int(meta["nobs"]),
                "risk_set_N": int(risk_set_n),
                "cities": int(meta["cities"]),
                "specification_note": specification_note,
            }
        )
    return rows

def estimate_threshold_sensitivity(panel: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    panel_labels = {"High-pressure": "A", "Entry": "B", "Persistence": "C"}
    for q in Q_GRID:
        work = add_threshold_state(panel, q)
        outcome = f"HighPressure_p{q}"
        lag = f"HighPressure_p{q}_lag"
        samples = {
            "High-pressure": work,
            "Entry": work[work[lag].eq(0)].copy(),
            "Persistence": work[work[lag].eq(1)].copy(),
        }
        for outcome_label, risk in samples.items():
            risk_set_n = int(risk[outcome].notna().sum())
            rows.extend(
                fit_adjacent_contrasts(
                    risk,
                    outcome,
                    figure_id="S-Fig. 3c",
                    panel_label=panel_labels[outcome_label],
                    outcome_label=outcome_label,
                    threshold_q=q,
                    risk_set_n=risk_set_n,
                    scale=100.0,
                    specification_note=(
                        "LPM; city FE + year FE; controls: insurance density and insurance depth; "
                        "SE clustered by city; within-city loss-ratio cutoff over 2001–2023"
                    ),
                )
            )
    return pd.DataFrame(rows)
