from __future__ import annotations

import numpy as np
import pandas as pd
import core  # noqa: E402

CONTROL_TERMS = ["insurance_density", "insurance_depth_calc"]

TERMS = ["Single", "Compound", *CONTROL_TERMS]

def estimate_fe_steps(panel: pd.DataFrame, variant: str) -> pd.DataFrame:
    samples = {
        "High-pressure": panel,
        "Entry": panel[panel["HighClaim_lag"].eq(0)].copy(),
        "Persistence": panel[panel["HighClaim_lag"].eq(1)].copy(),
    }
    rows: list[dict[str, object]] = []
    for outcome, risk in samples.items():
        result, cov, fitted_terms, meta = core.fit_twfe_cluster(risk, "HighClaim_city_p80", TERMS)
        beta = result["coef"].to_numpy(float)
        idx = {term: i for i, term in enumerate(fitted_terms)}
        vectors = {
            "Any-None": np.eye(len(fitted_terms))[idx["Single"]],
            "Multiple-One": (
                np.eye(len(fitted_terms))[idx["Compound"]]
                - np.eye(len(fitted_terms))[idx["Single"]]
            ),
        }
        for order, (contrast, weights) in enumerate(vectors.items()):
            stats = core.lincom(beta, cov, weights)
            rows.append(
                {
                    "baseline_variant": variant.upper(),
                    "outcome": outcome,
                    "contrast": contrast,
                    "contrast_label": {
                        "Any-None": "Single − None",
                        "Multiple-One": "Compound − Single",
                    }[contrast],
                    "step_order": order,
                    "estimate": stats["estimate"],
                    "estimate_pp": stats["estimate_pp"],
                    "ci_low_pp": stats["ci_low_pp"],
                    "ci_high_pp": stats["ci_high_pp"],
                    "p_value": stats["p_value"],
                    "N": int(meta["nobs"]),
                    "cities": int(meta["cities"]),
                    "fixed_effects": "city + year",
                    "clustered_se": "city",
                    "controls": "insurance_density + insurance_depth_calc",
                    "data_role": "FE-adjusted ladder jump",
                }
            )
    return pd.DataFrame(rows)
