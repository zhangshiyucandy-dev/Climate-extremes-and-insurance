from __future__ import annotations

import numpy as np
import pandas as pd
from line_base import within_transform

LINES = [
    "Enterprise property", "Motor vehicle", "Cargo transport", "Liability",
    "Credit guarantee", "Agriculture", "Engineering", "Accident injury",
    "Short-term health", "Other",
]

TARGET_LINES = ["Agriculture", "Enterprise property"]

STATES = ["H", "P", "W", "H+P", "H+W", "P+W", "H+P+W"]

STATE_TERMS = ["D_heat", "D_precip", "D_wind", "D_heat_precip", "D_heat_wind", "D_precip_wind", "D_triple"]

CONTROLS = ["ln_pc_gdp", "ln_population"]

N_BOOT = 1000

SEED = 20260811

def fit_beta_arrays(y: np.ndarray, x: np.ndarray, city: np.ndarray, year: np.ndarray) -> np.ndarray:
    yw = within_transform(y, [pd.Series(city), pd.Series(year)]).ravel()
    xw = within_transform(x, [pd.Series(city), pd.Series(year)])
    if np.linalg.matrix_rank(xw) != xw.shape[1]:
        raise ValueError("Rank-deficient bootstrap draw")
    return np.linalg.pinv(xw.T @ xw) @ (xw.T @ yw)

def bootstrap_composition(sub: pd.DataFrame, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w = sub.dropna(subset=["high_claim", "city_id", "year", *STATE_TERMS, *CONTROLS]).copy()
    xcols = [*STATE_TERMS, *CONTROLS]
    groups = []
    for _city, g in w.groupby("city_id", observed=True, sort=False):
        groups.append((g.high_claim.to_numpy(float), g[xcols].to_numpy(float), g.year.to_numpy(int)))
    y = w.high_claim.to_numpy(float)
    x = w[xcols].to_numpy(float)
    city = pd.factorize(w.city_id, sort=False)[0]
    year = w.year.to_numpy(int)
    point = fit_beta_arrays(y, x, city, year)
    draws = np.empty((N_BOOT, len(STATE_TERMS)), dtype=float)
    n_city = len(groups)
    for b in range(N_BOOT):
        sampled = rng.integers(0, n_city, size=n_city)
        ys, xs, years, boot_ids = [], [], [], []
        for boot_city, source_city in enumerate(sampled):
            gy, gx, gyr = groups[source_city]
            ys.append(gy); xs.append(gx); years.append(gyr)
            boot_ids.append(np.full(len(gy), boot_city, dtype=int))
        draws[b] = fit_beta_arrays(np.concatenate(ys), np.vstack(xs), np.concatenate(boot_ids), np.concatenate(years))[:len(STATE_TERMS)]
    return 100 * point[:len(STATE_TERMS)], 100 * draws
