from __future__ import annotations

import numpy as np
import pandas as pd

def construct_panel(raw: pd.DataFrame, lines: list[str]) -> pd.DataFrame:
    use = ["city_name_norm", "year", "line", "loss_ratio", "CompoundCount"]
    data = raw[use].copy()
    data = data[data["line"].isin(lines)].copy()
    for col in ["year", "loss_ratio", "CompoundCount"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=use).copy()
    data["city_id"] = data["city_name_norm"].astype(str)
    data["year"] = data["year"].astype(int)
    counts = data.groupby(["city_id", "line"], observed=True)["loss_ratio"].transform("size")
    data = data[counts >= 5].copy()
    cutoff = data.groupby(["city_id", "line"], observed=True)["loss_ratio"].transform(lambda x: x.quantile(.8))
    data["high_claim"] = data["loss_ratio"].gt(cutoff).astype(float)
    data["Single"] = data["CompoundCount"].eq(1).astype(float)
    data["Compound"] = data["CompoundCount"].ge(2).astype(float)
    data["city_line"] = data["city_id"] + "||" + data["line"]
    data["line_year"] = data["line"] + "||" + data["year"].astype(str)
    data["city_year"] = data["city_id"] + "||" + data["year"].astype(str)
    return data.reset_index(drop=True)

def within_transform(values: np.ndarray, groups: list[pd.Series], max_iter: int = 1000, tol: float = 1e-11) -> np.ndarray:
    out = np.asarray(values, dtype=float).copy()
    if out.ndim == 1:
        out = out[:, None]
    aligned = [pd.Series(group.to_numpy(), index=pd.RangeIndex(len(group))) for group in groups]
    for _ in range(max_iter):
        old = out.copy()
        for group in aligned:
            frame = pd.DataFrame(out, index=pd.RangeIndex(len(group)))
            out -= frame.groupby(group, observed=True).transform("mean").to_numpy()
        if float(np.max(np.abs(out - old))) < tol:
            return out
    raise RuntimeError("High-dimensional FE residualization did not converge")

def pooled_rank(reg):
    """Rank of city-line, city-year and line-year effects on the observed rows."""
    # City-specific blocks are disjoint. Only the line-year indicators left
    # after projection onto those blocks can add independent parameters.
    codes, levels = pd.factorize(reg['line_year'])
    gram = np.zeros((len(levels), len(levels)))
    rank = 0
    for idx in reg.groupby('city_id', sort=False).indices.values():
        local = pd.get_dummies(reg.iloc[idx][['city_line', 'city_year']], dtype=float).to_numpy()
        u, singular, _ = np.linalg.svd(local, full_matrices=False)
        basis = u[:, singular > 1e-9]
        rank += basis.shape[1]
        cols = codes[idx]
        assert len(np.unique(cols)) == len(cols)
        gram[np.ix_(cols, cols)] += np.eye(len(idx)) - basis @ basis.T
    return rank + np.linalg.matrix_rank(gram, tol=1e-7)


def line_fit(reg, xcols, pooled=False):
    """City-clustered OLS, counting the full rank of the absorbed effects."""
    groups = [reg.city_line, reg.line_year, reg.city_year] if pooled else [reg.city_id, reg.year]
    if pooled:
        fe_rank = pooled_rank(reg)
    else:
        years = pd.get_dummies(reg.year, dtype=float)
        fe_rank = reg.city_id.nunique() + np.linalg.matrix_rank(
            years - years.groupby(reg.city_id).transform('mean'), tol=1e-8)
    y = within_transform(reg.high_claim.to_numpy(float), groups).ravel()
    x = within_transform(reg[xcols].to_numpy(float), groups)
    n, k = x.shape
    if np.linalg.matrix_rank(x) != k:
        raise ValueError('Line model is rank deficient')
    inv = np.linalg.pinv(x.T @ x)
    beta = inv @ x.T @ y
    residual = y - x @ beta
    meat = np.zeros((k, k))
    for idx in reg.groupby('city_id', sort=False).indices.values():
        score = x[idx].T @ residual[idx]
        meat += np.outer(score, score)
    cities = reg.city_id.nunique()
    df = n - fe_rank - k
    if df <= 0 or cities <= 1:
        raise ValueError('Insufficient residual degrees of freedom or clusters')
    correction = cities / (cities - 1) * (n - 1) / df
    return beta, correction * inv @ meat @ inv, y, residual, n, cities
