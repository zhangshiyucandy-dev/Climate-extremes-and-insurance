from __future__ import annotations

import math
import numpy as np

def regularized_gamma_q(a: float, x: float) -> float:
    """Regularized upper incomplete gamma Q(a, x), without scipy."""
    if a <= 0 or x < 0 or not np.isfinite(a + x):
        return np.nan
    if x == 0:
        return 1.0
    eps = 3e-14
    max_iter = 1000
    log_factor = -x + a * math.log(x) - math.lgamma(a)
    if x < a + 1:
        ap = a
        term = 1 / a
        total = term
        for _ in range(max_iter):
            ap += 1
            term *= x / ap
            total += term
            if abs(term) < abs(total) * eps:
                break
        p = total * math.exp(log_factor)
        return float(min(max(1 - p, 0.0), 1.0))
    tiny = 1e-300
    b = x + 1 - a
    c = 1 / tiny
    d = 1 / b
    h = d
    for i in range(1, max_iter + 1):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < eps:
            break
    q = math.exp(log_factor) * h
    return float(min(max(q, 0.0), 1.0))

def chi2_sf(stat: float, df: int) -> float:
    if not np.isfinite(stat) or stat < 0 or df <= 0:
        return np.nan
    return regularized_gamma_q(df / 2, stat / 2)

def critical_975(df):
    """Large-df Student t quantile for the monetary contrast (312 df)."""
    from statistics import NormalDist
    if df < 100:
        raise ValueError('Use an exact t quantile for a smaller sample')
    z = NormalDist().inv_cdf(.975)
    return (z + (z**3+z)/(4*df) + (5*z**5+16*z**3+3*z)/(96*df**2)
            + (3*z**7+19*z**5+17*z**3-15*z)/(384*df**3))
