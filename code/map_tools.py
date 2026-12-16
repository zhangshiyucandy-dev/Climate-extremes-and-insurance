from __future__ import annotations

import json
from prepare import INPUT
def segments():return json.loads((INPUT/"segments.json").read_text())
import math
import geopandas as gpd
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.collections import LineCollection

CLIMATE_CMAP = mcolors.LinearSegmentedColormap.from_list(
    'climate_raw_trend', ['#2F6F9F', '#DDEAF0', '#F8F5EF', '#D98D56', '#9B3F35'], N=256
)
INSURANCE_CMAP = mcolors.LinearSegmentedColormap.from_list(
    'insurance_trend_teal_purple', ['#1F6F78', '#BFD5D5', '#F2F1EC', '#A99BC6', '#4B2C6F'], N=256
)

def setup_china(ax: plt.Axes) -> None:
    xmin, xmax = 73, 135.5
    ymin, ymax = 17.5, 54.8
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    mid_lat = (ymin + ymax) / 2.0
    ax.set_aspect(1.0 / np.cos(np.deg2rad(mid_lat)))
    ax.set_axis_off()

def draw_mnr_scs_discontinuous_line(ax: plt.Axes) -> None:
    segments = json.loads((INPUT/"segments.json").read_text())
    if segments:
        ax.add_collection(LineCollection(segments, colors='#343A40', linewidths=1.05, capstyle='round', zorder=8))

def draw_south_china_sea_inset(ax: plt.Axes, provinces: gpd.GeoDataFrame, mapped: gpd.GeoDataFrame | None = None, *, column: str | None = None, cmap=None, norm=None, missing_hatch: bool = False, bounds: tuple[float, float, float, float] = (0.765, 0.030, 0.205, 0.255)) -> None:
    iax = ax.inset_axes(bounds)
    if mapped is not None and column is not None and column in mapped.columns:
        missing = {'color': '#F4F5F7', 'edgecolor': '#B8BDC3'}
        if missing_hatch:
            missing['hatch'] = '////'
        mapped.plot(column=column, ax=iax, cmap=cmap, norm=norm, linewidth=0.045, edgecolor='white', missing_kwds=missing)
    provinces.boundary.plot(ax=iax, color='#343A40', linewidth=0.42, alpha=0.98)
    draw_mnr_scs_discontinuous_line(iax)
    xmin, xmax = 105.0, 124.8
    ymin, ymax = 3.0, 25.0
    iax.set_xlim(xmin, xmax)
    iax.set_ylim(ymin, ymax)
    mid_lat = (ymin + ymax) / 2.0
    iax.set_aspect(1.0 / np.cos(np.deg2rad(mid_lat)))
    iax.set_xticks([])
    iax.set_yticks([])
    iax.set_facecolor('white')
    for spine in iax.spines.values():
        spine.set_visible(True)
        spine.set_color('#475467')
        spine.set_linewidth(0.45)

def normal_two_sided_p(z: float) -> float:
    return float(math.erfc(abs(z) / math.sqrt(2.0)))

def build_claim_ratio_trends(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    src = panel[['city_code', 'year', 'claim_ratio']].copy()
    for city_code, part in src.groupby('city_code', observed=True, sort=False):
        data = part.dropna(subset=['year', 'claim_ratio']).sort_values('year')
        first_year = int(data['year'].min()) if len(data) else np.nan
        last_year = int(data['year'].max()) if len(data) else np.nan
        complete_23 = len(data) == 23 and first_year == 2001 and last_year == 2023
        estimable = len(data) >= 3
        if estimable:
            x = data['year'].to_numpy(dtype=float)
            xc = x - x.mean()
            y = data['claim_ratio'].to_numpy(dtype=float) * 100.0
            slope, intercept = np.polyfit(xc, y, 1)
            resid = y - (slope * xc + intercept)
            sxx = float(np.sum(xc ** 2))
            sigma2 = float(np.sum(resid ** 2) / max(len(y) - 2, 1))
            se = math.sqrt(sigma2 / sxx) if sxx > 0 else np.nan
            z = slope / se if np.isfinite(se) and se > 0 else np.nan
            pval = normal_two_sided_p(z) if np.isfinite(z) else np.nan
            mean_pct = float(np.nanmean(y))
        else:
            slope = np.nan; se = np.nan; pval = np.nan; mean_pct = np.nan
        rows.append({
            'city_code': int(city_code),
            'n_years': int(len(data)),
            'first_year': first_year,
            'last_year': last_year,
            'claim_ratio_mean_percent': mean_pct,
            'claim_ratio_slope_pp_per_year': float(slope) if np.isfinite(slope) else np.nan,
            'claim_ratio_slope_se': float(se) if np.isfinite(se) else np.nan,
            'claim_ratio_slope_p_norm_approx': float(pval) if np.isfinite(pval) else np.nan,
            'claim_ratio_slope_pp_per_decade': float(slope * 10.0) if np.isfinite(slope) else np.nan,
            'complete_23_years': bool(complete_23),
            'trend_estimated_from_available_years': bool(estimable),
        })
    return pd.DataFrame(rows)
