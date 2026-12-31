"""FAO-56 Penman-Monteith Reference Evapotranspiration (ET0) for Marrakech, Morocco.

Computes physically grounded daily ET0 (mm/day) and climatic water deficit
directly from the preserved NASA POWER meteorology CSV (2018-2025).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml import config as cfg
from ml.preprocessing.loader import load_nasa_power_daily


def compute_fao56_eto_daily(
    t_mean: float,
    t_max: float,
    t_min: float,
    rh_mean: float,
    wind_2m: float,
    rs_mj: float,
    doy: int,
    latitude_deg: float = cfg.MOROCCO_ORIGIN["latitude"],
    elevation_m: float = cfg.MOROCCO_ORIGIN["elevation_m"],
) -> float:
    """Compute daily FAO-56 Penman-Monteith reference evapotranspiration (mm/day)."""
    # Atmospheric pressure (kPa) & psychrometric constant gamma (kPa/°C)
    pressure = 101.3 * ((293.0 - 0.0065 * elevation_m) / 293.0) ** 5.26
    gamma = 0.000665 * pressure

    # Saturation vapor pressure e_s (kPa) & actual vapor pressure e_a (kPa)
    e_tmax = 0.6108 * math.exp((17.27 * t_max) / (t_max + 237.3))
    e_tmin = 0.6108 * math.exp((17.27 * t_min) / (t_min + 237.3))
    es = 0.5 * (e_tmax + e_tmin)
    ea = max(0.0, (rh_mean / 100.0) * es)

    # Slope of saturation vapor pressure curve (kPa/°C)
    delta = (4098.0 * (0.6108 * math.exp((17.27 * t_mean) / (t_mean + 237.3)))) / (
        (t_mean + 237.3) ** 2
    )

    # Extraterrestrial radiation R_a (MJ/m²/day)
    lat_rad = math.radians(latitude_deg)
    dr = 1.0 + 0.033 * math.cos((2.0 * math.pi / 365.0) * doy)
    declination = 0.409 * math.sin((2.0 * math.pi / 365.0) * doy - 1.39)
    ws_arg = max(-1.0, min(1.0, -math.tan(lat_rad) * math.tan(declination)))
    omega_s = math.acos(ws_arg)

    g_sc = 0.0820
    ra = (
        (24.0 * 60.0 / math.pi)
        * g_sc
        * dr
        * (
            omega_s * math.sin(lat_rad) * math.sin(declination)
            + math.cos(lat_rad) * math.cos(declination) * math.sin(omega_s)
        )
    )

    # Clear-sky radiation R_so & net radiation R_n (albedo = 0.23)
    rso = max(0.1, (0.75 + 2e-5 * elevation_m) * ra)
    rns = (1.0 - 0.23) * rs_mj

    sigma = 4.903e-9  # Stefan-Boltzmann constant (MJ K^-4 m^-2 day^-1)
    tmax_k4 = (t_max + 273.16) ** 4
    tmin_k4 = (t_min + 273.16) ** 4
    rs_ratio = min(1.0, max(0.25, rs_mj / rso))
    rnl = (
        sigma
        * 0.5
        * (tmax_k4 + tmin_k4)
        * (0.34 - 0.14 * math.sqrt(max(ea, 0.0)))
        * (1.35 * rs_ratio - 0.35)
    )
    rn = rns - rnl

    # Daily FAO-56 Penman-Monteith equation (soil heat flux G ≈ 0 at daily step)
    num = 0.408 * delta * rn + gamma * (900.0 / (t_mean + 273.0)) * wind_2m * (es - ea)
    den = delta + gamma * (1.0 + 0.34 * wind_2m)
    return max(0.0, num / den)


def compute_marrakech_eto_series(
    nasa_path: Path | None = None,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """Compute daily ET0 and climatic water deficit across 2018-2025 Marrakech data."""
    df, _ = load_nasa_power_daily(nasa_path)
    df["eto_mm_day"] = [
        round(
            compute_fao56_eto_daily(
                t_mean=float(row.T2M),
                t_max=float(row.T2M_MAX),
                t_min=float(row.T2M_MIN),
                rh_mean=float(row.RH2M),
                wind_2m=float(row.WS2M),
                rs_mj=float(row.ALLSKY_SFC_SW_DWN),
                doy=int(row.DOY),
            ),
            3,
        )
        for row in df.itertuples(index=False)
    ]
    df["water_deficit_mm_day"] = np.maximum(0.0, df["eto_mm_day"] - df["PRECTOTCORR"]).round(3)
    df["month"] = df["date"].dt.month

    target_file = output_path or cfg.MARRAKECH_ETO_CSV
    target_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target_file, index=False)
    return df


def get_marrakech_eto_summary() -> dict[str, Any]:
    """Load cached Marrakech ET0 series (computing if missing) and return monthly & annual stats."""
    if cfg.MARRAKECH_ETO_CSV.exists():
        df = pd.read_csv(cfg.MARRAKECH_ETO_CSV, parse_dates=["date"])
    else:
        df = compute_marrakech_eto_series()

    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    n_years = max(1, int(df["YEAR"].nunique()))

    monthly: list[dict[str, Any]] = []
    for m, grp in df.groupby("month"):
        monthly.append({
            "month": int(m),
            "label": month_names[int(m) - 1],
            "eto_mean_mm_day": round(float(grp["eto_mm_day"].mean()), 2),
            "eto_monthly_mm": round(float(grp["eto_mm_day"].sum() / n_years), 1),
            "rain_monthly_mm": round(float(grp["PRECTOTCORR"].sum() / n_years), 1),
            "deficit_monthly_mm": round(float(grp["water_deficit_mm_day"].sum() / n_years), 1),
            "t2m_mean": round(float(grp["T2M"].mean()), 1),
            "rh2m_mean": round(float(grp["RH2M"].mean()), 1),
        })

    annual: list[dict[str, Any]] = []
    for y, grp in df.groupby("YEAR"):
        annual.append({
            "year": int(y),
            "eto_total_mm": round(float(grp["eto_mm_day"].sum()), 1),
            "rain_total_mm": round(float(grp["PRECTOTCORR"].sum()), 1),
            "deficit_total_mm": round(float(grp["water_deficit_mm_day"].sum()), 1),
        })

    return {
        "daily_rows": int(len(df)),
        "eto_overall_mean_mm_day": round(float(df["eto_mm_day"].mean()), 2),
        "eto_overall_max_mm_day": round(float(df["eto_mm_day"].max()), 2),
        "annual_eto_mean_mm": round(float(df.groupby("YEAR")["eto_mm_day"].sum().mean()), 1),
        "monthly": monthly,
        "annual": annual,
    }
