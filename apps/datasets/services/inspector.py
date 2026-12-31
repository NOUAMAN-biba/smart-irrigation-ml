"""Read-only dataset inspection engine for Mendeley (Italy) and NASA POWER (Morocco).

Inspects files on disk without modifying any source CSVs, summarizes schema,
coverage, missingness, anomalies, and climate contrasts, and caches structured
snapshots in SQLite for fast dashboard rendering.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import pandas as pd
from django.conf import settings
from django.db import transaction

from apps.datasets.models import DatasetFileProfile, DatasetInspectionRun, DatasetSource
from ml import config as ml_cfg
from ml.preprocessing.loader import load_nasa_power_daily


def _round_or_none(value: Any, digits: int = 2) -> float | None:
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, digits)


def _fast_csv_metadata(path: Path) -> tuple[int, list[str], float]:
    """Return (data_row_count, header_columns, size_mb) cleanly without loading full file."""
    size_mb = round(path.stat().st_size / (1024 * 1024), 3)
    with path.open("rb") as handle:
        first_line = handle.readline().decode("utf-8", errors="replace").strip()
        columns = next(csv.reader([first_line])) if first_line else []
        newline_count = 0
        while chunk := handle.read(1024 * 1024):
            newline_count += chunk.count(b"\n")
    # Handle files without trailing newline on last line conservatively
    return max(newline_count, 0), columns, size_mb


def _inspect_preprocessed_sector(sector: int, path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Inspect one 02_processed_data/preprocessed CSV and return (summary_dict, file_profile_dict)."""
    df = pd.read_csv(path, parse_dates=["ts"])
    size_mb = round(path.stat().st_size / (1024 * 1024), 3)
    meta = ml_cfg.SECTOR_METADATA[sector]

    bad_ec = int((~df["ec"].between(*ml_cfg.SENSOR_VALID_RANGES["ec"])).sum())
    bad_ph = int((~df["ph"].between(*ml_cfg.SENSOR_VALID_RANGES["ph"])).sum())
    null_counts = {col: int(cnt) for col, cnt in df.isna().sum().items() if cnt > 0}

    dt_hours = (df["ts"].shift(-144) - df["ts"]).dropna().dt.total_seconds() / 3600.0
    rho = df[["water_vol_to_24h", "real_moisture_delta"]].dropna().corr(method="spearman").iloc[0, 1]

    date_start = df["ts"].min().strftime("%Y-%m-%d %H:%M")
    date_end = df["ts"].max().strftime("%Y-%m-%d %H:%M")

    sector_summary = {
        "sector": sector,
        "file_name": path.name,
        "crop": meta["crop"],
        "soil_model": meta["soil_model"],
        "pwp": meta["PWP"],
        "madp": meta["MADP"],
        "fc": meta["FC"],
        "sp": meta["SP"],
        "actual_flow_rate_l_min": meta["actual_flow_rate_l_min"],
        "preprocessed_flow_rate_l_min": meta["preprocessed_flow_rate_l_min"],
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "size_mb": size_mb,
        "date_start": date_start,
        "date_end": date_end,
        "null_counts": null_counts,
        "bad_ec_count": bad_ec,
        "bad_ph_count": bad_ph,
        "ec_min": _round_or_none(df["ec"].min()),
        "ec_max": _round_or_none(df["ec"].max()),
        "ph_min": _round_or_none(df["ph"].min()),
        "ph_max": _round_or_none(df["ph"].max()),
        "moisture_min": _round_or_none(df["soil_moisture"].min()),
        "moisture_mean": _round_or_none(df["soil_moisture"].mean()),
        "moisture_max": _round_or_none(df["soil_moisture"].max()),
        "water_to_24h_mean": _round_or_none(df["water_vol_to_24h"].mean()),
        "water_to_24h_max": _round_or_none(df["water_vol_to_24h"].max()),
        "horizon_span_median_h": _round_or_none(dt_hours.median(), 1),
        "horizon_span_p95_h": _round_or_none(dt_hours.quantile(0.95), 1),
        "horizon_span_max_h": _round_or_none(dt_hours.max(), 1),
        "spearman_water_vs_delta": _round_or_none(rho, 3),
    }

    notes_parts = []
    if bad_ec or bad_ph:
        notes_parts.append(f"Sensor overflow codes present (EC={bad_ec}, pH={bad_ph}).")
    if sector == 3:
        notes_parts.append("Truncated series (probe stopped in late June; 144-row median span 335.7h).")
    if sector == 5:
        notes_parts.append("Water volume columns scaled at 1.1 L/min instead of actual 0.4 L/min.")

    file_profile = {
        "layer": "02_processed_data/preprocessed",
        "file_name": path.name,
        "relative_path": str(path.relative_to(settings.BASE_DIR)).replace("\\", "/"),
        "size_mb": size_mb,
        "row_count": int(len(df)),
        "column_count": int(df.shape[1]),
        "date_start": date_start,
        "date_end": date_end,
        "is_modeling_candidate": True,
        "notes": " ".join(notes_parts) or "Primary cleaned candidate table; 144 trailing rows null in real_moisture_delta.",
    }
    return sector_summary, file_profile


def _inspect_merged_sector(sector: int, path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Inspect one 02_processed_data/merged CSV."""
    df = pd.read_csv(path)
    size_mb = round(path.stat().st_size / (1024 * 1024), 3)
    date_start = str(df["ts"].min())[:16]
    date_end = str(df["ts"].max())[:16]

    missing_pct = {
        col: round(float(df[col].isna().mean() * 100.0), 1)
        for col in (
            "soil_moisture",
            "ec",
            "ph",
            "outside_temperature",
            "inside_temperature",
            "outside_humidity",
            "inside_humidity",
        )
        if col in df.columns
    }

    summary = {
        "sector": sector,
        "file_name": path.name,
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "size_mb": size_mb,
        "date_start": date_start,
        "date_end": date_end,
        "missing_pct": missing_pct,
        "liters_total_max": _round_or_none(df["liters_total"].max(), 2),
    }

    file_profile = {
        "layer": "02_processed_data/merged",
        "file_name": path.name,
        "relative_path": str(path.relative_to(settings.BASE_DIR)).replace("\\", "/"),
        "size_mb": size_mb,
        "row_count": int(len(df)),
        "column_count": int(df.shape[1]),
        "date_start": date_start,
        "date_end": date_end,
        "is_modeling_candidate": False,
        "notes": "Regular 10-min grid with ERA5 weather & raw uncleaned soil probes; suitable for rebuilding true 24h horizons.",
    }
    return summary, file_profile


def _inspect_mendeley_dataset(mendeley_dir: Path) -> dict[str, Any]:
    """Inspect all layers of the Arnesano, Italy Mendeley dataset (read-only)."""
    preprocessed_sectors: list[dict[str, Any]] = []
    merged_sectors: list[dict[str, Any]] = []
    file_profiles: list[dict[str, Any]] = []
    column_schema: list[str] = []

    prep_dir = mendeley_dir / "02_processed_data" / "preprocessed"
    for sector in sorted(ml_cfg.SECTOR_METADATA):
        p = prep_dir / f"dataset_zone_{sector}_preprocessed.csv"
        if p.exists():
            sec_sum, fp = _inspect_preprocessed_sector(sector, p)
            preprocessed_sectors.append(sec_sum)
            file_profiles.append(fp)
            if not column_schema:
                column_schema = list(pd.read_csv(p, nrows=0).columns)

    merged_dir = mendeley_dir / "02_processed_data" / "merged"
    for sector in sorted(ml_cfg.SECTOR_METADATA):
        p = merged_dir / f"dataset_zone_{sector}.csv"
        if p.exists():
            m_sum, fp = _inspect_merged_sector(sector, p)
            merged_sectors.append(m_sum)
            file_profiles.append(fp)

    # Irrigation events & sector stats
    events_dir = mendeley_dir / "02_processed_data" / "irrigation_events"
    events_summary: dict[str, Any] = {}
    sector_stats_rows: list[dict[str, Any]] = []

    events_csv = events_dir / "final_irrigation_events.csv"
    if events_csv.exists():
        ev = pd.read_csv(events_csv)
        size_mb = round(events_csv.stat().st_size / (1024 * 1024), 3)
        events_summary = {
            "total_events": int(len(ev)),
            "start": str(ev["start"].min()),
            "end": str(ev["end"].max()),
            "by_type": {str(k): int(v) for k, v in ev["type"].value_counts().items()},
            "by_stop_reason": {str(k): int(v) for k, v in ev["stop_reason"].value_counts().items()},
            "duration_min_h": _round_or_none(ev["duration_hours"].min(), 2),
            "duration_mean_h": _round_or_none(ev["duration_hours"].mean(), 2),
            "duration_max_h": _round_or_none(ev["duration_hours"].max(), 2),
        }
        file_profiles.append({
            "layer": "02_processed_data/irrigation_events",
            "file_name": events_csv.name,
            "relative_path": str(events_csv.relative_to(settings.BASE_DIR)).replace("\\", "/"),
            "size_mb": size_mb,
            "row_count": int(len(ev)),
            "column_count": int(ev.shape[1]),
            "date_start": str(ev["start"].min())[:16],
            "date_end": str(ev["end"].max())[:16],
            "is_modeling_candidate": False,
            "notes": "Reconstructed valve/fertigation event log.",
        })

    stats_csv = events_dir / "sector_statistics_report.csv"
    if stats_csv.exists():
        st_df = pd.read_csv(stats_csv)
        sector_stats_rows = st_df.to_dict(orient="records")
        file_profiles.append({
            "layer": "02_processed_data/irrigation_events",
            "file_name": stats_csv.name,
            "relative_path": str(stats_csv.relative_to(settings.BASE_DIR)).replace("\\", "/"),
            "size_mb": round(stats_csv.stat().st_size / (1024 * 1024), 4),
            "row_count": int(len(st_df)),
            "column_count": int(st_df.shape[1]),
            "date_start": "",
            "date_end": "",
            "is_modeling_candidate": False,
            "notes": "Per-sector irrigation & fertigation optimal-start diagnostics.",
        })

    # Raw layer inventory (fast byte scan, never modifies or loads huge CSVs into RAM)
    raw_inventory: list[dict[str, Any]] = []
    for sub in ("raw_sensor", "raw_irrigation_actuators"):
        sub_dir = mendeley_dir / "01_raw_data" / sub
        if not sub_dir.exists():
            continue
        for csv_file in sorted(sub_dir.glob("*.csv")):
            row_count, cols, size_mb = _fast_csv_metadata(csv_file)
            item = {
                "subfolder": sub,
                "file_name": csv_file.name,
                "row_count": row_count,
                "column_count": len(cols),
                "columns": cols,
                "size_mb": size_mb,
            }
            raw_inventory.append(item)
            file_profiles.append({
                "layer": f"01_raw_data/{sub}",
                "file_name": csv_file.name,
                "relative_path": str(csv_file.relative_to(settings.BASE_DIR)).replace("\\", "/"),
                "size_mb": size_mb,
                "row_count": row_count,
                "column_count": len(cols),
                "date_start": "",
                "date_end": "",
                "is_modeling_candidate": False,
                "notes": "Preserved original IoT export (reference provenance only).",
            })

    # Reference code inventory
    ref_code_dir = mendeley_dir / "03_code"
    ref_code_files = (
        [p.name for p in sorted(ref_code_dir.iterdir()) if p.is_file()]
        if ref_code_dir.exists()
        else []
    )

    # Arnesano 2025 ERA5 climate summary from Zone 1 merged (weather columns are site-wide)
    arnesano_weather: dict[str, Any] = {}
    z1_merged = merged_dir / "dataset_zone_1.csv"
    if z1_merged.exists():
        wz = pd.read_csv(z1_merged, parse_dates=["ts"])
        hourly_rain_sum = wz.set_index("ts")["weather_rain"].resample("1h").mean().sum()
        arnesano_weather = {
            "window": f"{wz['ts'].min():%Y-%m-%d} to {wz['ts'].max():%Y-%m-%d}",
            "temp_mean_c": _round_or_none(wz["weather_temp"].mean(), 2),
            "temp_min_c": _round_or_none(wz["weather_temp"].min(), 2),
            "temp_max_c": _round_or_none(wz["weather_temp"].max(), 2),
            "rh_mean_pct": _round_or_none(wz["weather_humidity"].mean(), 2),
            "wind_mean_kmh": _round_or_none(wz["weather_wind_speed"].mean(), 2),
            "wind_mean_ms": _round_or_none(wz["weather_wind_speed"].mean() / 3.6, 2),
            "radiation_mean_wm2": _round_or_none(wz["weather_radiation"].mean(), 2),
            "rain_hourly_approx_mm": _round_or_none(hourly_rain_sum, 1),
            "rain_raw_10min_sum_artifact_mm": _round_or_none(wz["weather_rain"].sum(), 1),
        }

    total_preprocessed_rows = sum(item["rows"] for item in preprocessed_sectors)

    return {
        "origin": ml_cfg.MENDELEY_ORIGIN,
        "preprocessed_sectors": preprocessed_sectors,
        "preprocessed_total_rows": total_preprocessed_rows,
        "column_schema": column_schema,
        "merged_sectors": merged_sectors,
        "events_summary": events_summary,
        "sector_statistics": sector_stats_rows,
        "raw_inventory": raw_inventory,
        "ref_code_files": ref_code_files,
        "arnesano_weather": arnesano_weather,
        "file_profiles": file_profiles,
    }


def _inspect_nasa_power_dataset(nasa_path: Path) -> dict[str, Any]:
    """Inspect the Marrakech, Morocco NASA POWER daily CSV (read-only)."""
    df, header_lines = load_nasa_power_daily(nasa_path)
    size_mb = round(nasa_path.stat().st_size / (1024 * 1024), 3)

    # Check original sentinel count directly in raw file before na_values conversion
    raw_df = pd.read_csv(nasa_path, skiprows=len(header_lines))
    sentinel_count = int((raw_df == ml_cfg.NASA_MISSING_SENTINEL).sum().sum())
    null_count = int(df.drop(columns=["date", "origin_country"]).isna().sum().sum())

    variable_stats: list[dict[str, Any]] = []
    for var, label in ml_cfg.NASA_VARIABLES.items():
        s = df[var].dropna()
        variable_stats.append({
            "code": var,
            "label": label,
            "min": _round_or_none(s.min(), 2),
            "p25": _round_or_none(s.quantile(0.25), 2),
            "median": _round_or_none(s.median(), 2),
            "mean": _round_or_none(s.mean(), 2),
            "p75": _round_or_none(s.quantile(0.75), 2),
            "max": _round_or_none(s.max(), 2),
            "std": _round_or_none(s.std(), 2),
        })

    annual_summary: list[dict[str, Any]] = []
    for year, grp in df.groupby("YEAR"):
        annual_summary.append({
            "year": int(year),
            "days": int(len(grp)),
            "t2m_mean": _round_or_none(grp["T2M"].mean(), 2),
            "t2m_max": _round_or_none(grp["T2M_MAX"].max(), 2),
            "t2m_min": _round_or_none(grp["T2M_MIN"].min(), 2),
            "rh2m_mean": _round_or_none(grp["RH2M"].mean(), 1),
            "rain_total_mm": _round_or_none(grp["PRECTOTCORR"].sum(), 1),
            "rad_mean_mj": _round_or_none(grp["ALLSKY_SFC_SW_DWN"].mean(), 2),
        })

    monthly_climatology: list[dict[str, Any]] = []
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    df["month"] = df["date"].dt.month
    for month_num, grp in df.groupby("month"):
        monthly_climatology.append({
            "month": int(month_num),
            "label": month_names[int(month_num) - 1],
            "t2m_mean": _round_or_none(grp["T2M"].mean(), 2),
            "t2m_max_mean": _round_or_none(grp["T2M_MAX"].mean(), 2),
            "rh2m_mean": _round_or_none(grp["RH2M"].mean(), 1),
            "rain_avg_monthly_mm": _round_or_none(grp["PRECTOTCORR"].sum() / df["YEAR"].nunique(), 1),
            "rad_mean_mj": _round_or_none(grp["ALLSKY_SFC_SW_DWN"].mean(), 2),
        })

    overlap_2025 = df[(df["date"] >= "2025-02-09") & (df["date"] <= "2025-09-27")]
    marrakech_2025_window = {
        "window": "2025-02-09 to 2025-09-27",
        "days": int(len(overlap_2025)),
        "t2m_mean_c": _round_or_none(overlap_2025["T2M"].mean(), 2),
        "t2m_min_c": _round_or_none(overlap_2025["T2M_MIN"].min(), 2),
        "t2m_max_c": _round_or_none(overlap_2025["T2M_MAX"].max(), 2),
        "rh2m_mean_pct": _round_or_none(overlap_2025["RH2M"].mean(), 2),
        "ws2m_mean_ms": _round_or_none(overlap_2025["WS2M"].mean(), 2),
        "rad_mean_mj": _round_or_none(overlap_2025["ALLSKY_SFC_SW_DWN"].mean(), 2),
        "rad_equiv_wm2": _round_or_none(overlap_2025["ALLSKY_SFC_SW_DWN"].mean() * 1e6 / 86400.0, 2),
        "rain_total_mm": _round_or_none(overlap_2025["PRECTOTCORR"].sum(), 2),
    }

    date_start = df["date"].min().strftime("%Y-%m-%d")
    date_end = df["date"].max().strftime("%Y-%m-%d")

    file_profile = {
        "layer": "nasa_power_daily",
        "file_name": nasa_path.name,
        "relative_path": str(nasa_path.relative_to(settings.BASE_DIR)).replace("\\", "/"),
        "size_mb": size_mb,
        "row_count": int(len(df)),
        "column_count": int(raw_df.shape[1]),
        "date_start": date_start,
        "date_end": date_end,
        "is_modeling_candidate": False,
        "notes": "Daily Moroccan meteorology only (no soil moisture, irrigation, or crop labels).",
    }

    return {
        "origin": ml_cfg.MOROCCO_ORIGIN,
        "file_name": nasa_path.name,
        "size_mb": size_mb,
        "rows": int(len(df)),
        "columns": int(raw_df.shape[1]),
        "column_names": list(raw_df.columns),
        "date_start": date_start,
        "date_end": date_end,
        "header_lines": header_lines,
        "sentinel_missing_count": sentinel_count,
        "null_count": null_count,
        "variable_stats": variable_stats,
        "annual_summary": annual_summary,
        "monthly_climatology": monthly_climatology,
        "marrakech_2025_window": marrakech_2025_window,
        "file_profile": file_profile,
    }


def _build_limitations_and_compatibility(mendeley: dict[str, Any], nasa: dict[str, Any]) -> list[dict[str, str]]:
    """Compile explicit, evidence-backed dataset limitations and domain-gap findings."""
    return [
        {
            "severity": "critical",
            "title": "Geographic & Domain Separation (Italy vs. Morocco)",
            "detail": (
                "Mendeley field telemetry comes exclusively from Arnesano, Apulia, Italy (40.35°N, 18.08°E), "
                "whereas NASA POWER covers a 0.5°×0.625° grid cell over Marrakech, Morocco (31.63°N, -7.99°W). "
                "The two datasets must NOT be merged row-wise and Italian models are NOT validated for Moroccan farms."
            ),
        },
        {
            "severity": "critical",
            "title": "No Soil Moisture or Irrigation Labels in Moroccan Data",
            "detail": (
                "The NASA POWER CSV contains only 7 daily meteorological variables (temperature, RH, precipitation, "
                "wind speed, solar irradiance). It has zero soil moisture, soil EC/pH, crop type, or irrigation water-volume records."
            ),
        },
        {
            "severity": "warning",
            "title": "Surviving Sensor Error Codes in Published Preprocessed CSVs",
            "detail": (
                "Despite DATA_DICTIONARY notes, dataset_zone_3_preprocessed.csv and dataset_zone_5_preprocessed.csv "
                "still contain 16-bit sensor fault codes (EC down to -32256 and up to 31488 µS/cm; pH up to 76.76). "
                "Filtering EC in [0, 1000] and pH in [3, 9] is mandatory before modeling."
            ),
        },
        {
            "severity": "warning",
            "title": "Discontinuous 144-Row Horizon vs. True 24 Hours",
            "detail": (
                "In 02_processed_data/preprocessed/, targets were shifted 144 rows on the post-cleaning irregular series. "
                "In Zone 3 (1,118 rows ending 2025-06-25), 144 rows span a median of 335.7 hours (~14 days, max 678h), "
                "and Zones 1, 2, 4, 5 also show multi-day tail spans (max 416–640h)."
            ),
        },
        {
            "severity": "warning",
            "title": "Zone 5 Flow-Rate Discrepancy & Forward-Looking Leakage",
            "detail": (
                "Published preprocessed tables compute water_vol_to_24h and water_vol_past_4h at 1.1 L/min across all sectors, "
                "overstating Zone 5's 0.4 L/min emitter line by 2.75×. In addition, water_vol_to_24h is forward-looking "
                "and real_moisture_delta is target-derived (never a valid input feature)."
            ),
        },
        {
            "severity": "info",
            "title": "Meteorological Unit & Definition Mismatch",
            "detail": (
                "Arnesano ERA5 weather is 10-minute interpolated (with weather_rain reflecting hourly mm/h intensity rather "
                "than 10-min increments; wind at 10 m in km/h; direct solar radiation in W/m²), whereas NASA POWER provides "
                "daily totals/averages (PRECTOTCORR in mm/day, WS2M at 2 m in m/s, ALLSKY_SFC_SW_DWN in MJ/m²/day)."
            ),
        },
    ]


@transaction.atomic
def run_dataset_inspection() -> DatasetInspectionRun:
    """Execute a full read-only dataset inspection and persist a snapshot in SQLite."""
    mendeley_dir: Path = settings.MENDELEY_DATA_DIR
    nasa_path: Path = settings.NASA_POWER_CSV

    mendeley = _inspect_mendeley_dataset(mendeley_dir)
    nasa = _inspect_nasa_power_dataset(nasa_path)
    limitations = _build_limitations_and_compatibility(mendeley, nasa)

    # Upsert DatasetSource records
    mendeley_source, _ = DatasetSource.objects.update_or_create(
        slug="mendeley-arnesano-italy",
        defaults={
            "name": ml_cfg.MENDELEY_ORIGIN["name"],
            "country": "Italy",
            "region": ml_cfg.MENDELEY_ORIGIN["region"],
            "latitude": ml_cfg.MENDELEY_ORIGIN["latitude"],
            "longitude": ml_cfg.MENDELEY_ORIGIN["longitude"],
            "temporal_resolution": "10-minute grid / reconstructed events",
            "coverage_start": "2025-02-09",
            "coverage_end": "2025-09-27",
            "relative_path": str(mendeley_dir.relative_to(settings.BASE_DIR)).replace("\\", "/"),
            "role_in_project": "Primary ML modeling source (soil moisture, valve telemetry, ERA5 weather)",
            "notes": "Contains 5 sectors (tomato open field, tomato pots, zucchini, blueberry). Not Moroccan data.",
        },
    )
    nasa_source, _ = DatasetSource.objects.update_or_create(
        slug="nasa-power-marrakech-morocco",
        defaults={
            "name": ml_cfg.MOROCCO_ORIGIN["name"],
            "country": "Morocco",
            "region": ml_cfg.MOROCCO_ORIGIN["region"],
            "latitude": ml_cfg.MOROCCO_ORIGIN["latitude"],
            "longitude": ml_cfg.MOROCCO_ORIGIN["longitude"],
            "temporal_resolution": "Daily (LST)",
            "coverage_start": nasa["date_start"],
            "coverage_end": nasa["date_end"],
            "relative_path": str(nasa_path.relative_to(settings.BASE_DIR)).replace("\\", "/"),
            "role_in_project": "Moroccan agro-climatic characterization & domain-shift reference",
            "notes": "MERRA-2 / CERES 0.5°×0.625° grid cell (elev. 836.94 m). Meteorology only; no soil/irrigation labels.",
        },
    )

    mendeley_profiles = mendeley.pop("file_profiles")
    nasa_profile = nasa.pop("file_profile")
    total_files = len(mendeley_profiles) + 1

    payload = {
        "mendeley": mendeley,
        "nasa_power": nasa,
        "limitations": limitations,
    }

    run = DatasetInspectionRun.objects.create(
        status="completed",
        total_files_inspected=total_files,
        preprocessed_rows_total=mendeley["preprocessed_total_rows"],
        morocco_daily_rows=nasa["rows"],
        summary_payload=payload,
    )

    profile_objs = [
        DatasetFileProfile(inspection_run=run, source=mendeley_source, **fp)
        for fp in mendeley_profiles
    ]
    profile_objs.append(DatasetFileProfile(inspection_run=run, source=nasa_source, **nasa_profile))
    DatasetFileProfile.objects.bulk_create(profile_objs)

    return run


def get_latest_inspection_summary(force_refresh: bool = False) -> tuple[DatasetInspectionRun, dict[str, Any]]:
    """Return the newest cached inspection run, executing one if none exists yet."""
    if not force_refresh:
        latest = DatasetInspectionRun.objects.first()
        if latest is not None and latest.summary_payload:
            return latest, latest.summary_payload
    run = run_dataset_inspection()
    return run, run.summary_payload
