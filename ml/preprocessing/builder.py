"""Clean, leakage-free Phase 2 training dataset builder from 02_processed_data/merged/.

Reads only preserved merged tables under Data/ and writes clean, regular-grid
24h-target tables outside Data/ (ml/processed/clean_zones_1_2_4_5.csv).
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from ml import config as cfg


def _clean_single_zone(sector: int, merged_dir: Path | None = None) -> pd.DataFrame:
    """Clean one zone from merged/ and compute strictly backward-looking features."""
    src_dir = merged_dir or cfg.MENDELEY_MERGED_DIR
    path = src_dir / f"dataset_zone_{sector}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing merged zone file: {path}")

    df = pd.read_csv(path, parse_dates=["ts"]).sort_values("ts").set_index("ts")
    grid = pd.date_range(df.index.min(), df.index.max(), freq=cfg.SAMPLING_INTERVAL)
    df = df.reindex(grid)
    df.index.name = "ts"

    # Reconstructed irrigation signals are zero where no valve event occurred
    df["irrigation_duration_minutes"] = df["irrigation_duration_minutes"].fillna(0.0)
    df["liters_total"] = df["liters_total"].fillna(0.0)

    # Short-gap interpolation (<= 20 min) for soil probes
    interp_cols = [c for c in ("soil_moisture", "ph", "ec") if c in df.columns]
    df[interp_cols] = df[interp_cols].interpolate(method="time", limit=cfg.INTERPOLATION_LIMIT)

    # Validate moisture fault range [0, 115] BEFORE clipping over-saturation (100, 115] to 100%
    lo_m, hi_m = cfg.MOISTURE_VALID_RANGE
    valid_moisture_range = df["soil_moisture"].between(lo_m, hi_m)
    df.loc[valid_moisture_range & (df["soil_moisture"] > cfg.MOISTURE_CLIP_MAX), "soil_moisture"] = (
        cfg.MOISTURE_CLIP_MAX
    )

    # Mask EC/pH 16-bit sensor overflow codes as NaN rather than discarding valid moisture rows
    for col in ("ec", "ph"):
        low, high = cfg.SENSOR_VALID_RANGES[col]
        df.loc[~df[col].between(low, high), col] = np.nan

    # Soil moisture fault, spike, and trailing flatline cleaning
    cleaned = df[valid_moisture_range].copy()
    rolling_med = cleaned["soil_moisture"].rolling(window=cfg.SPIKE_WINDOW, center=True).median()
    cleaned = cleaned[~((cleaned["soil_moisture"] - rolling_med).abs() > cfg.SPIKE_THRESHOLD)]

    rev_std = cleaned["soil_moisture"].iloc[::-1].rolling(window=cfg.FLATLINE_WINDOW).std()
    varying = rev_std[rev_std > 0.001]
    if not varying.empty:
        cleaned = cleaned[cleaned.index <= varying.index[0]]

    # Blank out discarded probe readings on the full 10-minute grid before taking windows
    df.loc[~df.index.isin(cleaned.index), "soil_moisture"] = np.nan
    df["soil_moisture"] = df["soil_moisture"].astype(float)

    # Strictly backward-looking engineered features (<= t)
    df["water_vol_past_4h"] = df["liters_total"].rolling(24, min_periods=1).sum()
    df["water_vol_past_24h"] = df["liters_total"].rolling(144, min_periods=1).sum()
    df["water_vol_past_72h"] = df["liters_total"].rolling(432, min_periods=1).sum()

    # weather_rain in merged/ is an interpolated hourly mm/h intensity; dividing sum by 6 approximates mm
    df["rain_past_24h_mm"] = df["weather_rain"].rolling(144, min_periods=1).sum() / 6.0
    df["rain_past_72h_mm"] = df["weather_rain"].rolling(432, min_periods=1).sum() / 6.0
    df["temp_mean_past_24h"] = df["weather_temp"].rolling(144, min_periods=1).mean()
    df["rh_mean_past_24h"] = df["weather_humidity"].rolling(144, min_periods=1).mean()
    df["rad_mean_past_24h"] = df["weather_radiation"].rolling(144, min_periods=1).mean()

    # Require >=50% sensor coverage in backward moisture windows so outages do not collapse deviations to 0.0
    df["sm_mean_past_6h"] = df["soil_moisture"].rolling(
        cfg.PAST_6H_STEPS, min_periods=cfg.MIN_PAST_6H_SAMPLES
    ).mean()
    df["sm_mean_past_24h"] = df["soil_moisture"].rolling(
        cfg.PAST_24H_STEPS, min_periods=cfg.MIN_PAST_24H_SAMPLES
    ).mean()
    df["sm_change_past_6h"] = df["soil_moisture"] - df["sm_mean_past_6h"]
    df["sm_change_past_24h"] = df["soil_moisture"] - df["sm_mean_past_24h"]

    irr_times = pd.Series(df.index.where(df["liters_total"] > 0), index=df.index).ffill()
    df["hours_since_last_irrigation"] = (
        (df.index - irr_times).dt.total_seconds() / 3600.0
    ).fillna(240.0).clip(upper=240.0)

    hour_float = df.index.hour + df.index.minute / 60.0
    df["hour_sin"] = np.sin(2.0 * np.pi * hour_float / 24.0)
    df["hour_cos"] = np.cos(2.0 * np.pi * hour_float / 24.0)

    # Static physical parameters (no leakage)
    meta = cfg.SECTOR_METADATA[sector]
    df["sector"] = sector
    df["pwp"] = meta["PWP"]
    df["madp"] = meta["MADP"]
    df["fc"] = meta["FC"]
    df["sp"] = meta["SP"]
    df["flow_rate"] = meta["actual_flow_rate_l_min"]

    # Strict future 24h grid target (t, t+24h], excluding current observation t
    forward = pd.api.indexers.FixedForwardWindowIndexer(window_size=cfg.TARGET_HORIZON_STEPS)
    df["target_mean_24h"] = df["soil_moisture"].shift(-1).rolling(
        window=forward, min_periods=cfg.MIN_WINDOW_SAMPLES
    ).mean()
    df["target_delta_24h"] = df["target_mean_24h"] - df["soil_moisture"]

    valid = df.loc[cleaned.index].dropna(
        subset=["target_mean_24h", "sm_change_past_24h", "sm_change_past_6h"]
    ).copy()
    # Keep MODEL_FEATURES plus static agronomic evaluation bounds (madp, flow_rate, pwp, fc, sp)
    eval_extra = [c for c in ("madp", "flow_rate", "pwp", "fc", "sp") if c not in cfg.MODEL_FEATURES]
    keep_cols = ["sector"] + cfg.MODEL_FEATURES + eval_extra + ["target_mean_24h", "target_delta_24h"]
    out = valid[keep_cols].reset_index()
    return out


def build_clean_training_dataset(
    output_path: Path | None = None,
    merged_dir: Path | None = None,
    write_csv: bool = True,
) -> pd.DataFrame:
    """Build and optionally persist the clean multi-sector dataset outside Data/."""
    frames = [_clean_single_zone(sector, merged_dir=merged_dir) for sector in cfg.TRAINING_SECTORS]
    combined = pd.concat(frames, ignore_index=True).sort_values(["ts", "sector"]).reset_index(drop=True)

    if write_csv:
        target_file = output_path or cfg.CLEAN_TRAINING_CSV
        target_file.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(target_file, index=False)
    return combined
