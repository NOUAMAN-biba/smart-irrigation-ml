"""Leakage checks, chronological splitters, and Morocco domain-shift safeguards."""

from typing import Sequence
import pandas as pd

from ml import config as cfg


DOMAIN_TRANSFER_SAFEGUARDS = [
    {
        "title": "Purged Chronological Splits (24h Gap)",
        "detail": (
            "Active-season train, validation, and test blocks are strictly ordered by timestamp "
            "with a 24-hour purge gap between blocks so 24h target windows never overlap."
        ),
    },
    {
        "title": "Zero Forward-Looking Feature Leakage",
        "detail": (
            "All 8 selected inputs (soil moisture, 6h/24h moisture trends, past 24h water, "
            "hours since irrigation, temperature, radiation, EC) use strictly t or earlier observations; "
            "static sector MADP and flow_rate proxies are excluded from ML inputs."
        ),
    },
    {
        "title": "Rebuilt Grid & Sensor Fault Cleaning",
        "detail": (
            "Built directly from 02_processed_data/merged/ (Zones 1, 2, 4, 5) with EC/pH overflow codes "
            "masked, Zone 5 corrected to 0.4 L/min, and sparse Zone 3 excluded."
        ),
    },
    {
        "title": "Geographical Separation (Italy vs. Morocco)",
        "detail": (
            "ML soil-moisture models are trained on Arnesano, Italy telemetry; Marrakech, Morocco is "
            "modeled physically via FAO-56 Penman-Monteith ET0 until local Moroccan soil probes are collected."
        ),
    },
]


def assert_no_feature_leakage(
    feature_columns: Sequence[str],
    allow_known_schedule: bool = False,
) -> None:
    """Raise ValueError if any target-derived or forward-looking column is selected."""
    forbidden = set(cfg.FORBIDDEN_LEAKAGE_COLUMNS)
    if not allow_known_schedule:
        forbidden.update(cfg.SCHEDULE_ONLY_FEATURES)
    found = [col for col in feature_columns if col in forbidden]
    if found:
        raise ValueError(f"Forbidden leakage column(s) in feature set: {found}")


def chronological_split(
    df: pd.DataFrame,
    timestamp_col: str = "ts",
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a time-ordered dataframe into contiguous train / validation / test blocks."""
    if not 0 < train_frac < 1 or not 0 <= val_frac < 1 or train_frac + val_frac >= 1:
        raise ValueError("train_frac and val_frac must sum to less than 1.0.")
    ordered = df.sort_values(timestamp_col).reset_index(drop=True)
    n = len(ordered)
    i_train = int(n * train_frac)
    i_val = int(n * (train_frac + val_frac))
    return ordered.iloc[:i_train].copy(), ordered.iloc[i_train:i_val].copy(), ordered.iloc[i_val:].copy()


def purged_active_chronological_split(
    df: pd.DataFrame,
    timestamp_col: str = "ts",
    active_cutoff: str = cfg.ACTIVE_SEASON_CUTOFF,
    train_frac: float = 0.65,
    val_frac: float = 0.15,
    purge_hours: int = 24,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split active irrigation season chronologically with strict 24h purge gaps."""
    ordered = df.copy()
    ordered[timestamp_col] = pd.to_datetime(ordered[timestamp_col])
    active = ordered[ordered[timestamp_col] <= pd.Timestamp(active_cutoff)].sort_values(timestamp_col)

    t_train_end = active[timestamp_col].quantile(train_frac)
    t_val_start = t_train_end + pd.Timedelta(hours=purge_hours)

    t_val_end = active[timestamp_col].quantile(train_frac + val_frac)
    t_test_start = t_val_end + pd.Timedelta(hours=purge_hours)

    train_df = active[active[timestamp_col] <= t_train_end].reset_index(drop=True)
    val_df = active[(active[timestamp_col] >= t_val_start) & (active[timestamp_col] <= t_val_end)].reset_index(drop=True)
    test_df = active[active[timestamp_col] >= t_test_start].reset_index(drop=True)
    return train_df, val_df, test_df


BASELINE_SPLIT_BOUNDS = {
    "train_end": "2025-08-15 19:10:00",
    "val_start": "2025-08-16 19:10:00",
    "val_end": "2025-08-22 12:20:00",
    "test_start": "2025-08-23 12:20:00",
    "active_cutoff": cfg.ACTIVE_SEASON_CUTOFF,
}


def fixed_window_chronological_split(
    df: pd.DataFrame,
    timestamp_col: str = "ts",
    train_end: str = BASELINE_SPLIT_BOUNDS["train_end"],
    val_start: str = BASELINE_SPLIT_BOUNDS["val_start"],
    val_end: str = BASELINE_SPLIT_BOUNDS["val_end"],
    test_start: str = BASELINE_SPLIT_BOUNDS["test_start"],
    active_cutoff: str = cfg.ACTIVE_SEASON_CUTOFF,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split df using fixed 24h-purged timestamp boundaries for controlled comparisons."""
    ordered = df.copy()
    ordered[timestamp_col] = pd.to_datetime(ordered[timestamp_col])
    active = ordered[ordered[timestamp_col] <= pd.Timestamp(active_cutoff)].sort_values(timestamp_col)

    train_df = active[active[timestamp_col] <= pd.Timestamp(train_end)].reset_index(drop=True)
    val_df = active[
        (active[timestamp_col] >= pd.Timestamp(val_start))
        & (active[timestamp_col] <= pd.Timestamp(val_end))
    ].reset_index(drop=True)
    test_df = active[active[timestamp_col] >= pd.Timestamp(test_start)].reset_index(drop=True)
    return train_df, val_df, test_df
