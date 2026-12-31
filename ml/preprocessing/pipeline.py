"""Modular Scikit-learn preprocessing scaffolding (no model fitting performed)."""

from typing import Sequence
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml import config as cfg


def filter_sensor_faults(df: pd.DataFrame) -> pd.DataFrame:
    """Remove rows with documented sensor error codes in EC/pH/soil moisture."""
    mask = pd.Series(True, index=df.index)
    for col, (low, high) in cfg.SENSOR_VALID_RANGES.items():
        if col in df.columns:
            mask &= df[col].between(low, high)
    return df.loc[mask].copy()


def normalize_sector5_water_volumes(df: pd.DataFrame, sector: int) -> pd.DataFrame:
    """Correct Sector 5 water volume features in published preprocessed CSVs.

    The published ``dataset_zone_5_preprocessed.csv`` computed ``water_vol_to_24h``
    and ``water_vol_past_4h`` using 1.1 L/min instead of Sector 5's documented
    0.4 L/min emitter line.
    """
    out = df.copy()
    if sector == 5:
        scale = 0.4 / 1.1
        for col in ("water_vol_to_24h", "water_vol_past_4h"):
            if col in out.columns:
                out[col] = out[col] * scale
    return out


def prepare_feature_matrix(
    df: pd.DataFrame,
    target_column: str = "target_mean_24h",
    include_calendar: bool = False,
    allow_known_schedule: bool = False,
) -> tuple[pd.DataFrame, pd.Series]:
    """Extract leakage-checked ``(X, y)`` frames from a preprocessed sector table.

    Note: Does NOT train any model. Simply validates column governance and drops
    rows where ``target_column`` is missing.
    """
    if target_column not in cfg.TARGET_COLUMNS:
        raise ValueError(f"Unsupported target '{target_column}'; choose from {cfg.TARGET_COLUMNS}.")

    feature_cols: list[str] = list(cfg.PREDICTIVE_FEATURES)
    if include_calendar:
        feature_cols.extend(cfg.CALENDAR_FEATURES)
    if allow_known_schedule:
        feature_cols.extend(cfg.SCHEDULE_ONLY_FEATURES)

    # Guardrail against accidental leakage
    forbidden = set(cfg.FORBIDDEN_LEAKAGE_COLUMNS)
    if not allow_known_schedule:
        forbidden.update(cfg.SCHEDULE_ONLY_FEATURES)
    leaked = [col for col in feature_cols if col in forbidden]
    if leaked:
        raise ValueError(f"Leakage columns detected in feature selection: {leaked}")

    clean_df = df.dropna(subset=[target_column]).copy()
    missing_cols = [col for col in feature_cols if col not in clean_df.columns]
    if missing_cols:
        raise KeyError(f"Expected feature columns not present: {missing_cols}")

    return clean_df[feature_cols], clean_df[target_column]


def build_numeric_preprocessor(
    feature_columns: Sequence[str] | None = None,
    scale_features: bool = True,
) -> ColumnTransformer:
    """Create an unfitted Scikit-learn preprocessing transformer for numeric inputs."""
    cols = list(feature_columns or cfg.PREDICTIVE_FEATURES)
    steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_features:
        steps.append(("scaler", StandardScaler()))
    numeric_pipe = Pipeline(steps=steps)
    return ColumnTransformer(
        transformers=[("numeric", numeric_pipe, cols)],
        remainder="drop",
    )
