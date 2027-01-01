"""Strict 8-feature inference, separated MADP 3-tier decision logic, and real sample loader."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ml import config as cfg
from ml.evaluation.metrics import map_moisture_to_agronomic_class
from ml.ood import PHASE_A_TRAIN_OOD_REFERENCE, assess_ood

# Forecast uncertainty margin derived from verified test RMSE (~1.0%)
FORECAST_UNCERTAINTY_BELOW = 1.0
FORECAST_WATCH_ABOVE = 3.0
RAPID_DROP_DELTA = -3.0
RAPID_DROP_CEILING_OFFSET = 8.0

BOUNDED_FEATURE_RULES: dict[str, tuple[float, float]] = {
    "soil_moisture": (0.0, 100.0),
    "sm_change_past_24h": (-100.0, 100.0),
    "sm_change_past_6h": (-100.0, 100.0),
    "water_vol_past_24h": (0.0, 2000.0),
    "hours_since_last_irrigation": (0.0, 240.0),
    "weather_temp": (-20.0, 60.0),
    "weather_radiation": (0.0, 1500.0),
    "ec": (0.0, 1000.0),
    "madp": (0.0, 100.0),
    "flow_rate": (0.01, 20.0),
}


def get_training_summary() -> dict[str, Any] | None:
    """Load saved training summary JSON if available."""
    if not cfg.TRAINING_REPORT_JSON.exists():
        return None
    with cfg.TRAINING_REPORT_JSON.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_model_bundle(model_key: str | None = None) -> dict[str, Any] | None:
    """Load a trained joblib model bundle (defaults to the best validated model)."""
    summary = get_training_summary()
    if not summary:
        return None
    chosen_key = model_key or summary.get("best_model_key")
    if not chosen_key:
        return None
    artifact = cfg.ML_ARTIFACTS_DIR / f"{chosen_key}.joblib"
    if not artifact.exists():
        return None
    return joblib.load(artifact)


@lru_cache(maxsize=1)
def _load_clean_dataset_cached() -> pd.DataFrame:
    """Load the clean training dataset once for fast historical sequence lookup."""
    if not cfg.CLEAN_TRAINING_CSV.exists():
        raise FileNotFoundError(
            f"Clean training dataset not found at {cfg.CLEAN_TRAINING_CSV}. "
            "Run 'python manage.py train_models' first."
        )
    return pd.read_csv(cfg.CLEAN_TRAINING_CSV)


def clear_dataset_cache() -> None:
    """Reset the cached clean dataset dataframe (useful after retraining)."""
    _load_clean_dataset_cached.cache_clear()


def evaluate_irrigation_decision(
    current_moisture: float,
    predicted_moisture_24h: float,
    madp: float,
    agronomic_class: str,
) -> dict[str, Any]:
    """Determine IRRIGATE / MONITOR / DO NOT IRRIGATE using MADP and uncertainty band.

    All moisture values and MADP share the 0-100% relative volumetric probe scale.
    A [-1%, +3%) band around MADP accounts for the ~1.0% test RMSE forecast uncertainty,
    rapid downward depletion, and post-irrigation recovery above MADP.
    """
    predicted_delta = predicted_moisture_24h - current_moisture

    if predicted_moisture_24h < madp - FORECAST_UNCERTAINTY_BELOW or (
        current_moisture < madp and predicted_moisture_24h < madp
    ):
        status = "IRRIGATE"
        needs_irrigation = True
        explanation = (
            f"24h forecast ({predicted_moisture_24h:.1f}%) drops below the {madp:.0f}% MADP "
            f"trigger ({agronomic_class} status); irrigation is recommended."
        )
    elif madp - FORECAST_UNCERTAINTY_BELOW <= predicted_moisture_24h < madp + FORECAST_WATCH_ABOVE:
        status = "MONITOR"
        needs_irrigation = False
        explanation = (
            f"24h forecast ({predicted_moisture_24h:.1f}%) lies within the near-MADP watch band "
            f"({madp - FORECAST_UNCERTAINTY_BELOW:.0f}–{madp + FORECAST_WATCH_ABOVE:.0f}%); monitor closely before irrigating."
        )
    elif current_moisture < madp and predicted_moisture_24h >= madp:
        status = "MONITOR"
        needs_irrigation = False
        explanation = (
            f"Current moisture ({current_moisture:.1f}%) is recovering to {predicted_moisture_24h:.1f}% "
            f"(>= {madp:.0f}% MADP); verify soil probe stability before adding water."
        )
    elif predicted_delta <= RAPID_DROP_DELTA and predicted_moisture_24h < madp + RAPID_DROP_CEILING_OFFSET:
        status = "MONITOR"
        needs_irrigation = False
        explanation = (
            f"Moisture is declining rapidly ({predicted_delta:+.1f}% over 24h) toward the "
            f"{madp:.0f}% MADP threshold; schedule a follow-up check."
        )
    else:
        status = "DO NOT IRRIGATE"
        needs_irrigation = False
        explanation = (
            f"24h forecast ({predicted_moisture_24h:.1f}%) remains safely above the "
            f"{madp:.0f}% MADP threshold ({agronomic_class} status); no irrigation needed."
        )

    return {
        "decision_status": status,
        "needs_irrigation": needs_irrigation,
        "explanation": explanation,
    }


def get_historical_test_samples(sector: int, limit: int = 12) -> list[dict[str, Any]]:
    """Return real active-season and held-out test observations across moisture regimes.

    Prioritizes representative observations across dry (< MADP), near-threshold,
    moist (>= MADP + 3), and held-out late-August test periods so users can verify
    all three decision regimes on real field measurements.
    """
    if sector not in cfg.TRAINING_SECTORS:
        raise ValueError(f"Sector {sector} has no trained 24h model; supported: {cfg.TRAINING_SECTORS}.")

    df = _load_clean_dataset_cached()
    sec_df = df[(df["sector"] == sector) & (df["ts"] <= cfg.ACTIVE_SEASON_CUTOFF)].sort_values("ts").copy()
    if sec_df.empty:
        return []

    madp = float(cfg.SECTOR_METADATA[sector]["MADP"])

    test_start = ""
    summary = get_training_summary()
    if summary and "dataset_summary" in summary:
        test_range = summary["dataset_summary"].get("test_range", "")
        if "->" in test_range:
            test_start = test_range.split("->")[0].strip()

    picked: list[tuple[str, pd.Series]] = []
    seen_ts: set[str] = set()

    def _add_candidate(tag: str, subset: pd.DataFrame, from_tail: bool = False) -> None:
        if subset.empty:
            return
        candidates = subset.iloc[::-1] if from_tail else subset
        for _, row in candidates.iterrows():
            ts_val = str(row["ts"])
            if ts_val not in seen_ts:
                seen_ts.add(ts_val)
                picked.append((tag, row))
                break

    # Pick balanced, real observations across regimes (preferring recent/test rows where available)
    _add_candidate("Moist / Optimal", sec_df[sec_df["soil_moisture"] >= madp + 4.0], from_tail=True)
    _add_candidate("Near Threshold", sec_df[(sec_df["soil_moisture"] - madp).abs() <= 2.5], from_tail=True)
    _add_candidate("Recent Irrigation", sec_df[sec_df["water_vol_past_24h"] >= 15.0], from_tail=True)
    _add_candidate("Dry / Stress", sec_df[sec_df["soil_moisture"] < madp - 5.0], from_tail=True)

    if test_start:
        test_sub = sec_df[sec_df["ts"] >= test_start]
        if not test_sub.empty:
            _add_candidate("Held-Out Test", test_sub, from_tail=False)
            _add_candidate("Held-Out Test", test_sub, from_tail=True)

    # Fill remaining slots evenly across the active season
    if len(picked) < limit:
        step_indices = np.linspace(0, len(sec_df) - 1, num=limit, dtype=int)
        for idx in step_indices:
            if len(picked) >= limit:
                break
            row = sec_df.iloc[idx]
            ts_val = str(row["ts"])
            if ts_val not in seen_ts:
                seen_ts.add(ts_val)
                tag = "Held-Out Test" if (test_start and ts_val >= test_start) else "Active Season"
                picked.append((tag, row))

    samples: list[dict[str, Any]] = []
    for tag, row in picked[:limit]:
        samples.append({
            "ts": str(row["ts"]),
            "regime_label": tag,
            "soil_moisture": round(float(row["soil_moisture"]), 1),
            "water_vol_past_24h": round(float(row["water_vol_past_24h"]), 1),
            "weather_temp": round(float(row["weather_temp"]), 1),
            "actual_target_mean_24h": round(float(row["target_mean_24h"]), 1),
        })
    return samples


def load_historical_feature_row(sector: int, timestamp_str: str) -> tuple[dict[str, float], float]:
    """Return the active model feature dict (8 features) and actual target_mean_24h for a real observation."""
    df = _load_clean_dataset_cached()
    match = df[(df["sector"] == sector) & (df["ts"] == timestamp_str)]
    if match.empty:
        raise ValueError(f"No observation found for Zone {sector} at timestamp '{timestamp_str}'.")

    row = match.iloc[0]
    features: dict[str, float] = {}
    for col in cfg.MODEL_FEATURES:
        val = row[col]
        features[col] = float("nan") if pd.isna(val) else round(float(val), 4)
    return features, round(float(row["target_mean_24h"]), 2)


def _is_missing_input(raw_val: Any) -> bool:
    if raw_val is None:
        return True
    if isinstance(raw_val, (bool, np.bool_)):
        return False
    if isinstance(raw_val, str):
        stripped = raw_val.strip().lower()
        return stripped == "" or stripped == "nan"
    if isinstance(raw_val, (float, np.floating)):
        return bool(math.isnan(float(raw_val)))
    return False


def validate_feature_vector(
    inputs: dict[str, Any],
    expected_features: list[str],
    allow_nan_for_imputable: tuple[str, ...] = ("ec",),
) -> dict[str, float]:
    """Validate presence, finiteness, and physical bounds for every selected feature."""
    missing = [col for col in expected_features if col not in inputs or _is_missing_input(inputs[col])]
    real_missing = [col for col in missing if col not in allow_nan_for_imputable]
    if real_missing:
        raise ValueError(
            f"Missing required model feature(s): {', '.join(real_missing)}. "
            f"All {len(expected_features)} selected features must be provided explicitly."
        )

    cleaned: dict[str, float] = {}
    for col in expected_features:
        raw_val = inputs.get(col)
        if _is_missing_input(raw_val) and col in allow_nan_for_imputable:
            cleaned[col] = float("nan")
            continue

        if isinstance(raw_val, (bool, np.bool_)):
            raise ValueError(f"Feature '{col}' must be numeric (got bool {raw_val!r}).")

        try:
            val = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Feature '{col}' must be numeric (got {raw_val!r}).") from exc

        if not math.isfinite(val):
            raise ValueError(f"Feature '{col}' must be a finite number.")

        if col in BOUNDED_FEATURE_RULES:
            lo, hi = BOUNDED_FEATURE_RULES[col]
            if val < lo or val > hi:
                raise ValueError(f"Feature '{col}'={val} is outside valid physical range [{lo}, {hi}].")

        cleaned[col] = val

    return cleaned


def _resolve_agronomic_madp(
    sector: int,
    cleaned: dict[str, float],
    inputs: dict[str, Any],
    madp_threshold: float | None,
) -> float:
    """Resolve the post-prediction agronomic MADP decision threshold without passing it to ML."""
    raw = madp_threshold
    if raw is None and "madp" in cleaned:
        return float(cleaned["madp"])
    if raw is None and "madp" in inputs and not _is_missing_input(inputs["madp"]):
        raw = inputs["madp"]
    if raw is None:
        return float(cfg.SECTOR_METADATA[sector]["MADP"])

    if isinstance(raw, (bool, np.bool_)):
        raise ValueError(f"Agronomic MADP threshold must be numeric (got bool {raw!r}).")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Agronomic MADP threshold must be numeric (got {raw!r}).") from exc
    lo, hi = BOUNDED_FEATURE_RULES["madp"]
    if not math.isfinite(val) or val < lo or val > hi:
        raise ValueError(f"Agronomic MADP threshold {val} is outside valid physical range [{lo}, {hi}].")
    return val


def predict_24h_moisture(
    sector: int,
    inputs: dict[str, Any],
    model_key: str | None = None,
    actual_moisture_24h: float | None = None,
    source_timestamp: str | None = None,
    madp_threshold: float | None = None,
) -> dict[str, Any]:
    """Predict 24-hour mean soil moisture (%) and 3-tier irrigation action."""
    if isinstance(sector, bool) or not isinstance(sector, (int, np.integer)) or int(sector) not in cfg.TRAINING_SECTORS:
        raise ValueError(f"Sector {sector!r} is not supported by trained models; use {cfg.TRAINING_SECTORS}.")

    bundle = load_model_bundle(model_key=model_key)
    if bundle is None:
        raise RuntimeError("No trained model artifact found; run 'python manage.py train_models' first.")

    expected_features: list[str] = list(bundle["features"])
    cleaned = validate_feature_vector(inputs, expected_features)
    ood_reference = PHASE_A_TRAIN_OOD_REFERENCE if len(expected_features) == 8 else None
    ood_report = assess_ood(
        cleaned,
        sector=sector,
        expected_features=expected_features,
        reference=ood_reference,
    )

    frame = pd.DataFrame([[cleaned[col] for col in expected_features]], columns=expected_features)
    pred_delta = float(bundle["pipeline"].predict(frame)[0])
    soil_moisture = float(cleaned["soil_moisture"])
    pred_moisture = float(np.clip(soil_moisture + pred_delta, 0.0, 100.0))

    meta = cfg.SECTOR_METADATA[sector]
    madp_val = _resolve_agronomic_madp(sector, cleaned, inputs, madp_threshold)
    cls_id = map_moisture_to_agronomic_class(pred_moisture, meta["soil_model"])
    cls_label = cfg.AGRONOMIC_CLASSES.get(cls_id, "Unknown")

    decision = evaluate_irrigation_decision(
        current_moisture=soil_moisture,
        predicted_moisture_24h=pred_moisture,
        madp=madp_val,
        agronomic_class=cls_label,
    )

    abs_error = None
    if actual_moisture_24h is not None:
        abs_error = round(abs(pred_moisture - float(actual_moisture_24h)), 2)

    return {
        "model_key": bundle["model_key"],
        "model_name": bundle["display_name"],
        "sector": sector,
        "crop": meta["crop"],
        "source_timestamp": source_timestamp,
        "feature_count": len(expected_features),
        "current_moisture": round(soil_moisture, 2),
        "predicted_moisture_24h": round(pred_moisture, 2),
        "predicted_delta": round(pred_moisture - soil_moisture, 2),
        "actual_moisture_24h": round(float(actual_moisture_24h), 2) if actual_moisture_24h is not None else None,
        "abs_error_vs_actual": abs_error,
        "madp_threshold": madp_val,
        "fc_threshold": meta["FC"],
        "pwp_threshold": meta["PWP"],
        "sp_threshold": meta["SP"],
        "agronomic_class": cls_label,
        "decision_status": decision["decision_status"],
        "needs_irrigation": decision["needs_irrigation"],
        "action_label": decision["decision_status"],
        "explanation": decision["explanation"],
        "origin_note": "Trained on Arnesano, Italy telemetry (not validated for Moroccan farms).",
        "ood_status": ood_report["ood_status"],
        "ood_warnings": ood_report["ood_warnings"],
    }
