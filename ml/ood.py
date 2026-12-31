"""Out-of-distribution (OOD) detection strictly derived from training data.

All statistical bounds and discrete category sets in this module are computed
exclusively from the Arnesano, Italy chronological training split
(``ts <= 2025-08-15 19:10:00``) without peeking at validation or test sets.

Important scientific caveat:
OOD checks verify statistical proximity to the Italian training envelope.
An ``in_distribution`` status does NOT constitute agronomic field validation
(neither for unseen Arnesano regimes nor for Moroccan farms).
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from ml import config as cfg

# Empirical statistics computed strictly from the baseline training split
# (n=16,206 rows, 2025-02-17 09:30 -> 2025-08-15 19:10, Arnesano Italy).
# Used by the provisional 10-feature production .joblib models without runtime
# dependency on unversioned CSV files.
BASELINE_TRAIN_OOD_REFERENCE: dict[str, Any] = {
    "source_split": "baseline_train (ts <= 2025-08-15 19:10:00, n=16,206)",
    "origin": "Arnesano, Italy (Open-Meteo ERA5 + IoT probes)",
    "known_sectors": (1, 2, 4, 5),
    "known_soil_models": ("TOMATO_SOIL", "ZUCCHINI_SOIL", "BLUEBERRY_SOIL"),
    "known_weather_sources": ("open_meteo_era5",),
    "ec_train_median": 197.0,
    "discrete": {
        "madp": (40.0, 70.0, 80.0),
        "flow_rate": (0.4, 1.1),
    },
    "continuous": {
        "soil_moisture": {
            "min": 7.0,
            "p01": 18.0,
            "p99": 92.495,
            "max": 100.0,
            "unit": "%",
        },
        "sm_change_past_24h": {
            "min": -30.1221,
            "p01": -13.3143,
            "p99": 16.3030,
            "max": 30.7583,
            "unit": "%",
        },
        "sm_change_past_6h": {
            "min": -21.6665,
            "p01": -12.3558,
            "p99": 16.2716,
            "max": 33.0312,
            "unit": "%",
        },
        "water_vol_past_24h": {
            "min": 0.0,
            "p01": 0.0,
            "p99": 368.5,
            "max": 583.0,
            "unit": "L",
        },
        "hours_since_last_irrigation": {
            "min": 0.0,
            "p01": 0.0,
            "p99": 240.0,
            "max": 240.0,
            "unit": "h",
        },
        "weather_temp": {
            "min": 3.3225,
            "p01": 11.1009,
            "p99": 37.2383,
            "max": 41.2850,
            "unit": "°C",
            "note": "Arnesano ERA5 2m temperature; NOT calibrated for Marrakech extremes (>41.3 °C).",
        },
        "weather_radiation": {
            "min": 0.0,
            "p01": 0.0,
            "p99": 783.6396,
            "max": 813.3250,
            "unit": "W/m²",
            "note": "Arnesano ERA5 direct_radiation (hourly interpolated); NOT equivalent to NASA POWER ALLSKY_SFC_SW_DWN.",
        },
        "ec": {
            "min": 15.0,
            "p01": 21.0,
            "p99": 452.0,
            "max": 956.3333,
            "unit": "µS/cm",
            "missing_rate_pct": 3.31,
        },
    },
    "sectors": {
        1: {"madp": 40.0, "flow_rate": 1.1, "sm_min": 9.0, "sm_max": 80.0, "ec_min": 122.0, "ec_max": 515.0},
        2: {"madp": 40.0, "flow_rate": 1.1, "sm_min": 7.0, "sm_max": 74.0, "ec_min": 15.0, "ec_max": 436.0},
        4: {"madp": 80.0, "flow_rate": 1.1, "sm_min": 60.0, "sm_max": 100.0, "ec_min": 176.0, "ec_max": 956.3333},
        5: {"madp": 70.0, "flow_rate": 0.4, "sm_min": 28.0, "sm_max": 97.0, "ec_min": 122.0, "ec_max": 647.0},
    },
}

# Reference statistics strictly from the Phase A corrected training split
# (n=13,429 rows, 2025-02-28 09:40 -> 2025-08-15 19:10) computed directly via
# compute_training_ood_reference(a_tr) without intermediate rounding.
PHASE_A_TRAIN_OOD_REFERENCE: dict[str, Any] = {
    "source_split": "phase_a_train (ts <= 2025-08-15 19:10:00, n=13,429)",
    "origin": "Arnesano, Italy (Phase A cleaned grid, Open-Meteo ERA5 + IoT probes)",
    "known_sectors": (1, 2, 4, 5),
    "known_soil_models": ("TOMATO_SOIL", "ZUCCHINI_SOIL", "BLUEBERRY_SOIL"),
    "known_weather_sources": ("open_meteo_era5",),
    "ec_train_median": 194.0,
    "discrete": {
        "madp": (40.0, 70.0, 80.0),
        "flow_rate": (0.4, 1.1),
    },
    "continuous": {
        "soil_moisture": {"min": 7.0, "p01": 18.0, "p99": 89.36, "max": 100.0, "unit": "%"},
        "sm_change_past_24h": {"min": -23.0926, "p01": -11.8599, "p99": 15.5196, "max": 30.5547, "unit": "%"},
        "sm_change_past_6h": {"min": -21.6665, "p01": -12.1781, "p99": 14.9832, "max": 27.8571, "unit": "%"},
        "water_vol_past_24h": {"min": 0.0, "p01": 0.0, "p99": 231.0, "max": 506.0, "unit": "L"},
        "hours_since_last_irrigation": {"min": 0.0, "p01": 0.0, "p99": 240.0, "max": 240.0, "unit": "h"},
        "weather_temp": {"min": 9.1925, "p01": 13.4208, "p99": 37.3725, "max": 41.285, "unit": "°C"},
        "weather_radiation": {"min": 0.0, "p01": 0.0, "p99": 782.0333, "max": 813.325, "unit": "W/m²"},
        "ec": {"min": 15.0, "p01": 20.0, "p99": 428.0, "max": 515.0, "unit": "µS/cm", "missing_rate_pct": 1.62},
    },
    "sectors": {
        1: {"sm_min": 9.0, "sm_max": 80.0, "madp": 40.0, "flow_rate": 1.1, "ec_min": 122.0, "ec_max": 515.0},
        2: {"sm_min": 7.0, "sm_max": 50.25, "madp": 40.0, "flow_rate": 1.1, "ec_min": 15.0, "ec_max": 296.0},
        4: {"sm_min": 60.0, "sm_max": 100.0, "madp": 80.0, "flow_rate": 1.1, "ec_min": 176.0, "ec_max": 447.0},
        5: {"sm_min": 49.0, "sm_max": 97.0, "madp": 70.0, "flow_rate": 0.4, "ec_min": 185.0, "ec_max": 472.0},
    },
}


def compute_training_ood_reference(
    train_df: pd.DataFrame,
    feature_columns: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute OOD statistical envelopes solely from a training DataFrame."""
    if train_df.empty:
        raise ValueError("train_df must be non-empty to derive OOD bounds.")

    cols = list(feature_columns or cfg.MODEL_FEATURES)
    discrete: dict[str, tuple[float, ...]] = {}
    continuous: dict[str, dict[str, Any]] = {}

    for col in cols:
        if col not in train_df.columns:
            continue
        series = train_df[col].dropna().astype(float)
        if col in ("madp", "flow_rate"):
            discrete[col] = tuple(sorted({round(float(v), 4) for v in series.unique()}))
        else:
            unit = next((s["unit"] for s in cfg.MODEL_FEATURE_SPECS if s["name"] == col), "")
            continuous[col] = {
                "min": round(float(series.min()), 4),
                "p01": round(float(series.quantile(0.01)), 4),
                "p99": round(float(series.quantile(0.99)), 4),
                "max": round(float(series.max()), 4),
                "unit": unit,
            }

    sectors_meta: dict[int, dict[str, float]] = {}
    if "sector" in train_df.columns:
        known_sectors = tuple(sorted(int(s) for s in train_df["sector"].dropna().unique()))
        for sec in known_sectors:
            grp = train_df[train_df["sector"] == sec]
            entry: dict[str, float] = {
                "sm_min": round(float(grp["soil_moisture"].min()), 4),
                "sm_max": round(float(grp["soil_moisture"].max()), 4),
            }
            if "madp" in grp.columns:
                entry["madp"] = round(float(grp["madp"].iloc[0]), 4)
            if "flow_rate" in grp.columns:
                entry["flow_rate"] = round(float(grp["flow_rate"].iloc[0]), 4)
            if "ec" in grp.columns and grp["ec"].notna().any():
                entry["ec_min"] = round(float(grp["ec"].dropna().min()), 4)
                entry["ec_max"] = round(float(grp["ec"].dropna().max()), 4)
            sectors_meta[sec] = entry
    else:
        known_sectors = BASELINE_TRAIN_OOD_REFERENCE["known_sectors"]

    ec_median = (
        round(float(train_df["ec"].dropna().median()), 2)
        if "ec" in train_df.columns and train_df["ec"].notna().any()
        else BASELINE_TRAIN_OOD_REFERENCE["ec_train_median"]
    )

    return {
        "source_split": f"custom_train (n={len(train_df)})",
        "origin": BASELINE_TRAIN_OOD_REFERENCE["origin"],
        "known_sectors": known_sectors,
        "known_soil_models": BASELINE_TRAIN_OOD_REFERENCE["known_soil_models"],
        "known_weather_sources": BASELINE_TRAIN_OOD_REFERENCE["known_weather_sources"],
        "ec_train_median": ec_median,
        "discrete": discrete,
        "continuous": continuous,
        "sectors": sectors_meta,
    }


def _is_missing(raw: Any) -> bool:
    if raw is None:
        return True
    if isinstance(raw, bool):
        return False
    if isinstance(raw, str):
        stripped = raw.strip().lower()
        return stripped == "" or stripped == "nan"
    if isinstance(raw, (float, np.floating)):
        return bool(math.isnan(float(raw)))
    return False


def _add_issue(
    issues: list[dict[str, Any]],
    severity: str,
    code: str,
    feature: str,
    message: str,
) -> None:
    issues.append({
        "severity": severity,
        "code": code,
        "feature": feature,
        "message": message,
    })


def assess_ood(
    inputs: Mapping[str, Any],
    *,
    sector: int | None = None,
    soil_model: str | None = None,
    weather_source: str | None = None,
    region: str | None = None,
    expected_features: Sequence[str] | None = None,
    optional_features: tuple[str, ...] = ("ec",),
    reference: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assess whether inputs fall within the Italian training distribution.

    Returns ``ood_status`` in ``{"in_distribution", "near_boundary", "out_of_distribution"}``,
    ``ood_warnings`` (list of readable alert strings), and structured ``ood_details``.
    """
    ref = reference or BASELINE_TRAIN_OOD_REFERENCE
    cols = list(expected_features or cfg.MODEL_FEATURES)
    issues: list[dict[str, Any]] = []

    # 1. Domain / weather-source / region checks (explicit cross-region shift detection)
    if weather_source is not None:
        norm_src = str(weather_source).strip().lower().replace("-", "_").replace(" ", "_")
        known_sources = {"open_meteo_era5", "era5", "open_meteo", "open_meteo_era5_historical_reanalysis"}
        if norm_src not in known_sources:
            _add_issue(
                issues,
                "out_of_distribution",
                "unknown_weather_source",
                "weather_source",
                (
                    f"Weather source '{weather_source}' differs from training data (Open-Meteo ERA5). "
                    "NASA POWER ALLSKY_SFC_SW_DWN and ERA5 direct_radiation are not directly equivalent."
                ),
            )

    if region is not None:
        norm_reg = str(region).strip().lower()
        morocco_tokens = ("morocco", "maroc", "marrakech", "haouz", "souss", "gharb")
        arnesano_tokens = ("arnesano", "lecce", "apulia", "italy", "italie")
        is_arnesano = any(tok in norm_reg for tok in arnesano_tokens) and not any(
            tok in norm_reg for tok in morocco_tokens
        )
        if not is_arnesano:
            _add_issue(
                issues,
                "out_of_distribution",
                "unknown_region",
                "region",
                (
                    f"Region '{region}' is outside the Arnesano, Italy training site; "
                    "statistical OOD bounds do not imply Moroccan agronomic validity."
                ),
            )

    # 2. Sector and soil-model category checks (reject booleans explicitly since bool subclasses int)
    if sector is not None:
        if isinstance(sector, bool) or not isinstance(sector, (int, np.integer)):
            _add_issue(
                issues,
                "out_of_distribution",
                "invalid_sector_type",
                "sector",
                f"Sector {sector!r} has invalid type {type(sector).__name__}; expected integer in {ref.get('known_sectors')}.",
            )
            sec_ref = None
        elif int(sector) not in ref.get("known_sectors", ()):
            _add_issue(
                issues,
                "out_of_distribution",
                "unknown_sector",
                "sector",
                f"Sector {sector!r} was not part of training sectors {ref.get('known_sectors')}.",
            )
            sec_ref = None
        else:
            sec_ref = ref.get("sectors", {}).get(int(sector))
    else:
        sec_ref = None

    if soil_model is not None and soil_model not in ref.get("known_soil_models", ()):
        _add_issue(
            issues,
            "out_of_distribution",
            "unknown_soil_model",
            "soil_model",
            f"Soil model '{soil_model}' was unseen during training {ref.get('known_soil_models')}.",
        )

    # 3. Feature-by-feature checks (missingness, discrete categories, continuous bounds)
    discrete_ref = ref.get("discrete", {})
    cont_ref = ref.get("continuous", {})

    for col in cols:
        raw_val = inputs.get(col)
        if _is_missing(raw_val):
            if col in optional_features:
                _add_issue(
                    issues,
                    "near_boundary",
                    "missing_optional_imputed",
                    col,
                    (
                        f"Optional feature '{col}' is missing; the pipeline imputes the training median "
                        f"({ref.get('ec_train_median', 197.0)} µS/cm)."
                    ),
                )
            else:
                _add_issue(
                    issues,
                    "out_of_distribution",
                    "missing_required",
                    col,
                    f"Required feature '{col}' is missing; cannot verify training distribution support.",
                )
            continue

        if isinstance(raw_val, (bool, np.bool_)):
            _add_issue(
                issues,
                "out_of_distribution",
                "non_numeric_bool",
                col,
                f"Feature '{col}' value {raw_val!r} is boolean, not numeric.",
            )
            continue

        try:
            val = float(raw_val)
        except (TypeError, ValueError):
            _add_issue(
                issues,
                "out_of_distribution",
                "non_numeric",
                col,
                f"Feature '{col}' value {raw_val!r} is non-numeric.",
            )
            continue

        if not math.isfinite(val):
            _add_issue(
                issues,
                "out_of_distribution",
                "non_finite",
                col,
                f"Feature '{col}' value {raw_val!r} is not finite.",
            )
            continue

        # Discrete category check (madp, flow_rate)
        if col in discrete_ref:
            allowed_vals = discrete_ref[col]
            if not any(math.isclose(val, a, abs_tol=1e-4) for a in allowed_vals):
                _add_issue(
                    issues,
                    "out_of_distribution",
                    "unknown_category",
                    col,
                    (
                        f"Unseen {col}={val:g}; training data only observed discrete values "
                        f"{list(allowed_vals)}."
                    ),
                )
            elif sec_ref and col in sec_ref and not math.isclose(val, sec_ref[col], abs_tol=1e-4):
                _add_issue(
                    issues,
                    "near_boundary",
                    "sector_parameter_mismatch",
                    col,
                    (
                        f"{col}={val:g} differs from Zone {sector}'s trained setting "
                        f"({sec_ref[col]:g}); model predictions may shift across sector regimes."
                    ),
                )
            continue

        # Continuous training-envelope check
        if col in cont_ref:
            b = cont_ref[col]
            unit = f" {b['unit']}".rstrip() if b.get("unit") else ""
            if val < b["min"] or val > b["max"]:
                extra = ""
                if col == "weather_radiation" and val > b["max"]:
                    extra = " Note: training used ERA5 direct_radiation, not NASA POWER all-sky irradiance."
                elif col == "weather_temp" and val > b["max"]:
                    extra = f" Exceeds maximum observed Arnesano ERA5 temperature ({b['max']:g} °C)."
                lo_str = f"{b['max']:g}" if col == "weather_temp" else f"{b['max']:.2f}"
                _add_issue(
                    issues,
                    "out_of_distribution",
                    "outside_training_minmax",
                    col,
                    (
                        f"{col}={val:.2f}{unit} lies outside the training range "
                        f"[{b['min']:.2f}, {lo_str}]{unit}.{extra}"
                    ),
                )
            elif (val < b["p01"] and not math.isclose(b["p01"], b["min"], abs_tol=1e-6)) or (
                val > b["p99"] and not math.isclose(b["p99"], b["max"], abs_tol=1e-6)
            ):
                _add_issue(
                    issues,
                    "near_boundary",
                    "tail_quantile_p01_p99",
                    col,
                    (
                        f"{col}={val:.2f}{unit} lies in the sparse training tail outside "
                        f"the [p01={b['p01']:.2f}, p99={b['p99']:.2f}]{unit} core."
                    ),
                )
            if sec_ref and col == "soil_moisture" and b["min"] <= val <= b["max"]:
                if val < sec_ref["sm_min"] or val > sec_ref["sm_max"]:
                    _add_issue(
                        issues,
                        "near_boundary",
                        "outside_sector_training_range",
                        col,
                        (
                            f"soil_moisture={val:.2f}% is outside Zone {sector}'s training range "
                            f"[{sec_ref['sm_min']:.1f}%, {sec_ref['sm_max']:.1f}%]."
                        ),
                    )

    severities = {item["severity"] for item in issues}
    if "out_of_distribution" in severities:
        ood_status = "out_of_distribution"
    elif "near_boundary" in severities:
        ood_status = "near_boundary"
    else:
        ood_status = "in_distribution"

    return {
        "ood_status": ood_status,
        "ood_warnings": [item["message"] for item in issues],
        "ood_details": issues,
        "reference_split": ref.get("source_split", ""),
    }
