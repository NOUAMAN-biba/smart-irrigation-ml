"""Irrigation views separating Italy ML 8-feature forecasting from Morocco FAO-56 planning."""

from typing import Any
import math

from django.conf import settings
from django.contrib import messages
from django.shortcuts import render
from django.views.decorators.http import require_http_methods

from apps.datasets.services import get_latest_inspection_summary
from apps.irrigation.models import ItalianForecastLog, MoroccoPlanningLog
from ml import config as ml_cfg
from ml.inference import (
    _is_missing_input,
    get_historical_test_samples,
    get_training_summary,
    load_historical_feature_row,
    predict_24h_moisture,
    validate_feature_vector,
)
from ml.morocco import get_marrakech_eto_summary


def _compute_morocco_demand(
    eto_summary: dict[str, Any],
    month: int,
    crop_key: str,
    stage_key: str,
    efficiency_pct: float,
) -> dict[str, Any]:
    """Compute FAO-56 crop evapotranspiration & net/gross demand for Marrakech."""
    month_row = next(
        (m for m in eto_summary["monthly"] if m["month"] == month),
        eto_summary["monthly"][6],
    )
    crop = ml_cfg.FAO56_MOROCCO_CROPS.get(crop_key, ml_cfg.FAO56_MOROCCO_CROPS["olive"])
    stage_key = stage_key if stage_key in ml_cfg.FAO56_CROP_STAGES else "mid"
    kc = float(crop["stages"][stage_key])
    eto_day = float(month_row["eto_mean_mm_day"])
    etc_day = round(eto_day * kc, 2)

    days_in_month = {1: 31, 2: 28.25, 3: 31, 4: 30, 5: 31, 6: 30, 7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31}
    avg_rain_day = round(float(month_row["rain_monthly_mm"]) / days_in_month.get(month, 30), 2)
    effective_rain_day = round(avg_rain_day * 0.8, 2)
    net_day = round(max(0.0, etc_day - effective_rain_day), 2)
    eff = max(40.0, min(98.0, float(efficiency_pct))) / 100.0
    gross_day = round(net_day / eff, 2)

    return {
        "month": month_row["month"],
        "month_label": month_row["label"],
        "crop_key": crop_key,
        "crop_label": crop["label"],
        "stage_key": stage_key,
        "stage_label": ml_cfg.FAO56_CROP_STAGES[stage_key],
        "kc_source": crop["source"],
        "kc": kc,
        "efficiency_pct": round(eff * 100.0, 0),
        "eto_mm_day": eto_day,
        "etc_mm_day": etc_day,
        "avg_rain_mm_day": avg_rain_day,
        "effective_rain_mm_day": effective_rain_day,
        "net_mm_day": net_day,
        "gross_mm_day": gross_day,
        "gross_m3_ha_day": round(gross_day * 10.0, 1),
        "t2m_mean": month_row["t2m_mean"],
        "rh2m_mean": month_row["rh2m_mean"],
    }


def _build_sector_choices(summary: dict[str, Any]) -> tuple[list[dict[str, Any]], bool]:
    """Return active training sector descriptors without fabricating missing statistics."""
    preprocessed = [
        s for s in summary["mendeley"]["preprocessed_sectors"] if s["sector"] in ml_cfg.TRAINING_SECTORS
    ]
    if preprocessed:
        return [dict(item, has_dataset_stats=True) for item in preprocessed], True

    fallback_sectors: list[dict[str, Any]] = []
    for sector in ml_cfg.TRAINING_SECTORS:
        meta = ml_cfg.SECTOR_METADATA[sector]
        fallback_sectors.append(
            {
                "sector": sector,
                "crop": meta["crop"],
                "soil_model": meta["soil_model"],
                "madp": meta["MADP"],
                "has_dataset_stats": False,
            }
        )
    return fallback_sectors, False


def _collect_submitted_features(post_data: Any) -> dict[str, Any]:
    """Extract submitted feat_<col> values from POST data when present."""
    submitted: dict[str, Any] = {}
    for col in ml_cfg.MODEL_FEATURES:
        field_name = f"feat_{col}"
        if field_name in post_data:
            submitted[col] = post_data.get(field_name)
    return submitted


def _find_invalid_feature_names(submitted: dict[str, Any], allow_nan_for: tuple[str, ...] = ("ec",)) -> set[str]:
    """Identify specific feature keys failing validation without duplicating range logic."""
    invalid: set[str] = set()
    for col in ml_cfg.MODEL_FEATURES:
        subset = {col: submitted[col]} if col in submitted else {}
        try:
            validate_feature_vector(subset, [col], allow_nan_for_imputable=allow_nan_for)
        except ValueError:
            invalid.add(col)
    return invalid


def _was_edited_from_replay(submitted: dict[str, Any], baseline_features: dict[str, Any]) -> bool:
    """Return True if submitted values differ from the loaded historical observation."""
    if not baseline_features or not submitted:
        return True
    for col in ml_cfg.MODEL_FEATURES:
        if col not in submitted:
            return True
        orig_val = baseline_features.get(col)
        orig_str = "" if (orig_val is None or (isinstance(orig_val, float) and math.isnan(orig_val))) else str(orig_val)
        if orig_str != str(submitted[col]).strip():
            # Allow equal numeric values even if string formatting changed slightly unless EC missing vs literal
            try:
                if orig_str == "" and _is_missing_input(submitted[col]):
                    continue
                if math.isclose(float(orig_str), float(submitted[col]), rel_tol=0.0, abs_tol=1e-9):
                    continue
            except (TypeError, ValueError):
                pass
            return True
    return False


def _resolve_morocco_params(request) -> tuple[int, str, str, float, bool]:
    """Resolve Morocco FAO-56 parameters from POST -> GET -> session -> defaults."""
    session_params = request.session.get("irrigation_morocco_params", {}) if hasattr(request, "session") else {}

    def _pick(key: str, default: Any) -> Any:
        if request.method == "POST" and key in request.POST and str(request.POST.get(key)).strip() != "":
            return request.POST.get(key)
        if key in request.GET and str(request.GET.get(key)).strip() != "":
            return request.GET.get(key)
        if key in session_params:
            return session_params[key]
        return default

    try:
        month = int(_pick("eto_month", 7))
    except (TypeError, ValueError):
        month = 7
    if month < 1 or month > 12:
        month = 7

    crop = str(_pick("eto_crop", "olive"))
    if crop not in ml_cfg.FAO56_MOROCCO_CROPS:
        crop = "olive"

    stage = str(_pick("eto_stage", "mid"))
    if stage not in ml_cfg.FAO56_CROP_STAGES:
        stage = "mid"

    efficiency_clamped = False
    try:
        eff = float(_pick("efficiency_pct", 90.0))
    except (TypeError, ValueError):
        eff = 90.0
    if eff < 40.0 or eff > 98.0:
        efficiency_clamped = True
        eff = max(40.0, min(98.0, eff))

    return month, crop, stage, eff, efficiency_clamped


@require_http_methods(["GET", "POST"])
def index(request):
    """Render separated Italy ML 8-feature forecast & Morocco FAO-56 planning modules."""
    _, summary = get_latest_inspection_summary()
    eto_summary = get_marrakech_eto_summary()
    training_summary = get_training_summary()

    sectors, mendeley_dataset_available = _build_sector_choices(summary)

    try:
        selected_id = int(request.POST.get("sector") or request.GET.get("sector") or 1)
    except (TypeError, ValueError):
        selected_id = 1
    if selected_id not in ml_cfg.TRAINING_SECTORS:
        selected_id = 1

    selected_sector = next((s for s in sectors if s["sector"] == selected_id), sectors[0])

    historical_samples: list[dict[str, Any]] = []
    historical_dataset_available = True
    try:
        historical_samples = get_historical_test_samples(selected_id, limit=16)
    except FileNotFoundError:
        historical_dataset_available = False

    default_ts = historical_samples[0]["ts"] if historical_samples else ""
    selected_ts = (
        request.POST.get("sample_ts")
        or request.GET.get("sample_ts")
        or default_ts
    )

    best_default_model = training_summary.get("best_model_key") if training_summary else "ridge_regression"
    selected_model_key = (
        request.POST.get("model_key")
        or request.GET.get("model_key")
        or best_default_model
    )

    # Load exact 8-feature historical observation from clean_zones_1_2_4_5.csv when present
    feature_values: dict[str, Any] = {}
    actual_target_24h: float | None = None
    if historical_dataset_available and selected_ts:
        try:
            feature_values, actual_target_24h = load_historical_feature_row(selected_id, selected_ts)
        except (ValueError, FileNotFoundError):
            selected_ts = default_ts
            if selected_ts:
                try:
                    feature_values, actual_target_24h = load_historical_feature_row(selected_id, selected_ts)
                except FileNotFoundError:
                    historical_dataset_available = False
                    selected_ts = ""
    elif not historical_dataset_available:
        selected_ts = ""

    baseline_features = dict(feature_values)

    # Morocco planning inputs (carried across both GET and opposite POST)
    selected_month, selected_crop, selected_stage, efficiency_pct, eff_clamped = _resolve_morocco_params(request)
    if eff_clamped:
        messages.warning(request, "Irrigation efficiency clamped to valid physical bounds [40%, 98%].")

    ml_prediction = None
    ml_form_error = False
    ml_error_message = ""
    ml_invalid_fields: set[str] = set()
    form_type = request.POST.get("form_type", "") if request.method == "POST" else ""

    if request.method == "POST" and form_type == "ml_forecast":
        submitted_features = _collect_submitted_features(request.POST)
        edited_from_replay = _was_edited_from_replay(submitted_features, baseline_features)

        try:
            ml_prediction = predict_24h_moisture(
                sector=selected_id,
                inputs=submitted_features,
                model_key=selected_model_key,
                actual_moisture_24h=None if edited_from_replay else actual_target_24h,
                source_timestamp=None if edited_from_replay else (selected_ts or None),
            )
            feature_values = submitted_features
            if hasattr(request, "session"):
                request.session["irrigation_ml_state"] = {
                    "sector": selected_id,
                    "sample_ts": selected_ts,
                    "model_key": ml_prediction["model_key"],
                    "inputs": submitted_features,
                    "edited_from_replay": edited_from_replay,
                }
            ItalianForecastLog.objects.create(
                sector=selected_id,
                crop=ml_prediction["crop"],
                model_key=ml_prediction["model_key"],
                source_timestamp=ml_prediction["source_timestamp"] or "Custom 8-feature input",
                current_moisture=ml_prediction["current_moisture"],
                predicted_moisture_24h=ml_prediction["predicted_moisture_24h"],
                actual_moisture_24h=ml_prediction["actual_moisture_24h"],
                agronomic_class=ml_prediction["agronomic_class"],
                decision_status=ml_prediction["decision_status"],
                needs_irrigation=ml_prediction["needs_irrigation"],
            )
        except (ValueError, RuntimeError) as exc:
            feature_values = submitted_features or feature_values
            ml_form_error = True
            ml_error_message = str(exc)
            ml_invalid_fields = _find_invalid_feature_names(submitted_features)
            messages.error(request, f"Invalid ML forecast input: {exc}")

    elif request.method == "POST" and form_type == "morocco_eto":
        # Preserve Area A ML prediction & parameters when user submits Morocco FAO-56 form
        carried_features = _collect_submitted_features(request.POST)
        carried_model_key = request.POST.get("model_key")
        session_ml = request.session.get("irrigation_ml_state") if hasattr(request, "session") else None

        active_inputs: dict[str, Any] = {}
        active_edited = False
        if len(carried_features) == len(ml_cfg.MODEL_FEATURES):
            active_inputs = carried_features
            active_edited = _was_edited_from_replay(carried_features, baseline_features)
        elif (
            isinstance(session_ml, dict)
            and session_ml.get("sector") == selected_id
            and session_ml.get("sample_ts") == selected_ts
            and session_ml.get("inputs")
        ):
            active_inputs = dict(session_ml["inputs"])
            active_edited = bool(session_ml.get("edited_from_replay", True))
            if not carried_model_key and session_ml.get("model_key"):
                selected_model_key = str(session_ml["model_key"])
        elif baseline_features:
            active_inputs = baseline_features
            active_edited = False

        if settings.ML_TRAINING_ENABLED and active_inputs:
            try:
                ml_prediction = predict_24h_moisture(
                    sector=selected_id,
                    inputs=active_inputs,
                    model_key=selected_model_key,
                    actual_moisture_24h=None if active_edited else actual_target_24h,
                    source_timestamp=None if active_edited else (selected_ts or None),
                )
                feature_values = active_inputs
            except (ValueError, RuntimeError):
                # Fall back to valid baseline observation if carried draft had invalid numbers
                if baseline_features:
                    try:
                        ml_prediction = predict_24h_moisture(
                            sector=selected_id,
                            inputs=baseline_features,
                            model_key=selected_model_key,
                            actual_moisture_24h=actual_target_24h,
                            source_timestamp=selected_ts or None,
                        )
                        feature_values = baseline_features
                    except (ValueError, RuntimeError):
                        ml_prediction = None
                        feature_values = active_inputs

    # On initial GET (or unhandled non-ML POST fallback), evaluate selected historical sample
    if ml_prediction is None and not ml_form_error and request.method == "GET" and settings.ML_TRAINING_ENABLED and feature_values:
        try:
            ml_prediction = predict_24h_moisture(
                sector=selected_id,
                inputs=feature_values,
                model_key=selected_model_key,
                actual_moisture_24h=actual_target_24h,
                source_timestamp=selected_ts,
            )
            if hasattr(request, "session"):
                request.session["irrigation_ml_state"] = {
                    "sector": selected_id,
                    "sample_ts": selected_ts,
                    "model_key": ml_prediction["model_key"],
                    "inputs": {col: feature_values.get(col) for col in ml_cfg.MODEL_FEATURES},
                    "edited_from_replay": False,
                }
        except (ValueError, RuntimeError):
            ml_prediction = None

    morocco_demand = _compute_morocco_demand(
        eto_summary=eto_summary,
        month=selected_month,
        crop_key=selected_crop,
        stage_key=selected_stage,
        efficiency_pct=efficiency_pct,
    )

    if hasattr(request, "session"):
        request.session["irrigation_morocco_params"] = {
            "eto_month": selected_month,
            "eto_crop": selected_crop,
            "eto_stage": selected_stage,
            "efficiency_pct": efficiency_pct,
        }

    if request.method == "POST" and form_type == "morocco_eto":
        MoroccoPlanningLog.objects.create(
            month_label=morocco_demand["month_label"],
            crop_label=morocco_demand["crop_label"],
            kc=morocco_demand["kc"],
            efficiency_pct=morocco_demand["efficiency_pct"],
            eto_mm_day=morocco_demand["eto_mm_day"],
            etc_mm_day=morocco_demand["etc_mm_day"],
            effective_rain_mm_day=morocco_demand["effective_rain_mm_day"],
            net_mm_day=morocco_demand["net_mm_day"],
            gross_mm_day=morocco_demand["gross_mm_day"],
            gross_m3_ha_day=morocco_demand["gross_m3_ha_day"],
        )

    feature_fields = [
        {
            **spec,
            "value": (
                ""
                if (spec["name"] in feature_values and str(feature_values[spec["name"]]).strip().lower() == "nan")
                else feature_values.get(spec["name"], "")
            ),
            "is_invalid": spec["name"] in ml_invalid_fields,
        }
        for spec in ml_cfg.MODEL_FEATURE_SPECS
    ]

    dataset_missing_for_ml = not historical_dataset_available or not mendeley_dataset_available
    expand_inputs_accordion = ml_form_error or not historical_dataset_available

    context = {
        "active_page": "irrigation",
        "ml_training_enabled": settings.ML_TRAINING_ENABLED,
        "feature_count": len(ml_cfg.MODEL_FEATURES),
        "sectors": sectors,
        "selected_sector": selected_sector,
        "historical_samples": historical_samples,
        "selected_ts": selected_ts,
        "feature_fields": feature_fields,
        "ml_prediction": ml_prediction,
        "ml_form_error": ml_form_error,
        "ml_error_message": ml_error_message,
        "expand_inputs_accordion": expand_inputs_accordion,
        "mendeley_dataset_available": mendeley_dataset_available,
        "historical_dataset_available": historical_dataset_available,
        "dataset_missing_for_ml": dataset_missing_for_ml,
        "available_models": training_summary["models"] if training_summary else [],
        "selected_model_key": selected_model_key,
        "eto_months": eto_summary["monthly"],
        "eto_crops": ml_cfg.FAO56_MOROCCO_CROPS,
        "eto_stages": ml_cfg.FAO56_CROP_STAGES,
        "morocco_demand": morocco_demand,
        "recent_ml_logs": ItalianForecastLog.objects.all()[:5],
        "recent_morocco_logs": MoroccoPlanningLog.objects.all()[:5],
    }
    return render(request, "irrigation/index.html", context)
