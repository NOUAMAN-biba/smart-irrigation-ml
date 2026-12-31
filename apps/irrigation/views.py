"""Irrigation views separating Italy ML 32-feature forecasting from Morocco FAO-56 planning."""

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
    get_historical_test_samples,
    get_training_summary,
    load_historical_feature_row,
    predict_24h_moisture,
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


@require_http_methods(["GET", "POST"])
def index(request):
    """Render separated Italy ML 32-feature forecast & Morocco FAO-56 planning modules."""
    _, summary = get_latest_inspection_summary()
    eto_summary = get_marrakech_eto_summary()
    training_summary = get_training_summary()

    sectors = [s for s in summary["mendeley"]["preprocessed_sectors"] if s["sector"] in ml_cfg.TRAINING_SECTORS]

    try:
        selected_id = int(request.POST.get("sector") or request.GET.get("sector") or 1)
    except ValueError:
        selected_id = 1
    if selected_id not in ml_cfg.TRAINING_SECTORS:
        selected_id = 1

    selected_sector = next((s for s in sectors if s["sector"] == selected_id), sectors[0])
    historical_samples = get_historical_test_samples(selected_id, limit=16)
    default_ts = historical_samples[0]["ts"] if historical_samples else ""
    selected_ts = (
        request.POST.get("sample_ts")
        or request.GET.get("sample_ts")
        or default_ts
    )

    selected_model_key = request.POST.get("model_key") or (
        training_summary.get("best_model_key") if training_summary else "gradient_boosting"
    )

    # Load exact 32-feature historical observation from clean_zones_1_2_4_5.csv
    feature_values: dict[str, Any] = {}
    actual_target_24h: float | None = None
    if selected_ts:
        try:
            feature_values, actual_target_24h = load_historical_feature_row(selected_id, selected_ts)
        except ValueError:
            selected_ts = default_ts
            if selected_ts:
                feature_values, actual_target_24h = load_historical_feature_row(selected_id, selected_ts)

    # Morocco planning inputs
    try:
        selected_month = int(request.POST.get("eto_month") or request.GET.get("eto_month") or 7)
    except ValueError:
        selected_month = 7
    if selected_month < 1 or selected_month > 12:
        selected_month = 7

    selected_crop = request.POST.get("eto_crop") or request.GET.get("eto_crop") or "olive"
    if selected_crop not in ml_cfg.FAO56_MOROCCO_CROPS:
        selected_crop = "olive"

    selected_stage = request.POST.get("eto_stage") or request.GET.get("eto_stage") or "mid"
    if selected_stage not in ml_cfg.FAO56_CROP_STAGES:
        selected_stage = "mid"

    try:
        efficiency_pct = float(request.POST.get("efficiency_pct") or 90.0)
    except ValueError:
        efficiency_pct = 90.0
    if efficiency_pct < 40.0 or efficiency_pct > 98.0:
        messages.warning(request, "Irrigation efficiency clamped to valid physical bounds [40%, 98%].")
        efficiency_pct = max(40.0, min(98.0, efficiency_pct))

    ml_prediction = None
    form_type = request.POST.get("form_type", "") if request.method == "POST" else ""

    if request.method == "POST" and form_type == "ml_forecast":
        # Collect all 32 features explicitly from POST without inventing missing values
        submitted_features: dict[str, Any] = {}
        edited_from_replay = False
        for col in ml_cfg.MODEL_FEATURES:
            field_name = f"feat_{col}"
            if field_name in request.POST:
                submitted_features[col] = request.POST.get(field_name)
                orig_val = feature_values.get(col)
                orig_str = "" if (orig_val is None or (isinstance(orig_val, float) and math.isnan(orig_val))) else str(orig_val)
                if feature_values and orig_str != str(submitted_features[col]):
                    edited_from_replay = True

        try:
            ml_prediction = predict_24h_moisture(
                sector=selected_id,
                inputs=submitted_features,
                model_key=selected_model_key,
                actual_moisture_24h=None if edited_from_replay else actual_target_24h,
                source_timestamp=None if edited_from_replay else selected_ts,
            )
            feature_values = submitted_features
            ItalianForecastLog.objects.create(
                sector=selected_id,
                crop=ml_prediction["crop"],
                model_key=ml_prediction["model_key"],
                source_timestamp=ml_prediction["source_timestamp"] or "Custom 10-feature input",
                current_moisture=ml_prediction["current_moisture"],
                predicted_moisture_24h=ml_prediction["predicted_moisture_24h"],
                actual_moisture_24h=ml_prediction["actual_moisture_24h"],
                agronomic_class=ml_prediction["agronomic_class"],
                decision_status=ml_prediction["decision_status"],
                needs_irrigation=ml_prediction["needs_irrigation"],
            )
        except (ValueError, RuntimeError) as exc:
            feature_values = submitted_features or feature_values
            messages.error(request, f"Invalid ML forecast input: {exc}")

    # On initial GET, run live prediction on the selected real 32-feature historical sample
    if ml_prediction is None and request.method == "GET" and settings.ML_TRAINING_ENABLED and feature_values:
        try:
            ml_prediction = predict_24h_moisture(
                sector=selected_id,
                inputs=feature_values,
                model_key=selected_model_key,
                actual_moisture_24h=actual_target_24h,
                source_timestamp=selected_ts,
            )
        except Exception:
            ml_prediction = None

    morocco_demand = _compute_morocco_demand(
        eto_summary=eto_summary,
        month=selected_month,
        crop_key=selected_crop,
        stage_key=selected_stage,
        efficiency_pct=efficiency_pct,
    )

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
            "value": "" if (spec["name"] in feature_values and str(feature_values[spec["name"]]) == "nan") else feature_values.get(spec["name"], ""),
        }
        for spec in ml_cfg.MODEL_FEATURE_SPECS
    ]

    context = {
        "active_page": "irrigation",
        "ml_training_enabled": settings.ML_TRAINING_ENABLED,
        "sectors": sectors,
        "selected_sector": selected_sector,
        "historical_samples": historical_samples,
        "selected_ts": selected_ts,
        "feature_fields": feature_fields,
        "ml_prediction": ml_prediction,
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
