"""Dashboard views powered by real inspected datasets, Phase 2 models, and Marrakech ET0."""

from typing import Any

from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_GET

from apps.datasets.services import get_latest_inspection_summary
from apps.predictions.models import ModelExperiment
from apps.predictions.views import _ensure_experiments_synced
from ml.inference import get_training_summary
from ml.morocco import get_marrakech_eto_summary


def _build_chart_payload(summary: dict[str, Any], eto_summary: dict[str, Any]) -> dict[str, Any]:
    """Extract Chart.js datasets directly from verified dataset & ET0 summaries."""
    mendeley = summary["mendeley"]
    nasa = summary["nasa_power"]

    sectors = mendeley["preprocessed_sectors"]
    stats_by_sector = {int(row["sector"]): row for row in mendeley["sector_statistics"]}

    sector_labels = [f"Zone {s['sector']} ({s['crop']})" for s in sectors]
    preprocessed_counts = [s["rows"] for s in sectors]
    irr_events = [stats_by_sector.get(s["sector"], {}).get("total_irrigation", 0) for s in sectors]
    fert_events = [stats_by_sector.get(s["sector"], {}).get("total_fertigation", 0) for s in sectors]

    moisture_min = [s["moisture_min"] for s in sectors]
    moisture_mean = [s["moisture_mean"] for s in sectors]
    moisture_max = [s["moisture_max"] for s in sectors]
    madp_thresholds = [s["madp"] for s in sectors]
    fc_thresholds = [s["fc"] for s in sectors]

    annual = nasa["annual_summary"]
    years = [str(row["year"]) for row in annual]
    annual_rain = [row["rain_total_mm"] for row in annual]
    annual_temp = [row["t2m_mean"] for row in annual]

    monthly_eto = eto_summary["monthly"]
    month_labels = [row["label"] for row in monthly_eto]
    monthly_rain = [row["rain_monthly_mm"] for row in monthly_eto]
    monthly_eto_mm = [row["eto_monthly_mm"] for row in monthly_eto]
    monthly_temp = [row["t2m_mean"] for row in monthly_eto]

    return {
        "sector_coverage": {
            "labels": sector_labels,
            "preprocessed_rows": preprocessed_counts,
            "irrigation_events": irr_events,
            "fertigation_events": fert_events,
        },
        "sector_moisture": {
            "labels": sector_labels,
            "min": moisture_min,
            "mean": moisture_mean,
            "max": moisture_max,
            "madp": madp_thresholds,
            "fc": fc_thresholds,
        },
        "morocco_annual": {
            "labels": years,
            "rain_mm": annual_rain,
            "temp_c": annual_temp,
        },
        "morocco_monthly": {
            "labels": month_labels,
            "rain_mm": monthly_rain,
            "eto_mm": monthly_eto_mm,
            "temp_c": monthly_temp,
        },
    }


@require_GET
def index(request):
    """Render the clean agricultural overview dashboard."""
    run, summary = get_latest_inspection_summary()
    eto_summary = get_marrakech_eto_summary()
    training_summary = get_training_summary()
    _ensure_experiments_synced(training_summary)
    best_model = ModelExperiment.objects.filter(status="evaluated", is_best_model=True).first()
    best_entry = (
        next((m for m in training_summary["models"] if m["model_key"] == training_summary.get("best_model_key")), None)
        if training_summary
        else None
    )
    charts = _build_chart_payload(summary, eto_summary)

    context = {
        "active_page": "dashboard",
        "inspection_run": run,
        "mendeley": summary["mendeley"],
        "nasa": summary["nasa_power"],
        "eto_summary": eto_summary,
        "training_summary": training_summary,
        "best_model": best_model,
        "best_entry": best_entry,
        "charts_payload": charts,
    }
    return render(request, "dashboard/index.html", context)


@require_GET
def charts_data(request):
    """Serve verified Chart.js series as JSON."""
    _, summary = get_latest_inspection_summary()
    eto_summary = get_marrakech_eto_summary()
    return JsonResponse(_build_chart_payload(summary, eto_summary))
