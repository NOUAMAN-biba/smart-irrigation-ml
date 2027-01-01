"""Views for inspecting and summarizing the preserved datasets."""

from django.contrib import messages
from django.http import JsonResponse
from django.shortcuts import redirect, render
from django.views.decorators.http import require_GET, require_POST

from apps.datasets.models import DatasetSource
from apps.datasets.services import get_latest_inspection_summary
from ml import config as ml_cfg
from ml.inference import get_training_summary


def _build_dataset_charts(summary: dict) -> dict:
    """Prepare readable Chart.js series for the Dataset Overview page."""
    mendeley = summary["mendeley"]
    nasa = summary["nasa_power"]
    sectors = mendeley["preprocessed_sectors"]
    stats_by_sector = {int(row["sector"]): row for row in mendeley["sector_statistics"]}

    return {
        "sector_coverage": {
            "labels": [f"Zone {s['sector']} ({s['crop']})" for s in sectors],
            "preprocessed_rows": [s["rows"] for s in sectors],
            "irrigation_events": [stats_by_sector.get(s["sector"], {}).get("total_irrigation", 0) for s in sectors],
            "fertigation_events": [stats_by_sector.get(s["sector"], {}).get("total_fertigation", 0) for s in sectors],
        },
        "morocco_annual": {
            "labels": [str(row["year"]) for row in nasa["annual_summary"]],
            "rain_mm": [row["rain_total_mm"] for row in nasa["annual_summary"]],
            "temp_c": [row["t2m_mean"] for row in nasa["annual_summary"]],
        },
    }


@require_GET
def overview(request):
    """Render simplified Dataset Overview with charts and collapsible detailed audits."""
    run, summary = get_latest_inspection_summary()
    sources = DatasetSource.objects.all()

    context = {
        "active_page": "datasets",
        "inspection_run": run,
        "training_summary": get_training_summary(),
        "sources": sources,
        "mendeley": summary["mendeley"],
        "nasa": summary["nasa_power"],
        "limitations": summary["limitations"],
        "charts_payload": _build_dataset_charts(summary),
    }
    return render(request, "datasets/overview.html", context)


@require_POST
def refresh(request):
    """Re-run read-only inspection across Data/ and store a new SQLite snapshot."""
    run, _ = get_latest_inspection_summary(force_refresh=True)
    messages.success(
        request,
        f"Dataset inspection refreshed (#{run.pk}): {run.total_files_inspected} files verified read-only.",
    )
    return redirect("datasets:overview")


@require_GET
def api_summary(request):
    """Return the latest dataset inspection JSON payload."""
    run, summary = get_latest_inspection_summary()
    return JsonResponse(
        {
            "inspection_id": run.pk,
            "created_at": run.created_at.isoformat(),
            "total_files_inspected": run.total_files_inspected,
            "preprocessed_rows_total": run.preprocessed_rows_total,
            "morocco_daily_rows": run.morocco_daily_rows,
            "summary": summary,
        }
    )
