"""Model Evaluation views comparing original 32-feature vs reduced 10-feature models."""

from django.conf import settings
from django.shortcuts import render
from django.views.decorators.http import require_GET

from apps.predictions.management.commands.train_models import sync_training_summary_to_db
from apps.predictions.models import ModelExperiment
from ml.evaluation import DOMAIN_TRANSFER_SAFEGUARDS
from ml.inference import get_training_summary
from ml.models import MODEL_REGISTRY


def _ensure_experiments_synced(training_summary: dict | None) -> None:
    """Keep SQLite ModelExperiment aligned with saved training metrics or specs."""
    if training_summary:
        best_key = training_summary.get("best_model_key")
        best_entry = next((m for m in training_summary["models"] if m["model_key"] == best_key), None)
        db_best = ModelExperiment.objects.filter(status="evaluated", is_best_model=True).first()
        in_sync = (
            db_best is not None
            and best_entry is not None
            and db_best.model_key == best_key
            and db_best.rmse == best_entry["test_metrics"]["rmse"]
            and db_best.alert_balanced_accuracy is not None
        )
        if not in_sync:
            sync_training_summary_to_db(training_summary)
        return

    for spec in MODEL_REGISTRY.values():
        ModelExperiment.objects.get_or_create(
            model_key=spec.key,
            defaults={
                "display_name": spec.display_name,
                "model_family": spec.family,
                "status": "prepared",
                "target_column": "target_mean_24h",
                "dataset_origin": "Arnesano, Italy (10 Selected Features)",
                "validated_for_morocco": False,
                "notes": spec.description,
            },
        )


@require_GET
def evaluation(request):
    """Render simplified Model Evaluation with 32-vs-10 feature comparison & details accordion."""
    training_summary = get_training_summary()
    _ensure_experiments_synced(training_summary)
    experiments = ModelExperiment.objects.all()

    best_entry = None
    comparison_rows = []
    eval_charts = {}

    if training_summary:
        best_key = training_summary.get("best_model_key")
        best_entry = next(
            (m for m in training_summary["models"] if m["model_key"] == best_key),
            None,
        )
        pers = training_summary["persistence_baseline_test"]
        ref32 = training_summary.get("reference_32_features") or {}
        ref_by_key = {m["model_key"]: m for m in ref32.get("models", [])}

        for m in training_summary["models"]:
            r = ref_by_key.get(m["model_key"], {})
            comparison_rows.append({
                "model_key": m["model_key"],
                "display_name": m["display_name"],
                "is_best": m["is_best_model"],
                "rmse_32": r.get("test_rmse"),
                "mae_32": r.get("test_mae"),
                "rmse_10": m["test_metrics"]["rmse"],
                "mae_10": m["test_metrics"]["mae"],
                "r2_10": m["test_metrics"]["r2"],
                "delta_r2_10": m["test_metrics"]["delta_r2"],
                "skill_10": m["test_metrics"]["persistence_skill_pct"],
            })

        eval_charts = {
            "comparison": {
                "labels": ["Persistence"] + [m["display_name"].replace(" Regressor", "") for m in training_summary["models"]],
                "rmse_32": [pers["rmse"]] + [ref_by_key.get(m["model_key"], {}).get("test_rmse") for m in training_summary["models"]],
                "rmse_10": [pers["rmse"]] + [m["test_metrics"]["rmse"] for m in training_summary["models"]],
            },
            "importances": {
                "labels": [item["feature"] for item in training_summary["top_feature_importances"]],
                "values": [item["importance"] for item in training_summary["top_feature_importances"]],
            },
        }

    context = {
        "active_page": "evaluation",
        "ml_training_enabled": settings.ML_TRAINING_ENABLED,
        "experiments": experiments,
        "training_summary": training_summary,
        "best_entry": best_entry,
        "comparison_rows": comparison_rows,
        "eval_charts": eval_charts,
        "safeguards": DOMAIN_TRANSFER_SAFEGUARDS,
    }
    return render(request, "predictions/evaluation.html", context)
