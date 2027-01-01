"""Model Evaluation views comparing historical 32f -> 10f -> Phase A 8-feature models."""

import json

from django.conf import settings
from django.shortcuts import render
from django.views.decorators.http import require_GET

from apps.predictions.management.commands.train_models import sync_training_summary_to_db
from apps.predictions.models import ModelExperiment
from ml import config as ml_cfg
from ml.evaluation import DOMAIN_TRANSFER_SAFEGUARDS
from ml.inference import get_training_summary
from ml.models import MODEL_REGISTRY


def _load_optional_report(path) -> dict | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _ensure_experiments_synced(training_summary: dict | None) -> None:
    """Keep SQLite ModelExperiment aligned with saved training metrics or specs."""
    if training_summary:
        n_feats = training_summary["dataset_summary"]["feature_count"]
        expected_origin = f"Arnesano, Italy (Phase A — {n_feats} Selected Features)"
        best_key = training_summary.get("best_model_key")
        best_entry = next((m for m in training_summary["models"] if m["model_key"] == best_key), None)
        db_best = ModelExperiment.objects.filter(status="evaluated", is_best_model=True).first()
        in_sync = (
            db_best is not None
            and best_entry is not None
            and db_best.model_key == best_key
            and db_best.dataset_origin == expected_origin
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
                "dataset_origin": "Arnesano, Italy (Phase A — 8 Selected Features)",
                "validated_for_morocco": False,
                "notes": spec.description,
            },
        )


@require_GET
def evaluation(request):
    """Render Model Evaluation across 32f -> 10f -> 8f Phase A progression, ablation & LOSO."""
    training_summary = get_training_summary()
    _ensure_experiments_synced(training_summary)
    experiments = ModelExperiment.objects.all()

    best_entry = None
    comparison_rows = []
    per_sector_rows = []
    ablation_rows = []
    eval_charts = {}
    ref32 = {}
    ref10 = {}

    if training_summary:
        best_key = training_summary.get("best_model_key")
        best_entry = next(
            (m for m in training_summary["models"] if m["model_key"] == best_key),
            None,
        )
        pers = training_summary["persistence_baseline_test"]
        ref32 = training_summary.get("reference_32_features") or {}
        ref10 = training_summary.get("reference_10_features") or {}
        if not ref10:
            raw_10 = _load_optional_report(ml_cfg.REFERENCE_10_REPORT_JSON)
            if raw_10:
                b10 = next((m for m in raw_10.get("models", []) if m["model_key"] == raw_10.get("best_model_key")), None)
                ref10 = {
                    "best_display_name": b10["display_name"] if b10 else "",
                    "best_val_metrics": b10.get("val_metrics") if b10 else None,
                    "best_test_metrics": b10.get("test_metrics") if b10 else None,
                    "models": [
                        {
                            "model_key": m["model_key"],
                            "val_rmse": m["val_metrics"]["rmse"],
                            "test_rmse": m["test_metrics"]["rmse"],
                            "test_mae": m["test_metrics"]["mae"],
                        }
                        for m in raw_10.get("models", [])
                    ],
                }

        ref32_by_key = {m["model_key"]: m for m in ref32.get("models", [])}
        ref10_by_key = {m["model_key"]: m for m in ref10.get("models", [])}

        for m in training_summary["models"]:
            r32 = ref32_by_key.get(m["model_key"], {})
            r10 = ref10_by_key.get(m["model_key"], {})
            comparison_rows.append({
                "model_key": m["model_key"],
                "display_name": m["display_name"],
                "is_best": m["is_best_model"],
                "is_validated_8f": bool(m.get("is_scientifically_validated_8f", False)),
                "hyperparameter_validation": m.get("hyperparameter_validation", "evaluated"),
                "rmse_32": r32.get("test_rmse"),
                "rmse_10": r10.get("test_rmse"),
                "val_rmse": m["val_metrics"]["rmse"],
                "rmse": m["test_metrics"]["rmse"],
                "mae": m["test_metrics"]["mae"],
                "r2": m["test_metrics"]["r2"],
                "delta_r2": m["test_metrics"]["delta_r2"],
                "skill": m["test_metrics"]["persistence_skill_pct"],
            })

        if best_entry and best_entry.get("per_sector_test"):
            for sec_str in sorted(best_entry["per_sector_test"].keys(), key=int):
                sec_id = int(sec_str)
                sm = best_entry["per_sector_test"][sec_str]
                meta = ml_cfg.SECTOR_METADATA[sec_id]
                per_sector_rows.append({
                    "sector": sec_id,
                    "crop": meta["crop"],
                    "n_samples": sm["n_samples"],
                    "rmse": sm["rmse"],
                    "persistence_rmse": sm["persistence_rmse"],
                    "mae": sm["mae"],
                    "delta_r2": sm["delta_r2"],
                    "persistence_skill_pct": sm["persistence_skill_pct"],
                    "r2": sm["r2"],
                })

        ablation_report = _load_optional_report(ml_cfg.ML_REPORTS_DIR / "ablation_and_validation.json")
        if ablation_report and "ablation_phase_a_all_models" in ablation_report:
            ab_phase_a = ablation_report["ablation_phase_a_all_models"]
            for cfg_key in ("full_10f", "no_madp", "no_flow_rate", "no_madp_no_flow_rate"):
                cfg_data = ab_phase_a.get(cfg_key)
                if not cfg_data:
                    continue
                ridge = cfg_data["models"].get("ridge_regression", {})
                hgb = cfg_data["models"].get("gradient_boosting", {})
                ridge_loso = {r["held_out_sector"]: r["metrics"] for r in ridge.get("loso_validation", [])}
                ablation_rows.append({
                    "config_key": cfg_key,
                    "label": cfg_data["label"],
                    "feature_count": cfg_data["feature_count"],
                    "ridge_val_rmse": ridge.get("val_metrics", {}).get("rmse"),
                    "ridge_test_rmse": ridge.get("test_metrics", {}).get("rmse"),
                    "ridge_test_mae": ridge.get("test_metrics", {}).get("mae"),
                    "ridge_delta_r2": ridge.get("test_metrics", {}).get("delta_r2"),
                    "ridge_skill": ridge.get("test_metrics", {}).get("persistence_skill_pct"),
                    "ridge_loso_z4": ridge_loso.get(4, {}).get("rmse"),
                    "ridge_loso_z4_r2": ridge_loso.get(4, {}).get("r2"),
                    "ridge_loso_z5": ridge_loso.get(5, {}).get("rmse"),
                    "ridge_loso_z5_r2": ridge_loso.get(5, {}).get("r2"),
                    "hgb_val_rmse": hgb.get("val_metrics", {}).get("rmse"),
                    "hgb_test_rmse": hgb.get("test_metrics", {}).get("rmse"),
                })

        eval_charts = {
            "comparison": {
                "labels": ["Persistence"] + [m["display_name"].replace(" Regressor", "").replace(" (L2 Baseline)", "") for m in training_summary["models"]],
                "rmse_32": [pers["rmse"]] + [ref32_by_key.get(m["model_key"], {}).get("test_rmse") for m in training_summary["models"]],
                "rmse_10": [pers["rmse"]] + [ref10_by_key.get(m["model_key"], {}).get("test_rmse") for m in training_summary["models"]],
                "rmse_8": [pers["rmse"]] + [m["test_metrics"]["rmse"] for m in training_summary["models"]],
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
        "ref32": ref32,
        "ref10": ref10,
        "comparison_rows": comparison_rows,
        "per_sector_rows": per_sector_rows,
        "ablation_rows": ablation_rows,
        "eval_charts": eval_charts,
        "safeguards": DOMAIN_TRANSFER_SAFEGUARDS,
    }
    return render(request, "predictions/evaluation.html", context)
