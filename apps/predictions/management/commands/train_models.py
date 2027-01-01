"""Management command to run controlled Phase A training & sync SQLite metrics."""

from django.core.management.base import BaseCommand

from apps.predictions.models import ModelExperiment
from ml.inference import clear_dataset_cache
from ml.train import run_training_pipeline


def sync_training_summary_to_db(summary: dict) -> None:
    """Persist verified train/test metrics and confusion matrices into SQLite."""
    n_feats = summary["dataset_summary"]["feature_count"]
    for item in summary["models"]:
        tm = item["test_metrics"]
        vm = item.get("val_metrics") or {}
        trm = item.get("train_metrics") or {}
        prov = item.get("hyperparameter_validation", "evaluated")
        ModelExperiment.objects.update_or_create(
            model_key=item["model_key"],
            defaults={
                "display_name": item["display_name"],
                "model_family": item["family"],
                "status": "evaluated",
                "target_column": "target_mean_24h (via residual delta)",
                "dataset_origin": f"Arnesano, Italy (Phase A — {n_feats} Selected Features)",
                "validated_for_morocco": False,
                "is_best_model": bool(item.get("is_best_model", False)),
                "train_mae": trm.get("mae"),
                "train_rmse": trm.get("rmse"),
                "train_r2": trm.get("r2"),
                "overfitting_gap_rmse": item.get("overfitting_gap_rmse"),
                "mae": tm["mae"],
                "rmse": tm["rmse"],
                "r2_score": tm["r2"],
                "delta_r2": tm["delta_r2"],
                "persistence_skill_pct": tm["persistence_skill_pct"],
                "alert_accuracy": tm["alert_accuracy"],
                "alert_precision": tm.get("alert_precision"),
                "alert_recall": tm.get("alert_recall"),
                "alert_specificity": tm.get("alert_specificity"),
                "alert_balanced_accuracy": tm.get("alert_balanced_accuracy"),
                "alert_pr_auc": tm.get("alert_pr_auc"),
                "alert_f1": tm["alert_f1"],
                "confusion_matrix": tm.get("confusion_matrix", {}),
                "agronomic_class_accuracy": tm["agronomic_class_accuracy"],
                "artifact_path": item["artifact_path"],
                "best_params": item["best_params"],
                "notes": (
                    f"{n_feats} features ({prov}); Val RMSE={vm.get('rmse', 'n/a')}%; "
                    f"trained on {summary['dataset_summary']['train_rows']:,} rows; "
                    f"evaluated on {tm['n_samples']:,} test rows."
                ),
            },
        )


class Command(BaseCommand):
    help = "Build Phase A clean dataset, compute Marrakech ET0, train 8-feature models, and store metrics."

    def handle(self, *args, **options):
        self.stdout.write("Running Phase A 8-feature training pipeline...")
        summary = run_training_pipeline()
        clear_dataset_cache()
        sync_training_summary_to_db(summary)

        pers = summary["persistence_baseline_test"]
        self.stdout.write(
            f"Persistence baseline (test n={pers['n_samples']}): "
            f"MAE={pers['mae']}, RMSE={pers['rmse']}, R2={pers['r2']}"
        )
        for item in summary["models"]:
            tm = item["test_metrics"]
            tag = " [BEST]" if item.get("is_best_model") else ""
            self.stdout.write(
                f"  {item['display_name']}{tag}: MAE={tm['mae']}, RMSE={tm['rmse']}, "
                f"R2={tm['r2']}, DeltaR2={tm['delta_r2']}, Skill={tm['persistence_skill_pct']}%, "
                f"AlertF1={tm['alert_f1']}"
            )
        self.stdout.write(
            self.style.SUCCESS(
                f"Training complete. Best model: {summary['best_model_key']}. "
                f"Morocco ET0 rows: {summary['morocco_eto_summary']['daily_rows']}."
            )
        )
