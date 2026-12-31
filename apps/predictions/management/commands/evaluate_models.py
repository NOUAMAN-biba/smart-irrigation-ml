"""Management command to evaluate existing .joblib artifacts + LOSO without retraining."""

from django.core.management.base import BaseCommand

from apps.predictions.management.commands.train_models import sync_training_summary_to_db
from ml.train import evaluate_existing_artifacts_and_loso


class Command(BaseCommand):
    help = "Evaluate saved .joblib models for train/test metrics, confusion matrix, and LOSO."

    def handle(self, *args, **options):
        summary = evaluate_existing_artifacts_and_loso()
        sync_training_summary_to_db(summary)
        self.stdout.write(self.style.SUCCESS("Updated evaluation report from saved .joblib artifacts."))
        for item in summary["models"]:
            trm = item["train_metrics"]
            tm = item["test_metrics"]
            cm = tm["confusion_matrix"]
            self.stdout.write(
                f"  {item['display_name']}: Train RMSE={trm['rmse']} -> Test RMSE={tm['rmse']} "
                f"(gap={item['overfitting_gap_rmse']}), CM={cm}"
            )
        for row in summary.get("loso_validation", []):
            m = row["metrics"]
            self.stdout.write(
                f"  LOSO Held-out Zone {row['held_out_sector']} ({row['crop']}): "
                f"RMSE={m['rmse']} vs Pers={m['persistence_rmse']}, Skill={m['persistence_skill_pct']}%"
            )
