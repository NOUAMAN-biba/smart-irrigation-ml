"""SQLite schema tracking trained ML models and out-of-sample metrics."""

from django.db import models


class ModelExperiment(models.Model):
    """Stores prepared or trained ML models and verified train/val/test metrics."""

    STATUS_CHOICES = [
        ("prepared", "Prepared (Not Yet Trained)"),
        ("training", "Training"),
        ("evaluated", "Evaluated"),
        ("archived", "Archived"),
    ]

    model_key = models.SlugField(max_length=64, unique=True)
    display_name = models.CharField(max_length=120)
    model_family = models.CharField(max_length=80)
    status = models.CharField(max_length=24, choices=STATUS_CHOICES, default="prepared")
    target_column = models.CharField(max_length=80, default="target_mean_24h")
    dataset_origin = models.CharField(max_length=150, default="Arnesano, Italy (Zones 1, 2, 4, 5 Clean Grid)")
    validated_for_morocco = models.BooleanField(default=False)
    is_best_model = models.BooleanField(default=False)

    train_mae = models.FloatField(null=True, blank=True)
    train_rmse = models.FloatField(null=True, blank=True)
    train_r2 = models.FloatField(null=True, blank=True)
    overfitting_gap_rmse = models.FloatField(null=True, blank=True)

    mae = models.FloatField(null=True, blank=True)
    rmse = models.FloatField(null=True, blank=True)
    r2_score = models.FloatField(null=True, blank=True)
    delta_r2 = models.FloatField(null=True, blank=True)
    persistence_skill_pct = models.FloatField(null=True, blank=True)
    alert_accuracy = models.FloatField(null=True, blank=True)
    alert_precision = models.FloatField(null=True, blank=True)
    alert_recall = models.FloatField(null=True, blank=True)
    alert_specificity = models.FloatField(null=True, blank=True)
    alert_balanced_accuracy = models.FloatField(null=True, blank=True)
    alert_pr_auc = models.FloatField(null=True, blank=True)
    alert_f1 = models.FloatField(null=True, blank=True)
    confusion_matrix = models.JSONField(default=dict, blank=True)
    agronomic_class_accuracy = models.FloatField(null=True, blank=True)

    artifact_path = models.CharField(max_length=255, blank=True)
    best_params = models.JSONField(default=dict, blank=True)
    notes = models.TextField(blank=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["rmse", "model_key"]

    def __str__(self) -> str:
        return f"{self.display_name} [{self.get_status_display()}]"
