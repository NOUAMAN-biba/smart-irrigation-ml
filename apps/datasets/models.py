"""SQLite models for persisting dataset source provenance and inspection runs."""

from django.db import models


class DatasetSource(models.Model):
    """Metadata describing an independent geographic dataset source."""

    slug = models.SlugField(max_length=64, unique=True)
    name = models.CharField(max_length=200)
    country = models.CharField(max_length=100)
    region = models.CharField(max_length=150)
    latitude = models.FloatField()
    longitude = models.FloatField()
    temporal_resolution = models.CharField(max_length=100)
    coverage_start = models.CharField(max_length=40, blank=True)
    coverage_end = models.CharField(max_length=40, blank=True)
    relative_path = models.CharField(max_length=255)
    role_in_project = models.CharField(max_length=200)
    notes = models.TextField(blank=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["slug"]

    def __str__(self) -> str:
        return f"{self.name} ({self.country})"


class DatasetInspectionRun(models.Model):
    """Cached snapshot of a read-only inspection across ``Data/``."""

    created_at = models.DateTimeField(auto_now_add=True)
    status = models.CharField(max_length=32, default="completed")
    total_files_inspected = models.PositiveIntegerField(default=0)
    preprocessed_rows_total = models.PositiveIntegerField(default=0)
    morocco_daily_rows = models.PositiveIntegerField(default=0)
    summary_payload = models.JSONField(default=dict)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"Inspection #{self.pk} ({self.created_at:%Y-%m-%d %H:%M})"


class DatasetFileProfile(models.Model):
    """Per-file structural metadata recorded during an inspection run."""

    inspection_run = models.ForeignKey(
        DatasetInspectionRun,
        on_delete=models.CASCADE,
        related_name="file_profiles",
    )
    source = models.ForeignKey(
        DatasetSource,
        on_delete=models.CASCADE,
        related_name="file_profiles",
    )
    layer = models.CharField(max_length=64)
    file_name = models.CharField(max_length=180)
    relative_path = models.CharField(max_length=320)
    size_mb = models.FloatField(default=0.0)
    row_count = models.PositiveIntegerField(default=0)
    column_count = models.PositiveIntegerField(default=0)
    date_start = models.CharField(max_length=40, blank=True)
    date_end = models.CharField(max_length=40, blank=True)
    is_modeling_candidate = models.BooleanField(default=False)
    notes = models.TextField(blank=True)

    class Meta:
        ordering = ["source__slug", "layer", "file_name"]

    def __str__(self) -> str:
        return f"{self.layer}/{self.file_name} ({self.row_count} rows)"
