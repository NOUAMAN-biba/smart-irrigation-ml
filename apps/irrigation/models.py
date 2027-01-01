"""SQLite models for logging real ML forecasts (Italy) and FAO-56 plans (Morocco)."""

from django.db import models


class ItalianForecastLog(models.Model):
    """Stores executed Phase A 8-feature ML soil moisture forecasts (Arnesano, Italy)."""

    sector = models.PositiveSmallIntegerField()
    crop = models.CharField(max_length=100)
    model_key = models.CharField(max_length=64)
    source_timestamp = models.CharField(max_length=40, blank=True)
    current_moisture = models.FloatField()
    predicted_moisture_24h = models.FloatField()
    actual_moisture_24h = models.FloatField(null=True, blank=True)
    agronomic_class = models.CharField(max_length=32)
    decision_status = models.CharField(max_length=24, default="IRRIGATE")
    needs_irrigation = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"Zone {self.sector} ({self.model_key}): {self.predicted_moisture_24h}%"


class MoroccoPlanningLog(models.Model):
    """Stores FAO-56 Penman-Monteith water demand estimates for Marrakech, Morocco."""

    month_label = models.CharField(max_length=16)
    crop_label = models.CharField(max_length=120)
    kc = models.FloatField()
    efficiency_pct = models.FloatField()
    eto_mm_day = models.FloatField()
    etc_mm_day = models.FloatField()
    effective_rain_mm_day = models.FloatField()
    net_mm_day = models.FloatField()
    gross_mm_day = models.FloatField()
    gross_m3_ha_day = models.FloatField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"Marrakech {self.month_label} - {self.crop_label}: {self.gross_mm_day} mm/d"
