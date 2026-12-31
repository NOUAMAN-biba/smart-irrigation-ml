from django.contrib import admin

from .models import ItalianForecastLog, MoroccoPlanningLog


@admin.register(ItalianForecastLog)
class ItalianForecastLogAdmin(admin.ModelAdmin):
    list_display = ("sector", "crop", "model_key", "current_moisture", "predicted_moisture_24h", "decision_status", "created_at")
    list_filter = ("sector", "model_key", "decision_status")


@admin.register(MoroccoPlanningLog)
class MoroccoPlanningLogAdmin(admin.ModelAdmin):
    list_display = ("month_label", "crop_label", "eto_mm_day", "etc_mm_day", "gross_mm_day", "created_at")
    list_filter = ("month_label",)
