from django.contrib import admin

from .models import ModelExperiment


@admin.register(ModelExperiment)
class ModelExperimentAdmin(admin.ModelAdmin):
    list_display = ("display_name", "model_family", "status", "target_column", "validated_for_morocco", "updated_at")
    list_filter = ("status", "model_family", "validated_for_morocco")
