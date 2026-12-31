from django.contrib import admin

from .models import DatasetFileProfile, DatasetInspectionRun, DatasetSource


@admin.register(DatasetSource)
class DatasetSourceAdmin(admin.ModelAdmin):
    list_display = ("name", "country", "region", "temporal_resolution", "coverage_start", "coverage_end")
    search_fields = ("name", "country", "region")


@admin.register(DatasetInspectionRun)
class DatasetInspectionRunAdmin(admin.ModelAdmin):
    list_display = ("id", "created_at", "status", "total_files_inspected", "preprocessed_rows_total", "morocco_daily_rows")
    readonly_fields = ("created_at",)


@admin.register(DatasetFileProfile)
class DatasetFileProfileAdmin(admin.ModelAdmin):
    list_display = ("file_name", "source", "layer", "row_count", "column_count", "size_mb", "is_modeling_candidate")
    list_filter = ("source", "layer", "is_modeling_candidate")
    search_fields = ("file_name", "relative_path")
