"""Root URL configuration for the Smart Irrigation Recommendation System."""

from django.contrib import admin
from django.urls import include, path

urlpatterns = [
    path("admin/", admin.site.urls),
    path("", include("apps.dashboard.urls")),
    path("datasets/", include("apps.datasets.urls")),
    path("irrigation/", include("apps.irrigation.urls")),
    path("evaluation/", include("apps.predictions.urls")),
]
