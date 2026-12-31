from django.urls import path

from . import views

app_name = "datasets"

urlpatterns = [
    path("", views.overview, name="overview"),
    path("refresh/", views.refresh, name="refresh"),
    path("api/summary/", views.api_summary, name="api_summary"),
]
