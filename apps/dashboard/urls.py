from django.urls import path

from . import views

app_name = "dashboard"

urlpatterns = [
    path("", views.index, name="index"),
    path("api/overview-charts/", views.charts_data, name="charts_data"),
]
