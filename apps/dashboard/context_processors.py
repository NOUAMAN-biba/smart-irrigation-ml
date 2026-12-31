"""Context processors exposing global governance and phase flags to templates."""

from django.conf import settings


def project_status(request):
    """Provide global ML phase status flags without fabricating metrics."""
    return {
        "ml_training_enabled": getattr(settings, "ML_TRAINING_ENABLED", False),
        "project_phase": getattr(settings, "PROJECT_PHASE", "Phase 1 — Infrastructure & Dataset Inspection"),
    }
