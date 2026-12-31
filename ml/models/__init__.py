"""Controlled ML model registry."""

from ml.models.base import ModelSpec
from ml.models.gradient_boosting import GRADIENT_BOOSTING_SPEC
from ml.models.random_forest import RANDOM_FOREST_SPEC
from ml.models.regression import RIDGE_BASELINE_SPEC
from ml.models.xgboost_model import XGBOOST_SPEC

MODEL_REGISTRY: dict[str, ModelSpec] = {
    RIDGE_BASELINE_SPEC.key: RIDGE_BASELINE_SPEC,
    RANDOM_FOREST_SPEC.key: RANDOM_FOREST_SPEC,
    GRADIENT_BOOSTING_SPEC.key: GRADIENT_BOOSTING_SPEC,
    XGBOOST_SPEC.key: XGBOOST_SPEC,
}


def get_registered_models() -> list[dict[str, object]]:
    """Serialize registered model metadata cleanly."""
    return [
        {
            "key": spec.key,
            "display_name": spec.display_name,
            "family": spec.family,
            "estimator_name": spec.estimator_name,
            "description": spec.description,
            "requires_scaling": spec.requires_scaling,
            "default_hyperparameters": spec.default_hyperparameters,
            "status": "Prepared",
            "mae": None,
            "rmse": None,
            "r2": None,
        }
        for spec in MODEL_REGISTRY.values()
    ]
