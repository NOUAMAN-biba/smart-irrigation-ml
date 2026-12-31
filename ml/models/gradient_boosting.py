"""Histogram Gradient Boosting regression pipeline builder."""

from typing import Any, Sequence
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline

from ml import config as cfg
from ml.models.base import ModelSpec
from ml.preprocessing.pipeline import build_numeric_preprocessor


def build_gradient_boosting_pipeline(
    params: dict[str, Any] | None = None,
    feature_columns: Sequence[str] | None = None,
) -> Pipeline:
    """Return an unfitted HistGradientBoostingRegressor pipeline."""
    cfg_params = {
        "max_iter": 200,
        "learning_rate": 0.05,
        "max_depth": 6,
        "min_samples_leaf": 20,
        "l2_regularization": 0.1,
        "random_state": 42,
    }
    if params:
        cfg_params.update(params)
    cols = list(feature_columns or cfg.MODEL_FEATURES)
    return Pipeline(
        steps=[
            ("preprocessor", build_numeric_preprocessor(feature_columns=cols, scale_features=False)),
            ("regressor", HistGradientBoostingRegressor(**cfg_params)),
        ]
    )


GRADIENT_BOOSTING_SPEC = ModelSpec(
    key="gradient_boosting",
    display_name="HistGradientBoosting Regressor",
    family="Gradient Boosted Trees",
    estimator_name="sklearn.ensemble.HistGradientBoostingRegressor",
    description=(
        "Histogram-based Scikit-learn gradient boosting tuned for tabular weather/soil "
        "interactions and non-linear wetting/drying curves."
    ),
    requires_scaling=False,
    default_hyperparameters={
        "max_iter": 200,
        "learning_rate": 0.05,
        "max_depth": 6,
        "min_samples_leaf": 20,
        "l2_regularization": 0.1,
        "random_state": 42,
    },
    search_space={
        "regressor__max_iter": [150, 250, 350],
        "regressor__learning_rate": [0.03, 0.05, 0.08],
        "regressor__max_depth": [4, 6, 8],
        "regressor__min_samples_leaf": [15, 25, 40],
        "regressor__l2_regularization": [0.0, 0.1, 1.0],
    },
    builder=build_gradient_boosting_pipeline,
)
