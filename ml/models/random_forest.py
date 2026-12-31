"""Random Forest regression pipeline builder."""

from typing import Any, Sequence
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from ml import config as cfg
from ml.models.base import ModelSpec
from ml.preprocessing.pipeline import build_numeric_preprocessor


def build_random_forest_pipeline(
    params: dict[str, Any] | None = None,
    feature_columns: Sequence[str] | None = None,
) -> Pipeline:
    """Return an unfitted Random Forest regression pipeline."""
    cfg_params = {
        "n_estimators": 150,
        "max_depth": 12,
        "min_samples_leaf": 10,
        "max_features": "sqrt",
        "random_state": 42,
        "n_jobs": -1,
    }
    if params:
        cfg_params.update(params)
    cols = list(feature_columns or cfg.MODEL_FEATURES)
    return Pipeline(
        steps=[
            ("preprocessor", build_numeric_preprocessor(feature_columns=cols, scale_features=False)),
            ("regressor", RandomForestRegressor(**cfg_params)),
        ]
    )


RANDOM_FOREST_SPEC = ModelSpec(
    key="random_forest",
    display_name="Random Forest Regressor",
    family="Bagged Decision Trees",
    estimator_name="sklearn.ensemble.RandomForestRegressor",
    description=(
        "Non-linear ensemble capturing threshold effects across current moisture, "
        "recent applied irrigation, solar radiation, and air humidity."
    ),
    requires_scaling=False,
    default_hyperparameters={
        "n_estimators": 200,
        "max_depth": 12,
        "min_samples_leaf": 10,
        "max_features": "sqrt",
        "random_state": 42,
    },
    search_space={
        "regressor__n_estimators": [100, 150],
        "regressor__max_depth": [8, 12],
        "regressor__min_samples_leaf": [5, 10, 20],
        "regressor__max_features": ["sqrt", 0.5],
    },
    builder=build_random_forest_pipeline,
)
