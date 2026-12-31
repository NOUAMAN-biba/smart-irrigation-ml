"""XGBoost regression pipeline builder."""

from typing import Any, Sequence
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from ml import config as cfg
from ml.models.base import ModelSpec
from ml.preprocessing.pipeline import build_numeric_preprocessor


def build_xgboost_pipeline(
    params: dict[str, Any] | None = None,
    feature_columns: Sequence[str] | None = None,
) -> Pipeline:
    """Return an unfitted XGBRegressor pipeline."""
    cfg_params = {
        "n_estimators": 200,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "n_jobs": -1,
    }
    if params:
        cfg_params.update(params)
    cols = list(feature_columns or cfg.MODEL_FEATURES)
    return Pipeline(
        steps=[
            ("preprocessor", build_numeric_preprocessor(feature_columns=cols, scale_features=False)),
            ("regressor", XGBRegressor(**cfg_params)),
        ]
    )


XGBOOST_SPEC = ModelSpec(
    key="xgboost",
    display_name="XGBoost Regressor",
    family="Extreme Gradient Boosting",
    estimator_name="xgboost.XGBRegressor",
    description=(
        "Regularized gradient boosted trees using subsampling and column sampling "
        "to generalize across multi-sector irrigation cycles."
    ),
    requires_scaling=False,
    default_hyperparameters={
        "n_estimators": 200,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
    },
    search_space={
        "regressor__n_estimators": [150, 250],
        "regressor__max_depth": [4, 6, 8],
        "regressor__learning_rate": [0.03, 0.05, 0.08],
        "regressor__subsample": [0.8, 0.9],
        "regressor__colsample_bytree": [0.7, 0.9],
    },
    builder=build_xgboost_pipeline,
)
