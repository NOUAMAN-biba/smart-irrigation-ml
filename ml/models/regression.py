"""Linear & regularized regression baseline builders."""

from typing import Any, Sequence
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from ml import config as cfg
from ml.models.base import ModelSpec
from ml.preprocessing.pipeline import build_numeric_preprocessor


def build_ridge_pipeline(
    params: dict[str, Any] | None = None,
    feature_columns: Sequence[str] | None = None,
) -> Pipeline:
    """Return an unfitted StandardScaler + Ridge regression pipeline."""
    cfg_params = {"alpha": 10.0}
    if params:
        cfg_params.update(params)
    cols = list(feature_columns or cfg.MODEL_FEATURES)
    return Pipeline(
        steps=[
            ("preprocessor", build_numeric_preprocessor(feature_columns=cols, scale_features=True)),
            ("regressor", Ridge(**cfg_params)),
        ]
    )


RIDGE_BASELINE_SPEC = ModelSpec(
    key="ridge_regression",
    display_name="Ridge Regression (L2 Baseline)",
    family="Linear Regression",
    estimator_name="sklearn.linear_model.Ridge",
    description=(
        "Interpretable L2-regularized linear baseline predicting 24h moisture delta "
        "from weather, soil probes, and backward-looking irrigation history."
    ),
    requires_scaling=True,
    default_hyperparameters={"alpha": 10.0},
    search_space={"regressor__alpha": [0.1, 1.0, 10.0, 50.0, 100.0]},
    builder=build_ridge_pipeline,
)
