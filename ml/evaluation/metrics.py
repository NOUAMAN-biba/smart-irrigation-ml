"""Regression, persistence-skill, and downstream agronomic evaluation metrics."""

import math
from typing import Any, Iterable
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)

from ml import config as cfg


def map_moisture_to_agronomic_class(moisture: float | None, soil_model: str) -> int | None:
    """Map relative probe moisture (%) to class 0..4 using documented sector bands."""
    if moisture is None or (isinstance(moisture, float) and math.isnan(moisture)):
        return None
    params = next(
        (s for s in cfg.SECTOR_METADATA.values() if s["soil_model"] == soil_model),
        None,
    )
    if params is None:
        raise ValueError(f"Unknown soil model: {soil_model}")

    if moisture < params["PWP"]:
        return 0
    if moisture < params["MADP"]:
        return 1
    if moisture < params["FC"]:
        return 2
    if moisture < params["SP"]:
        return 3
    return 4


def classify_series_thresholds(
    moisture: np.ndarray,
    pwp: np.ndarray,
    madp: np.ndarray,
    fc: np.ndarray,
    sp: np.ndarray,
) -> np.ndarray:
    """Vectorized mapping of moisture predictions/targets to 5 agronomic classes."""
    classes = np.full(moisture.shape, 4, dtype=int)
    classes = np.where(moisture < sp, 3, classes)
    classes = np.where(moisture < fc, 2, classes)
    classes = np.where(moisture < madp, 1, classes)
    classes = np.where(moisture < pwp, 0, classes)
    return classes


def compute_regression_metrics(
    y_true: Iterable[float],
    y_pred: Iterable[float],
) -> dict[str, float]:
    """Compute MAE, RMSE, and R² from out-of-sample predictions."""
    yt = np.asarray(list(y_true), dtype=float)
    yp = np.asarray(list(y_pred), dtype=float)
    if yt.size == 0 or yt.size != yp.size:
        raise ValueError("y_true and y_pred must be non-empty arrays of identical length.")
    return {
        "mae": float(mean_absolute_error(yt, yp)),
        "rmse": float(math.sqrt(mean_squared_error(yt, yp))),
        "r2": float(r2_score(yt, yp)),
        "n_samples": int(yt.size),
    }


def compute_irrigation_evaluation(
    df_eval: pd.DataFrame,
    y_pred_moisture: np.ndarray,
) -> dict[str, Any]:
    """Evaluate moisture forecast against persistence baseline and irrigation triggers."""
    y_true = df_eval["target_mean_24h"].to_numpy(dtype=float)
    y_cur = df_eval["soil_moisture"].to_numpy(dtype=float)
    y_pred = np.clip(np.asarray(y_pred_moisture, dtype=float), 0.0, 100.0)

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(math.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))

    pers_mae = float(mean_absolute_error(y_true, y_cur))
    pers_rmse = float(math.sqrt(mean_squared_error(y_true, y_cur)))
    pers_r2 = float(r2_score(y_true, y_cur))
    skill_pct = (1.0 - rmse / pers_rmse) * 100.0 if pers_rmse > 0 else 0.0

    true_delta = y_true - y_cur
    pred_delta = y_pred - y_cur
    delta_r2 = float(r2_score(true_delta, pred_delta)) if np.var(true_delta) > 1e-9 else 0.0

    madp = df_eval["madp"].to_numpy(dtype=float)
    true_alert = (y_true < madp).astype(int)
    pred_alert = (y_pred < madp).astype(int)
    alert_acc = float(accuracy_score(true_alert, pred_alert))
    alert_prec = float(precision_score(true_alert, pred_alert, zero_division=0))
    alert_rec = float(recall_score(true_alert, pred_alert, zero_division=0))
    alert_f1 = float(f1_score(true_alert, pred_alert, zero_division=0))
    tn, fp, fn, tp = confusion_matrix(true_alert, pred_alert, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else None
    balanced_acc = float(0.5 * (alert_rec + specificity)) if specificity is not None else None
    # Continuous alert score: higher when predicted moisture is further below MADP
    alert_score = madp - y_pred
    pr_auc = float(average_precision_score(true_alert, alert_score)) if len(np.unique(true_alert)) > 1 else None
    pos_rate_pct = float(np.mean(true_alert) * 100.0)

    true_cls = classify_series_thresholds(
        y_true,
        df_eval["pwp"].to_numpy(dtype=float),
        madp,
        df_eval["fc"].to_numpy(dtype=float),
        df_eval["sp"].to_numpy(dtype=float),
    )
    pred_cls = classify_series_thresholds(
        y_pred,
        df_eval["pwp"].to_numpy(dtype=float),
        madp,
        df_eval["fc"].to_numpy(dtype=float),
        df_eval["sp"].to_numpy(dtype=float),
    )
    class_acc = float(accuracy_score(true_cls, pred_cls))

    return {
        "n_samples": int(len(y_true)),
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "r2": round(r2, 4),
        "delta_r2": round(delta_r2, 4),
        "persistence_mae": round(pers_mae, 3),
        "persistence_rmse": round(pers_rmse, 3),
        "persistence_r2": round(pers_r2, 4),
        "persistence_skill_pct": round(skill_pct, 1),
        "alert_accuracy": round(alert_acc, 4),
        "alert_precision": round(alert_prec, 4),
        "alert_recall": round(alert_rec, 4),
        "alert_specificity": round(specificity, 4) if specificity is not None else None,
        "alert_balanced_accuracy": round(balanced_acc, 4) if balanced_acc is not None else None,
        "alert_pr_auc": round(pr_auc, 4) if pr_auc is not None else None,
        "alert_positive_rate_pct": round(pos_rate_pct, 2),
        "alert_f1": round(alert_f1, 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "agronomic_class_accuracy": round(class_acc, 4),
    }
