"""Controlled ML training, evaluation, LOSO, and artifact persistence (10 selected features)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, TimeSeriesSplit

from ml import config as cfg
from ml.evaluation import (
    assert_no_feature_leakage,
    compute_irrigation_evaluation,
    purged_active_chronological_split,
)
from ml.models import MODEL_REGISTRY
from ml.morocco import compute_marrakech_eto_series
from ml.preprocessing import build_clean_training_dataset


def _load_reference_32_summary() -> dict[str, Any] | None:
    """Load the archived 32-feature benchmark report if present."""
    if not cfg.REFERENCE_32_REPORT_JSON.exists():
        return None
    with cfg.REFERENCE_32_REPORT_JSON.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _tune_and_fit(spec_key: str, X_train: pd.DataFrame, y_train_delta: pd.Series) -> tuple[Any, dict[str, Any]]:
    """Tune hyperparameters chronologically with TimeSeriesSplit and fit on X_train."""
    spec = MODEL_REGISTRY[spec_key]
    base_pipe = spec.build_unfitted_pipeline()
    cv = TimeSeriesSplit(n_splits=3)

    n_candidates = 1
    for vals in spec.search_space.values():
        n_candidates *= len(vals)

    if n_candidates <= 8:
        search = GridSearchCV(
            estimator=base_pipe,
            param_grid=spec.search_space,
            cv=cv,
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
            verbose=1,
        )
    else:
        search = RandomizedSearchCV(
            estimator=base_pipe,
            param_distributions=spec.search_space,
            n_iter=5,
            cv=cv,
            scoring="neg_root_mean_squared_error",
            random_state=42,
            n_jobs=1,
            verbose=1,
        )

    search.fit(X_train, y_train_delta)
    clean_params = {
        k.replace("regressor__", ""): (
            float(v) if isinstance(v, np.floating) else int(v) if isinstance(v, np.integer) else v
        )
        for k, v in search.best_params_.items()
    }
    return search.best_estimator_, clean_params


def _fit_with_existing_config(
    spec_key: str,
    X_train: pd.DataFrame,
    y_train_delta: pd.Series,
    existing_params: dict[str, dict[str, Any]],
) -> tuple[Any, dict[str, Any]]:
    """Reuse tuned hyperparameters from reference benchmark when available (RAM-efficient)."""
    if spec_key in existing_params:
        params = dict(existing_params[spec_key])
        pipe = MODEL_REGISTRY[spec_key].build_unfitted_pipeline(params)
        pipe.fit(X_train, y_train_delta)
        return pipe, params
    return _tune_and_fit(spec_key, X_train, y_train_delta)


def _extract_top_importances(
    fitted_pipe: Any,
    X_val: pd.DataFrame,
    y_val_delta: pd.Series,
    top_n: int = 10,
) -> list[dict[str, Any]]:
    """Compute validation permutation importance cleanly without peeking at test set."""
    sample_n = min(2000, len(X_val))
    X_sub = X_val.iloc[-sample_n:]
    y_sub = y_val_delta.iloc[-sample_n:]
    perm = permutation_importance(
        fitted_pipe,
        X_sub,
        y_sub,
        n_repeats=5,
        random_state=42,
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
    )
    items = [
        {"feature": col, "importance": round(float(imp), 4)}
        for col, imp in zip(cfg.MODEL_FEATURES, perm.importances_mean)
    ]
    items.sort(key=lambda x: x["importance"], reverse=True)
    return items[:top_n]


def run_loso_validation(
    full_df: pd.DataFrame,
    model_key: str,
    fold_params: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate cross-sector generalization via Leave-One-Sector-Out on active season.

    Each held-out sector is completely excluded from training (and tuning).
    """
    ordered = full_df.copy()
    ordered["ts"] = pd.to_datetime(ordered["ts"])
    active = ordered[ordered["ts"] <= pd.Timestamp(cfg.ACTIVE_SEASON_CUTOFF)].sort_values("ts").copy()

    loso_rows: list[dict[str, Any]] = []
    for held_out in cfg.TRAINING_SECTORS:
        tr = active[active["sector"] != held_out]
        te = active[active["sector"] == held_out]
        if fold_params is not None:
            fitted_pipe = MODEL_REGISTRY[model_key].build_unfitted_pipeline(fold_params)
            fitted_pipe.fit(tr[cfg.MODEL_FEATURES], tr["target_delta_24h"])
            used_params = dict(fold_params)
        else:
            fitted_pipe, used_params = _tune_and_fit(model_key, tr[cfg.MODEL_FEATURES], tr["target_delta_24h"])

        pred_moisture = te["soil_moisture"].to_numpy() + fitted_pipe.predict(te[cfg.MODEL_FEATURES])
        metrics = compute_irrigation_evaluation(te, pred_moisture)
        meta = cfg.SECTOR_METADATA[held_out]
        loso_rows.append({
            "held_out_sector": held_out,
            "crop": meta["crop"],
            "soil_model": meta["soil_model"],
            "train_rows": int(len(tr)),
            "test_rows": int(len(te)),
            "tuned_params": used_params,
            "metrics": metrics,
        })
    return loso_rows


def _build_reference_32_comparison(ref_summary: dict[str, Any] | None) -> dict[str, Any] | None:
    """Extract compact 32-feature benchmark stats for direct side-by-side comparison."""
    if not ref_summary:
        return None
    best_key = ref_summary.get("best_model_key", "gradient_boosting")
    best_32 = next((m for m in ref_summary.get("models", []) if m["model_key"] == best_key), None)
    return {
        "feature_count": len(cfg.LEGACY_32_FEATURES),
        "best_model_key": best_key,
        "best_display_name": best_32["display_name"] if best_32 else best_key,
        "best_val_metrics": best_32.get("val_metrics") if best_32 else None,
        "best_test_metrics": best_32.get("test_metrics") if best_32 else None,
        "models": [
            {
                "model_key": m["model_key"],
                "display_name": m["display_name"],
                "val_rmse": m["val_metrics"]["rmse"],
                "test_rmse": m["test_metrics"]["rmse"],
                "test_mae": m["test_metrics"]["mae"],
                "test_r2": m["test_metrics"]["r2"],
                "delta_r2": m["test_metrics"]["delta_r2"],
                "skill_pct": m["test_metrics"]["persistence_skill_pct"],
            }
            for m in ref_summary.get("models", [])
        ],
    }


def run_training_pipeline(reuse_existing_hyperparams: bool = True) -> dict[str, Any]:
    """Build clean dataset, compute Marrakech ET0, train reduced 10-feature models, and evaluate."""
    assert_no_feature_leakage(cfg.MODEL_FEATURES, allow_known_schedule=False)

    ref_summary = _load_reference_32_summary()
    existing_params: dict[str, dict[str, Any]] = {}
    if reuse_existing_hyperparams and ref_summary:
        existing_params = {
            m["model_key"]: m["best_params"]
            for m in ref_summary.get("models", [])
            if "best_params" in m
        }

    # 1. Build clean Italian training tables & Marrakech ET0 series
    full_df = build_clean_training_dataset()
    eto_df = compute_marrakech_eto_series()

    # 2. Purged chronological active-season split (zero 24h target overlap)
    train_df, val_df, test_df = purged_active_chronological_split(full_df)
    X_train, y_train_delta = train_df[cfg.MODEL_FEATURES], train_df["target_delta_24h"]
    X_val, y_val_delta = val_df[cfg.MODEL_FEATURES], val_df["target_delta_24h"]
    X_test = test_df[cfg.MODEL_FEATURES]

    cfg.ML_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    cfg.ML_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    fitted_bundles: dict[str, tuple[Any, dict[str, Any]]] = {}

    for key, spec in MODEL_REGISTRY.items():
        print(f"[train] Fitting {key} on {len(cfg.MODEL_FEATURES)} selected features...", flush=True)
        fitted_pipe, used_params = _fit_with_existing_config(
            key, X_train, y_train_delta, existing_params
        )

        train_pred_moisture = train_df["soil_moisture"].to_numpy() + fitted_pipe.predict(X_train)
        train_metrics = compute_irrigation_evaluation(train_df, train_pred_moisture)

        val_pred_moisture = val_df["soil_moisture"].to_numpy() + fitted_pipe.predict(X_val)
        val_metrics = compute_irrigation_evaluation(val_df, val_pred_moisture)

        test_pred_moisture = test_df["soil_moisture"].to_numpy() + fitted_pipe.predict(X_test)
        test_metrics = compute_irrigation_evaluation(test_df, test_pred_moisture)

        per_sector = {}
        for sec, grp in test_df.groupby("sector"):
            sec_pred = grp["soil_moisture"].to_numpy() + fitted_pipe.predict(grp[cfg.MODEL_FEATURES])
            per_sector[str(int(sec))] = compute_irrigation_evaluation(grp, sec_pred)

        artifact_path = cfg.ML_ARTIFACTS_DIR / f"{key}.joblib"
        bundle = {
            "model_key": key,
            "display_name": spec.display_name,
            "family": spec.family,
            "target_mode": "residual_delta",
            "features": list(cfg.MODEL_FEATURES),
            "best_params": used_params,
            "pipeline": fitted_pipe,
            "trained_on": "Arnesano, Italy (Merged Clean Zones 1, 2, 4, 5 — 10 Selected Features)",
            "validated_for_morocco": False,
        }
        joblib.dump(bundle, artifact_path)

        results.append({
            "model_key": key,
            "display_name": spec.display_name,
            "family": spec.family,
            "estimator_name": spec.estimator_name,
            "best_params": used_params,
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "overfitting_gap_rmse": round(test_metrics["rmse"] - train_metrics["rmse"], 3),
            "per_sector_test": per_sector,
            "artifact_path": str(artifact_path.relative_to(cfg.PROJECT_ROOT)).replace("\\", "/"),
        })
        fitted_bundles[key] = (fitted_pipe, val_metrics)

    # Select best model strictly by validation RMSE (without peeking at test set)
    best_entry = min(results, key=lambda r: r["val_metrics"]["rmse"])
    best_key = best_entry["model_key"]
    for entry in results:
        entry["is_best_model"] = entry["model_key"] == best_key

    best_pipe, _ = fitted_bundles[best_key]
    top_importances = _extract_top_importances(best_pipe, X_val, y_val_delta, top_n=len(cfg.MODEL_FEATURES))

    # Persistence baseline computed directly on test_df
    pers_test = compute_irrigation_evaluation(test_df, test_df["soil_moisture"].to_numpy())
    loso_results = run_loso_validation(full_df, best_key, fold_params=best_entry["best_params"])

    summary = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "feature_reduction": {
            "original_feature_count": len(cfg.LEGACY_32_FEATURES),
            "selected_feature_count": len(cfg.MODEL_FEATURES),
            "selected_features": list(cfg.MODEL_FEATURES),
            "selection_criterion": "Validation-only permutation importance & collinearity pruning (never using test set)",
        },
        "reference_32_features": _build_reference_32_comparison(ref_summary),
        "dataset_summary": {
            "total_clean_rows": int(len(full_df)),
            "active_season_cutoff": cfg.ACTIVE_SEASON_CUTOFF,
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
            "train_range": f"{train_df['ts'].min():%Y-%m-%d %H:%M} -> {train_df['ts'].max():%Y-%m-%d %H:%M}",
            "val_range": f"{val_df['ts'].min():%Y-%m-%d %H:%M} -> {val_df['ts'].max():%Y-%m-%d %H:%M}",
            "test_range": f"{test_df['ts'].min():%Y-%m-%d %H:%M} -> {test_df['ts'].max():%Y-%m-%d %H:%M}",
            "training_sectors": list(cfg.TRAINING_SECTORS),
            "feature_count": len(cfg.MODEL_FEATURES),
        },
        "morocco_eto_summary": {
            "daily_rows": int(len(eto_df)),
            "eto_mean_mm_day": round(float(eto_df["eto_mm_day"].mean()), 2),
        },
        "persistence_baseline_test": pers_test,
        "best_model_key": best_key,
        "models": results,
        "loso_validation": loso_results,
        "top_feature_importances": top_importances,
    }

    with cfg.TRAINING_REPORT_JSON.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    return summary


def evaluate_existing_artifacts_and_loso() -> dict[str, Any]:
    """Re-evaluate saved .joblib artifacts (preserving them) for train/val/test & LOSO."""
    if not cfg.CLEAN_TRAINING_CSV.exists():
        raise FileNotFoundError(f"Missing clean dataset: {cfg.CLEAN_TRAINING_CSV}")
    if not cfg.TRAINING_REPORT_JSON.exists():
        raise FileNotFoundError(f"Missing training summary: {cfg.TRAINING_REPORT_JSON}")

    full_df = pd.read_csv(cfg.CLEAN_TRAINING_CSV)
    train_df, val_df, test_df = purged_active_chronological_split(full_df)
    X_train = train_df[cfg.MODEL_FEATURES]
    X_val = val_df[cfg.MODEL_FEATURES]
    X_test = test_df[cfg.MODEL_FEATURES]

    with cfg.TRAINING_REPORT_JSON.open("r", encoding="utf-8") as handle:
        summary = json.load(handle)

    for entry in summary["models"]:
        key = entry["model_key"]
        artifact = cfg.ML_ARTIFACTS_DIR / f"{key}.joblib"
        if not artifact.exists():
            raise FileNotFoundError(f"Missing saved artifact: {artifact}")
        bundle = joblib.load(artifact)
        pipe = bundle["pipeline"]

        train_pred = train_df["soil_moisture"].to_numpy() + pipe.predict(X_train)
        val_pred = val_df["soil_moisture"].to_numpy() + pipe.predict(X_val)
        test_pred = test_df["soil_moisture"].to_numpy() + pipe.predict(X_test)

        entry["train_metrics"] = compute_irrigation_evaluation(train_df, train_pred)
        entry["val_metrics"] = compute_irrigation_evaluation(val_df, val_pred)
        entry["test_metrics"] = compute_irrigation_evaluation(test_df, test_pred)
        entry["overfitting_gap_rmse"] = round(
            entry["test_metrics"]["rmse"] - entry["train_metrics"]["rmse"], 3
        )

        per_sector = {}
        for sec, grp in test_df.groupby("sector"):
            sec_pred = grp["soil_moisture"].to_numpy() + pipe.predict(grp[cfg.MODEL_FEATURES])
            per_sector[str(int(sec))] = compute_irrigation_evaluation(grp, sec_pred)
        entry["per_sector_test"] = per_sector

    summary["persistence_baseline_test"] = compute_irrigation_evaluation(
        test_df, test_df["soil_moisture"].to_numpy()
    )
    best_key = summary["best_model_key"]
    best_entry = next(m for m in summary["models"] if m["model_key"] == best_key)
    summary["loso_validation"] = run_loso_validation(
        full_df, best_key, fold_params=best_entry.get("best_params")
    )

    with cfg.TRAINING_REPORT_JSON.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    return summary
