"""Non-destructive Phase A/B scientific evaluation & MADP/flow_rate ablation study.

Evaluates preprocessing fixes (Phase A), 10-feature hyperparameter tuning,
4-way feature ablation (with/without MADP and flow_rate), per-sector performance,
and 4-sector Leave-One-Sector-Out (LOSO) generalization on identical temporal
splits without modifying production .joblib artifacts or training_summary.json.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, TimeSeriesSplit

from ml import config as cfg
from ml.evaluation import (
    BASELINE_SPLIT_BOUNDS,
    assert_no_feature_leakage,
    compute_irrigation_evaluation,
    fixed_window_chronological_split,
)
from ml.models import MODEL_REGISTRY
from ml.preprocessing import build_clean_training_dataset

ABLATION_REPORT_JSON = cfg.ML_REPORTS_DIR / "ablation_and_validation.json"

ABLATION_CONFIGS: dict[str, dict[str, Any]] = {
    "full_10f": {
        "label": "Full 10 Features (with MADP + flow_rate)",
        "features": list(cfg.LEGACY_10_FEATURES),
    },
    "no_madp": {
        "label": "9 Features (without MADP)",
        "features": [f for f in cfg.LEGACY_10_FEATURES if f != "madp"],
    },
    "no_flow_rate": {
        "label": "9 Features (without flow_rate)",
        "features": [f for f in cfg.LEGACY_10_FEATURES if f != "flow_rate"],
    },
    "no_madp_no_flow_rate": {
        "label": "8 Features (without MADP or flow_rate)",
        "features": [f for f in cfg.LEGACY_10_FEATURES if f not in ("madp", "flow_rate")],
    },
}


def _load_baseline_reference_params() -> dict[str, dict[str, Any]]:
    """Read baseline hyperparameters from reference_10_features_summary.json or training_summary.json (read-only)."""
    report_path = cfg.REFERENCE_10_REPORT_JSON if cfg.REFERENCE_10_REPORT_JSON.exists() else cfg.TRAINING_REPORT_JSON
    if not report_path.exists():
        return {k: dict(spec.default_hyperparameters) for k, spec in MODEL_REGISTRY.items()}
    with report_path.open("r", encoding="utf-8") as handle:
        summary = json.load(handle)
    return {
        m["model_key"]: dict(m["best_params"])
        for m in summary.get("models", [])
        if "best_params" in m
    }


def _evaluate_split_predictions(
    split_df: pd.DataFrame,
    fitted_pipe: Any,
    feature_cols: Sequence[str],
) -> dict[str, Any]:
    """Compute overall + per-sector metrics on a given evaluation split."""
    preds = split_df["soil_moisture"].to_numpy() + fitted_pipe.predict(split_df[list(feature_cols)])
    overall = compute_irrigation_evaluation(split_df, preds)
    per_sector = {}
    for sec, grp in split_df.groupby("sector"):
        sec_preds = grp["soil_moisture"].to_numpy() + fitted_pipe.predict(grp[list(feature_cols)])
        per_sector[str(int(sec))] = compute_irrigation_evaluation(grp, sec_preds)
    return {"overall": overall, "per_sector": per_sector}


def _run_loso_for_model(
    df: pd.DataFrame,
    model_key: str,
    feature_cols: Sequence[str],
    params: dict[str, Any],
) -> list[dict[str, Any]]:
    """Run Leave-One-Sector-Out across all 4 active sectors for a given model/feature set."""
    ordered = df.copy()
    ordered["ts"] = pd.to_datetime(ordered["ts"])
    active = ordered[ordered["ts"] <= pd.Timestamp(cfg.ACTIVE_SEASON_CUTOFF)].sort_values("ts")

    spec = MODEL_REGISTRY[model_key]
    rows: list[dict[str, Any]] = []
    for held_out in cfg.TRAINING_SECTORS:
        tr = active[active["sector"] != held_out]
        te = active[active["sector"] == held_out]
        pipe = spec.build_unfitted_pipeline(params, feature_columns=feature_cols)
        pipe.fit(tr[list(feature_cols)], tr["target_delta_24h"])
        preds = te["soil_moisture"].to_numpy() + pipe.predict(te[list(feature_cols)])
        metrics = compute_irrigation_evaluation(te, preds)
        meta = cfg.SECTOR_METADATA[held_out]
        rows.append({
            "held_out_sector": held_out,
            "crop": meta["crop"],
            "train_rows": int(len(tr)),
            "test_rows": int(len(te)),
            "metrics": metrics,
        })
    return rows


def _evaluate_model_suite(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    full_df: pd.DataFrame,
    feature_cols: Sequence[str],
    params_by_model: dict[str, dict[str, Any]],
    model_keys: Sequence[str] | None = None,
    loso_models: Sequence[str] = ("gradient_boosting", "ridge_regression", "random_forest", "xgboost"),
) -> dict[str, Any]:
    """Fit selected models on fixed splits and compute Train/Val/Test + LOSO + permutation importances."""
    assert_no_feature_leakage(feature_cols, allow_known_schedule=False)
    feat_list = list(feature_cols)
    X_train, y_train = train_df[feat_list], train_df["target_delta_24h"]
    X_val, y_val = val_df[feat_list], val_df["target_delta_24h"]

    selected_keys = list(model_keys or MODEL_REGISTRY.keys())
    models_out: dict[str, Any] = {}
    fitted_pipes: dict[str, Any] = {}

    for key in selected_keys:
        spec = MODEL_REGISTRY[key]
        params = dict(params_by_model.get(key, spec.default_hyperparameters))
        pipe = spec.build_unfitted_pipeline(params, feature_columns=feat_list)
        pipe.fit(X_train, y_train)
        fitted_pipes[key] = pipe

        train_eval = _evaluate_split_predictions(train_df, pipe, feat_list)
        val_eval = _evaluate_split_predictions(val_df, pipe, feat_list)
        test_eval = _evaluate_split_predictions(test_df, pipe, feat_list)

        models_out[key] = {
            "display_name": spec.display_name,
            "params": params,
            "train_metrics": train_eval["overall"],
            "val_metrics": val_eval["overall"],
            "test_metrics": test_eval["overall"],
            "per_sector_test": test_eval["per_sector"],
            "loso_validation": (
                _run_loso_for_model(full_df, key, feat_list, params)
                if key in loso_models
                else []
            ),
        }

    # Validation permutation importance for best family (gradient_boosting)
    sample_n = min(2000, len(X_val))
    perm = permutation_importance(
        fitted_pipes["gradient_boosting"],
        X_val.iloc[-sample_n:],
        y_val.iloc[-sample_n:],
        n_repeats=5,
        random_state=42,
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
    )
    importances = sorted(
        [
            {"feature": col, "importance": round(float(imp), 4)}
            for col, imp in zip(feat_list, perm.importances_mean)
        ],
        key=lambda x: x["importance"],
        reverse=True,
    )
    return {
        "feature_count": len(feat_list),
        "features": feat_list,
        "models": models_out,
        "gb_val_permutation_importance": importances,
    }


def _tune_10f_hyperparameters(
    train_df: pd.DataFrame,
    feature_cols: Sequence[str],
    n_iter: int = 8,
) -> dict[str, dict[str, Any]]:
    """Run TimeSeriesSplit(3) hyperparameter tuning specifically on Phase A 10-feature data."""
    feat_list = list(feature_cols)
    X_train, y_train = train_df[feat_list], train_df["target_delta_24h"]
    cv = TimeSeriesSplit(n_splits=3)
    tuned_params: dict[str, dict[str, Any]] = {}

    for key, spec in MODEL_REGISTRY.items():
        base_pipe = spec.build_unfitted_pipeline(feature_columns=feat_list)
        total_combos = 1
        for vals in spec.search_space.values():
            total_combos *= len(vals)

        if total_combos <= n_iter:
            search = GridSearchCV(
                estimator=base_pipe,
                param_grid=spec.search_space,
                cv=cv,
                scoring="neg_root_mean_squared_error",
                n_jobs=1,
            )
        else:
            search = RandomizedSearchCV(
                estimator=base_pipe,
                param_distributions=spec.search_space,
                n_iter=n_iter,
                cv=cv,
                scoring="neg_root_mean_squared_error",
                random_state=42,
                n_jobs=1,
            )

        search.fit(X_train, y_train)
        tuned_params[key] = {
            k.replace("regressor__", ""): (
                float(v) if isinstance(v, np.floating) else int(v) if isinstance(v, np.integer) else v
            )
            for k, v in search.best_params_.items()
        }
    return tuned_params


def run_ablation_and_validation_study(
    output_path: Path | None = None,
    baseline_csv: Path | None = None,
) -> dict[str, Any]:
    """Run controlled Phase A vs baseline comparison, hyperparameter check, and 4-way ablation."""
    base_csv = baseline_csv or (cfg.ML_ARTIFACTS_DIR.parent / "backups" / "baseline_10f" / "processed" / "clean_zones_1_2_4_5.csv")
    if not base_csv.exists():
        base_csv = cfg.CLEAN_TRAINING_CSV

    baseline_df = pd.read_csv(base_csv)
    phase_a_df = build_clean_training_dataset(write_csv=False)

    b_tr, b_va, b_te = fixed_window_chronological_split(baseline_df)
    a_tr, a_va, a_te = fixed_window_chronological_split(phase_a_df)

    reused_params = _load_baseline_reference_params()

    # 1. Before vs After Phase A preprocessing on identical temporal bounds (reused params)
    print("[ablation] 1/4 Evaluating baseline dataset on fixed temporal splits...", flush=True)
    baseline_eval = _evaluate_model_suite(
        b_tr, b_va, b_te, baseline_df, cfg.LEGACY_10_FEATURES, reused_params
    )

    print("[ablation] 2/4 Evaluating Phase A corrected dataset (reused params)...", flush=True)
    phase_a_reused_eval = _evaluate_model_suite(
        a_tr, a_va, a_te, phase_a_df, cfg.LEGACY_10_FEATURES, reused_params
    )

    # 2. Hyperparameter tuning verification specifically on Phase A 10f
    print("[ablation] 3/4 Running TimeSeriesSplit hyperparameter tuning check on Phase A 10f...", flush=True)
    tuned_10f_params = _tune_10f_hyperparameters(a_tr, cfg.LEGACY_10_FEATURES, n_iter=8)
    phase_a_tuned_eval = _evaluate_model_suite(
        a_tr, a_va, a_te, phase_a_df, cfg.LEGACY_10_FEATURES, tuned_10f_params
    )

    # 3. 4-way Ablation study on Phase A dataset (identical fixed splits)
    print("[ablation] 4/4 Running 4-way MADP/flow_rate ablation study...", flush=True)
    ablation_phase_a: dict[str, Any] = {}
    for cfg_key, cfg_meta in ABLATION_CONFIGS.items():
        if cfg_key == "full_10f":
            ablation_phase_a[cfg_key] = {
                "label": cfg_meta["label"],
                **phase_a_reused_eval,
            }
        else:
            res = _evaluate_model_suite(
                a_tr, a_va, a_te, phase_a_df, cfg_meta["features"], reused_params
            )
            ablation_phase_a[cfg_key] = {
                "label": cfg_meta["label"],
                **res,
            }

    # Also cross-check ablation on baseline dataset for HistGradientBoosting & Ridge
    ablation_baseline_gb_ridge: dict[str, Any] = {}
    for cfg_key, cfg_meta in ABLATION_CONFIGS.items():
        res = _evaluate_model_suite(
            b_tr,
            b_va,
            b_te,
            baseline_df,
            cfg_meta["features"],
            {k: reused_params[k] for k in ("gradient_boosting", "ridge_regression")},
            model_keys=("gradient_boosting", "ridge_regression"),
            loso_models=("gradient_boosting", "ridge_regression"),
        )
        ablation_baseline_gb_ridge[cfg_key] = {
            "label": cfg_meta["label"],
            "models": res["models"],
            "gb_val_permutation_importance": res["gb_val_permutation_importance"],
        }

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "production_artifacts_modified": False,
        "split_definition": {
            "method": "fixed_window_chronological_split (24h purge gaps matching baseline bounds)",
            "bounds": BASELINE_SPLIT_BOUNDS,
            "baseline_rows": {
                "total_clean": int(len(baseline_df)),
                "train": int(len(b_tr)),
                "val": int(len(b_va)),
                "test": int(len(b_te)),
            },
            "phase_a_rows": {
                "total_clean": int(len(phase_a_df)),
                "train": int(len(a_tr)),
                "val": int(len(a_va)),
                "test": int(len(a_te)),
            },
            "persistence_test_baseline": compute_irrigation_evaluation(b_te, b_te["soil_moisture"].to_numpy()),
            "persistence_test_phase_a": compute_irrigation_evaluation(a_te, a_te["soil_moisture"].to_numpy()),
        },
        "preprocessing_comparison_fixed_splits": {
            "baseline_10f_reused_params": baseline_eval,
            "phase_a_10f_reused_params": phase_a_reused_eval,
        },
        "hyperparameter_tuning_check_phase_a": {
            "reused_32f_params": reused_params,
            "tuned_10f_params": tuned_10f_params,
            "phase_a_tuned_eval": phase_a_tuned_eval,
        },
        "ablation_phase_a_all_models": ablation_phase_a,
        "ablation_baseline_gb_and_ridge": ablation_baseline_gb_ridge,
    }

    target_json = output_path or ABLATION_REPORT_JSON
    target_json.parent.mkdir(parents=True, exist_ok=True)
    with target_json.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    return report


if __name__ == "__main__":
    out = run_ablation_and_validation_study()
    print(f"[ablation] Saved report to {ABLATION_REPORT_JSON}")
