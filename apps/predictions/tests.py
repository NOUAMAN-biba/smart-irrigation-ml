"""Tests for strict 10-feature inference, leakage checks, ET0, and evaluation metrics."""

import unittest
import pandas as pd
from django.test import TestCase

from apps.predictions.models import ModelExperiment
from ml import config as ml_cfg
from ml.evaluation import (
    assert_no_feature_leakage,
    chronological_split,
    compute_regression_metrics,
    purged_active_chronological_split,
)
from ml.inference import (
    evaluate_irrigation_decision,
    get_historical_test_samples,
    get_training_summary,
    load_historical_feature_row,
    predict_24h_moisture,
    validate_feature_vector,
)
from ml.models import MODEL_REGISTRY
from ml.morocco import compute_fao56_eto_daily, get_marrakech_eto_summary
from ml.preprocessing import build_numeric_preprocessor, filter_sensor_faults, prepare_feature_matrix


class MLScaffoldingAndPhase2Tests(TestCase):
    def test_registered_models_build_unfitted_pipelines(self):
        self.assertEqual(
            set(MODEL_REGISTRY.keys()),
            {"ridge_regression", "random_forest", "gradient_boosting", "xgboost"},
        )
        for spec in MODEL_REGISTRY.values():
            pipe = spec.build_unfitted_pipeline()
            self.assertTrue(hasattr(pipe, "fit"))
            self.assertTrue(hasattr(pipe, "predict"))

    def test_leakage_guard_rejects_forward_or_target_columns(self):
        with self.assertRaises(ValueError):
            assert_no_feature_leakage(["soil_moisture", "water_vol_to_24h"], allow_known_schedule=False)
        with self.assertRaises(ValueError):
            assert_no_feature_leakage(["soil_moisture", "real_moisture_delta"], allow_known_schedule=True)
        assert_no_feature_leakage(ml_cfg.MODEL_FEATURES, allow_known_schedule=False)

    def test_strict_feature_validation_rejects_missing_and_out_of_range(self):
        with self.assertRaises(ValueError):
            validate_feature_vector({"soil_moisture": 30.0}, ml_cfg.MODEL_FEATURES)

        full = {col: 1.0 for col in ml_cfg.MODEL_FEATURES}
        full["soil_moisture"] = 120.0  # Out of [0, 100]
        full["ec"] = 250.0
        with self.assertRaises(ValueError):
            validate_feature_vector(full, ml_cfg.MODEL_FEATURES)

    def test_sensor_fault_filter_and_feature_matrix_preparation(self):
        row = {col: 1.0 for col in ml_cfg.PREDICTIVE_FEATURES}
        row["ec"] = 300.0
        row["ph"] = 6.5
        row["soil_moisture"] = 45.0
        row["target_mean_24h"] = 46.0
        bad_row = dict(row, ec=-32256.0)

        df = pd.DataFrame([row, bad_row])
        cleaned = filter_sensor_faults(df)
        self.assertEqual(len(cleaned), 1)

        X, y = prepare_feature_matrix(cleaned, target_column="target_mean_24h")
        self.assertEqual(list(X.columns), ml_cfg.PREDICTIVE_FEATURES)
        self.assertEqual(len(y), 1)
        self.assertIsNotNone(build_numeric_preprocessor())

    def test_chronological_and_purged_split_have_no_overlap(self):
        df = pd.DataFrame({"ts": pd.date_range("2025-07-01", periods=1000, freq="10min"), "val": range(1000)})
        tr, va, te = chronological_split(df, train_frac=0.7, val_frac=0.15)
        self.assertLess(tr["ts"].max(), va["ts"].min())
        self.assertLess(va["ts"].max(), te["ts"].min())

        ptr, pva, pte = purged_active_chronological_split(df, purge_hours=24)
        self.assertGreaterEqual((pva["ts"].min() - ptr["ts"].max()).total_seconds(), 24 * 3600)
        self.assertGreaterEqual((pte["ts"].min() - pva["ts"].max()).total_seconds(), 24 * 3600)

        metrics = compute_regression_metrics([10.0, 20.0], [11.0, 19.0])
        self.assertAlmostEqual(metrics["mae"], 1.0)
        self.assertAlmostEqual(metrics["rmse"], 1.0)
        self.assertEqual(metrics["n_samples"], 2)

    @unittest.skipUnless(ml_cfg.TRAINING_REPORT_JSON.exists(), "Requires trained artifacts")
    def test_trained_artifacts_loso_confusion_matrix_and_replay_inference(self):
        summary = get_training_summary()
        self.assertIsNotNone(summary)
        self.assertEqual(summary["dataset_summary"]["total_clean_rows"], 35214)
        self.assertEqual(summary["dataset_summary"]["feature_count"], 10)
        self.assertIsNotNone(summary.get("reference_32_features"))
        self.assertIn("loso_validation", summary)
        self.assertEqual(len(summary["loso_validation"]), 4)

        resp = self.client.get("/evaluation/")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(ModelExperiment.objects.filter(status="evaluated").count(), 4)
        best = ModelExperiment.objects.get(is_best_model=True)
        self.assertEqual(best.model_key, summary["best_model_key"])
        self.assertFalse(best.validated_for_morocco)
        self.assertIsNotNone(best.train_rmse)
        self.assertIsNotNone(best.alert_specificity)
        self.assertIsNotNone(best.alert_balanced_accuracy)
        self.assertIsNotNone(best.alert_pr_auc)
        self.assertIn("tp", best.confusion_matrix)
        self.assertGreater(best.persistence_skill_pct, 50.0)
        self.assertIn("tuned_params", summary["loso_validation"][0])

        samples = get_historical_test_samples(sector=1, limit=10)
        self.assertTrue(len(samples) > 0)
        statuses = set()
        for s in samples:
            feat_dict, actual_24h = load_historical_feature_row(1, s["ts"])
            self.assertEqual(len(feat_dict), 10)
            pred = predict_24h_moisture(
                sector=1,
                inputs=feat_dict,
                actual_moisture_24h=actual_24h,
                source_timestamp=s["ts"],
            )
            self.assertEqual(pred["feature_count"], 10)
            self.assertIn(pred["decision_status"], {"IRRIGATE", "MONITOR", "DO NOT IRRIGATE"})
            statuses.add(pred["decision_status"])
            self.assertGreaterEqual(pred["predicted_moisture_24h"], 0.0)
            self.assertLessEqual(pred["predicted_moisture_24h"], 100.0)
        # Real Zone 1 active-season observations must span both IRRIGATE and DO NOT IRRIGATE
        self.assertIn("IRRIGATE", statuses)
        self.assertIn("DO NOT IRRIGATE", statuses)

    def test_three_tier_decision_logic_cases(self):
        # 1. Clearly dry -> IRRIGATE
        d_dry = evaluate_irrigation_decision(current_moisture=22.0, predicted_moisture_24h=21.0, madp=40.0, agronomic_class="Stress")
        self.assertEqual(d_dry["decision_status"], "IRRIGATE")
        self.assertTrue(d_dry["needs_irrigation"])

        # 2a. Near threshold watch band [MADP - 1, MADP + 3) -> MONITOR
        d_near = evaluate_irrigation_decision(current_moisture=42.0, predicted_moisture_24h=41.2, madp=40.0, agronomic_class="Optimal")
        self.assertEqual(d_near["decision_status"], "MONITOR")
        self.assertFalse(d_near["needs_irrigation"])

        # 2b. Recovering above MADP after irrigation -> MONITOR
        d_rec = evaluate_irrigation_decision(current_moisture=25.0, predicted_moisture_24h=46.7, madp=40.0, agronomic_class="Optimal")
        self.assertEqual(d_rec["decision_status"], "MONITOR")
        self.assertFalse(d_rec["needs_irrigation"])

        # 2c. Rapid downward drop toward MADP -> MONITOR
        d_drop = evaluate_irrigation_decision(current_moisture=50.0, predicted_moisture_24h=45.5, madp=40.0, agronomic_class="Optimal")
        self.assertEqual(d_drop["decision_status"], "MONITOR")
        self.assertFalse(d_drop["needs_irrigation"])

        # 3. Sufficiently moist well above MADP -> DO NOT IRRIGATE
        d_ok = evaluate_irrigation_decision(current_moisture=47.0, predicted_moisture_24h=46.5, madp=40.0, agronomic_class="Optimal")
        self.assertEqual(d_ok["decision_status"], "DO NOT IRRIGATE")
        self.assertFalse(d_ok["needs_irrigation"])

    def test_marrakech_fao56_eto_calculations(self):
        eto_july = compute_fao56_eto_daily(
            t_mean=29.5, t_max=37.5, t_min=21.5, rh_mean=32.0, wind_2m=2.4, rs_mj=27.5, doy=196
        )
        self.assertGreater(eto_july, 5.0)
        self.assertLess(eto_july, 11.0)

        eto_sum = get_marrakech_eto_summary()
        self.assertEqual(eto_sum["daily_rows"], 2922)
        self.assertEqual(len(eto_sum["monthly"]), 12)
