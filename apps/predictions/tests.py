"""Tests for Phase A 8-feature inference, MADP separation, leakage checks, ET0, and evaluation metrics."""

import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from django.test import TestCase

from apps.predictions.models import ModelExperiment
from ml import config as ml_cfg
from ml.evaluation import (
    assert_no_feature_leakage,
    chronological_split,
    compute_regression_metrics,
    fixed_window_chronological_split,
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
from ml.ood import (
    BASELINE_TRAIN_OOD_REFERENCE,
    PHASE_A_TRAIN_OOD_REFERENCE,
    assess_ood,
    compute_training_ood_reference,
)
from ml.preprocessing import (
    build_clean_training_dataset,
    build_numeric_preprocessor,
    filter_sensor_faults,
    prepare_feature_matrix,
)
from ml.preprocessing.builder import _clean_single_zone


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
        self.assertEqual(summary["pipeline_version"], "phase_a_ridge_8f")
        self.assertEqual(summary["dataset_summary"]["total_clean_rows"], 32238)
        self.assertEqual(summary["dataset_summary"]["train_rows"], 13429)
        self.assertEqual(summary["dataset_summary"]["val_rows"], 3186)
        self.assertEqual(summary["dataset_summary"]["test_rows"], 4431)
        self.assertEqual(summary["dataset_summary"]["feature_count"], 8)
        self.assertEqual(summary["best_model_key"], "ridge_regression")
        self.assertIsNotNone(summary.get("reference_32_features"))
        self.assertIsNotNone(summary.get("reference_10_features"))
        self.assertIn("loso_validation", summary)
        self.assertEqual(len(summary["loso_validation"]), 4)

        resp = self.client.get("/evaluation/")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(ModelExperiment.objects.filter(status="evaluated").count(), 4)
        best = ModelExperiment.objects.get(is_best_model=True)
        self.assertEqual(best.model_key, "ridge_regression")
        self.assertFalse(best.validated_for_morocco)
        self.assertAlmostEqual(best.rmse, 1.019, places=3)
        self.assertAlmostEqual(best.mae, 0.544, places=3)
        self.assertAlmostEqual(best.delta_r2, 0.9298, places=4)
        self.assertAlmostEqual(best.persistence_skill_pct, 73.5, places=1)
        self.assertIsNotNone(best.train_rmse)
        self.assertIsNotNone(best.alert_specificity)
        self.assertIsNotNone(best.alert_balanced_accuracy)
        self.assertIsNotNone(best.alert_pr_auc)
        self.assertIn("tp", best.confusion_matrix)
        self.assertIn("tuned_params", summary["loso_validation"][0])

        loso_by_sector = {r["held_out_sector"]: r["metrics"] for r in summary["loso_validation"]}
        self.assertAlmostEqual(loso_by_sector[1]["rmse"], 0.902, places=3)
        self.assertAlmostEqual(loso_by_sector[2]["rmse"], 0.481, places=3)
        self.assertAlmostEqual(loso_by_sector[4]["rmse"], 2.100, places=3)
        self.assertAlmostEqual(loso_by_sector[4]["r2"], 0.3412, places=4)
        self.assertAlmostEqual(loso_by_sector[5]["rmse"], 2.141, places=3)
        self.assertAlmostEqual(loso_by_sector[5]["r2"], 0.2956, places=4)

        samples = get_historical_test_samples(sector=1, limit=10)
        self.assertTrue(len(samples) > 0)
        statuses = set()
        for s in samples:
            feat_dict, actual_24h = load_historical_feature_row(1, s["ts"])
            self.assertEqual(len(feat_dict), 8)
            pred = predict_24h_moisture(
                sector=1,
                inputs=feat_dict,
                actual_moisture_24h=actual_24h,
                source_timestamp=s["ts"],
            )
            self.assertEqual(pred["feature_count"], 8)
            self.assertEqual(pred["model_key"], "ridge_regression")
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

    def test_builder_excludes_current_t_enforces_history_and_filters_over115(self):
        # Build synthetic 10-min grid: 72 valid baseline steps + gap >24h + isolated point + valid stretch
        n_total = 460
        idx = pd.date_range("2025-07-01 00:00:00", periods=n_total, freq="10min")
        sm = np.full(n_total, np.nan)
        # Isolated point after start (index 0..10): insufficient 24h (<72) and 6h (<18) coverage
        sm[10] = 55.0
        # Gap from 11..199, then continuous valid segment 200..459 with linear ramp 40 -> 65
        sm[200:460] = np.linspace(40.0, 65.0, 260)
        # Inject >115 fault at index 280 (must be dropped, not clipped to 100)
        sm[280] = 120.0

        df_in = pd.DataFrame({
            "ts": idx,
            "weather_temp": 25.0,
            "weather_humidity": 50.0,
            "weather_rain": 0.0,
            "weather_pressure": 1013.0,
            "weather_wind_speed": 5.0,
            "weather_radiation": 200.0,
            "soil_temperature_0-7cm": 24.0,
            "soil_temperature_7-18cm": 22.0,
            "ec": 250.0,
            "ph": 6.5,
            "soil_moisture": sm,
            "irrigation_duration_minutes": 0.0,
            "liters_total": 0.0,
        })

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            df_in.to_csv(tmp_path / "dataset_zone_1.csv", index=False)
            out = _clean_single_zone(1, merged_dir=tmp_path)

        # Isolated point (idx=10) and early segment lacking >=72 past points (<271) must be excluded
        out_ts = pd.to_datetime(out["ts"])
        self.assertNotIn(idx[10], set(out_ts))
        self.assertGreaterEqual(out_ts.min(), idx[271])
        # Over-115 sensor fault at idx[280] must be discarded rather than clipped to 100
        self.assertNotIn(idx[280], set(out_ts))

        # Check strict future target_mean_24h excludes t: at idx[300], future (301..444) has no fault
        row_300 = out[out_ts == idx[300]].iloc[0]
        expected_future_mean = float(np.mean(sm[301:445]))
        self.assertAlmostEqual(float(row_300["target_mean_24h"]), expected_future_mean, places=5)
        self.assertNotAlmostEqual(float(row_300["target_mean_24h"]), float(np.mean(sm[300:444])), places=3)

    def test_feature_specs_and_ablation_feature_subsets(self):
        self.assertEqual(len(ml_cfg.MODEL_FEATURES), 8)
        self.assertEqual(len(ml_cfg.LEGACY_10_FEATURES), 10)
        self.assertNotIn("madp", ml_cfg.MODEL_FEATURES)
        self.assertNotIn("flow_rate", ml_cfg.MODEL_FEATURES)
        specs_by_name = {s["name"]: s for s in ml_cfg.MODEL_FEATURE_SPECS}
        self.assertNotIn("Trend", specs_by_name["sm_change_past_24h"]["label"])
        self.assertNotIn("Trend", specs_by_name["sm_change_past_6h"]["label"])
        self.assertIn("formula", specs_by_name["sm_change_past_24h"])

        subset_8f = list(ml_cfg.MODEL_FEATURES)
        self.assertEqual(len(subset_8f), 8)
        rng = np.random.default_rng(42)
        X_dummy = pd.DataFrame(rng.normal(size=(40, 8)), columns=subset_8f)
        y_dummy = pd.Series(rng.normal(size=40))
        for spec in MODEL_REGISTRY.values():
            pipe = spec.build_unfitted_pipeline(feature_columns=subset_8f)
            pipe.fit(X_dummy, y_dummy)
            preds = pipe.predict(X_dummy.iloc[:5])
            self.assertEqual(len(preds), 5)

        df_split = pd.DataFrame({
            "ts": pd.date_range("2025-08-14", periods=1600, freq="10min"),
            "val": range(1600),
        })
        tr, va, te = fixed_window_chronological_split(df_split)
        self.assertGreater(len(tr), 0)
        self.assertGreater(len(va), 0)
        self.assertGreater(len(te), 0)
        self.assertGreaterEqual((va["ts"].min() - tr["ts"].max()).total_seconds(), 24 * 3600)
        self.assertGreaterEqual((te["ts"].min() - va["ts"].max()).total_seconds(), 24 * 3600)

    def test_builder_computes_exact_backward_deviation_and_irrigation_features(self):
        n_total = 320
        idx = pd.date_range("2025-07-10 00:00:00", periods=n_total, freq="10min")
        sm = np.linspace(35.0, 55.0, n_total)
        liters = np.zeros(n_total)
        liters[150] = 11.0  # 10 min @ 1.1 L/min
        liters[151] = 5.5   # 5 min @ 1.1 L/min

        df_in = pd.DataFrame({
            "ts": idx,
            "weather_temp": 26.0,
            "weather_humidity": 52.0,
            "weather_rain": 0.0,
            "weather_pressure": 1012.0,
            "weather_wind_speed": 6.0,
            "weather_radiation": 250.0,
            "soil_temperature_0-7cm": 24.0,
            "soil_temperature_7-18cm": 22.0,
            "ec": 200.0,
            "ph": 6.4,
            "soil_moisture": sm,
            "irrigation_duration_minutes": np.where(liters > 0, liters / 1.1, 0.0),
            "liters_total": liters,
        })

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            df_in.to_csv(tmp_path / "dataset_zone_1.csv", index=False)
            out = _clean_single_zone(1, merged_dir=tmp_path)

        out_ts = pd.to_datetime(out["ts"])
        row_160 = out[out_ts == idx[160]].iloc[0]
        # sm_change_past_24h = SM(t) - mean(SM[t-143..t]) (144 steps); sm_change_past_6h = SM(t) - mean(SM[t-35..t])
        self.assertAlmostEqual(float(row_160["sm_change_past_24h"]), float(sm[160] - np.mean(sm[17:161])), places=5)
        self.assertAlmostEqual(float(row_160["sm_change_past_6h"]), float(sm[160] - np.mean(sm[125:161])), places=5)
        self.assertAlmostEqual(float(row_160["water_vol_past_24h"]), 16.5, places=5)
        self.assertAlmostEqual(float(row_160["hours_since_last_irrigation"]), (160 - 151) * 10.0 / 60.0, places=5)

    def test_ood_normal_boundary_extreme_categories_and_missing(self):
        normal_8f = {
            "soil_moisture": 48.0,
            "sm_change_past_24h": 1.5,
            "sm_change_past_6h": 0.5,
            "water_vol_past_24h": 17.6,
            "hours_since_last_irrigation": 12.0,
            "weather_temp": 26.5,
            "weather_radiation": 320.0,
            "ec": 210.0,
        }

        # 1. Normal in-distribution inputs (Arnesano ERA5 + Zone 1) under active Phase A 8f reference
        res_ok = assess_ood(
            normal_8f,
            sector=1,
            soil_model="TOMATO_SOIL",
            weather_source="open_meteo_era5",
            region="Arnesano, Italy",
        )
        self.assertEqual(res_ok["ood_status"], "in_distribution")
        self.assertEqual(res_ok["ood_warnings"], [])

        # 2. Boundary / tail quantile check on 8f + explicit legacy 10f cross-sector mismatch check
        tail_8f = dict(normal_8f, soil_moisture=15.0)
        res_tail = assess_ood(tail_8f, sector=1)
        self.assertEqual(res_tail["ood_status"], "near_boundary")
        self.assertTrue(any("sparse training tail" in w for w in res_tail["ood_warnings"]))

        legacy_tail = dict(normal_8f, soil_moisture=15.0, madp=80.0, flow_rate=1.1)
        res_legacy_tail = assess_ood(
            legacy_tail,
            sector=1,
            expected_features=ml_cfg.LEGACY_10_FEATURES,
            reference=BASELINE_TRAIN_OOD_REFERENCE,
        )
        self.assertEqual(res_legacy_tail["ood_status"], "near_boundary")
        self.assertTrue(any("differs from Zone 1" in w for w in res_legacy_tail["ood_warnings"]))

        # 3. Extreme values outside Phase A training envelope [min, max]
        extreme_inputs = dict(normal_8f, weather_temp=45.5, weather_radiation=950.0, soil_moisture=3.0)
        res_ext = assess_ood(extreme_inputs, sector=1)
        self.assertEqual(res_ext["ood_status"], "out_of_distribution")
        self.assertTrue(any("weather_temp" in w and "outside the training range" in w for w in res_ext["ood_warnings"]))
        self.assertTrue(any("weather_radiation" in w and "NASA POWER" in w for w in res_ext["ood_warnings"]))
        self.assertTrue(any("soil_moisture" in w and "outside the training range" in w for w in res_ext["ood_warnings"]))

        # 4. Unknown discrete categories & domain/source mismatch
        unknown_cat_inputs = dict(normal_8f, madp=55.0, flow_rate=2.5)
        res_cat = assess_ood(
            unknown_cat_inputs,
            sector=3,
            soil_model="TOMATO_POT",
            weather_source="nasa_power",
            region="Marrakech, Morocco",
            expected_features=ml_cfg.LEGACY_10_FEATURES,
            reference=BASELINE_TRAIN_OOD_REFERENCE,
        )
        self.assertEqual(res_cat["ood_status"], "out_of_distribution")
        joined = " | ".join(res_cat["ood_warnings"])
        self.assertIn("Unseen madp=55", joined)
        self.assertIn("Unseen flow_rate=2.5", joined)
        self.assertIn("Sector 3", joined)
        self.assertIn("TOMATO_POT", joined)
        self.assertIn("nasa_power", joined)
        self.assertIn("Marrakech, Morocco", joined)

        # 5a. Missing optional EC -> near_boundary with Phase A median imputation notice (194.0)
        missing_ec = dict(normal_8f, ec="")
        res_ec = assess_ood(missing_ec, sector=1)
        self.assertEqual(res_ec["ood_status"], "near_boundary")
        self.assertTrue(any("ec" in w and "194.0" in w for w in res_ec["ood_warnings"]))

        # 5b. Missing required feature -> out_of_distribution
        missing_req = dict(normal_8f)
        missing_req.pop("weather_temp")
        res_req = assess_ood(missing_req, sector=1)
        self.assertEqual(res_req["ood_status"], "out_of_distribution")
        self.assertTrue(any("weather_temp" in w and "missing" in w for w in res_req["ood_warnings"]))

    def test_ood_thresholds_derived_only_from_training_split(self):
        # Verify compute_training_ood_reference ignores val/test extremes when only train_df is supplied
        train_df = pd.DataFrame({
            "sector": [1, 1, 5, 5],
            "soil_moisture": [20.0, 60.0, 50.0, 80.0],
            "sm_change_past_24h": [-5.0, 5.0, -4.0, 4.0],
            "sm_change_past_6h": [-2.0, 2.0, -1.5, 1.5],
            "water_vol_past_24h": [0.0, 50.0, 0.0, 20.0],
            "hours_since_last_irrigation": [1.0, 48.0, 2.0, 72.0],
            "weather_temp": [15.0, 30.0, 16.0, 32.0],
            "weather_radiation": [0.0, 600.0, 10.0, 650.0],
            "ec": [150.0, 300.0, 180.0, 320.0],
            "madp": [40.0, 40.0, 70.0, 70.0],
            "flow_rate": [1.1, 1.1, 0.4, 0.4],
        })
        ref = compute_training_ood_reference(train_df, feature_columns=ml_cfg.LEGACY_10_FEATURES)
        self.assertEqual(ref["continuous"]["weather_temp"]["max"], 32.0)
        self.assertEqual(ref["discrete"]["madp"], (40.0, 70.0))
        self.assertEqual(ref["discrete"]["flow_rate"], (0.4, 1.1))
        self.assertEqual(ref["known_sectors"], (1, 5))

        if ml_cfg.CLEAN_TRAINING_CSV.exists():
            full_df = pd.read_csv(ml_cfg.CLEAN_TRAINING_CSV)
            p_tr, _, _ = fixed_window_chronological_split(full_df)
            ref_phase_a = compute_training_ood_reference(p_tr, feature_columns=ml_cfg.LEGACY_10_FEATURES)
            self.assertEqual(ref_phase_a["continuous"]["weather_temp"]["max"], PHASE_A_TRAIN_OOD_REFERENCE["continuous"]["weather_temp"]["max"])
            self.assertEqual(ref_phase_a["continuous"]["ec"]["min"], PHASE_A_TRAIN_OOD_REFERENCE["continuous"]["ec"]["min"])
            self.assertEqual(ref_phase_a["discrete"]["madp"], PHASE_A_TRAIN_OOD_REFERENCE["discrete"]["madp"])

    @unittest.skipUnless(ml_cfg.TRAINING_REPORT_JSON.exists(), "Requires trained artifacts")
    def test_predict_24h_moisture_preserves_django_contract_and_exposes_ood(self):
        normal_inputs = {
            "soil_moisture": 48.0,
            "sm_change_past_24h": 1.5,
            "sm_change_past_6h": 0.5,
            "water_vol_past_24h": 17.6,
            "hours_since_last_irrigation": 12.0,
            "weather_temp": 26.5,
            "weather_radiation": 320.0,
            "ec": 210.0,
        }
        res = predict_24h_moisture(sector=1, inputs=normal_inputs)

        expected_existing_keys = {
            "model_key", "model_name", "sector", "crop", "source_timestamp",
            "feature_count", "current_moisture", "predicted_moisture_24h",
            "predicted_delta", "actual_moisture_24h", "abs_error_vs_actual",
            "madp_threshold", "fc_threshold", "pwp_threshold", "sp_threshold",
            "agronomic_class", "decision_status", "needs_irrigation",
            "action_label", "explanation", "origin_note",
        }
        self.assertTrue(expected_existing_keys.issubset(res.keys()))
        self.assertEqual(res["model_key"], "ridge_regression")
        self.assertEqual(res["feature_count"], 8)
        self.assertEqual(res["madp_threshold"], 40.0)
        self.assertEqual(res["ood_status"], "in_distribution")
        self.assertEqual(res["ood_warnings"], [])

        # Agronomic MADP separation: changing madp_threshold alters decision only, never ML forecast
        res_low_madp = predict_24h_moisture(sector=1, inputs=normal_inputs, madp_threshold=20.0)
        res_high_madp = predict_24h_moisture(sector=1, inputs=normal_inputs, madp_threshold=85.0)
        self.assertEqual(res_low_madp["predicted_moisture_24h"], res["predicted_moisture_24h"])
        self.assertEqual(res_high_madp["predicted_moisture_24h"], res["predicted_moisture_24h"])
        self.assertEqual(res_low_madp["decision_status"], "DO NOT IRRIGATE")
        self.assertEqual(res_high_madp["decision_status"], "IRRIGATE")

        # Missing optional EC preserves forecast and emits near_boundary Phase A OOD warning (194.0)
        res_nan_ec = predict_24h_moisture(sector=1, inputs=dict(normal_inputs, ec=""))
        self.assertEqual(res_nan_ec["ood_status"], "near_boundary")
        self.assertTrue(any("194.0" in w for w in res_nan_ec["ood_warnings"]))

        # Extreme temperature & moisture trigger out_of_distribution
        res_ood = predict_24h_moisture(sector=1, inputs=dict(normal_inputs, weather_temp=45.0, soil_moisture=3.0))
        self.assertEqual(res_ood["ood_status"], "out_of_distribution")
        self.assertTrue(any("weather_temp" in w for w in res_ood["ood_warnings"]))
        self.assertTrue(any("soil_moisture" in w for w in res_ood["ood_warnings"]))

    def test_strict_boolean_rejection_m1(self):
        normal_inputs = {
            "soil_moisture": 48.0,
            "sm_change_past_24h": 1.5,
            "sm_change_past_6h": 0.5,
            "water_vol_past_24h": 17.6,
            "hours_since_last_irrigation": 12.0,
            "weather_temp": 26.5,
            "weather_radiation": 320.0,
            "ec": 210.0,
        }
        # Boolean sector values must be rejected explicitly (bool subclasses int in Python)
        for bad_sector in (True, False, np.bool_(True), np.bool_(False)):
            res = assess_ood(normal_inputs, sector=bad_sector)
            self.assertEqual(res["ood_status"], "out_of_distribution")
            codes = {d["code"] for d in res["ood_details"]}
            self.assertIn("invalid_sector_type", codes)
            if ml_cfg.TRAINING_REPORT_JSON.exists():
                with self.assertRaises(ValueError):
                    predict_24h_moisture(sector=bad_sector, inputs=normal_inputs)

        # Boolean numeric feature values on active 8f features + explicit legacy 10f checks
        for feat in ml_cfg.MODEL_FEATURES:
            for bool_val in (True, False, np.bool_(True), np.bool_(False)):
                bad_inputs = dict(normal_inputs, **{feat: bool_val})
                res = assess_ood(bad_inputs, sector=1)
                self.assertEqual(res["ood_status"], "out_of_distribution")
                codes = {d["code"] for d in res["ood_details"] if d["feature"] == feat}
                self.assertEqual(codes, {"non_numeric_bool"})
                with self.assertRaises(ValueError):
                    validate_feature_vector(bad_inputs, list(ml_cfg.MODEL_FEATURES))
                if ml_cfg.TRAINING_REPORT_JSON.exists():
                    with self.assertRaises(ValueError):
                        predict_24h_moisture(sector=1, inputs=bad_inputs)

        # Boolean agronomic MADP override must also be rejected
        if ml_cfg.TRAINING_REPORT_JSON.exists():
            with self.assertRaises(ValueError):
                predict_24h_moisture(sector=1, inputs=normal_inputs, madp_threshold=True)

        # Explicit legacy 10f discrete features also reject booleans
        legacy_inputs = dict(normal_inputs, madp=40.0, flow_rate=1.1)
        for feat in ("madp", "flow_rate"):
            bad_leg = dict(legacy_inputs, **{feat: True})
            res = assess_ood(bad_leg, sector=1, expected_features=ml_cfg.LEGACY_10_FEATURES, reference=BASELINE_TRAIN_OOD_REFERENCE)
            self.assertEqual(res["ood_status"], "out_of_distribution")
            self.assertEqual({d["code"] for d in res["ood_details"] if d["feature"] == feat}, {"non_numeric_bool"})

    def test_phase_a_ood_reference_constants_m2(self):
        self.assertEqual(PHASE_A_TRAIN_OOD_REFERENCE["ec_train_median"], 194.0)
        self.assertEqual(PHASE_A_TRAIN_OOD_REFERENCE["known_sectors"], (1, 2, 4, 5))
        self.assertEqual(sorted(PHASE_A_TRAIN_OOD_REFERENCE["sectors"].keys()), [1, 2, 4, 5])

    @unittest.skipUnless(ml_cfg.MENDELEY_MERGED_DIR.exists(), "Requires Mendeley merged CSVs")
    def test_phase_a_ood_reference_matches_split_m2(self):
        phase_a_df = build_clean_training_dataset(write_csv=False)
        a_tr, _, _ = fixed_window_chronological_split(phase_a_df)
        computed = compute_training_ood_reference(a_tr)
        computed_with_static = compute_training_ood_reference(a_tr, feature_columns=ml_cfg.LEGACY_10_FEATURES)

        self.assertEqual(computed["known_sectors"], PHASE_A_TRAIN_OOD_REFERENCE["known_sectors"])
        self.assertEqual(computed["ec_train_median"], PHASE_A_TRAIN_OOD_REFERENCE["ec_train_median"])
        self.assertEqual(computed_with_static["discrete"], PHASE_A_TRAIN_OOD_REFERENCE["discrete"])
        self.assertEqual(computed["sectors"], PHASE_A_TRAIN_OOD_REFERENCE["sectors"])
        self.assertEqual(set(computed["continuous"].keys()), set(PHASE_A_TRAIN_OOD_REFERENCE["continuous"].keys()))
        for feat, stats in computed["continuous"].items():
            ref_stats = PHASE_A_TRAIN_OOD_REFERENCE["continuous"][feat]
            for stat_key in ("min", "p01", "p99", "max"):
                self.assertEqual(
                    stats[stat_key],
                    ref_stats[stat_key],
                    msg=f"Mismatch in Phase A OOD reference continuous[{feat}][{stat_key}]",
                )

    def test_missing_ec_variants_and_infinity_separation_m3(self):
        import math

        normal_inputs = {
            "soil_moisture": 48.0,
            "sm_change_past_24h": 1.5,
            "sm_change_past_6h": 0.5,
            "water_vol_past_24h": 17.6,
            "hours_since_last_irrigation": 12.0,
            "weather_temp": 26.5,
            "weather_radiation": 320.0,
            "ec": 210.0,
        }

        # M3: numpy NaN floats, whitespace strings, and "NaN"/"nan" on optional ec must impute cleanly
        missing_ec_variants = [
            None,
            "",
            "   ",
            "NaN",
            "nan",
            float("nan"),
            np.float32("nan"),
            np.float64("nan"),
        ]
        for missing_ec in missing_ec_variants:
            inputs_ec = dict(normal_inputs, ec=missing_ec)
            res_ood = assess_ood(inputs_ec, sector=1)
            self.assertEqual(res_ood["ood_status"], "near_boundary")
            codes = {d["code"] for d in res_ood["ood_details"] if d["feature"] == "ec"}
            self.assertEqual(codes, {"missing_optional_imputed"})

            # Missing required feature must remain out_of_distribution
            inputs_req = dict(normal_inputs, weather_temp=missing_ec)
            res_req = assess_ood(inputs_req, sector=1)
            self.assertEqual(res_req["ood_status"], "out_of_distribution")
            req_codes = {d["code"] for d in res_req["ood_details"] if d["feature"] == "weather_temp"}
            self.assertEqual(req_codes, {"missing_required"})

            vec = validate_feature_vector(inputs_ec, list(ml_cfg.MODEL_FEATURES))
            self.assertTrue(math.isnan(vec["ec"]))
            with self.assertRaises(ValueError):
                validate_feature_vector(inputs_req, list(ml_cfg.MODEL_FEATURES))

            if ml_cfg.TRAINING_REPORT_JSON.exists():
                pred = predict_24h_moisture(sector=1, inputs=inputs_ec)
                self.assertEqual(pred["ood_status"], "near_boundary")
                self.assertTrue(any("ec" in w and "194.0" in w for w in pred["ood_warnings"]))

        # M3: true infinities must NOT be treated as missing/imputable, even for optional ec
        inf_variants = [
            float("inf"),
            float("-inf"),
            "inf",
            "-inf",
            np.float32("inf"),
            np.float64("-inf"),
        ]
        for inf_val in inf_variants:
            bad_ec = dict(normal_inputs, ec=inf_val)
            res_inf = assess_ood(bad_ec, sector=1)
            self.assertEqual(res_inf["ood_status"], "out_of_distribution")
            codes = {d["code"] for d in res_inf["ood_details"] if d["feature"] == "ec"}
            self.assertEqual(codes, {"non_finite"})
            with self.assertRaises(ValueError):
                validate_feature_vector(bad_ec, list(ml_cfg.MODEL_FEATURES))
            if ml_cfg.TRAINING_REPORT_JSON.exists():
                with self.assertRaises(ValueError):
                    predict_24h_moisture(sector=1, inputs=bad_ec)
