"""Tests for dataset inspection, strict 8-feature irrigation forecasts, OOD UI, and ET0 planning."""

import tempfile
from pathlib import Path
from unittest.mock import patch

from django.conf import settings
from django.test import TestCase, override_settings
from django.urls import reverse

from apps.datasets.models import DatasetInspectionRun, DatasetSource
from apps.datasets.services import get_latest_inspection_summary
from apps.irrigation.models import ItalianForecastLog, MoroccoPlanningLog
from ml import config as ml_cfg
from ml.inference import clear_dataset_cache, get_historical_test_samples, load_historical_feature_row


class DatasetInspectionTests(TestCase):
    def test_inspection_persists_separate_origins_and_audit_counts(self):
        run, summary = get_latest_inspection_summary(force_refresh=True)
        self.assertIsInstance(run, DatasetInspectionRun)
        self.assertEqual(DatasetSource.objects.count(), 2)

        origins = {s.slug: s.country for s in DatasetSource.objects.all()}
        self.assertEqual(origins["mendeley-arnesano-italy"], "Italy")
        self.assertEqual(origins["nasa-power-marrakech-morocco"], "Morocco")

        mendeley = summary["mendeley"]
        nasa = summary["nasa_power"]
        self.assertEqual(mendeley["preprocessed_total_rows"], 47068)
        self.assertEqual(nasa["rows"], 2922)
        self.assertEqual(nasa["null_count"], 0)

        by_sector = {s["sector"]: s for s in mendeley["preprocessed_sectors"]}
        self.assertGreater(by_sector[3]["bad_ec_count"], 0)
        self.assertGreater(by_sector[5]["bad_ph_count"], 0)
        self.assertEqual(by_sector[5]["actual_flow_rate_l_min"], 0.4)


class WebNavigationTests(TestCase):
    def test_all_primary_routes_render_cleanly(self):
        for name in ("dashboard:index", "datasets:overview", "irrigation:index", "predictions:evaluation"):
            resp = self.client.get(reverse(name))
            self.assertEqual(resp.status_code, 200, f"Failed route {name}")

    def test_api_json_endpoints_return_real_data(self):
        charts_resp = self.client.get(reverse("dashboard:charts_data"))
        self.assertEqual(charts_resp.status_code, 200)
        charts_json = charts_resp.json()
        self.assertEqual(len(charts_json["sector_coverage"]["labels"]), 5)
        self.assertEqual(len(charts_json["morocco_annual"]["labels"]), 8)
        self.assertEqual(len(charts_json["morocco_monthly"]["eto_mm"]), 12)

        summary_resp = self.client.get(reverse("datasets:api_summary"))
        self.assertEqual(summary_resp.status_code, 200)
        self.assertEqual(summary_resp.json()["morocco_daily_rows"], 2922)

    def test_irrigation_8_feature_ml_post_and_morocco_eto_logging(self):
        samples = get_historical_test_samples(sector=1, limit=4)
        self.assertTrue(len(samples) > 0)
        ts = samples[0]["ts"]
        feat_dict, _ = load_historical_feature_row(1, ts)
        self.assertEqual(len(feat_dict), 8)
        self.assertNotIn("madp", feat_dict)
        self.assertNotIn("flow_rate", feat_dict)

        post_data = {
            "form_type": "ml_forecast",
            "sector": "1",
            "sample_ts": ts,
            "model_key": "ridge_regression",
        }
        for col in ml_cfg.MODEL_FEATURES:
            val = feat_dict[col]
            post_data[f"feat_{col}"] = "" if str(val) == "nan" else str(val)

        resp_ml = self.client.post(reverse("irrigation:index"), data=post_data)
        self.assertEqual(resp_ml.status_code, 200)
        self.assertContains(resp_ml, "Recommended Action")
        self.assertContains(resp_ml, "Model: Ridge Regression (L2 Baseline)")
        self.assertEqual(ItalianForecastLog.objects.count(), 1)
        log = ItalianForecastLog.objects.first()
        self.assertEqual(log.model_key, "ridge_regression")
        self.assertIn(log.decision_status, {"IRRIGATE", "MONITOR", "DO NOT IRRIGATE"})

        # Dashboard and Evaluation routes reflect the active Phase A 8-feature state
        resp_dash = self.client.get(reverse("dashboard:index"))
        self.assertEqual(resp_dash.status_code, 200)
        self.assertContains(resp_dash, "Best Model (8 Features)")
        self.assertContains(resp_dash, "Ridge Regression (L2 Baseline)")

        resp_eval = self.client.get(reverse("predictions:evaluation"))
        self.assertEqual(resp_eval.status_code, 200)
        self.assertContains(resp_eval, "4-Way Feature Ablation")
        self.assertContains(resp_eval, "Validated 8f Production")
        self.assertContains(resp_eval, "Per-Sector Test Breakdown")

        resp_ds = self.client.get(reverse("datasets:overview"))
        self.assertEqual(resp_ds.status_code, 200)
        self.assertContains(resp_ds, "32,238")

        # Missing required feature must fail validation cleanly instead of inventing values
        bad_data = dict(post_data)
        bad_data.pop("feat_sm_change_past_24h")
        resp_bad = self.client.post(reverse("irrigation:index"), data=bad_data)
        self.assertEqual(resp_bad.status_code, 200)
        self.assertContains(resp_bad, "Missing required model feature")

        resp_eto = self.client.post(
            reverse("irrigation:index"),
            data={
                "form_type": "morocco_eto",
                "eto_month": "7",
                "eto_crop": "olive",
                "eto_stage": "mid",
                "efficiency_pct": "90",
            },
        )
        self.assertEqual(resp_eto.status_code, 200)
        self.assertContains(resp_eto, "Weather-based FAO-56 estimate from NASA POWER meteorology")
        self.assertContains(resp_eto, "Allen et al. (1998), FAO-56 Table 12")
        self.assertEqual(MoroccoPlanningLog.objects.count(), 1)

    def test_datasets_refresh_post_redirects_cleanly(self):
        resp = self.client.post(reverse("datasets:refresh"), follow=True)
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "Dataset inspection refreshed")

    def _base_valid_ml_post(self) -> dict[str, str]:
        return {
            "form_type": "ml_forecast",
            "sector": "1",
            "model_key": "ridge_regression",
            "feat_soil_moisture": "48.0",
            "feat_sm_change_past_24h": "1.2345",
            "feat_sm_change_past_6h": "0.4321",
            "feat_water_vol_past_24h": "17.6",
            "feat_hours_since_last_irrigation": "12.0",
            "feat_weather_temp": "26.525",
            "feat_weather_radiation": "320.375",
            "feat_ec": "210.0",
        }

    def test_irrigation_form_steps_and_error_auto_opens_accordion_p0a(self):
        # All 8 Phase A feature specs must allow multi-decimal historical telemetry
        self.assertEqual(len(ml_cfg.MODEL_FEATURE_SPECS), 8)
        for spec in ml_cfg.MODEL_FEATURE_SPECS:
            self.assertEqual(spec["step"], "any", f"Feature {spec['name']} must use step='any'")
        self.assertNotIn("madp", [s["name"] for s in ml_cfg.MODEL_FEATURE_SPECS])
        self.assertNotIn("flow_rate", [s["name"] for s in ml_cfg.MODEL_FEATURE_SPECS])

        resp_get = self.client.get(reverse("irrigation:index"))
        self.assertEqual(resp_get.status_code, 200)
        self.assertContains(resp_get, 'id="mlForecastForm" method="post" action="/irrigation/" novalidate')
        self.assertContains(resp_get, 'step="any"')

        # Missing required input opens #collapseInputs automatically, highlights field, keeps edits
        bad_missing = self._base_valid_ml_post()
        bad_missing["feat_soil_moisture"] = "49.125"
        bad_missing["feat_weather_temp"] = ""
        resp_missing = self.client.post(reverse("irrigation:index"), data=bad_missing)
        self.assertEqual(resp_missing.status_code, 200)
        self.assertContains(resp_missing, "Missing required model feature(s): weather_temp")
        self.assertContains(resp_missing, 'id="collapseInputs" class="accordion-collapse collapse show"')
        self.assertContains(resp_missing, 'name="feat_weather_temp"')
        self.assertContains(resp_missing, "is-invalid")
        self.assertContains(resp_missing, 'value="49.125"')

        # Out-of-physical-range backend check remains strictly enforced
        bad_range = self._base_valid_ml_post()
        bad_range["feat_soil_moisture"] = "150.0"
        resp_range = self.client.post(reverse("irrigation:index"), data=bad_range)
        self.assertEqual(resp_range.status_code, 200)
        self.assertContains(resp_range, "outside valid physical range [0.0, 100.0]")
        self.assertContains(resp_range, 'id="collapseInputs" class="accordion-collapse collapse show"')

    def test_irrigation_displays_ood_status_and_unreliable_warnings_p0b(self):
        # Normal inputs -> In Distribution + Ridge 8f production model badge shown
        resp_ok = self.client.post(reverse("irrigation:index"), data=self._base_valid_ml_post())
        self.assertEqual(resp_ok.status_code, 200)
        self.assertContains(resp_ok, 'data-ood-status="in_distribution"')
        self.assertContains(resp_ok, "Model: Ridge Regression (L2 Baseline)")

        # Missing optional EC -> Near Boundary warning banner with Phase A median (194.0)
        near_data = dict(self._base_valid_ml_post(), feat_ec="")
        resp_near = self.client.post(reverse("irrigation:index"), data=near_data)
        self.assertEqual(resp_near.status_code, 200)
        self.assertContains(resp_near, 'data-ood-status="near_boundary"')
        self.assertContains(resp_near, "Near-Boundary / Imputed Input Notice")
        self.assertContains(resp_near, "194.0")

        # Extreme weather & soil moisture -> Out of Distribution unreliable warning
        ood_data = dict(
            self._base_valid_ml_post(),
            feat_weather_temp="45.0",
            feat_weather_radiation="950.0",
            feat_soil_moisture="3.0",
        )
        resp_ood = self.client.post(reverse("irrigation:index"), data=ood_data)
        self.assertEqual(resp_ood.status_code, 200)
        self.assertContains(resp_ood, 'data-ood-status="out_of_distribution"')
        self.assertContains(resp_ood, "Out-of-Distribution Input Warning")
        self.assertContains(resp_ood, "Experimental OOD Output (Do Not Rely)")
        self.assertContains(resp_ood, "weather_temp=45.00")
        self.assertContains(resp_ood, "weather_radiation=950.00")
        self.assertContains(resp_ood, "soil_moisture=3.00")

    def test_irrigation_handles_missing_mendeley_dataset_gracefully_p0c(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # Keep simulated missing Mendeley dir under BASE_DIR (never created on disk)
            missing_mendeley = settings.BASE_DIR / "__test_missing_mendeley__"
            missing_clean_csv = Path(tmpdir) / "missing_clean.csv"
            clear_dataset_cache()
            try:
                with override_settings(MENDELEY_DATA_DIR=missing_mendeley):
                    with patch.object(ml_cfg, "CLEAN_TRAINING_CSV", missing_clean_csv):
                        # Force fresh empty Mendeley inspection into in-memory test DB
                        get_latest_inspection_summary(force_refresh=True)
                        resp_get = self.client.get(reverse("irrigation:index"))
                        self.assertEqual(resp_get.status_code, 200)
                        self.assertContains(resp_get, "Local Mendeley Dataset Unavailable")
                        self.assertContains(resp_get, 'id="collapseInputs" class="accordion-collapse collapse show"')
                        self.assertContains(resp_get, "Morocco Irrigation Planning (FAO-56)")
                        # Manual 8-feature inference still works cleanly without historical CSVs
                        resp_manual = self.client.post(reverse("irrigation:index"), data=self._base_valid_ml_post())
                        self.assertEqual(resp_manual.status_code, 200)
                        self.assertContains(resp_manual, "Recommended Action")
            finally:
                clear_dataset_cache()

    def test_irrigation_preserves_both_panels_across_posts_p1d(self):
        # 1. Submit ML forecast with HistGB + OOD input -> preserved across Morocco submit
        ml_post = dict(
            self._base_valid_ml_post(),
            model_key="gradient_boosting",
            feat_weather_temp="45.0",
        )
        resp1 = self.client.post(reverse("irrigation:index"), data=ml_post)
        self.assertEqual(resp1.status_code, 200)
        self.assertEqual(ItalianForecastLog.objects.count(), 1)
        self.assertEqual(MoroccoPlanningLog.objects.count(), 0)
        self.assertContains(resp1, "Model: HistGradientBoosting Regressor")

        # 2. Submit Morocco FAO-56 -> Area A (HistGB + OOD warning) MUST remain visible without duplicate ML log
        morocco_post = {
            "form_type": "morocco_eto",
            "sector": "1",
            "sample_ts": "",
            "eto_crop": "citrus",
            "eto_stage": "ini",
            "eto_month": "1",
            "efficiency_pct": "85",
        }
        resp2 = self.client.post(reverse("irrigation:index"), data=morocco_post)
        self.assertEqual(resp2.status_code, 200)
        self.assertEqual(ItalianForecastLog.objects.count(), 1)
        self.assertEqual(MoroccoPlanningLog.objects.count(), 1)
        self.assertContains(resp2, "Recommended Action")
        self.assertContains(resp2, "Model: HistGradientBoosting Regressor")
        self.assertContains(resp2, 'data-ood-status="out_of_distribution"')
        self.assertContains(resp2, "1.22 mm/day")
        self.assertContains(resp2, "Citrus (~70% canopy, no ground cover)")

        # 3. Submit another ML forecast -> Morocco parameters (Citrus, Jan, 1.22 mm/day) remain preserved without duplicate Morocco log
        ml_post2 = self._base_valid_ml_post()
        resp3 = self.client.post(reverse("irrigation:index"), data=ml_post2)
        self.assertEqual(resp3.status_code, 200)
        self.assertEqual(ItalianForecastLog.objects.count(), 2)
        self.assertEqual(MoroccoPlanningLog.objects.count(), 1)
        self.assertContains(resp3, "1.22 mm/day")
        self.assertContains(resp3, "Citrus (~70% canopy, no ground cover)")
