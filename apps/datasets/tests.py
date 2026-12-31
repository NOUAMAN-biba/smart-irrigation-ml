"""Tests for dataset inspection, strict 10-feature irrigation forecasts, and ET0 planning."""

from django.test import TestCase
from django.urls import reverse

from apps.datasets.models import DatasetInspectionRun, DatasetSource
from apps.datasets.services import get_latest_inspection_summary
from apps.irrigation.models import ItalianForecastLog, MoroccoPlanningLog
from ml import config as ml_cfg
from ml.inference import get_historical_test_samples, load_historical_feature_row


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

    def test_irrigation_10_feature_ml_post_and_morocco_eto_logging(self):
        samples = get_historical_test_samples(sector=1, limit=4)
        self.assertTrue(len(samples) > 0)
        ts = samples[0]["ts"]
        feat_dict, _ = load_historical_feature_row(1, ts)
        self.assertEqual(len(feat_dict), 10)

        post_data = {
            "form_type": "ml_forecast",
            "sector": "1",
            "sample_ts": ts,
            "model_key": "gradient_boosting",
        }
        for col in ml_cfg.MODEL_FEATURES:
            val = feat_dict[col]
            post_data[f"feat_{col}"] = "" if str(val) == "nan" else str(val)

        resp_ml = self.client.post(reverse("irrigation:index"), data=post_data)
        self.assertEqual(resp_ml.status_code, 200)
        self.assertContains(resp_ml, "Recommended Action")
        self.assertEqual(ItalianForecastLog.objects.count(), 1)
        log = ItalianForecastLog.objects.first()
        self.assertIn(log.decision_status, {"IRRIGATE", "MONITOR", "DO NOT IRRIGATE"})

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
