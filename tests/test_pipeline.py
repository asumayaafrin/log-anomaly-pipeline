import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from alerts import build_alert, group_incidents  # noqa: E402
from detector import DETECTORS, HybridDetector, IsolationForestDetector, ZScoreDetector  # noqa: E402
from evaluation import incident_metrics, labels_to_series, minute_metrics  # noqa: E402
from features import FEATURES, build_features  # noqa: E402
from logparse import load_log, parse_line  # noqa: E402


def log_line(minute, status=200, ip="203.0.113.1", path="/", rt="0.100", hour=10):
    return f'{ip} - - [24/Nov/2026:{hour:02d}:{minute:02d}:05 +0530] "GET {path} HTTP/1.1" {status} 512 {rt}'


class ParseTests(unittest.TestCase):
    def test_valid_line(self):
        rec = parse_line(log_line(5, 503, path="/api/pay?id=9"))
        self.assertEqual(rec["status"], 503)
        self.assertEqual(rec["path"], "/api/pay")
        self.assertEqual(rec["ts"].minute, 5)

    def test_missing_response_time_is_nan(self):
        rec = parse_line('1.2.3.4 - - [24/Nov/2026:10:10:00 +0530] "GET / HTTP/1.1" 200 -')
        self.assertTrue(np.isnan(rec["response_time"]))

    def test_malformed_returns_none(self):
        self.assertIsNone(parse_line("not a log line"))

    def test_load_log_counts_skipped(self):
        with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as f:
            f.write(log_line(1) + "\ngarbage\n\n" + log_line(2) + "\n")
        df, skipped = load_log(f.name)
        os.unlink(f.name)
        self.assertEqual((len(df), skipped), (2, 1))


class FeatureTests(unittest.TestCase):
    def test_silent_minute_is_kept_as_zero(self):
        lines = [log_line(1), log_line(1), log_line(4)]          # minutes 2 and 3 have no traffic
        with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as f:
            f.write("\n".join(lines) + "\n")
        df, _ = load_log(f.name)
        os.unlink(f.name)
        feats = build_features(df)
        self.assertEqual(len(feats), 4)
        self.assertEqual(feats["requests"].tolist(), [2, 0, 0, 1])

    def test_error_rate_and_top_ip_share(self):
        lines = [log_line(1, 500, ip="1.1.1.1"), log_line(1, 200, ip="1.1.1.1"),
                 log_line(1, 200, ip="2.2.2.2"), log_line(1, 404, ip="1.1.1.1")]
        with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as f:
            f.write("\n".join(lines) + "\n")
        df, _ = load_log(f.name)
        os.unlink(f.name)
        row = build_features(df).iloc[0]
        self.assertAlmostEqual(row["err5xx_rate"], 0.25)
        self.assertAlmostEqual(row["err4xx_rate"], 0.25)
        self.assertAlmostEqual(row["top_ip_share"], 0.75)


def synthetic_features(n=600, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-11-24 00:00", periods=n, freq="min")
    return pd.DataFrame({
        "requests": rng.normal(20, 3, n), "err5xx_rate": rng.normal(0.02, 0.01, n).clip(0),
        "err4xx_rate": rng.normal(0.05, 0.01, n).clip(0), "avg_latency": rng.normal(0.3, 0.03, n),
        "p95_latency": rng.normal(0.7, 0.05, n), "unique_ips": rng.normal(17, 2, n),
        "top_ip_share": rng.normal(0.12, 0.02, n),
    }, index=idx)[FEATURES]


class DetectorTests(unittest.TestCase):
    def setUp(self):
        self.train = synthetic_features(seed=0)
        self.test = synthetic_features(seed=1)
        self.test.loc["2026-11-24 05:00":"2026-11-24 05:10", "err5xx_rate"] = 0.6   # injected outage
        self.test.loc["2026-11-24 08:00":"2026-11-24 08:10", ["requests", "top_ip_share"]] = [150, 0.8]

    def test_detectors_flag_incidents_and_stay_quiet_elsewhere(self):
        outage = slice("2026-11-24 05:00", "2026-11-24 05:10")     # ONE metric changes
        flood = slice("2026-11-24 08:00", "2026-11-24 08:10")      # SEVERAL metrics change together
        for cls in DETECTORS.values():
            flags = cls(false_alarm_rate=0.005).fit(self.train).predict(self.test)
            self.assertGreater(flags[flood].mean(), 0.5, cls.name)
            self.assertLessEqual(flags["2026-11-24 01:00":"2026-11-24 04:00"].mean(), 0.05, cls.name)
            if cls is not IsolationForestDetector:
                # Known limitation (see README): Isolation Forest can miss a change in a single metric.
                self.assertGreater(flags[outage].mean(), 0.8, cls.name)

    def test_false_alarm_rate_is_respected_on_training_data(self):
        flags = ZScoreDetector(false_alarm_rate=0.01).fit(self.train).predict(self.train)
        self.assertLessEqual(flags.mean(), 0.011)

    def test_save_and_load_roundtrip(self):
        det = IsolationForestDetector().fit(self.train)
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            path = f.name
        det.save(path)
        loaded = IsolationForestDetector.load(path)
        os.unlink(path)
        self.assertEqual(det.predict(self.test).tolist(), loaded.predict(self.test).tolist())


class IncidentTests(unittest.TestCase):
    def test_group_merges_close_flags_and_drops_blips(self):
        idx = pd.date_range("2026-11-24 00:00", periods=60, freq="min")
        flags = pd.Series(False, index=idx)
        flags.iloc[[10, 11, 13, 14]] = True      # one incident (gap of 1 minute is merged)
        flags.iloc[30] = True                    # single-minute blip -> dropped
        flags.iloc[50:53] = True                 # second incident
        incidents = group_incidents(flags)
        self.assertEqual(incidents, [(idx[10], idx[14]), (idx[50], idx[52])])

    def test_build_alert_names_busiest_client_and_failing_endpoint(self):
        train, test = synthetic_features(seed=0), synthetic_features(seed=1)
        test.loc["2026-11-24 05:00":"2026-11-24 05:05", "err5xx_rate"] = 0.9
        det = ZScoreDetector().fit(train)
        requests = pd.DataFrame({
            "ts": pd.to_datetime(["2026-11-24 05:01:00"] * 3), "ip": ["9.9.9.9"] * 3,
            "path": ["/api/pay"] * 3, "status": [503] * 3})
        alert = build_alert(pd.Timestamp("2026-11-24 05:00"), pd.Timestamp("2026-11-24 05:05"), test, det, requests)
        self.assertEqual(alert["top_signals"][0]["feature"], "err5xx_rate")
        self.assertEqual(alert["top_failing_endpoint"], "/api/pay")
        self.assertEqual(alert["busiest_client"], "9.9.9.9")
        self.assertEqual(alert["duration_min"], 6)


class EvaluationTests(unittest.TestCase):
    def test_minute_metrics(self):
        idx = pd.date_range("2026-11-24 00:00", periods=10, freq="min")
        truth = pd.Series([False] * 3 + [True] * 4 + [False] * 3, index=idx)
        pred = pd.Series([False] * 4 + [True] * 4 + [False] * 2, index=idx)   # 3 hit, 1 false alarm, 1 miss
        m = minute_metrics(truth, pred)
        self.assertEqual((m["tp"], m["fp"], m["fn"]), (3, 1, 1))
        self.assertAlmostEqual(m["precision"], 0.75)
        self.assertAlmostEqual(m["recall"], 0.75)

    def test_incident_metrics(self):
        labels = [{"type": "a", "start": "2026-11-24 01:00:00", "end": "2026-11-24 01:10:00"},
                  {"type": "b", "start": "2026-11-24 05:00:00", "end": "2026-11-24 05:10:00"}]
        found = [(pd.Timestamp("2026-11-24 01:02:00"), pd.Timestamp("2026-11-24 01:09:00")),
                 (pd.Timestamp("2026-11-24 09:00:00"), pd.Timestamp("2026-11-24 09:05:00"))]
        m = incident_metrics(found, labels)
        self.assertEqual((m["caught"], m["total"], m["false_alerts"]), (1, 2, 1))
        self.assertEqual(m["avg_delay_min"], 2)

    def test_labels_to_series(self):
        idx = pd.date_range("2026-11-24 00:00", periods=5, freq="min")
        s = labels_to_series([{"type": "x", "start": "2026-11-24 00:01:00", "end": "2026-11-24 00:02:00"}], idx)
        self.assertEqual(s.tolist(), [False, True, True, False, False])


class EndToEndTests(unittest.TestCase):
    def test_demo_day_hybrid_finds_all_four_incidents(self):
        from datetime import date
        import generate_logs
        train_lines, _ = generate_logs.generate_day(date(2026, 11, 23), seed=1, with_incidents=False)
        test_lines, labels = generate_logs.generate_day(date(2026, 11, 24), seed=2, with_incidents=True)
        with tempfile.TemporaryDirectory() as d:
            for name, lines in (("train.log", train_lines), ("test.log", test_lines)):
                with open(os.path.join(d, name), "w") as f:
                    f.write("\n".join(lines) + "\n")
            train_f = build_features(load_log(os.path.join(d, "train.log"))[0])
            test_f = build_features(load_log(os.path.join(d, "test.log"))[0])
        pred = HybridDetector().fit(train_f).predict(test_f)
        m = incident_metrics(group_incidents(pred), labels)
        self.assertEqual(m["caught"], 4)
        self.assertLessEqual(m["false_alerts"], 1)


if __name__ == "__main__":
    unittest.main()
