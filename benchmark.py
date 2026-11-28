#!/usr/bin/env python3
"""Score every detector on several different simulated days.

One test day can be lucky or unlucky, so this repeats the experiment with
different random seeds (each seed = a new training day and a new test day)
and reports the mean and spread.
"""
import json
import statistics
import sys
from datetime import date

import generate_logs
from detector import DETECTORS
from alerts import group_incidents
from evaluation import incident_metrics, labels_to_series, minute_metrics
from features import build_features
from logparse import parse_line
import pandas as pd


def to_features(lines):
    rows = [r for r in (parse_line(l) for l in lines) if r]
    df = pd.DataFrame(rows)
    df["ts"] = pd.to_datetime(df["ts"])
    return build_features(df)


def run(seeds):
    results = {name: {"p": [], "r": [], "f1": [], "caught": [], "fa": []} for name in DETECTORS}
    for seed in seeds:
        train_lines, _ = generate_logs.generate_day(date(2026, 11, 23), seed=seed * 2, with_incidents=False)
        test_lines, labels = generate_logs.generate_day(date(2026, 11, 24), seed=seed * 2 + 1, with_incidents=True)
        train_f, test_f = to_features(train_lines), to_features(test_lines)
        truth = labels_to_series(labels, test_f.index)
        for name, cls in DETECTORS.items():
            det = cls().fit(train_f)
            pred = det.predict(test_f)
            mm = minute_metrics(truth, pred)
            im = incident_metrics(group_incidents(pred), labels)
            r = results[name]
            r["p"].append(mm["precision"]); r["r"].append(mm["recall"]); r["f1"].append(mm["f1"])
            r["caught"].append(im["caught"]); r["fa"].append(im["false_alerts"])
    return results


def main():
    seeds = list(range(1, (int(sys.argv[1]) if len(sys.argv) > 1 else 10) + 1))
    res = run(seeds)
    n = len(seeds)
    print(f"Benchmark over {n} simulated days (4 injected incidents each = {4 * n} incidents)\n")
    print(f"{'Detector':<24}{'Precision':>10}{'Recall':>8}{'F1':>12}{'Incidents caught':>20}{'False alerts/day':>18}")
    for name, cls in DETECTORS.items():
        r = res[name]
        f1 = f"{statistics.mean(r['f1']):.2f} ±{statistics.pstdev(r['f1']):.2f}"
        print(f"{cls.name:<24}{statistics.mean(r['p']):>10.2f}{statistics.mean(r['r']):>8.2f}{f1:>12}"
              f"{sum(r['caught']):>14}/{4 * n:<5}{statistics.mean(r['fa']):>18.1f}")


if __name__ == "__main__":
    main()
