#!/usr/bin/env python3
"""Log anomaly detection and alerting pipeline (command line).

    python pipeline.py demo                      # generate data, train, detect, evaluate
    python pipeline.py train  --log train.log --model model.pkl
    python pipeline.py detect --log new.log   --model model.pkl --alerts alerts.jsonl
    python pipeline.py evaluate --log test.log --labels labels.json --model model.pkl
"""
import argparse
import json
import os
import sys

from alerts import (ConsoleNotifier, EmailNotifier, JsonlNotifier, WebhookNotifier,
                    build_alert, dispatch, group_incidents)
from detector import DETECTORS, BaseDetector
from evaluation import incident_metrics, labels_to_series, minute_metrics
from features import build_features
from logparse import load_log


def cmd_train(log, model_path, detector="hybrid", false_alarm_rate=0.005):
    df, skipped = load_log(log)
    feats = build_features(df)
    det = DETECTORS[detector](false_alarm_rate=false_alarm_rate).fit(feats)
    det.save(model_path)
    print(f"[{det.name}] trained on {len(df)} requests / {len(feats)} minutes ({skipped} bad lines skipped). Saved {model_path}")
    return det


def cmd_detect(log, model_path, alerts_path=None, email=None, webhook=None, quiet=False):
    det = BaseDetector.load(model_path)
    df, _ = load_log(log)
    feats = build_features(df)
    flags = det.predict(feats)
    incidents = group_incidents(flags)
    alerts = [build_alert(s, e, feats, det, df) for s, e in incidents]
    notifiers = [] if quiet else [ConsoleNotifier()]
    if alerts_path:
        notifiers.append(JsonlNotifier(alerts_path))
    if webhook:
        notifiers.append(WebhookNotifier(webhook))
    if email:
        notifiers.append(EmailNotifier(email.split(",")))
    dispatch(alerts, notifiers)
    if not alerts and not quiet:
        print("No anomalies found.")
    return feats, flags, incidents, alerts


def cmd_evaluate(log, labels_path, model_path, train_log=None):
    with open(labels_path) as f:
        labels = json.load(f)
    df, _ = load_log(log)
    feats = build_features(df)
    truth = labels_to_series(labels, feats.index)
    if train_log:   # compare all detector types, each trained on the same normal day
        train_feats = build_features(load_log(train_log)[0])
        detectors = [cls().fit(train_feats) for cls in DETECTORS.values()]
    else:
        detectors = [BaseDetector.load(model_path)]
    rows = []
    for det in detectors:
        pred = det.predict(feats)
        mm = minute_metrics(truth, pred)
        im = incident_metrics(group_incidents(pred), labels)
        rows.append((det.name, mm, im))
    print(f"\n{'Detector':<24}{'Precision':>10}{'Recall':>8}{'F1':>7}  {'Incidents caught':<18}{'False alerts':>12}{'Avg delay':>11}")
    for name, mm, im in rows:
        delay = "n/a" if im["avg_delay_min"] is None else f"{im['avg_delay_min']:.1f} min"
        print(f"{name:<24}{mm['precision']:>10.2f}{mm['recall']:>8.2f}{mm['f1']:>7.2f}  "
              f"{str(im['caught']) + '/' + str(im['total']):<18}{im['false_alerts']:>12}{delay:>11}")
    print("\nPer-incident result:")
    for kind, *_ in rows[0][2]["details"]:
        cells = []
        for name, _, im in rows:
            _, ok, delay = next(d for d in im["details"] if d[0] == kind)
            cells.append(f"{name.split()[0]}: " + (f"caught ({delay} min)" if ok else "MISSED"))
        print(f"  {kind:<22}" + " | ".join(cells))
    return rows


def cmd_demo(outdir="demo_output"):
    import generate_logs
    from datetime import date
    os.makedirs(outdir, exist_ok=True)
    train, _ = generate_logs.generate_day(date(2026, 11, 23), seed=1, with_incidents=False)
    test, labels = generate_logs.generate_day(date(2026, 11, 24), seed=2, with_incidents=True)
    paths = {k: os.path.join(outdir, k) for k in ("train.log", "test.log", "labels.json", "model.pkl", "alerts.jsonl")}
    with open(paths["train.log"], "w") as f:
        f.write("\n".join(train) + "\n")
    with open(paths["test.log"], "w") as f:
        f.write("\n".join(test) + "\n")
    with open(paths["labels.json"], "w") as f:
        json.dump(labels, f, indent=2)
    if os.path.exists(paths["alerts.jsonl"]):
        os.remove(paths["alerts.jsonl"])
    print("1) Simulated logs written to", outdir)
    print("2) Training on a normal day...")
    cmd_train(paths["train.log"], paths["model.pkl"])
    print("\n3) Detecting incidents on the test day...\n")
    cmd_detect(paths["test.log"], paths["model.pkl"], alerts_path=paths["alerts.jsonl"])
    print("\n4) Scoring against the known incidents...")
    cmd_evaluate(paths["test.log"], paths["labels.json"], paths["model.pkl"], train_log=paths["train.log"])


def main(argv=None):
    ap = argparse.ArgumentParser(description="Log anomaly detection and alerting pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="run the full pipeline on simulated data")
    t = sub.add_parser("train")
    t.add_argument("--log", required=True)
    t.add_argument("--model", default="model.pkl")
    t.add_argument("--detector", choices=list(DETECTORS), default="hybrid")
    d = sub.add_parser("detect")
    d.add_argument("--log", required=True)
    d.add_argument("--model", default="model.pkl")
    d.add_argument("--alerts", help="append alerts to this JSON-lines file")
    d.add_argument("--email", help="comma-separated recipients (needs SMTP_HOST/SMTP_USER/SMTP_PASSWORD env vars)")
    d.add_argument("--webhook", help="POST alerts to this URL")
    e = sub.add_parser("evaluate")
    e.add_argument("--log", required=True)
    e.add_argument("--labels", required=True)
    e.add_argument("--model", default="model.pkl")
    e.add_argument("--train-log", help="also compare against the z-score baseline trained on this log")
    args = ap.parse_args(argv)
    if args.cmd == "demo":
        cmd_demo()
    elif args.cmd == "train":
        cmd_train(args.log, args.model, args.detector)
    elif args.cmd == "detect":
        cmd_detect(args.log, args.model, args.alerts, args.email, args.webhook)
    elif args.cmd == "evaluate":
        cmd_evaluate(args.log, args.labels, args.model, args.train_log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
