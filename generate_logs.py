#!/usr/bin/env python3
"""Generate simulated access logs with known incidents (no real user data).

Normal traffic follows a daily cycle (quiet at night, busy in the afternoon).
The test day contains four injected incidents, saved to a labels file so a
detector can be scored against the truth:

    02:10-02:40  upstream outage       -> many 502/503/504 responses
    09:00-09:25  latency degradation   -> responses about 6x slower
    14:30-14:45  traffic flood         -> one client sends a huge burst
    19:00-19:20  brute-force login     -> one client hammers /login with 401s
"""
import argparse
import json
from datetime import date, datetime, timedelta

import numpy as np

PATHS = ["/", "/products", "/api/orders", "/api/search", "/api/payment", "/login", "/api/reports", "/static/app.js"]
PATH_WEIGHTS = np.array([25, 20, 15, 12, 8, 8, 4, 8], dtype=float)
PATH_WEIGHTS /= PATH_WEIGHTS.sum()
POST_PATHS = {"/login", "/api/orders", "/api/payment"}
STATUSES = [200, 304, 404, 401, 403, 500, 502, 503]
STATUS_WEIGHTS = np.array([900, 30, 30, 12, 5, 12, 3, 3], dtype=float)
STATUS_WEIGHTS /= STATUS_WEIGHTS.sum()
IPS = [f"203.0.113.{i}" for i in range(1, 81)]
FLOOD_IP, BRUTE_IP = "198.51.100.23", "198.51.100.77"

INCIDENTS = [
    {"type": "upstream outage", "start": "02:10", "end": "02:40"},
    {"type": "latency degradation", "start": "09:00", "end": "09:25"},
    {"type": "traffic flood", "start": "14:30", "end": "14:45"},
    {"type": "brute-force login", "start": "19:00", "end": "19:20"},
]


def _in_window(minute_of_day, window):
    sh, sm = map(int, window["start"].split(":"))
    eh, em = map(int, window["end"].split(":"))
    return sh * 60 + sm <= minute_of_day <= eh * 60 + em


def _active(minute_of_day):
    return {w["type"] for w in INCIDENTS if _in_window(minute_of_day, w)}


def _line(ts, ip, method, path, status, rt, rng):
    size = int(rng.integers(300, 9000)) if status < 400 else int(rng.integers(150, 600))
    return (ts, f'{ip} - - [{ts.strftime("%d/%b/%Y:%H:%M:%S")} +0530] '
                f'"{method} {path} HTTP/1.1" {status} {size} {rt:.3f}')


def generate_day(day, seed, with_incidents):
    """Return (log_lines, labels) for one simulated day."""
    rng = np.random.default_rng(seed)
    base = datetime(day.year, day.month, day.day)
    rows = []
    for m in range(24 * 60):
        active = _active(m) if with_incidents else set()
        rate = 20 + 12 * np.sin(2 * np.pi * (m - 540) / 1440)  # daily traffic cycle
        for _ in range(int(rng.poisson(rate))):
            ts = base + timedelta(minutes=m, seconds=int(rng.integers(0, 60)))
            path = str(rng.choice(PATHS, p=PATH_WEIGHTS))
            status = int(rng.choice(STATUSES, p=STATUS_WEIGHTS))
            rt = float(rng.uniform(1.0, 3.0) if path == "/api/reports" else rng.uniform(0.03, 0.4))
            if "upstream outage" in active and rng.random() < 0.45:
                status = int(rng.choice([502, 503, 503, 504]))
            if "latency degradation" in active:
                rt *= 6
            method = "POST" if path in POST_PATHS else "GET"
            rows.append(_line(ts, str(rng.choice(IPS)), method, path, status, rt, rng))
        if "traffic flood" in active:
            for _ in range(120):
                ts = base + timedelta(minutes=m, seconds=int(rng.integers(0, 60)))
                status = 429 if rng.random() < 0.3 else 200
                rows.append(_line(ts, FLOOD_IP, "GET", "/api/search", status, float(rng.uniform(0.03, 0.4)), rng))
        if "brute-force login" in active:
            for _ in range(40):
                ts = base + timedelta(minutes=m, seconds=int(rng.integers(0, 60)))
                rows.append(_line(ts, BRUTE_IP, "POST", "/login", 401, float(rng.uniform(0.03, 0.4)), rng))
    rows.sort(key=lambda r: r[0])
    labels = []
    if with_incidents:
        for w in INCIDENTS:
            labels.append({
                "type": w["type"],
                "start": f"{day.isoformat()} {w['start']}:00",
                "end": f"{day.isoformat()} {w['end']}:00",
            })
    return [line for _, line in rows], labels


def main():
    ap = argparse.ArgumentParser(description="Generate simulated train/test access logs")
    ap.add_argument("--outdir", default="demo_data")
    args = ap.parse_args()
    import os
    os.makedirs(args.outdir, exist_ok=True)
    train, _ = generate_day(date(2026, 11, 23), seed=1, with_incidents=False)
    test, labels = generate_day(date(2026, 11, 24), seed=2, with_incidents=True)
    with open(f"{args.outdir}/train.log", "w") as f:
        f.write("\n".join(train) + "\n")
    with open(f"{args.outdir}/test.log", "w") as f:
        f.write("\n".join(test) + "\n")
    with open(f"{args.outdir}/labels.json", "w") as f:
        json.dump(labels, f, indent=2)
    print(f"Wrote {len(train)} training lines, {len(test)} test lines and {len(labels)} labelled incidents to {args.outdir}/")


if __name__ == "__main__":
    main()
