# Log Anomaly Detection and Alerting Pipeline

A Python pipeline that learns what a *normal* day of web-server traffic looks like, then watches new logs and raises an alert when something unusual happens. Each alert says **when** it started, **which metrics** changed, **which endpoint and client** are involved, and **what to check first**.

It extends the idea of a rule-based log analyzer: instead of fixed rules ("more than 20 failed logins"), it learns the normal range of each metric from data.

## How it works

```
access.log -> parse (regex) -> per-minute features -> detector -> incidents -> alerts
                                  requests, 5xx rate,   Isolation Forest     grouped      console,
                                  4xx rate, avg/p95     z-score rule         minutes      JSON file,
                                  latency, unique IPs,  hybrid (both)                     webhook, email
                                  busiest-client share
```

1. **Parse** Nginx/Apache-style log lines with a regular expression; bad lines are counted and skipped.
2. **Features:** aggregate requests into one row of health metrics per minute. Minutes with no traffic are kept as zeros so a silent outage is visible.
3. **Detect:** score each minute against what was normal in the training day. Three detectors are included and compared (see results).
4. **Group** flagged minutes into incidents (gaps of up to 2 minutes are merged, single-minute blips are dropped).
5. **Explain and alert:** name the metrics that moved most (in standard deviations from normal), the most-failing endpoint and the busiest client, and give a first troubleshooting step for each metric. Alerts go to the console, a JSON-lines file, a webhook (Slack-style) or email (SMTP).
6. **Dashboard:** Streamlit page with charts and incident details.

## Results

There is no public labelled log dataset with known incidents, so the project **simulates** a daily traffic cycle and injects four labelled incidents into the test day: an upstream outage (many 502/503/504), a latency degradation (responses about 6x slower), a traffic flood from one client, and a brute-force login attempt. Every detector is trained on a separate normal day and calibrated to the same false-alarm budget (0.5% of normal minutes), so the comparison is fair.

Benchmark over **10 simulated days (40 incidents)**, `python benchmark.py 10`:

| Detector | Precision | Recall | F1 (mean ± std) | Incidents caught | False alerts / day |
|---|---|---|---|---|---|
| Isolation Forest | 0.89 | 0.46 | 0.60 ± 0.06 | 30 / 40 | 0.2 |
| Z-score rule | 0.94 | 0.96 | 0.95 ± 0.02 | 40 / 40 | 0.3 |
| Hybrid (either fires) | 0.95 | 0.95 | 0.95 ± 0.02 | 40 / 40 | 0.1 |

Precision, recall and F1 are per minute; "incidents caught" counts a real incident as caught if any alert overlaps it.

### What I learned

- **The simple z-score rule beat Isolation Forest** on this data. Isolation Forest did score the missed incidents as unusual, but not unusual enough to cross the strict threshold: it judges all 7 metrics together, so an outage that changes only one metric gets diluted. The z-score rule checks each metric on its own.
- Isolation Forest is better suited to **unusual combinations** of normal-looking values, which these simulated incidents mostly do not contain.
- The **hybrid** keeps the z-score rule's coverage and adds Isolation Forest as a second opinion, with a lower false-alarm rate. It is the default.
- A baseline is worth building before reaching for ML: here it was the stronger method.

### Limitations

- The data is **simulated**. Real traffic is messier (weekly cycles, deployments, marketing spikes), so real-world numbers would be lower and need threshold tuning.
- Incidents are injected by the same code that generates the traffic, so the results show the method works on these incident shapes, not that it generalises to every failure.
- The model is trained on one day. A production version would retrain regularly and use hour-of-day baselines.
- Model files are pickles: only load files you created yourself.

## Run it

```bash
pip install -r requirements.txt

python pipeline.py demo              # simulate data, train, detect, score (about 10 s)
python benchmark.py 10               # repeat over 10 simulated days
streamlit run dashboard.py           # charts + incidents (run the demo first)
python -m unittest discover -s tests # 15 tests

# Use your own logs
python pipeline.py train    --log normal_day.log --model model.pkl
python pipeline.py detect   --log today.log --model model.pkl --alerts alerts.jsonl
python pipeline.py detect   --log today.log --model model.pkl --webhook https://hooks.example/xyz
# Email needs SMTP_HOST, SMTP_USER, SMTP_PASSWORD (and optional SMTP_PORT) set as environment variables:
python pipeline.py detect   --log today.log --model model.pkl --email oncall@example.com
```

Expected line format (response time in seconds is the last, optional field):

```
203.0.113.5 - - [24/Nov/2026:14:15:32 +0530] "POST /api/payment HTTP/1.1" 503 512 0.842
```

## Files

| File | Purpose |
|---|---|
| `logparse.py` | regex log parser into a DataFrame |
| `features.py` | per-minute feature builder |
| `detector.py` | Isolation Forest, z-score and hybrid detectors |
| `alerts.py` | incident grouping, explanations, notifiers |
| `evaluation.py` | precision/recall, incident catch rate, detection delay |
| `generate_logs.py` | simulated logs with labelled incidents |
| `pipeline.py` | command-line entry point |
| `benchmark.py` | multi-day comparison |
| `dashboard.py` | Streamlit dashboard |
| `tests/` | 15 unit and end-to-end tests |

## Ideas to extend

- Hour-of-day baselines and automatic retraining.
- Per-endpoint detection instead of whole-site metrics.
- Test on a real public log (for example the NASA HTTP logs) and report the difference from simulated data.
