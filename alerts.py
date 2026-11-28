"""Group anomalous minutes into incidents, explain them, and send alerts."""
import json
import os
import smtplib
import urllib.request
from email.message import EmailMessage

import pandas as pd

from features import FEATURES

HINTS = {
    "requests": "Traffic volume is abnormal: check for a traffic flood, a bot, or a broken upstream dropping requests.",
    "err5xx_rate": "Server errors are up: check service health, recent deployments and application logs.",
    "err4xx_rate": "Client errors are up: check for bad requests, broken links, or failed logins.",
    "avg_latency": "Responses are slower: check database queries and downstream dependencies.",
    "p95_latency": "Slowest requests got much slower: check database queries, timeouts and overloaded servers.",
    "unique_ips": "The number of distinct clients changed sharply: check for a bot network or a dropped traffic source.",
    "top_ip_share": "One client dominates traffic: possible flood or brute force; consider rate limiting or blocking.",
}


def group_incidents(flags, max_gap=2, min_len=2):
    """Merge flagged minutes into incidents.

    Flags closer than `max_gap` minutes apart are merged. Incidents shorter
    than `min_len` flagged minutes are dropped, which removes one-minute blips.
    Returns a list of (start, end) Timestamps.
    """
    flagged = list(flags.index[flags.to_numpy()])
    if not flagged:
        return []
    groups, current = [], [flagged[0]]
    for t in flagged[1:]:
        if (t - current[-1]) <= pd.Timedelta(minutes=max_gap):
            current.append(t)
        else:
            groups.append(current)
            current = [t]
    groups.append(current)
    return [(g[0], g[-1]) for g in groups if len(g) >= min_len]


def build_alert(start, end, feats, detector, requests):
    """Describe one incident: when, how bad, what changed, what to check first."""
    z = detector.zscores(feats.loc[start:end])
    signals = z.abs().mean().sort_values(ascending=False).head(2)
    peak = float(z.abs().to_numpy().max())
    window = requests[(requests["ts"] >= start) & (requests["ts"] < end + pd.Timedelta(minutes=1))]
    top_ip = window["ip"].value_counts()
    failing = window[window["status"] >= 500]["path"].value_counts()
    alert = {
        "start": str(start),
        "end": str(end),
        "duration_min": int((end - start) / pd.Timedelta(minutes=1)) + 1,
        "severity": "critical" if peak >= 10 else "warning",
        "top_signals": [{"feature": f, "avg_zscore": round(float(v), 1)} for f, v in signals.items()],
        "next_steps": [HINTS[f] for f in signals.index],
        "busiest_client": top_ip.index[0] if len(top_ip) else None,
        "top_failing_endpoint": failing.index[0] if len(failing) else None,
    }
    alert["message"] = (
        f"[{alert['severity'].upper()}] anomaly {alert['start']} to {alert['end']} "
        f"({alert['duration_min']} min): " + ", ".join(s["feature"] for s in alert["top_signals"])
    )
    return alert


class ConsoleNotifier:
    def send(self, alert):
        print(alert["message"])
        for step in alert["next_steps"]:
            print("   - " + step)


class JsonlNotifier:
    """Append alerts to a JSON-lines file (easy to ship to other tools)."""

    def __init__(self, path):
        self.path = path

    def send(self, alert):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(alert) + "\n")


class WebhookNotifier:
    """POST the alert as JSON (works with Slack-style incoming webhooks)."""

    def __init__(self, url):
        self.url = url

    def send(self, alert):
        body = json.dumps({"text": alert["message"], "alert": alert}).encode()
        req = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=10)


class EmailNotifier:
    """Send alerts by SMTP. Credentials come from environment variables."""

    def __init__(self, recipients):
        self.recipients = recipients
        self.host = os.environ["SMTP_HOST"]
        self.port = int(os.environ.get("SMTP_PORT", "587"))
        self.user = os.environ["SMTP_USER"]
        self.password = os.environ["SMTP_PASSWORD"]

    def send(self, alert):
        msg = EmailMessage()
        msg["Subject"] = alert["message"][:120]
        msg["From"] = self.user
        msg["To"] = ", ".join(self.recipients)
        msg.set_content(json.dumps(alert, indent=2))
        with smtplib.SMTP(self.host, self.port) as server:
            server.starttls()
            server.login(self.user, self.password)
            server.send_message(msg)


def dispatch(alerts, notifiers):
    for alert in alerts:
        for n in notifiers:
            try:
                n.send(alert)
            except Exception as exc:  # one failing channel must not stop the others
                print(f"Notifier {type(n).__name__} failed: {exc}")
