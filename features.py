"""Turn raw requests into one row of health metrics per minute."""
import pandas as pd

FEATURES = [
    "requests",       # traffic volume
    "err5xx_rate",    # share of server errors
    "err4xx_rate",    # share of client errors (401/403/404/429 ...)
    "avg_latency",    # mean response time (s)
    "p95_latency",    # 95th percentile response time (s)
    "unique_ips",     # distinct clients
    "top_ip_share",   # share of traffic from the single busiest client
]


def build_features(df):
    """Aggregate a request DataFrame into per-minute features.

    Minutes with no traffic at all are kept (as zeros) so that a silent
    outage is visible instead of being skipped.
    """
    if df.empty:
        return pd.DataFrame(columns=FEATURES)
    d = df.copy()
    d["minute"] = d["ts"].dt.floor("min")
    d["is5xx"] = d["status"] >= 500
    d["is4xx"] = (d["status"] >= 400) & (d["status"] < 500)
    g = d.groupby("minute")
    feats = pd.DataFrame({
        "requests": g.size(),
        "err5xx_rate": g["is5xx"].mean(),
        "err4xx_rate": g["is4xx"].mean(),
        "avg_latency": g["response_time"].mean(),
        "p95_latency": g["response_time"].quantile(0.95),
        "unique_ips": g["ip"].nunique(),
    })
    busiest = d.groupby(["minute", "ip"]).size().groupby("minute").max()
    feats["top_ip_share"] = busiest / feats["requests"]
    full_index = pd.date_range(feats.index.min(), feats.index.max(), freq="min")
    feats = feats.reindex(full_index).fillna(0.0)
    feats.index.name = "minute"
    return feats[FEATURES]
