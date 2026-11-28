"""Streamlit dashboard: pick a log, see traffic/error/latency charts and detected incidents.

    streamlit run dashboard.py
"""
import os
import tempfile

import pandas as pd
import streamlit as st

from alerts import build_alert, group_incidents
from detector import DETECTORS
from features import build_features
from logparse import load_log

st.set_page_config(page_title="Log Anomaly Monitor", layout="wide")
st.title("Log Anomaly Monitor")
st.caption("Learns what a normal day looks like, then flags unusual minutes and explains what to check.")

DEMO_DIR = "demo_output"
use_demo = os.path.exists(f"{DEMO_DIR}/train.log") and st.sidebar.checkbox("Use demo data", value=True)


def save_upload(upload):
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".log")
    tmp.write(upload.getvalue())
    tmp.close()
    return tmp.name


if use_demo:
    train_path, test_path = f"{DEMO_DIR}/train.log", f"{DEMO_DIR}/test.log"
else:
    train_up = st.sidebar.file_uploader("Normal-day training log", type=["log", "txt"])
    test_up = st.sidebar.file_uploader("Log to check", type=["log", "txt"])
    if not (train_up and test_up):
        st.info("Upload a normal-day log and a log to check, or run `python pipeline.py demo` to create demo data.")
        st.stop()
    train_path, test_path = save_upload(train_up), save_upload(test_up)

choice = st.sidebar.selectbox("Detector", list(DETECTORS), index=2, format_func=lambda k: DETECTORS[k].name)
rate = st.sidebar.select_slider("False-alarm budget (share of normal minutes)", [0.001, 0.005, 0.01, 0.02], value=0.005)


@st.cache_data(show_spinner="Training and detecting...")
def analyse(train_path, test_path, choice, rate):
    train_f = build_features(load_log(train_path)[0])
    test_df, _ = load_log(test_path)
    test_f = build_features(test_df)
    det = DETECTORS[choice](false_alarm_rate=rate).fit(train_f)
    flags = det.predict(test_f)
    alerts = [build_alert(s, e, test_f, det, test_df) for s, e in group_incidents(flags)]
    return test_f, flags, alerts


feats, flags, alerts = analyse(train_path, test_path, choice, rate)
c1, c2, c3 = st.columns(3)
c1.metric("Minutes analysed", len(feats))
c2.metric("Minutes flagged", int(flags.sum()))
c3.metric("Incidents", len(alerts))

for title, col in [("Requests per minute", "requests"), ("Server error rate (5xx)", "err5xx_rate"),
                   ("95th percentile latency (s)", "p95_latency"), ("Share of traffic from busiest client", "top_ip_share")]:
    chart = pd.DataFrame({title: feats[col], "flagged": feats[col].where(flags)})
    st.subheader(title)
    st.line_chart(chart, color=["#4c78a8", "#e45756"])

st.subheader("Incidents and what to check first")
if not alerts:
    st.success("No anomalies found.")
for a in alerts:
    with st.expander(f"{a['severity'].upper()}: {a['start']} to {a['end']} ({a['duration_min']} min)"):
        st.write("Main signals: " + ", ".join(f"{s['feature']} ({s['avg_zscore']} std dev from normal)" for s in a["top_signals"]))
        if a["top_failing_endpoint"]:
            st.write(f"Most failing endpoint: `{a['top_failing_endpoint']}`")
        st.write(f"Busiest client: `{a['busiest_client']}`")
        for step in a["next_steps"]:
            st.write("- " + step)
