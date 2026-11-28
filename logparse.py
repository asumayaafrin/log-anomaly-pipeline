"""Parse Nginx/Apache-style access log lines into a pandas DataFrame."""
import re
from datetime import datetime

import pandas as pd

LOG_PATTERN = re.compile(
    r'^(?P<ip>\S+) \S+ \S+ \[(?P<ts>[^\]]+)\] '
    r'"(?P<method>[A-Z]+) (?P<path>\S+) (?P<proto>[^"]+)" '
    r'(?P<status>\d{3}) (?P<bytes>\d+|-)(?: (?P<rt>\d+(?:\.\d+)?))?\s*$'
)
TS_FORMAT = "%d/%b/%Y:%H:%M:%S %z"
COLUMNS = ["ts", "ip", "method", "path", "status", "bytes", "response_time"]


def parse_line(line):
    """Return a dict for one log line, or None if the line is malformed.

    The timestamp is kept in the log's own local time (timezone dropped) so
    that per-minute buckets line up with what the operator sees in the logs.
    """
    m = LOG_PATTERN.match(line.strip())
    if not m:
        return None
    try:
        ts = datetime.strptime(m.group("ts"), TS_FORMAT).replace(tzinfo=None)
    except ValueError:
        return None
    return {
        "ts": ts,
        "ip": m.group("ip"),
        "method": m.group("method"),
        "path": m.group("path").split("?")[0],
        "status": int(m.group("status")),
        "bytes": 0 if m.group("bytes") == "-" else int(m.group("bytes")),
        "response_time": float(m.group("rt")) if m.group("rt") else float("nan"),
    }


def load_log(path):
    """Read a log file into a DataFrame. Returns (dataframe, skipped_line_count)."""
    rows, skipped = [], 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            rec = parse_line(line)
            if rec is None:
                skipped += 1
            else:
                rows.append(rec)
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["ts"] = pd.to_datetime(df["ts"])
    return df, skipped
