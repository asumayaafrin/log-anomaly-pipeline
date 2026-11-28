"""Measure how well a detector finds known incidents."""
import pandas as pd


def labels_to_series(labels, index):
    """Boolean Series over `index`: True for minutes inside a labelled incident."""
    truth = pd.Series(False, index=index)
    for item in labels:
        start, end = pd.Timestamp(item["start"]), pd.Timestamp(item["end"])
        truth[(truth.index >= start) & (truth.index <= end)] = True
    return truth


def minute_metrics(truth, pred):
    tp = int((truth & pred).sum())
    fp = int((~truth & pred).sum())
    fn = int((truth & ~pred).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def incident_metrics(incidents, labels):
    """Incident-level view: which real incidents were caught, how fast, and false alerts."""
    caught, delays = 0, []
    details = []
    for item in labels:
        start, end = pd.Timestamp(item["start"]), pd.Timestamp(item["end"])
        hits = [i for i in incidents if i[0] <= end and i[1] >= start]
        if hits:
            caught += 1
            delay = max(0, int((min(h[0] for h in hits) - start) / pd.Timedelta(minutes=1)))
            delays.append(delay)
            details.append((item["type"], True, delay))
        else:
            details.append((item["type"], False, None))
    false_alerts = sum(
        1 for i in incidents
        if not any(i[0] <= pd.Timestamp(l["end"]) and i[1] >= pd.Timestamp(l["start"]) for l in labels)
    )
    return {
        "caught": caught,
        "total": len(labels),
        "false_alerts": false_alerts,
        "avg_delay_min": (sum(delays) / len(delays)) if delays else None,
        "details": details,
    }
