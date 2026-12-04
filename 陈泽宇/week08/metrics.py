"""Positive-label threshold calibration and pair-level metrics."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)


def select_threshold(labels, scores):
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    p, r = precision[:-1], recall[:-1]
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    # Choose the higher threshold on a tie.
    return float(thresholds[np.flatnonzero(np.isclose(f1, f1.max(), atol=1e-12, rtol=0))[-1]])


def score_metrics(labels, scores, threshold):
    pred = np.asarray(scores) >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel().tolist()
    return {
        "rows": len(labels), "positives": int(np.sum(labels)), "threshold": float(threshold),
        "accuracy": accuracy_score(labels, pred),
        "positive_f1": f1_score(labels, pred, pos_label=1, zero_division=0),
        "weighted_f1": f1_score(labels, pred, average="weighted", zero_division=0),
        "precision": precision_score(labels, pred, pos_label=1, zero_division=0),
        "recall": recall_score(labels, pred, pos_label=1, zero_division=0),
        "average_precision": average_precision_score(labels, scores),
        "roc_auc": roc_auc_score(labels, scores),
        "confusion": dict(tn=tn, fp=fp, fn=fn, tp=tp),
    }


def paired_bootstrap(labels, score_a, threshold_a, score_b, threshold_b, count=1000):
    """Percentile interval for F1(b) − F1(a) on the same resampled pairs."""
    labels = np.asarray(labels).astype(bool)
    a, b = np.asarray(score_a) >= threshold_a, np.asarray(score_b) >= threshold_b
    rng = np.random.default_rng(42)
    diffs = []
    for _ in range(count):
        ids = rng.integers(0, len(labels), len(labels))
        y, pa, pb = labels[ids], a[ids], b[ids]
        fa = 2 * (y & pa).sum() / max(1, int(y.sum() + pa.sum()))
        fb = 2 * (y & pb).sum() / max(1, int(y.sum() + pb.sum()))
        diffs.append(fb - fa)
    return {"resamples": count, "seed": 42, "interval_95": np.quantile(diffs, [.025, .975]).tolist()}
