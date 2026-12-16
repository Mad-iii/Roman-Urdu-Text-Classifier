import json, os
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, classification_report

LABELS = ["negative", "neutral", "positive"]
L2I = {l: i for i, l in enumerate(LABELS)}
I2L = {i: l for l, i in L2I.items()}
K = len(LABELS)


def macro_f1(y_true, y_pred):
    """Macro F1 from a confusion matrix. Same value as sklearn's, but fast enough to bootstrap."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    cm = np.bincount(y_true * K + y_pred, minlength=K * K).reshape(K, K)
    tp = np.diag(cm)
    denom = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    return float(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0).mean())


def bootstrap_ci(y_true, y_pred, n=2000, seed=0, alpha=0.05):
    """Percentile bootstrap interval for macro F1, resampling messages with replacement."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y_true), size=(n, len(y_true)))
    scores = np.array([macro_f1(y_true[i], y_pred[i]) for i in idx])
    return float(np.quantile(scores, alpha / 2)), float(np.quantile(scores, 1 - alpha / 2))


def paired_bootstrap_diff(y_true, pred_a, pred_b, n=2000, seed=0, alpha=0.05):
    """Difference in macro F1 (a minus b) on the same messages, with a bootstrap interval and
    the share of resamples where a beats b. An interval that contains 0 means the gap is not
    distinguishable from sampling noise."""
    y_true, pa, pb = (np.asarray(v) for v in (y_true, pred_a, pred_b))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y_true), size=(n, len(y_true)))
    d = np.array([macro_f1(y_true[i], pa[i]) - macro_f1(y_true[i], pb[i]) for i in idx])
    return {
        "diff": macro_f1(y_true, pa) - macro_f1(y_true, pb),
        "ci95": [float(np.quantile(d, alpha / 2)), float(np.quantile(d, 1 - alpha / 2))],
        "p_a_better": float((d > 0).mean()),
    }


def parse_label(text):
    """Map a model's free-text answer to a label. Takes the label that appears first;
    returns None when no label is present."""
    out = (text or "").strip().lower()
    hits = [(out.find(l), l) for l in LABELS if l in out]
    return min(hits)[1] if hits else None


def per_class(y_true, y_pred):
    rep = classification_report(y_true, y_pred, labels=list(range(K)), target_names=LABELS,
                                output_dict=True, zero_division=0)
    return {l: {k: round(rep[l][k], 4) for k in ("precision", "recall", "f1-score")} | {"support": int(rep[l]["support"])}
            for l in LABELS}


def confusion(y_true, y_pred):
    cm = np.bincount(np.asarray(y_true) * K + np.asarray(y_pred), minlength=K * K).reshape(K, K)
    return {"labels": LABELS, "rows_are_true": cm.tolist()}


def save_predictions(name, y_true, y_pred, index=None):
    """Keep per-message predictions so two approaches can be compared on the same messages later."""
    os.makedirs("results", exist_ok=True)
    df = pd.DataFrame({
        "i": list(range(len(y_true))) if index is None else list(index),
        "y_true": [I2L[int(v)] for v in y_true],
        "y_pred": [I2L[int(v)] for v in y_pred],
    })
    df.to_csv(f"results/{name}_predictions.csv", index=False)


def summarize(name, y_true, y_pred, latencies_ms, cost_per_1k, extra=None):
    lo, hi = bootstrap_ci(y_true, y_pred)
    res = {
        "approach": name,
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "macro_f1_ci95": [round(lo, 4), round(hi, 4)],
        "latency_p50_ms": round(float(np.percentile(latencies_ms, 50)), 1),
        "latency_p95_ms": round(float(np.percentile(latencies_ms, 95)), 1),
        "cost_per_1k_usd": round(float(cost_per_1k), 5),
        "per_class": per_class(y_true, y_pred),
        "confusion": confusion(y_true, y_pred),
    }
    if extra:
        res.update(extra)
    print(json.dumps(res, indent=2))
    print(classification_report(y_true, y_pred, target_names=LABELS, digits=3))
    os.makedirs("results", exist_ok=True)
    with open(f"results/{name}.json", "w") as f:
        json.dump(res, f, indent=2)
    save_predictions(name, list(y_true), list(y_pred))
    return res
