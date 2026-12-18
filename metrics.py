"""评估指标工具：分类指标（含校准指标）。

AUC / Recall 这些看排序；Brier / ECE 看概率可不可信——外部验证报告缺的正是后者。
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score,
                             average_precision_score)


def brier(y_true, prob) -> float:
    return round(float(brier_score_loss(np.asarray(y_true).astype(int), np.asarray(prob, dtype=float))), 4)


def ece(y_true, prob, n_bins: int = 10) -> float:
    """Expected Calibration Error：分箱后 |平均预测概率 − 实际阳性率| 的加权平均。"""
    y = np.asarray(y_true).astype(float)
    p = np.asarray(prob, dtype=float)
    if len(p) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p < hi if i < n_bins - 1 else p <= hi)
        if mask.sum() == 0:
            continue
        out += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return round(float(out), 4)


def reliability_bins(y_true, prob, n_bins: int = 10) -> list[dict]:
    y = np.asarray(y_true).astype(float)
    p = np.asarray(prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p < hi if i < n_bins - 1 else p <= hi)
        if mask.sum() == 0:
            continue
        rows.append({"lo": round(float(lo), 2), "hi": round(float(hi), 2), "n": int(mask.sum()),
                     "mean_pred": round(float(p[mask].mean()), 4),
                     "frac_pos": round(float(y[mask].mean()), 4)})
    return rows


def classification_metrics(y_true, prob, threshold: float) -> dict:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(prob, dtype=float)
    pred = (p >= threshold).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    return {
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "threshold": round(float(threshold), 4),
        "n": int(len(y)),
        "n_pos": int(y.sum()),
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "missed_cases": fn,
        "brier": brier(y, p),
        "ece": ece(y, p),
    }
