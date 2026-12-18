"""决策层：决策曲线（DCA）、固定特异度/灵敏度工作点、成本敏感阈值。

AUC / Recall 只是统计量；临床上要回答的是"用这个阈值做决策，净获益是多少"。
- net_benefit = TP/n − FP/n × [p_t / (1 − p_t)]
- 成本敏感阈值：min cost = cost_FN·FN + cost_FP·FP
- 固定特异度口径：Spec≥0.90 时灵敏度是多少（跨中心比 Recall 更公平）
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_curve


def net_benefit(y_true, prob, threshold: float) -> float:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(prob, dtype=float)
    n = len(y)
    if n == 0:
        return 0.0
    pred = p >= threshold
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    return tp / n - fp / n * (threshold / (1 - threshold))


def dca(y_true, prob, thresholds) -> list[dict]:
    """每个阈值下：模型的净获益 vs 全治（treat all） vs 全不治（0）。"""
    y = np.asarray(y_true).astype(int)
    prev = float(y.mean())
    out = []
    for t in thresholds:
        out.append({
            "threshold": round(float(t), 3),
            "net_benefit": round(float(net_benefit(y, prob, t)), 4),
            "treat_all": round(prev - (1 - prev) * t / (1 - t), 4),
            "treat_none": 0.0,
        })
    return out


def _roc(y_true, prob):
    fpr, tpr, thr = roc_curve(np.asarray(y_true).astype(int), np.asarray(prob, dtype=float))
    return fpr, tpr, thr


def sens_at_specificity(y_true, prob, min_spec: float = 0.90) -> float | None:
    """特异度 ≥ min_spec 的前提下能达到的最高灵敏度。"""
    fpr, tpr, _ = _roc(y_true, prob)
    ok = np.where(1 - fpr >= min_spec - 1e-12)[0]
    return round(float(tpr[ok].max()), 4) if len(ok) else None


def spec_at_sensitivity(y_true, prob, min_sens: float = 0.90) -> float | None:
    """灵敏度 ≥ min_sens 的前提下能达到的最高特异度。"""
    fpr, tpr, _ = _roc(y_true, prob)
    ok = np.where(tpr >= min_sens - 1e-12)[0]
    return round(float(1 - fpr[ok].min()), 4) if len(ok) else None


def cost_optimal_threshold(y_true, prob, cost_fn: float = 5.0, cost_fp: float = 1.0) -> tuple[float, float]:
    """枚举候选阈值，取 cost = cost_fn·FN + cost_fp·FP 最小的点。返回 (阈值, 最小成本)。"""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(prob, dtype=float)
    cand = np.unique(np.round(p, 6))
    pred = p[None, :] >= cand[:, None]          # (阈值数, 样本数)
    fn = ((pred == 0) & (y[None, :] == 1)).sum(axis=1)
    fp = ((pred == 1) & (y[None, :] == 0)).sum(axis=1)
    cost = cost_fn * fn + cost_fp * fp
    i = int(np.argmin(cost))
    return float(cand[i]), float(cost[i])
