"""R1：概率校准 + 患病率先验校正。

- ProbabilityCalibrator：在验证集上拟合的 1 维校准器（sigmoid=Platt / isotonic）。
  树的投票比例、加了 class_weight 的逻辑回归，都不是"绝对风险"，这一步把分数拉回概率。
- prior_adjust：已知目标人群患病率时，按 Bayes 公式平移 log-odds。
  只在"患病率变了"时成立；病例构成变了还需要重新校准或重新训练。
"""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

EPS = 1e-6


def _clip(p):
    return np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)


class ProbabilityCalibrator:
    """拟合在 (raw_prob, y) 上的单调校准映射。"""

    def __init__(self, method: str = "sigmoid"):
        self.method = (method or "none").lower()
        self.model = None

    def fit(self, prob, y):
        p = _clip(prob)
        y = np.asarray(y).astype(int)
        if self.method in ("none", "identity", ""):
            self.model = None
            return self
        if self.method == "isotonic":
            self.model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)
            return self
        if self.method in ("sigmoid", "platt"):
            z = np.log(p / (1 - p)).reshape(-1, 1)
            self.model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000).fit(z, y)
            return self
        raise ValueError(f"未知校准方法 {self.method!r}")

    def transform(self, prob):
        p = _clip(prob)
        if self.model is None:
            return p
        if self.method == "isotonic":
            return np.asarray(self.model.predict(p), dtype=float)
        z = np.log(p / (1 - p)).reshape(-1, 1)
        return self.model.predict_proba(z)[:, 1]

    def describe(self) -> dict:
        d = {"method": self.method}
        if self.model is not None and self.method != "isotonic":
            d["coef"] = round(float(self.model.coef_[0][0]), 4)
            d["intercept"] = round(float(self.model.intercept_[0]), 4)
        return d


def prior_adjust(prob, source_rate: float, target_rate: float):
    """按患病率把概率的 log-odds 平移（Bayes 先验校正）。"""
    p = _clip(prob)
    d = np.log((target_rate / (1 - target_rate)) / (source_rate / (1 - source_rate)))
    z = np.log(p / (1 - p)) + d
    return 1.0 / (1.0 + np.exp(-z))


def estimate_prior_em(prob, source_rate: float, max_iter: int = 2000, tol: float = 1e-9):
    """无标签目标域的患病率估计（Saerens–Latinne–Decaestecker EM, 2002）。

    只需要目标域的预测概率 p（不需要标签）。假设 P(x|y) 不变（纯 label shift）：
      w_i = p_i·(π/π0) / [ p_i·(π/π0) + (1−p_i)·((1−π)/(1−π0)) ]
      π ← mean(w_i)
    返回 (估计的先验 π_hat, 校正后的概率 w)。
    """
    p = _clip(prob)
    pi = float(source_rate)
    w = p
    for _ in range(max_iter):
        a = p * (pi / source_rate)
        b = (1 - p) * ((1 - pi) / (1 - source_rate))
        w = a / (a + b)
        new = float(np.mean(w))
        if abs(new - pi) < tol:
            pi = new
            break
        pi = new
    return float(pi), w
