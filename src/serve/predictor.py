"""推理层：Predictor 是界面与模型的唯一入口。

界面不允许直接 import sklearn，也不允许自己算概率——所有算法动作都在这里。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ..config import disease_keys, load_config
from ..features.spec import FeatureSpec, spec_from_features
from ..models.calibrate import prior_adjust
from ..models.explain import occlusion_contributions

LEVELS = [(0.33, "低"), (0.66, "中"), (1.01, "高")]


def risk_level(prob: float) -> str:
    for cut, name in LEVELS:
        if prob < cut:
            return name
    return "高"


def positive_prob(bundle: dict, frame: pd.DataFrame) -> np.ndarray:
    """raw 概率 → 校准器 → 校准后概率。所有推理路径都走这里。"""
    raw = bundle["model"].predict_proba(bundle["preprocess"].transform(frame))[:, 1]
    cal = bundle.get("calibrator")
    return cal.transform(raw) if cal is not None else raw


class Predictor:
    def __init__(self, cfg: dict | None = None, model_dir: str | Path | None = None):
        self.cfg = cfg or load_config()
        self.model_dir = Path(model_dir or (Path(self.cfg["output_dir"]) / "models"))
        self.bundles: dict[str, dict] = {}
        self._specs: dict[str, FeatureSpec] = {}
        self.reload()

    # ------------------------------------------------------------ 载入
    @classmethod
    def from_bundles(cls, cfg: dict, bundles: dict[str, dict]) -> "Predictor":
        """不读磁盘，直接用内存里的 bundle 构造（Streamlit Cloud 首次访问训练用）。"""
        obj = cls.__new__(cls)
        obj.cfg = cfg
        obj.model_dir = None
        obj.bundles = dict(bundles)
        obj._specs = {k: spec_from_features(b["spec"], k) for k, b in obj.bundles.items()}
        return obj

    def reload(self) -> None:
        self.bundles.clear()
        self._specs.clear()
        for key in disease_keys(self.cfg):
            path = self.model_dir / f"{key}.joblib"
            if not path.exists():
                continue
            bundle = joblib.load(path)
            self.bundles[key] = bundle
            self._specs[key] = spec_from_features(bundle["spec"], key)

    def spec(self, key: str) -> FeatureSpec:
        if key not in self._specs:
            raise KeyError(f"病种 {key!r} 没有已训练的模型，先运行 python -m src.models.train")
        return self._specs[key]

    def available(self) -> list[dict]:
        return [
            {"key": k, "label": b["label"], "model": b["selected_model"],
             "threshold": b["threshold"], "trained_at": b["trained_at"]}
            for k, b in self.bundles.items()
        ]

    def model_card(self, key: str) -> dict:
        b = self.bundles[key]
        t = b["metrics"]["test"]
        return {
            "病种": b["label"],
            "主模型": b["selected_model"],
            "阈值": round(b["threshold"], 3),
            "阈值取法": b["threshold_note"],
            "测试集 AUC": t["roc_auc"],
            "测试集 Recall": t["recall"],
            "测试集 Precision": t["precision"],
            "测试集 F1": t["f1"],
            "测试集 Brier": t.get("brier"),
            "测试集 ECE": t.get("ece"),
            "概率校准": (b.get("calibrator").method if b.get("calibrator") is not None else "none"),
            "样本量": t["n"],
            "阳性数": t["n_pos"],
            "漏诊": t["missed_cases"],
            "训练时间": b["trained_at"],
            "数据来源": b["dataset"]["file"],
            "输入字段": len(b["spec"]),
            "版本": b["version"],
        }

    # ------------------------------------------------------------ 预测
    def predict(self, key: str, record: dict[str, Any], top_k: int = 5,
                target_prevalence: float | None = None) -> dict:
        """target_prevalence（可选）：按目标人群患病率做先验校正（Bayes）。

        bundle 里的阈值是在训练集患病率下、校准后概率上定的；如果部署人群患病率已知且不同，
        传入它即可把 log-odds 平移后再与同一个阈值比较。
        """
        b = self.bundles[key]
        spec = self.spec(key)
        row = spec.to_frame(record)
        warnings = spec.validate(record)
        prob = float(positive_prob(b, row)[0])
        if target_prevalence is not None:
            src = b["dataset"]["n_pos"] / b["dataset"]["n_rows"]
            prob = float(prior_adjust(np.array([prob]), src, float(target_prevalence))[0])

        baseline = pd.DataFrame([b["baselines"]], columns=spec.names)

        def _p(frame: pd.DataFrame) -> Any:
            return positive_prob(b, frame)

        factors = occlusion_contributions(_p, row, baseline, spec, top_k=top_k)
        return {
            "disease": key,
            "label": b["label"],
            "prob": round(prob, 4),
            "percent": f"{prob * 100:.1f}%",
            "threshold": round(float(b["threshold"]), 3),
            "positive": bool(prob >= b["threshold"]),
            "level": risk_level(prob),
            "top_factors": factors,
            "warnings": warnings,
            "model": b["selected_model"],
            "record": row.iloc[0].to_dict(),
        }

    def predict_all(self, record: dict[str, Any], top_k: int = 3) -> dict[str, dict]:
        return {k: self.predict(k, record, top_k=top_k) for k in self.bundles}

    def predict_frame(self, key: str, df: pd.DataFrame) -> pd.DataFrame:
        """批量预测：一次 transform 全部样本，比逐行调用快得多。"""
        b = self.bundles[key]
        spec = self.spec(key)
        missing = [c for c in spec.names if c not in df.columns]
        if missing:
            raise ValueError(f"CSV 缺少字段：{missing}")
        frame = df[spec.names].apply(pd.to_numeric, errors="coerce")
        prob = positive_prob(b, frame)
        out = df.copy()
        out["风险概率"] = prob.round(4)
        out["是否阳性"] = prob >= float(b["threshold"])
        out["风险分级"] = [risk_level(float(p)) for p in prob]
        return out


_default: Predictor | None = None


def get_predictor() -> Predictor:
    """进程内复用，避免 Streamlit 每次交互都重新载模型。"""
    global _default
    if _default is None:
        _default = Predictor()
    return _default
