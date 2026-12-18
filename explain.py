"""可解释性：全局重要性（三通道）+ 单样本贡献（模型无关遮挡法）。

两条原则：
1. 全局重要性只做"排序 + 相对大小"，不给因果解释；
2. 单样本解释一律回到**原始字段**上说话（"血压高 12 个单位使风险 +3.1 个点"），
   而不是"标准化后的第 7 维特征"。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..features.spec import FeatureSpec


def expanded_names(preprocessor, spec: FeatureSpec) -> list[str]:
    """预处理后实际进入模型的特征名（数值名 + 独热展开名）。"""
    try:
        return [str(n) for n in preprocessor.get_feature_names_out()]
    except Exception:
        return list(spec.names)


def map_to_original(name: str, spec: FeatureSpec) -> str:
    """把 'cp_2' 这类独热列、'missingindicator_ca' 这类缺失指示列映射回原始字段。"""
    if name in spec.names:
        return name
    if name.startswith("missingindicator_"):
        base = name[len("missingindicator_"):]
        return base if base in spec.names else name
    for cat in spec.categorical:
        if name.startswith(cat + "_"):
            return cat
    return name


def global_importance(clf, names_out: list[str], spec: FeatureSpec) -> pd.DataFrame:
    """逻辑回归用系数绝对值，树模型用不纯度/增益重要性，聚合回原始字段。"""
    if hasattr(clf, "coef_"):
        raw = np.abs(np.ravel(clf.coef_))
        channel = "系数绝对值"
    elif hasattr(clf, "feature_importances_"):
        raw = np.ravel(clf.feature_importances_)
        channel = "不纯度/增益"
    else:
        raise TypeError(f"{type(clf).__name__} 不支持重要性解析")

    if len(raw) != len(names_out):
        names_out = [f"f{i}" for i in range(len(raw))]

    agg: dict[str, float] = {n: 0.0 for n in spec.names}
    for name, val in zip(names_out, raw):
        mapped = map_to_original(name, spec)
        if mapped in agg:                       # 只汇总回原始字段，未知列跳过
            agg[mapped] += float(val)

    total = sum(agg.values()) or 1.0
    rows = [
        {
            "feature": spec.get(k).name,
            "label": spec.get(k).label,
            "importance": v,
            "share": v / total,
        }
        for k, v in agg.items()
    ]
    df = pd.DataFrame(rows).sort_values("importance", ascending=False).reset_index(drop=True)
    df.attrs["channel"] = channel
    return df


def occlusion_contributions(predict_fn, record: pd.DataFrame, baseline: pd.DataFrame,
                            spec: FeatureSpec, top_k: int = 5) -> list[dict]:
    """单样本解释：逐个字段替换成人群基线，看概率掉多少。

    predict_fn: 接收原始特征 DataFrame，返回正类概率数组。
    结果为正 = 该字段把风险推高了。
    """
    base_p = float(predict_fn(record)[0])
    rows = []
    for f in spec.features:
        probe = record.copy()
        probe[f.name] = baseline[f.name].iloc[0]
        p = float(predict_fn(probe)[0])
        rows.append({
            "feature": f.name,
            "label": f.label,
            "value": float(record[f.name].iloc[0]),
            "delta": base_p - p,
        })
    rows.sort(key=lambda r: abs(r["delta"]), reverse=True)
    out = rows[:top_k]
    for r in out:
        r["direction"] = "↑ 风险" if r["delta"] > 0 else "↓ 风险"
    return out


def baseline_record(X_train: pd.DataFrame, spec: FeatureSpec) -> pd.DataFrame:
    """人群基线：数值取中位数，类别取众数。"""
    row = {}
    for f in spec.features:
        col = X_train[f.name].dropna()
        if f.is_numeric:
            row[f.name] = float(col.median()) if len(col) else (f.default or 0)
        else:
            row[f.name] = float(col.mode().iloc[0]) if len(col) else float(f.default or 0)
    return pd.DataFrame([row], columns=spec.names)


def shap_or_none():
    """有 shap 就返回模块，没有就返回 None（本项目的标准路径是遮挡法）。"""
    try:
        import shap  # noqa: F401
        return shap
    except Exception:
        return None
