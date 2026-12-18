"""UCI 原始编码 → 训练用编码（Kaggle heart.csv 的重编码约定）。

为什么需要它：
- 训练数据 heart.csv（Kaggle 版）里 cp 是 0–3、slope 是 0–2、thal 是 0–3；
- 外部三中心（UCI processed.*.data）沿用原始编码：cp 1–4、slope 1–3、thal 3/6/7；
- 我们的 OneHotEncoder(handle_unknown="ignore") 遇到未知类别会把整行置 0，
  若不做映射，外部样本的这几列等于白填。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SLOPE_UCI_TO_TRAIN = {1: 2, 2: 1, 3: 0}   # 1 上斜 2 平 3 下斜  →  2 上斜 1 平 0 下斜
THAL_UCI_TO_TRAIN = {3: 1, 6: 2, 7: 3}    # 3 正常 6 固定缺损 7 可逆缺损 → 1 / 2 / 3


def looks_like_uci_codes(df: pd.DataFrame) -> bool:
    """粗判：cp 出现 4 或 thal 出现 6/7，就说明是 UCI 原始编码。"""
    cp_max = float(pd.to_numeric(df.get("cp"), errors="coerce").max()) if "cp" in df else np.nan
    thal_max = float(pd.to_numeric(df.get("thal"), errors="coerce").max()) if "thal" in df else np.nan
    return (cp_max > 3) or (thal_max > 3)


def to_training_codes(df: pd.DataFrame) -> pd.DataFrame:
    """把 UCI 原始编码转成训练编码；缺失保持 NaN，未知值保持原样（会被当未知类别）。"""
    out = df.copy()
    for col in ("cp", "slope", "thal", "ca"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")

    if "cp" in out.columns:
        out["cp"] = out["cp"] - 1.0
    if "slope" in out.columns:
        out["slope"] = out["slope"].map(lambda v: SLOPE_UCI_TO_TRAIN.get(int(v), v) if pd.notna(v) else np.nan)
    if "thal" in out.columns:
        out["thal"] = out["thal"].map(lambda v: THAL_UCI_TO_TRAIN.get(int(v), v) if pd.notna(v) else np.nan)
    return out
