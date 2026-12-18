"""数据层：两个公开数据集的适配器，输出统一的 (X, y)。

统一约定：
- X 的列名 = FeatureSpec 里的特征名，类型为 float（类别型也存编码后的数字）
- y 为 0/1 整数，1 = 阳性（患病）
- 缺失一律用 NaN 表示；"0 其实是缺失"的坑在适配器里处理，不带到特征层
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from ..features.spec import FeatureSpec

# Pima 数据集中用 0 表示"没测"的列（原始论文的数据缺陷）
PIMA_ZERO_AS_MISSING = ["glucose", "bloodpressure", "skinthickness", "insulin", "bmi"]
PIMA_COLUMNS = ["pregnancies", "glucose", "bloodpressure", "skinthickness",
                "insulin", "bmi", "diabetespedigree", "age", "outcome"]

HEART_COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
                 "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"]

# 这三个指标越大越像有病：用来判定标签方向，而不是靠猜数据集版本
HEART_DISEASE_MARKERS = ["oldpeak", "ca", "exang"]


def _label_is_inverted(df: pd.DataFrame, target: str) -> bool:
    """class 1 在多数"疾病标志物"上反而更低 → 标签方向反了。"""
    if df[target].nunique() != 2:
        return False
    pos = df[df[target] == 1][HEART_DISEASE_MARKERS].astype(float).mean()
    neg = df[df[target] == 0][HEART_DISEASE_MARKERS].astype(float).mean()
    return bool((pos < neg).sum() >= 2)


@dataclass
class Dataset:
    X: pd.DataFrame
    y: pd.Series
    name: str
    source_file: str
    n_rows: int = 0
    n_pos: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def positive_rate(self) -> float:
        return float(self.y.mean()) if len(self.y) else 0.0


def _read(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"找不到数据文件 {p}。先运行 `python scripts/fetch_data.py`，或把 CSV 放到 data/raw/。"
        )
    return pd.read_csv(p)


def load_heart(path: str, spec: FeatureSpec, target: str = "target") -> Dataset:
    df = _read(path)
    df.columns = [c.strip().lower() for c in df.columns]
    # 兼容 UCI 原始文件（无表头、14 列、? 表示缺失）
    if not set(HEART_COLUMNS).issubset(df.columns):
        raw = pd.read_csv(path, header=None, na_values="?")
        if raw.shape[1] != 14:
            raise ValueError(f"{path} 不是可识别的心脏病数据（列数 {raw.shape[1]}）")
        raw.columns = HEART_COLUMNS
        df = raw

    notes = []
    if df[target].max() > 1:
        # 原始 UCI 标签是 0-4（血管狭窄程度），这里合并为二分类
        df[target] = (df[target] > 0).astype(int)
        notes.append("原始标签 0-4 已合并为 0/1（>0 记为阳性）")

    df = df.dropna(subset=[target])
    if _label_is_inverted(df, target):
        # Kaggle 版 heart.csv 的标注是反的：1 = 无病。必须翻转，否则界面输出的
        # "风险概率"实际是"健康概率"，而且 Recall/Precision 会算在健康人头上。
        df[target] = 1 - df[target].astype(int)
        notes.append("检测到标注方向为 1=无病（Kaggle heart.csv 惯例），已翻转，统一为 1=患病")

    n_before = len(df)
    df = df.drop_duplicates()
    if len(df) < n_before:
        notes.append(f"去掉 {n_before - len(df)} 行完全重复的记录")

    y = df[target].astype(int)
    X = df[spec.names].astype(float)
    return Dataset(X=X, y=y, name="heart", source_file=str(path),
                   n_rows=len(df), n_pos=int(y.sum()), notes=notes)


def load_pima(path: str, spec: FeatureSpec, target: str = "outcome") -> Dataset:
    df = _read(path)
    df.columns = [c.strip().lower() for c in df.columns]
    if not set(PIMA_COLUMNS).issubset(df.columns):
        raw = pd.read_csv(path, header=None)
        if raw.shape[1] != 9:
            raise ValueError(f"{path} 不是可识别的 Pima 数据（列数 {raw.shape[1]}）")
        raw.columns = PIMA_COLUMNS
        df = raw

    notes = [f"{', '.join(PIMA_ZERO_AS_MISSING)} 中的 0 按缺失处理"]
    df = df.dropna(subset=[target])
    for col in PIMA_ZERO_AS_MISSING:
        if col in df.columns:
            # 0 视为缺失；用 mask 得到真正的 NaN（float dtype），避免 object 列
            df[col] = df[col].astype("float64").mask(df[col] == 0)

    y = df[target].astype(int)
    X = df[spec.names].astype("float64")
    return Dataset(X=X, y=y, name="pima", source_file=str(path),
                   n_rows=len(df), n_pos=int(y.sum()), notes=notes)


ADAPTERS = {"heart": load_heart, "pima": load_pima}


def load_dataset(disease_cfg: dict, spec: FeatureSpec) -> Dataset:
    kind = disease_cfg["dataset_kind"]
    if kind not in ADAPTERS:
        raise KeyError(f"未知数据集类型 {kind!r}，可选 {list(ADAPTERS)}")
    ds = ADAPTERS[kind](disease_cfg["dataset"], spec, disease_cfg["target"])
    missing = [c for c in spec.names if c not in ds.X.columns]
    if missing:
        raise ValueError(f"{kind} 数据缺少特征列：{missing}")
    return ds


def quality_report(ds: Dataset, spec: FeatureSpec) -> pd.DataFrame:
    """逐列体检：缺失率、越界值个数、取值分布，用于写进报告的数据质量小节。"""
    rows: list[dict[str, Any]] = []
    for f in spec.features:
        col = ds.X[f.name]
        n_missing = int(col.isna().sum())
        n_out = 0
        if f.is_numeric:
            if f.low is not None:
                n_out += int((col < f.low).sum())
            if f.high is not None:
                n_out += int((col > f.high).sum())
        rows.append({
            "特征": f.label,
            "列名": f.name,
            "类型": "数值" if f.is_numeric else "类别",
            "单位": f.unit,
            "缺失数": n_missing,
            "缺失率": round(n_missing / max(len(col), 1), 4),
            "越界数": n_out,
            "最小值": None if f.is_numeric is False else float(col.min()),
            "最大值": None if f.is_numeric is False else float(col.max()),
        })
    rep = pd.DataFrame(rows)
    rep.attrs["n_rows"] = ds.n_rows
    rep.attrs["n_pos"] = ds.n_pos
    return rep


def describe_dataset(ds: Dataset) -> dict[str, Any]:
    return {
        "name": ds.name,
        "file": ds.source_file,
        "n_rows": ds.n_rows,
        "n_pos": ds.n_pos,
        "positive_rate": round(ds.positive_rate, 4),
        "notes": ds.notes,
    }
