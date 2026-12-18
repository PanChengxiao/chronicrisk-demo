"""外部验证数据：UCI Heart Disease 的另外三个中心（Cleveland 之外）。

- Hungarian  294 例  data/external/hungarian.data
- Switzerland 123 例 data/external/switzerland.data
- Long Beach VA 200 例 data/external/va.data

三个文件都是无表头、空格分隔、`?` 表示缺失，列序同 Cleveland 的 14 列。
注意：它们用 UCI 原始类别编码，必须经过 `codes.to_training_codes()` 才能喂给模型。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT
from .adapters import HEART_COLUMNS, Dataset
from .codes import to_training_codes

EXTERNAL_DIR = PROJECT_ROOT / "data" / "external"
EXTERNAL_CENTERS = {
    "hungarian": "Hungarian",
    "switzerland": "Switzerland",
    "va": "Long Beach VA",
}

# ---- 糖尿病外部集：Type-2 Diabetes Dataset Bangladesh（Mendeley 10.17632/rn9m3zb7nt.2）----
BANGLADESH_DIR = EXTERNAL_DIR / "diabetes_bangladesh"
_BANGLADESH_MAP = {
    "pregnancies": "No. of Pregnancy",
    "glucose": "Glucose",
    "bloodpressure": "BP(Diastolic)",       # Pima 的 BloodPressure 是舒张压
    "skinthickness": "Skin Thickness(mm)",
    "insulin": "Insulin",
    "bmi": "BMI",
    "diabetespedigree": "DiabetesPedigreeFunction",
    "age": "Age",
}


def load_diabetes_bangladesh(spec, variant: str = "raw"):
    """孟加拉 T2D 外部集（1065 例，阳性 840）。

    variant:
      raw            — 原值（报告用的口径）
      units          — SkinThickness ÷10（原值中位 304.8 mm 明显是 ×10 的单位错）
      units_ins      — 再令 Insulin=0 → NaN（数据文章：324 有测、741 无测）
      units_ins_log  — 再把 DiabetesPedigreeFunction 取 log1p（它是 0–8 的等级分，不是 Pima 的连续函数）
    """
    path = BANGLADESH_DIR / "Diabetes_type.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    y = df["Type-2 Diabetic"].astype(int)
    X = pd.DataFrame({k: df[v].astype(float) for k, v in _BANGLADESH_MAP.items()}, columns=spec.names)
    if variant in ("units", "units_ins", "units_ins_log"):
        X["skinthickness"] = X["skinthickness"] / 10.0
    if variant in ("units_ins", "units_ins_log"):
        X["insulin"] = X["insulin"].mask(X["insulin"] == 0)
    if variant == "units_ins_log":
        X["diabetespedigree"] = np.log1p(X["diabetespedigree"])
    return Dataset(X=X, y=y, name="bangladesh", source_file=str(path), n_rows=len(df),
                   n_pos=int(y.sum()),
                   notes=[f"孟加拉 T2D 外部集；variant={variant}"])


def load_external(name: str, spec, harmonize: bool = True) -> Dataset:
    """读一个外部中心 → (X, y, n)。harmonize=False 时保留 UCI 原始编码（用于对比）。"""
    path: Path = EXTERNAL_DIR / f"{name}.data"
    if not path.exists():
        raise FileNotFoundError(
            f"找不到 {path}。外部三中心数据可从 "
            "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/ 下载 "
            "processed.hungarian.data / processed.switzerland.data / processed.va.data"
        )
    df = pd.read_csv(path, header=None, names=HEART_COLUMNS[:-1] + ["num"], na_values="?")
    df = df.apply(pd.to_numeric, errors="coerce").dropna(subset=["num"])
    y = (df["num"] > 0).astype(int)
    if harmonize:
        df = to_training_codes(df)
    X = df[spec.names].astype("float64")
    return Dataset(X=X, y=y, name=name, source_file=str(path), n_rows=len(df),
                   n_pos=int(y.sum()),
                   notes=[f"外部中心 {EXTERNAL_CENTERS.get(name, name)}；"
                          + ("编码已对齐训练集" if harmonize else "UCI 原始编码（未对齐）")])
