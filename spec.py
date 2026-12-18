"""特征契约（FeatureSpec）与预处理流水线。

设计意图：字段语义只在一处声明，训练、推理、界面、校验全部读同一份声明，
避免"界面能填、模型不认识"或"训练标准化、推理忘了标准化"。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class Feature:
    name: str
    label: str
    kind: str                      # "num" | "cat"
    unit: str = ""
    low: float | None = None
    high: float | None = None
    default: Any = None
    options: dict[str, str] = field(default_factory=dict)

    @property
    def is_numeric(self) -> bool:
        return self.kind == "num"

    @property
    def option_codes(self) -> list[str]:
        return list(self.options.keys())

    def label_of(self, value: Any) -> str:
        if self.is_numeric:
            v = f"{float(value):g}"
            return f"{self.label} {v}{self.unit}" if self.unit else f"{self.label} {v}"
        return self.options.get(str(int(float(value))), str(value))


@dataclass
class FeatureSpec:
    features: list[Feature]
    disease: str = ""

    # ---------- 结构 ----------
    @property
    def names(self) -> list[str]:
        return [f.name for f in self.features]

    @property
    def numeric(self) -> list[str]:
        return [f.name for f in self.features if f.is_numeric]

    @property
    def categorical(self) -> list[str]:
        return [f.name for f in self.features if not f.is_numeric]

    def get(self, name: str) -> Feature:
        for f in self.features:
            if f.name == name:
                return f
        raise KeyError(f"{self.disease} 没有特征 {name!r}")

    # ---------- 记录处理 ----------
    def default_record(self) -> dict[str, Any]:
        return {f.name: f.default for f in self.features}

    def coerce(self, record: dict[str, Any]) -> dict[str, Any]:
        """把界面/CSV 传来的字符串统一成 float，缺字段用默认值补齐。"""
        out: dict[str, Any] = {}
        for f in self.features:
            raw = record.get(f.name, f.default)
            if raw is None or (isinstance(raw, str) and raw.strip() == ""):
                out[f.name] = f.default
                continue
            try:
                out[f.name] = float(raw)
            except (TypeError, ValueError):
                out[f.name] = f.default
        return out

    def validate(self, record: dict[str, Any]) -> list[str]:
        """返回人话告警列表；不阻断预测，只提示越界/未知取值。"""
        msgs: list[str] = []
        rec = self.coerce(record)
        for f in self.features:
            v = rec[f.name]
            if v is None:
                msgs.append(f"{f.label} 缺失，已按训练集中位数/众数填补")
                continue
            if f.is_numeric:
                if f.low is not None and v < f.low:
                    msgs.append(f"{f.label} = {v:g}{f.unit} 低于训练范围下限 {f.low:g}")
                if f.high is not None and v > f.high:
                    msgs.append(f"{f.label} = {v:g}{f.unit} 高于训练范围上限 {f.high:g}")
            else:
                if str(int(v)) not in f.options:
                    msgs.append(f"{f.label} = {v:g} 不是已知取值，按未知类别处理")
        return msgs

    def to_frame(self, record: dict[str, Any]) -> pd.DataFrame:
        rec = self.coerce(record)
        return pd.DataFrame([{n: rec[n] for n in self.names}], columns=self.names)


def build_preprocessor(spec: FeatureSpec, add_indicators: bool = False) -> ColumnTransformer:
    """数值：中位数填补 + 标准化；类别：众数填补 + 独热。

    add_indicators=True 时，SimpleImputer 会为每个有缺失的输入列追加一个
    `missingindicator_<列名>` 的 0/1 列——外部中心 ca/thal 大量缺失时，
    "缺失"本身就是一个有信息的信号，不能被众数悄悄抹掉。
    """
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=add_indicators)),
        ("scale", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent", add_indicator=add_indicators)),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        [("num", num_pipe, spec.numeric), ("cat", cat_pipe, spec.categorical)],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def spec_from_features(rows: list[dict], disease: str = "") -> FeatureSpec:
    """从序列化的特征列表重建 spec（模型包自带的字段声明）。"""
    return spec_from_config({"features": rows}, disease=disease)


def spec_from_config(disease_cfg: dict, disease: str = "") -> FeatureSpec:
    feats: list[Feature] = []
    for raw in disease_cfg["features"]:
        feats.append(Feature(
            name=raw["name"],
            label=raw.get("label", raw["name"]),
            kind=raw.get("kind", "num"),
            unit=raw.get("unit", ""),
            low=raw.get("low"),
            high=raw.get("high"),
            default=raw.get("default"),
            options={str(k): str(v) for k, v in (raw.get("options") or {}).items()},
        ))
    return FeatureSpec(features=feats, disease=disease)
