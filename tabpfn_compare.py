"""R3：TabPFN 候选对比（可选依赖，本机装了 torch 2.6 + tabpfn 10.5.0）。

用法：python scripts/tabpfn_compare.py
- 内部：与 train.py 同一划分（train+val 合并 = 80%，test 20%，seed 42）
- 外部：编码对齐后的三个中心
- 模型：TabPFN 默认配置（CPU），阈值取内部验证集上的 recall_first（与主流程同策略）
输出：outputs/reports/tabpfn_compare.json / .md
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")   # 国内网络访问 HuggingFace 镜像
# tabpfn 10.x 默认 v3.5 权重在 HF 上是 gated（要登录接受条款）；v2 权重不需要 gate，
# 且 303 行的小数据上 v2（Nature 2025）足够。若装了其它版本可用环境变量覆盖。
os.environ.setdefault("TABPFN_MODEL_VERSION", "v2")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sklearn.metrics import roc_auc_score, average_precision_score        # noqa: E402
from sklearn.model_selection import train_test_split                      # noqa: E402

from src.config import load_config                                        # noqa: E402
from src.data.adapters import load_dataset                                # noqa: E402
from src.data.external import EXTERNAL_CENTERS, load_external             # noqa: E402
from src.features.spec import spec_from_config                            # noqa: E402
from src.models.metrics import classification_metrics                     # noqa: E402


def _metrics(y, prob):
    return classification_metrics(y, prob, 0.5)   # 只报 AUC/PR-AUC；阈值不再当真


def main() -> int:
    cfg = load_config()
    d = cfg["diseases"]["heart"]
    spec = spec_from_config(d, "heart")
    ds = load_dataset(d, spec)
    seed = int(cfg["project"]["seed"])

    from tabpfn import TabPFNClassifier

    X_trv, X_test, y_trv, y_test = train_test_split(
        ds.X, ds.y, test_size=cfg["project"]["test_size"], stratify=ds.y, random_state=seed)

    clf = TabPFNClassifier(device="cpu", random_state=seed)
    clf.fit(X_trv, y_trv)
    prob = clf.predict_proba(X_test)[:, 1]
    res = {"internal": {"n": int(len(y_test)), "auc": round(float(roc_auc_score(y_test, prob)), 4),
                        "pr_auc": round(float(average_precision_score(y_test, prob)), 4)},
           "external": {}}
    print("TabPFN internal AUC", res["internal"]["auc"])

    ys, ps = [], []
    for name, label in EXTERNAL_CENTERS.items():
        hs = load_external(name, spec, harmonize=True)
        p = clf.predict_proba(hs.X)[:, 1]
        m = {"n": int(len(hs.y)), "auc": round(float(roc_auc_score(hs.y, p)), 4),
             "pr_auc": round(float(average_precision_score(hs.y, p)), 4)}
        res["external"][label] = m
        ys.append(hs.y.values); ps.append(p)
        print(f"{label:14s} AUC {m['auc']:.3f}")

    y_all = np.concatenate(ys); p_all = np.concatenate(ps)
    res["external"]["外部合并"] = {"n": int(len(y_all)),
                                   "auc": round(float(roc_auc_score(y_all, p_all)), 4),
                                   "pr_auc": round(float(average_precision_score(y_all, p_all)), 4)}
    print("外部合并 AUC", res["external"]["外部合并"]["auc"])

    out = Path(cfg["output_dir"]) / "reports"
    (out / "tabpfn_compare.json").write_text(json.dumps(res, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
