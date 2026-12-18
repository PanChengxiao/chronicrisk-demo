"""R3：多中心池化 + 留一中心外部验证（Leave-One-Center-Out, LOCO）。

假设：Cleveland + Hungarian + Switzerland + VA 四个中心（编码对齐后）合起来训练，
每次完整留出一个中心做测试 —— 比"只在 Cleveland 训练、拿外部测"更接近真实的上线流程，
也能看出"多中心训练是否让模型对没见过的中心更稳"。

用法：python scripts/loco_validation.py
输出：outputs/reports/loco_validation.json / .md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config                                       # noqa: E402
from src.data.adapters import load_dataset                               # noqa: E402
from src.data.external import EXTERNAL_CENTERS, load_external            # noqa: E402
from src.features.spec import build_preprocessor, spec_from_config       # noqa: E402
from src.models.train import build_estimator                             # noqa: E402

MODELS = ["logistic", "random_forest", "xgboost", "hist_gbdt"]


def pooled(cfg: dict):
    spec = spec_from_config(cfg["diseases"]["heart"], "heart")
    ds = load_dataset(cfg["diseases"]["heart"], spec)
    parts = {"Cleveland": (ds.X, ds.y)}
    for name, label in EXTERNAL_CENTERS.items():
        hs = load_external(name, spec, harmonize=True)
        parts[label] = (hs.X, hs.y)
    return spec, parts


def main() -> int:
    cfg = load_config()
    out_dir = Path(cfg["output_dir"]) / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    spec, parts = pooled(cfg)
    seed = int(cfg["project"]["seed"])
    rows = []
    for hold in parts:
        Xtr = pd.concat([v[0] for k, v in parts.items() if k != hold], ignore_index=True)
        ytr = pd.concat([v[1] for k, v in parts.items() if k != hold], ignore_index=True)
        Xte, yte = parts[hold]
        rec = {"holdout": hold, "n_train": int(len(ytr)), "n_test": int(len(yte)),
               "pos_rate_test": round(float(np.mean(yte)), 4)}
        for m in MODELS:
            est = build_estimator(m, seed, ytr)
            if est is None:                      # 没装 xgboost → 跳过而不是塞 None 进 Pipeline
                rec[m] = {"auc": None, "pr_auc": None}
                continue
            pipe = Pipeline([("prep", build_preprocessor(spec, add_indicators=True)),
                             ("clf", est)])
            pipe.fit(Xtr, ytr)
            prob = pipe.predict_proba(Xte)[:, 1]
            rec[m] = {"auc": round(float(roc_auc_score(yte, prob)), 4),
                      "pr_auc": round(float(average_precision_score(yte, prob)), 4)}
        rows.append(rec)
        print(f"{hold:14s} n_test={rec['n_test']:3d}  " +
              "  ".join(f"{m}={rec[m]['auc']:.3f}" if rec[m]['auc'] is not None else f"{m}=NA" for m in MODELS))

    lines = ["# 多中心池化 + 留一中心（LOCO）", "",
             "每次用 3 个中心训练、第 4 个中心整体留出测试。编码已对齐，训练时含缺失指示列，不做缺失增广。", "",
             "| 留出中心 | n_test | " + " | ".join(MODELS) + " |",
             "|---|---|" + "---|" * len(MODELS)]
    for r in rows:
        lines.append(f"| {r['holdout']} | {r['n_test']} | " +
                     " | ".join((f"{r[m]['auc']:.3f}" if r[m]['auc'] is not None else "—") for m in MODELS) + " |")
    md = "\n".join(lines) + "\n"
    (out_dir / "loco_validation.md").write_text(md, encoding="utf-8")
    (out_dir / "loco_validation.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2),
                                                  encoding="utf-8")
    print("\n" + md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
