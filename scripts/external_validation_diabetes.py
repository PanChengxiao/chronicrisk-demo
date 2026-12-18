"""糖尿病外部验证：孟加拉 T2D 数据集（1065 例，阳性 840，患病率 78.9%）。

新报告指出：外部 AUC 0.851 看似没掉，但 ECE 0.263（概率严重失真）；
而且这份数据的单位/编码与 Pima 不一致（Skin Thickness 中位 304.8 "mm"、
DiabetesPedigreeFunction 是 0–8 的等级分、Insulin 仅 324 人有测）。

本脚本逐一对这些"口径问题"做测试：
  raw → units → units_ins → units_ins_log，并给出 prior 校正后的指标。

用法：python scripts/external_validation_diabetes.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config                                     # noqa: E402
from src.data.external import load_diabetes_bangladesh               # noqa: E402
from src.models.calibrate import estimate_prior_em, prior_adjust           # noqa: E402
from src.models.metrics import classification_metrics                 # noqa: E402
from src.serve.predictor import Predictor, positive_prob              # noqa: E402

VARIANTS = ["raw", "units", "units_ins", "units_ins_log"]


def main() -> int:
    cfg = load_config()
    pred = Predictor(cfg)
    key = "diabetes"
    bundle = pred.bundles[key]
    spec = pred.spec(key)
    thr = float(bundle["threshold"])
    prev0 = bundle["dataset"]["n_pos"] / bundle["dataset"]["n_rows"]

    out = {"threshold": round(thr, 4), "train_prevalence": round(prev0, 4), "variants": {}}
    lines = ["# 糖尿病外部验证：Type-2 Diabetes Dataset Bangladesh (1065 例)", "",
             f"阈值 {thr:.3f}（校准后概率） · 训练患病率 {prev0:.3f} · 外部患病率 0.789", "",
             "| 口径 | AUC | PR-AUC | Recall | 特异度 | 漏诊 | Brier | ECE | 先验校正后 ECE | 先验校正后 Recall |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    ems = []
    for variant in VARIANTS:
        ds = load_diabetes_bangladesh(spec, variant)
        prob = positive_prob(bundle, ds.X)
        m = classification_metrics(ds.y.values, prob, thr)
        adj = prior_adjust(prob, prev0, float(ds.y.mean()))
        ma = classification_metrics(ds.y.values, adj, thr)
        est_pi, prob_em = estimate_prior_em(prob, prev0)
        me = classification_metrics(ds.y.values, prob_em, thr)
        spec_v = round(1 - m["confusion"]["fp"] / max(m["confusion"]["fp"] + m["confusion"]["tn"], 1), 3)
        out["variants"][variant] = {"n": m["n"], "auc": m["roc_auc"], "pr_auc": m["pr_auc"],
                                    "recall": m["recall"], "specificity": spec_v,
                                    "missed": m["missed_cases"], "brier": m["brier"], "ece": m["ece"],
                                    "prior_adjusted": {"recall": ma["recall"], "specificity":
                                                       round(1 - ma["confusion"]["fp"] / max(ma["confusion"]["fp"] + ma["confusion"]["tn"], 1), 3),
                                                       "brier": ma["brier"], "ece": ma["ece"]},
                                    "em": {"est_prior": round(est_pi, 4), "recall": me["recall"],
                                           "brier": me["brier"], "ece": me["ece"]}}
        lines.append(f"| {variant} | {m['roc_auc']:.3f} | {m['pr_auc']:.3f} | {m['recall']:.3f} | {spec_v:.3f} | "
                     f"{m['missed_cases']} | {m['brier']:.3f} | {m['ece']:.3f} | {ma['ece']:.3f} | {ma['recall']:.3f} |")
        ems.append(f"| {variant} | {est_pi:.3f} | {me['ece']:.3f} | {me['brier']:.3f} | {me['recall']:.3f} |")
        print(f"{variant:14s} AUC {m['roc_auc']:.3f}  Recall {m['recall']:.3f}  Brier {m['brier']:.3f}  "
              f"ECE {m['ece']:.3f} → adj {ma['ece']:.3f}")

    lines += ['', '## 无监督 EM 先验估计（不使用标签，仅用预测概率）', '',
              '| 口径 | EM 估计患病率 π̂ | EM 校正后 ECE | Brier | Recall |', '|---|---|---|---|---|'] + ems
    p = Path(cfg["output_dir"]) / "reports"
    (p / "external_validation_diabetes.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                         encoding="utf-8")
    (p / "external_validation_diabetes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
