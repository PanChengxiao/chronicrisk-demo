"""决策层阈值分析：同一套概率上，不同阈值策略意味着什么。

- 当前默认：recall_first（验证集 TPR≥0.85 前提下 FPR 最小）
- Youden：max(TPR−FPR)
- 成本敏感：min cost = cost_FN·FN + cost_FP·FP（5:1、10:1）
- 固定特异度：验证集上 Sp≥0.90 时的最高灵敏度工作点

输出：outputs/reports/threshold_analysis.json / .md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config                                    # noqa: E402
from src.data.external import EXTERNAL_CENTERS, load_external        # noqa: E402
from src.models.decision import cost_optimal_threshold               # noqa: E402
from src.models.metrics import classification_metrics                # noqa: E402
from src.serve.predictor import Predictor, positive_prob             # noqa: E402


def threshold_for_specificity(y, prob, min_spec=0.90) -> float:
    fpr, tpr, thr = roc_curve(y, prob)
    ok = np.where(1 - fpr >= min_spec - 1e-12)[0]
    if len(ok) == 0:
        return 0.5
    i = int(ok[np.argmax(tpr[ok])])
    return float(min(max(thr[i], 0.001), 0.999))


def main() -> int:
    cfg = load_config()
    pred = Predictor(cfg)
    key = "heart"
    b = pred.bundles[key]
    spec = pred.spec(key)
    ev = b["eval"]
    yv, pv = np.array(ev["val_y"]), np.array(ev["val_prob"])
    yt, pt = np.array(ev["test_y"]), np.array(ev["test_prob"])

    ys, ps = [], []
    for name in EXTERNAL_CENTERS:
        hs = load_external(name, spec, harmonize=True)
        ys.append(hs.y.values); ps.append(positive_prob(b, hs.X))
    ye, pe = np.concatenate(ys), np.concatenate(ps)

    youden = float(roc_curve(yv, pv)[2][np.argmax(roc_curve(yv, pv)[1] - roc_curve(yv, pv)[0])])
    cost5, _ = cost_optimal_threshold(yv, pv, 5.0, 1.0)
    cost10, _ = cost_optimal_threshold(yv, pv, 10.0, 1.0)
    spec90 = threshold_for_specificity(yv, pv, 0.90)
    policies = {
        "当前默认 recall_first（TPR≥0.85）": float(b["threshold"]),
        "Youden（最大 TPR−FPR）": youden,
        "成本敏感 FN:FP = 5:1": cost5,
        "成本敏感 FN:FP = 10:1": cost10,
        "固定特异度 ≥0.90（验证集选点）": spec90,
    }

    rows = []
    for name, thr in policies.items():
        mt = classification_metrics(yt, pt, thr)
        me = classification_metrics(ye, pe, thr)
        mv = classification_metrics(yv, pv, thr)
        rows.append({
            "策略": name,
            "阈值": round(thr, 3),
            "验证 recall": mv["recall"],
            "测试 recall": mt["recall"],
            "测试 特异度": round(1 - (mt["confusion"]["fp"] / max(mt["confusion"]["fp"] + mt["confusion"]["tn"], 1)), 3),
            "外部 recall": me["recall"],
            "外部 特异度": round(1 - (me["confusion"]["fp"] / max(me["confusion"]["fp"] + me["confusion"]["tn"], 1)), 3),
            "外部 漏诊": me["missed_cases"],
            "外部 Brier": me["brier"],
        })
        print(f"{name:34s} thr={thr:.3f}  testRecall={mt['recall']:.3f}  extRecall={me['recall']:.3f}  extFN={me['missed_cases']}")

    out = Path(cfg["output_dir"]) / "reports"
    (out / "threshold_analysis.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2),
                                                encoding="utf-8")
    md = ["# 阈值策略分析（心脏病，数据来自 bundle['eval'] 与外部三中心）", "",
          "| 策略 | 阈值 | 验证 recall | 测试 recall | 测试特异度 | 外部 recall | 外部特异度 | 外部漏诊 | 外部 Brier |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['策略']} | {r['阈值']} | {r['验证 recall']} | {r['测试 recall']} | {r['测试 特异度']} | "
                  f"{r['外部 recall']} | {r['外部 特异度']} | {r['外部 漏诊']} | {r['外部 Brier']} |")
    (out / "threshold_analysis.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
