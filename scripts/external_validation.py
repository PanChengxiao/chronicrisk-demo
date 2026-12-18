"""R0：外部验证（UCI Heart Disease 的 Hungarian / Switzerland / Long Beach VA 三中心）。

关键点：外部中心用的是 UCI 原始类别编码（cp 1–4、slope 1–3、thal 3/6/7），
必须经过 `src.data.codes.to_training_codes` 才能喂给用 Kaggle 编码训练的模型。
本脚本同时输出"未对齐 / 对齐"两套结果，用来判断原报告的落差里有多少是编码错位造成的。

用法：
    python scripts/external_validation.py
    python scripts/external_validation.py --no-calibrated   # 只看原始概率（对照旧版）
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config                                     # noqa: E402
from src.data.external import EXTERNAL_CENTERS, load_external         # noqa: E402
from src.models.calibrate import estimate_prior_em, prior_adjust           # noqa: E402
from src.models.decision import (dca, net_benefit, sens_at_specificity,  # noqa: E402
                                 spec_at_sensitivity)
from src.models.metrics import brier, classification_metrics, ece     # noqa: E402

TRAIN_PREVALENCE = 138 / 302   # Cleveland 去重并翻转标签后的阳性率（与 bundle 一致时以它为来源率）


def _prob(bundle: dict, X: pd.DataFrame, calibrated: bool = True) -> np.ndarray:
    raw = bundle["model"].predict_proba(bundle["preprocess"].transform(X))[:, 1]
    if calibrated and bundle.get("calibrator") is not None:
        raw = bundle["calibrator"].transform(raw)
    return np.asarray(raw, dtype=float)


def _summary(name: str, y, prob, threshold: float) -> dict:
    m = classification_metrics(y, prob, threshold)
    m["center"] = name
    m["pos_rate"] = round(float(np.mean(y)), 4)
    m["mean_pred"] = round(float(np.mean(prob)), 4)
    # 阈值无关 / 固定特异度口径：跨中心更公平
    m["spec_at_sens90"] = spec_at_sensitivity(y, prob, 0.90)
    m["sens_at_spec90"] = sens_at_specificity(y, prob, 0.90)
    m["net_benefit"] = round(float(net_benefit(y, prob, threshold)), 4)
    return m


def run(cfg: dict, pred, calibrated: bool = True) -> dict:
    key = "heart"
    spec = pred.spec(key)
    bundle = pred.bundles[key]
    threshold = float(bundle["threshold"])
    train_prev = bundle["dataset"]["n_pos"] / bundle["dataset"]["n_rows"]

    out: dict = {"threshold": round(threshold, 4), "calibrated": calibrated,
                 "train_prevalence": round(train_prev, 4), "centers": {}, "merged": None,
                 "prior_adjusted": {}}

    ys, ps, ps_adj = [], [], []
    for name in EXTERNAL_CENTERS:
        hs = load_external(name, spec, harmonize=True)
        prob = _prob(bundle, hs.X, calibrated)
        rec = _summary(EXTERNAL_CENTERS[name], hs.y.values, prob, threshold)
        rec["n_missing_ca"] = int(hs.X["ca"].isna().sum()) if "ca" in hs.X else None
        rec["n_missing_thal"] = int(hs.X["thal"].isna().sum()) if "thal" in hs.X else None

        # 仅作示例：若已知该中心患病率，按 Bayes 先验平移后再看 Recall
        adj = prior_adjust(prob, train_prev, float(hs.y.mean()))
        rec_adj = classification_metrics(hs.y.values, adj, threshold)
        out["prior_adjusted"][name] = {"recall": rec_adj["recall"], "precision": rec_adj["precision"],
                                       "f1": rec_adj["f1"], "brier": brier(hs.y.values, adj)}
        # 无监督：只用预测概率估计目标域患病率（EM label-shift），再做先验校正
        est_pi, prob_em = estimate_prior_em(prob, train_prev)
        rec_em = classification_metrics(hs.y.values, prob_em, threshold)
        out.setdefault("em", {})[name] = {
            "est_prior": round(est_pi, 4), "true_prior": round(float(hs.y.mean()), 4),
            "recall": rec_em["recall"], "brier": rec_em["brier"], "ece": rec_em["ece"]}
        out["centers"][name] = rec
        ys.append(hs.y.values); ps.append(prob); ps_adj.append(adj)

    y_all = np.concatenate(ys); p_all = np.concatenate(ps)
    out["merged"] = _summary("外部合并", y_all, p_all, threshold)
    out["merged_prior_adjusted"] = classification_metrics(
        y_all, np.concatenate(ps_adj), threshold)
    grid = sorted(set([0.2, 0.3, 0.4, 0.5, 0.6, round(threshold, 3)]))
    out["dca"] = dca(y_all, p_all, grid)          # 外部合并的决策曲线
    return out


def table(block: dict) -> str:
    lines = ["| 中心 | n | 阳性率 | AUC | PR-AUC | 准确率 | 精确率 | 召回率 | F1 | 漏诊 | Brier | ECE |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = list(block["centers"].items()) + [("merged", block["merged"])]
    for k, m in rows:
        label = "外部合并" if k == "merged" else EXTERNAL_CENTERS.get(k, k)
        lines.append(
            f"| {label} | {m['n']} | {m['pos_rate']:.1%} | {m['roc_auc']:.3f} | {m['pr_auc']:.3f} | "
            f"{m['accuracy']:.3f} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | "
            f"{m['missed_cases']} | {m['brier']:.3f} | {m['ece']:.3f} |")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-calibrated", action="store_true", help="用未校准概率（与旧版对照）")
    args = ap.parse_args(argv)

    cfg = load_config()
    from src.serve.predictor import Predictor
    pred = Predictor(cfg)
    out_dir = Path(cfg["output_dir"]) / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)

    result = {"aligned": run(cfg, pred, calibrated=not args.no_calibrated)}

    # 未对齐时不能用 to_training_codes，直接读原值
    spec = pred.spec("heart")
    bundle = pred.bundles["heart"]
    unaligned_centers = {}
    for name in EXTERNAL_CENTERS:
        hs = load_external(name, spec, harmonize=False)
        prob = _prob(bundle, hs.X, calibrated=not args.no_calibrated)
        unaligned_centers[name] = _summary(EXTERNAL_CENTERS[name], hs.y.values, prob,
                                            float(bundle["threshold"]))
    result["unaligned"] = {"threshold": round(float(bundle["threshold"]), 4),
                           "centers": unaligned_centers,
                           "merged": _summary("外部合并（未对齐）",
                                              np.concatenate([load_external(n, spec, False).y.values for n in EXTERNAL_CENTERS]),
                                              np.concatenate([_prob(bundle, load_external(n, spec, False).X, calibrated=not args.no_calibrated) for n in EXTERNAL_CENTERS]),
                                              float(bundle["threshold"]))}

    (out_dir / "external_validation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    md = ["# 外部验证：编码对齐前 vs 对齐后", "",
          f"阈值 = {bundle['threshold']:.3f}（校准后概率），主模型 = {bundle['selected_model']}", "",
          "## 对齐后（正确口径）", "", table(result["aligned"]), "",
          "## 未对齐（UCI 原始编码直接喂给模型）", "", table(result["unaligned"]), "",
          "## 先验校正示例（oracle：假设已知各中心真实患病率）", "",
          "| 中心 | 对齐后 Recall | 先验校正后 Recall | 先验校正后 Brier |", "|---|---|---|---|"]
    for name, r in result["aligned"]["prior_adjusted"].items():
        md.append(f"| {EXTERNAL_CENTERS[name]} | {result['aligned']['centers'][name]['recall']:.3f} | "
                  f"{r['recall']:.3f} | {r['brier']:.3f} |")

    md += ["", "## 无监督先验估计（EM label-shift，不需要任何标签）", "",
           "| 中心 | 真实患病率 | EM 估计 π̂ | 原始 ECE | EM 校正后 ECE | EM 校正后 Recall |",
           "|---|---|---|---|---|---|"]
    for k, r in result["aligned"].get("em", {}).items():
        c0 = result["aligned"]["centers"][k]
        md.append(f"| {EXTERNAL_CENTERS[k]} | {r['true_prior']:.3f} | {r['est_prior']:.3f} | "
                  f"{c0['ece']:.3f} | {r['ece']:.3f} | {r['recall']:.3f} |")

    md += ["", "## 固定特异度口径（对齐后，阈值无关）", "",
           "| 中心 | 特异度≥0.90 时的灵敏度 | 灵敏度≥0.90 时的特异度 | 当前阈值净获益 |",
           "|---|---|---|---|"]
    for k, m in result["aligned"]["centers"].items():
        md.append(f"| {EXTERNAL_CENTERS[k]} | {m['sens_at_spec90']} | {m['spec_at_sens90']} | {m['net_benefit']:.4f} |")
    mm = result["aligned"]["merged"]
    md.append(f"| 外部合并 | {mm['sens_at_spec90']} | {mm['spec_at_sens90']} | {mm['net_benefit']:.4f} |")

    md += ["", "## 决策曲线 DCA（外部合并，对齐后）", "",
           "| 阈值概率 | 模型净获益 | 全治净获益 | 全不治 |", "|---|---|---|---|"]
    for row in result["aligned"]["dca"]:
        md.append(f"| {row['threshold']} | {row['net_benefit']} | {row['treat_all']} | {row['treat_none']} |")

    (out_dir / "external_validation.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(table(result["aligned"]))
    print("\n未对齐：")
    print(table(result["unaligned"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
