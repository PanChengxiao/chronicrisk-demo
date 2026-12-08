"""模型层：三模型横评 → 5 折 CV 选主模型 → 验证集定阈值 → 测试集只评一次 → 打包 ModelBundle。

两个入口：
- fit_disease(key, cfg)   纯计算，返回 (bundle, extras)，不落盘 —— Streamlit Cloud 上首次访问时在内存里训练
- train_disease(key, cfg) 训练 + 落盘 + 出图 + 汇总 —— 命令行批量跑

命令行：
    python -m src.models.train                # 训练 config 里所有病种
    python -m src.models.train --disease heart
    python -m src.models.train --no-plot
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from ..config import disease_keys, load_config
from ..data.adapters import describe_dataset, load_dataset, quality_report
from ..features.spec import build_preprocessor, spec_from_config
from .explain import baseline_record, expanded_names, global_importance

SCORING = {"roc_auc": "roc_auc", "accuracy": "accuracy", "precision": "precision",
           "recall": "recall", "f1": "f1"}


# ---------------------------------------------------------------- 模型工厂
def build_estimator(name: str, seed: int, y):
    if name == "logistic":
        return LogisticRegression(max_iter=5000, solver="liblinear",
                                  class_weight="balanced", random_state=seed)
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=400, min_samples_leaf=3,
                                      class_weight="balanced_subsample",
                                      random_state=seed, n_jobs=1)
    if name == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError:
            return None
        n_pos = max(int((y == 1).sum()), 1)
        n_neg = max(int((y == 0).sum()), 1)
        return XGBClassifier(
            n_estimators=400, max_depth=3, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
            scale_pos_weight=n_neg / n_pos, eval_metric="logloss",
            random_state=seed, n_jobs=4,
        )
    raise KeyError(f"未知模型 {name!r}")


# ---------------------------------------------------------------- 阈值
def pick_threshold(y_true, prob, policy: str, recall_floor: float, fixed: float) -> tuple[float, str]:
    if policy == "fixed":
        return float(fixed), f"固定阈值 {fixed}"
    fpr, tpr, thr = roc_curve(y_true, prob)
    mask = np.isfinite(thr)
    fpr, tpr, thr = fpr[mask], tpr[mask], thr[mask]
    if policy == "youden":
        i = int(np.argmax(tpr - fpr))
        return float(thr[i]), f"Youden 指数最大（TPR-FPR={tpr[i] - fpr[i]:.3f}）"
    # recall_first：先保证召回不低于下限，再最大化特异度
    ok = np.where(tpr >= recall_floor)[0]
    if len(ok):
        i = int(ok[np.argmin(fpr[ok])])
        return float(thr[i]), f"召回优先：TPR≥{recall_floor:.2f} 前提下 FPR 最小（{fpr[i]:.3f}）"
    i = int(np.argmax(tpr))
    return float(thr[i]), f"召回优先：未达 {recall_floor:.2f}，取 TPR 最大点"


def evaluate(y_true, prob, threshold: float) -> dict:
    pred = (prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    return {
        "roc_auc": round(float(roc_auc_score(y_true, prob)), 4),
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "threshold": round(float(threshold), 4),
        "n": int(len(y_true)),
        "n_pos": int(y_true.sum()),
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "missed_cases": fn,
    }


# ---------------------------------------------------------------- 纯计算：训练一个病种
def fit_disease(key: str, cfg: dict, verbose: bool = True) -> tuple[dict, dict]:
    """训练并返回 (ModelBundle, extras)。不写任何文件，Web 端可以直接在内存里调用。"""
    dcfg = cfg["diseases"][key]
    seed = int(cfg["project"]["seed"])
    log = print if verbose else (lambda *a, **k: None)

    spec = spec_from_config(dcfg, key)
    ds = load_dataset(dcfg, spec)
    X, y = ds.X, ds.y
    log(f"\n[{key}] {dcfg['label']}：{ds.n_rows} 例，阳性 {ds.n_pos}（{ds.positive_rate:.1%}）")

    X_trv, X_test, y_trv, y_test = train_test_split(
        X, y, test_size=cfg["project"]["test_size"], stratify=y, random_state=seed)
    val_ratio = cfg["project"]["val_size"] / (1 - cfg["project"]["test_size"])
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_trv, y_trv, test_size=val_ratio, stratify=y_trv, random_state=seed)

    skf = StratifiedKFold(n_splits=int(cfg["project"]["cv_folds"]), shuffle=True, random_state=seed)
    candidates: dict[str, dict] = {}
    fitted: dict[str, Pipeline] = {}

    for name in cfg["models"]["candidates"]:
        est = build_estimator(name, seed, y_tr)
        if est is None:
            log(f"  - {name}: 未安装，跳过（pip install xgboost 可启用）")
            continue
        pipe = Pipeline([("prep", build_preprocessor(spec)), ("clf", est)])
        scores = cross_validate(pipe, X_tr, y_tr, cv=skf, scoring=SCORING,
                                n_jobs=int(cfg["project"]["n_jobs"]), error_score="raise")
        candidates[name] = {
            k: {"mean": round(float(np.mean(scores[f"test_{k}"])), 4),
                "std": round(float(np.std(scores[f"test_{k}"])), 4)}
            for k in SCORING
        }
        pipe.fit(X_tr, y_tr)
        fitted[name] = pipe
        a = candidates[name]["roc_auc"]
        log(f"  - {name}: CV AUC {a['mean']:.3f} ± {a['std']:.3f}")

    if not fitted:
        raise RuntimeError("没有任何可用模型，请先安装 scikit-learn")

    metric = cfg["models"]["select_metric"]
    selected = max(candidates, key=lambda k: candidates[k][metric]["mean"])
    log(f"  → 主模型：{selected}（CV {metric} 最高）")

    prob_val = fitted[selected].predict_proba(X_val)[:, 1]
    thr, thr_note = pick_threshold(
        y_val.values, prob_val,
        dcfg.get("threshold_policy", "recall_first"),
        float(dcfg.get("recall_floor", 0.85)),
        float(dcfg.get("fixed_threshold", 0.5)),
    )
    val_metrics = evaluate(y_val.values, prob_val, thr)
    log(f"  → 阈值 {thr:.3f}（{thr_note}）；验证集 Recall {val_metrics['recall']:.3f} / "
        f"AUC {val_metrics['roc_auc']:.3f}")

    # 阈值定好后，用 train+val 重新拟合，测试集只评一次
    final = Pipeline([("prep", build_preprocessor(spec)),
                      ("clf", build_estimator(selected, seed, y_trv))])
    final.fit(pd.concat([X_tr, X_val]), pd.concat([y_tr, y_val]))
    prob_test = final.predict_proba(X_test)[:, 1]
    test_metrics = evaluate(y_test.values, prob_test, thr)
    log(f"  → 测试集：AUC {test_metrics['roc_auc']:.3f} | Recall {test_metrics['recall']:.3f} | "
        f"Precision {test_metrics['precision']:.3f} | 漏诊 {test_metrics['missed_cases']} 例")

    prep = final.named_steps["prep"]
    clf = final.named_steps["clf"]
    names_out = expanded_names(prep, spec)
    imp = global_importance(clf, names_out, spec)
    log(f"  → 关键因素：{'、'.join(imp['label'].head(5).tolist())}"
        f"（通道：{imp.attrs.get('channel')}）")

    bundle = {
        "version": "1.0.0",
        "disease": key,
        "label": dcfg["label"],
        "trained_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "selected_model": selected,
        "threshold": thr,
        "threshold_note": thr_note,
        "preprocess": prep,
        "model": clf,
        "spec": [f.__dict__ for f in spec.features],
        "baselines": baseline_record(X_trv, spec).to_dict(orient="records")[0],
        "feature_names_out": names_out,
        "importance": imp.drop(columns=["share"]).to_dict(orient="records"),
        "importance_channel": imp.attrs.get("channel"),
        "metrics": {"cv": candidates, "validation": val_metrics, "test": test_metrics},
        "dataset": describe_dataset(ds),
        "split": {"train": int(len(y_tr)), "val": int(len(y_val)), "test": int(len(y_test)),
                  "seed": seed},
    }
    extras = {"y_test": y_test.values, "prob_test": prob_test, "importance_df": imp}
    return bundle, extras


# ---------------------------------------------------------------- 落盘
def save_figures(label, y_test, prob_test, thr, imp, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    fpr, tpr, _ = roc_curve(y_test, prob_test)
    axes[0].plot(fpr, tpr, color="#6D28D9", lw=2,
                 label=f"AUC = {roc_auc_score(y_test, prob_test):.3f}")
    axes[0].plot([0, 1], [0, 1], "--", color="#94A3B8", lw=1)
    axes[0].scatter([((y_test == 0) & (prob_test >= thr)).sum() / max((y_test == 0).sum(), 1)],
                    [((y_test == 1) & (prob_test >= thr)).sum() / max((y_test == 1).sum(), 1)],
                    color="#DB2777", zorder=5, label=f"工作点 thr={thr:.2f}")
    axes[0].set_xlabel("假阳性率 FPR")
    axes[0].set_ylabel("真阳性率 TPR（召回）")
    axes[0].set_title(f"{label} · ROC")
    axes[0].legend(loc="lower right", fontsize=9)

    top = imp.head(8).iloc[::-1]
    axes[1].barh(top["label"], top["importance"], color="#7C3AED", alpha=0.85)
    axes[1].set_title(f"{label} · 特征重要性（{imp.attrs.get('channel', '')}）")
    axes[1].set_xlabel("相对重要性")
    axes[1].tick_params(labelsize=9)

    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def summarize(key: str, bundle: dict) -> dict:
    t = bundle["metrics"]["test"]
    return {
        "label": bundle["label"],
        "dataset": bundle["dataset"],
        "split": bundle["split"],
        "candidates": bundle["metrics"]["cv"],
        "selected_model": bundle["selected_model"],
        "threshold": bundle["threshold"],
        "threshold_note": bundle["threshold_note"],
        "validation": bundle["metrics"]["validation"],
        "test": t,
        "importance_channel": bundle.get("importance_channel"),
        "importance": bundle["importance"],
        "model_path": None,
    }


def train_disease(key: str, cfg: dict, make_plots: bool = True) -> dict:
    out_dir = Path(cfg["output_dir"])
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    (out_dir / "reports").mkdir(parents=True, exist_ok=True)

    bundle, extras = fit_disease(key, cfg, verbose=True)
    model_path = out_dir / "models" / f"{key}.joblib"
    joblib.dump(bundle, model_path)

    spec = spec_from_config(cfg["diseases"][key], key)
    ds = load_dataset(cfg["diseases"][key], spec)
    quality_report(ds, spec).to_csv(out_dir / "reports" / f"{key}_data_quality.csv",
                                    index=False, encoding="utf-8-sig")
    extras["importance_df"].to_csv(out_dir / "reports" / f"{key}_importance.csv",
                                   index=False, encoding="utf-8-sig")

    result = summarize(key, bundle)
    result["model_path"] = str(model_path)
    result["accuracy_at_0.5"] = round(float(accuracy_score(
        extras["y_test"], (extras["prob_test"] >= 0.5).astype(int))), 4)

    if make_plots:
        try:
            save_figures(bundle["label"], extras["y_test"], extras["prob_test"],
                         bundle["threshold"], extras["importance_df"],
                         out_dir / "reports" / f"{key}_panel.png")
        except Exception as e:  # 画图失败不影响训练结果
            print(f"  ! 出图失败（{type(e).__name__}: {e}），已跳过")
    return result


# ---------------------------------------------------------------- 主流程
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="训练慢病风险预测模型")
    ap.add_argument("--config", default=None)
    ap.add_argument("--disease", default=None, help="只训练某个病种")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    keys = [args.disease] if args.disease else disease_keys(cfg)
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {k: train_disease(k, cfg, make_plots=not args.no_plot) for k in keys}

    payload = {
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "environment": {"python": sys.version.split()[0], "platform": platform.platform()},
        "config": cfg["_path"],
        "diseases": results,
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    lines = ["| 病种 | 主模型 | 阈值 | AUC | Recall | Precision | F1 | 漏诊 | 样本 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for k, r in results.items():
        t = r["test"]
        lines.append(f"| {r['label']} | {r['selected_model']} | {r['threshold']:.2f} | "
                     f"{t['roc_auc']:.3f} | {t['recall']:.3f} | {t['precision']:.3f} | "
                     f"{t['f1']:.3f} | {t['missed_cases']}/{t['n_pos']} | {t['n']} |")
    table = "\n".join(lines)
    (out_dir / "reports").mkdir(parents=True, exist_ok=True)
    (out_dir / "reports" / "summary.md").write_text(
        "# 双病种模型对比\n\n" + table + "\n", encoding="utf-8")
    print("\n" + table)
    print(f"\n产物已写入 {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
