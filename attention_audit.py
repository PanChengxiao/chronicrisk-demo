"""注意力审计（attention audit）：模型到底"看"哪些特征？三种口径对齐 + 稳定性。

报告指出：内置重要性（不纯度 / 系数）与 SHAP 的排序不一致（heart: ca 第1 vs SHAP 不在前5；
diabetes: 家族史 SHAP 第2 但内置第4）。原因通常是：
- 树的不纯度重要性对高基数/连续特征有偏，且在相关特征间"分摊"不稳定；
- 线性模型系数大小受特征尺度、编码方式影响；
- 相关特征（ca/thal/cp/sex）会互相抢功劳。

做法：对每个病种、每个特征算三种口径，并做 bootstrap 稳定性:
1. 内置重要性（bundle.importance，原报告里的那种）
2. 置换重要性 permutation importance（测试集，scoring=roc_auc，模型无关）
3. 遮挡重要性 occlusion（把该列整列换成训练集基线，看平均 |Δprob|）
再算排序的 Spearman 相关、bootstrap 下 top-5 出现频率。

输出：outputs/reports/attention_audit.json / .md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config                                       # noqa: E402
from src.data.adapters import load_dataset                               # noqa: E402
from src.features.spec import spec_from_config                           # noqa: E402
from src.serve.predictor import Predictor, positive_prob                 # noqa: E402


def occlusion_importance(bundle, spec, X: pd.DataFrame) -> np.ndarray:
    """把第 j 列全部换成训练集基线，平均 |Δprob|。"""
    base = pd.DataFrame([bundle["baselines"]], columns=spec.names)
    p0 = positive_prob(bundle, X)
    out = []
    for j, col in enumerate(spec.names):
        Xp = X.copy()
        Xp[col] = float(base[col].iloc[0])
        out.append(float(np.mean(np.abs(p0 - positive_prob(bundle, Xp)))))
    return np.array(out)


def audit(pred: Predictor, cfg: dict, key: str, seed: int) -> dict:
    b = pred.bundles[key]
    spec = pred.spec(key)
    ds = load_dataset(cfg["diseases"][key], spec)
    X, y = ds.X, ds.y
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=cfg["project"]["test_size"], stratify=y, random_state=seed)
    assert list(y_test.values) == b["eval"]["test_y"], "测试集重建与 bundle 不一致"

    pipe = Pipeline([("prep", b["preprocess"]), ("clf", b["model"])])
    pi = permutation_importance(pipe, X_test, y_test, scoring="roc_auc",
                                n_repeats=30, random_state=seed, n_jobs=1)
    perm = pd.Series(pi.importances_mean, index=spec.names)
    perm_std = pd.Series(pi.importances_std, index=spec.names)
    occ = pd.Series(occlusion_importance(b, spec, X_test), index=spec.names)

    builtin = pd.Series({r["feature"]: r["importance"] for r in b["importance"]})
    builtin = builtin.reindex(spec.names)

    # bootstrap 稳定性：重抽 test 行，重算置换重要性，统计 top-5 出现频率
    rng = np.random.default_rng(seed)
    freq = pd.Series(0.0, index=spec.names)
    n_boot = 100
    for i in range(n_boot):
        idx = rng.integers(0, len(X_test), len(X_test))
        Xb = X_test.iloc[idx].reset_index(drop=True)
        yb = pd.Series(np.asarray(y_test)[idx])
        if yb.nunique() < 2:
            continue
        r = permutation_importance(pipe, Xb, yb, scoring="roc_auc",
                                   n_repeats=8, random_state=seed + i, n_jobs=1)
        top5 = set(np.argsort(-r.importances_mean)[:5])
        for j in top5:
            freq.iloc[j] += 1.0 / n_boot

    dense = spec
    ranks = pd.DataFrame({
        "feature": spec.names,
        "label": [dense.get(n).label for n in spec.names],
        "builtin": builtin.values,
        "perm": perm.values,
        "perm_std": perm_std.values,
        "occlusion": occ.values,
        "top5_freq": freq.values,
    }).sort_values("perm", ascending=False)
    for col in ("builtin", "perm", "occlusion"):
        ranks[col + "_rank"] = ranks[col].rank(ascending=False).astype(int)

    rho_bp = float(ranks["builtin"].corr(ranks["perm"], method="spearman"))
    rho_po = float(ranks["perm"].corr(ranks["occlusion"], method="spearman"))
    return {"disease": key, "n_test": int(len(X_test)),
            "spearman_builtin_perm": round(rho_bp, 3),
            "spearman_perm_occlusion": round(rho_po, 3),
            "table": ranks.round(4).to_dict(orient="records")}


def main() -> int:
    cfg = load_config()
    pred = Predictor(cfg)
    seed = int(cfg["project"]["seed"])
    out = {}
    for key in ["heart", "diabetes"]:
        out[key] = audit(pred, cfg, key, seed)
        print(f"\n== {key} ==")
        print(pd.DataFrame(out[key]["table"])[
            ["label", "builtin", "perm", "occlusion", "top5_freq"]].to_string(index=False))
        print("spearman builtin~perm:", out[key]["spearman_builtin_perm"])

    p = Path(cfg["output_dir"]) / "reports"
    (p / "attention_audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    lines = ["# 注意力审计：三种重要性口径 + bootstrap 稳定性", ""]
    for key, res in out.items():
        lines += [f"## {key}", "",
                  f"Spearman(builtin, perm)={res['spearman_builtin_perm']} · "
                  f"Spearman(perm, occlusion)={res['spearman_perm_occlusion']} · n_test={res['n_test']}", "",
                  "| 特征 | 内置重要性 | 置换重要性 ± std | 置换排名 | 遮挡 | top5 频率 |",
                  "|---|---|---|---|---|---|"]
        for r in res["table"]:
            lines.append(f"| {r['label']} | {r['builtin']:.3f} | {r['perm']:.4f} ± {r['perm_std']:.4f} | "
                         f"{r['perm_rank']} | {r['occlusion']:.4f} | {r['top5_freq']:.2f} |")
        lines.append("")
    (p / "attention_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
