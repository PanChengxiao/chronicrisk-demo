"""端到端冒烟测试（不依赖 pytest）：

    python tests/smoke_test.py            # 有模型则连预测一起测
    python tests/smoke_test.py --train    # 先训练再测

覆盖：数据适配 → 特征契约 → 训练产物 → 推理 → 双病对比 → 批量预测。
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import disease_keys, load_config          # noqa: E402
from src.data.adapters import load_dataset, quality_report  # noqa: E402
from src.features.spec import spec_from_config            # noqa: E402

PASS, FAIL = 0, 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS  {name} {detail}")
    else:
        FAIL += 1
        print(f"  FAIL  {name} {detail}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    args = ap.parse_args()

    if args.train:
        print("== 训练 ==")
        subprocess.run([sys.executable, "-m", "src.models.train", "--no-plot"],
                       cwd=ROOT, check=True)

    cfg = load_config()
    print("== 数据与特征 ==")
    for key in disease_keys(cfg):
        dcfg = cfg["diseases"][key]
        spec = spec_from_config(dcfg, key)
        ds = load_dataset(dcfg, spec)
        check(f"{key}: 行数 > 100", ds.n_rows > 100, f"({ds.n_rows})")
        check(f"{key}: 阳性率在 0.2~0.6", 0.2 <= ds.positive_rate <= 0.6,
              f"({ds.positive_rate:.3f})")
        check(f"{key}: 特征列齐全", list(ds.X.columns) == spec.names)
        rep = quality_report(ds, spec)
        check(f"{key}: 质量报告有越界/缺失列", len(rep) == len(spec.features))

    # 标签方向守卫：心脏病的阳性组必须在"疾病标志物"上更高，否则说明标签反了
    dcfg = cfg["diseases"]["heart"]
    hspec = spec_from_config(dcfg, "heart")
    hds = load_dataset(dcfg, hspec)
    marker_gap = (hds.X.loc[hds.y == 1, "oldpeak"].mean()
                  - hds.X.loc[hds.y == 0, "oldpeak"].mean())
    check("heart: 标签方向正确（阳性组 ST 压低更高）", marker_gap > 0, f"({marker_gap:+.2f})")

    print("== 推理 ==")
    from src.serve.predictor import Predictor
    pred = Predictor()
    if not pred.bundles:
        print("  SKIP  没有模型产物，先跑 --train")
        return 0 if FAIL == 0 else 1

    for key in pred.bundles:
        spec = pred.spec(key)
        rec = spec.default_record()
        res = pred.predict(key, rec)
        check(f"{key}: 概率在 [0,1]", 0.0 <= res["prob"] <= 1.0, f"({res['prob']})")
        check(f"{key}: 返回 Top 因素", len(res["top_factors"]) == 5)
        check(f"{key}: 分级合法", res["level"] in {"低", "中", "高"})
        check(f"{key}: 越界输入有告警",
              len(pred.predict(key, {**rec, spec.features[0].name: 10 ** 4})["warnings"]) >= 1)

    print("== 双病对比与批量 ==")
    rec = {}
    for k in pred.bundles:
        rec.update(pred.spec(k).default_record())
    both = pred.predict_all(rec)
    check("两病种都能出结果", len(both) == len(pred.bundles))

    df = pd.DataFrame([rec] * 5)[pred.spec(next(iter(pred.bundles))).names]
    out = pred.predict_frame(next(iter(pred.bundles)), df)
    check("批量预测行数一致", len(out) == 5)
    check("批量结果含风险列", "风险概率" in out.columns)

    print(f"\n{PASS} passed, {FAIL} failed")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
