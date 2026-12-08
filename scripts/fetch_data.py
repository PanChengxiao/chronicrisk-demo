"""数据下载脚本：把两个公开数据集放到 data/raw/。

    python scripts/fetch_data.py            # 两个都下
    python scripts/fetch_data.py --check    # 只检查本地文件是否齐全

数据来源（均为公开数据，无需伦理审批）：
- Heart Disease（Cleveland，303 例）: UCI ML Repository / Kaggle 镜像
- Pima Indians Diabetes（768 例）: UCI ML Repository / jbrownlee 镜像
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

SOURCES = {
    "heart.csv": [
        "https://raw.githubusercontent.com/kb22/Heart-Disease-Prediction/master/dataset.csv",
        "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data",
    ],
    "pima.csv": [
        "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.csv",
        "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv",
    ],
}

PIMA_HEADER = ("pregnancies,glucose,bloodpressure,skinthickness,insulin,"
               "bmi,diabetespedigree,age,outcome\n")


def download(name: str) -> None:
    dest = RAW / name
    if dest.exists() and dest.stat().st_size > 1000:
        print(f"[skip] {name} 已存在（{dest.stat().st_size} 字节）")
        return
    RAW.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for url in SOURCES[name]:
        try:
            print(f"[get ] {url}")
            with urllib.request.urlopen(url, timeout=30) as r:
                text = r.read().decode("utf-8", errors="replace")
            if not text.strip():
                raise ValueError("空响应")
            # 无表头的镜像补一行表头，保证下游按列名读取
            if name == "pima.csv" and not text.lower().lstrip().startswith("pregnancies"):
                text = PIMA_HEADER + text
            if name == "heart.csv" and "age" not in text.splitlines()[0].lower():
                header = ("age,sex,cp,trestbps,chol,fbs,restecg,thalach,exang,"
                          "oldpeak,slope,ca,thal,target\n")
                text = header + text
            dest.write_text(text, encoding="utf-8")
            print(f"[ok  ] {dest}  {dest.stat().st_size} 字节")
            return
        except Exception as e:  # 换下一个镜像
            last_err = e
            print(f"[fail] {type(e).__name__}: {e}")
    raise SystemExit(f"下载 {name} 失败：{last_err}\n可手动下载后放到 {RAW}")


def check() -> None:
    ok = True
    for name in SOURCES:
        p = RAW / name
        if p.exists() and p.stat().st_size > 1000:
            n = len(p.read_text(encoding="utf-8").splitlines()) - 1
            print(f"[ok  ] {p.name}: 约 {n} 行")
        else:
            ok = False
            print(f"[miss] {p}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        check()
    for n in SOURCES:
        download(n)
