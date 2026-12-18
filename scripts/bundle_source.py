"""把项目源码打包成两个交付物：

1. docs/SOURCE.md —— 全部源码拼成一份可直接阅读/粘贴的文档
2. dist/chronic-risk-src.zip —— 可直接解压运行的源码包（不含 .deps 与模型大文件）

用法：python scripts/bundle_source.py
"""
from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
DIST = ROOT / "dist"

# 阅读顺序：先看分层，再看实现
SECTIONS = [
    ("入口与配置", ["run.ps1", "requirements.txt", "requirements-dev.txt",
                    "configs/config.toml", "src/config.py", ".streamlit/config.toml"]),
    ("数据层", ["src/data/adapters.py", "src/data/codes.py", "src/data/external.py"]),
    ("特征层", ["src/features/spec.py"]),
    ("模型层", ["src/models/train.py", "src/models/explain.py", "src/models/metrics.py", "src/models/calibrate.py", "src/models/decision.py"]),
    ("推理层", ["src/serve/predictor.py"]),
    ("应用层", ["streamlit_app.py", "app/streamlit_app.py"]),
    ("辅助", ["scripts/fetch_data.py", "scripts/external_validation.py", "scripts/loco_validation.py", "scripts/tabpfn_compare.py", "scripts/threshold_analysis.py", "scripts/attention_audit.py", "scripts/external_validation_diabetes.py", "tests/smoke_test.py", "scripts/bundle_source.py"]),
]

LANG = {".py": "python", ".toml": "toml", ".ps1": "powershell", ".txt": "text"}
SKIP_DIRS = {".deps", "__pycache__", "dist", "docs", ".git"}


def build_source_md() -> Path:
    DOCS.mkdir(parents=True, exist_ok=True)
    out = [
        "# 慢病风险预测系统 · 完整源码",
        "",
        "> 本文件由 `scripts/bundle_source.py` 自动汇总，与 `dist/chronic-risk-src.zip` 内容一致。",
        "> 运行方式见文末。",
        "",
        "## 目录",
        "",
    ]
    for title, files in SECTIONS:
        out.append(f"- {title}")
        for f in files:
            out.append(f"  - `{f}`")

    for title, files in SECTIONS:
        out += ["", "---", "", f"## {title}", ""]
        for f in files:
            p = ROOT / f
            code = p.read_text(encoding="utf-8")
            lang = LANG.get(p.suffix, "text")
            out += [f"### `{f}`", "", f"```{lang}", code.rstrip(), "```", ""]

    out += [
        "---",
        "",
        "## 运行",
        "",
        "```bash",
        "pip install -r requirements.txt",
        "python scripts/fetch_data.py",
        "python -m src.models.train",
        "python tests/smoke_test.py",
        "streamlit run app/streamlit_app.py",
        "```",
        "",
        "Windows 可直接 `.\\run.ps1 data|train|test|app`。",
        "",
    ]
    path = DOCS / "SOURCE.md"
    path.write_text("\n".join(out), encoding="utf-8")
    return path


def build_zip() -> Path:
    DIST.mkdir(parents=True, exist_ok=True)
    path = DIST / "chronic-risk-src.zip"
    include_dirs = ["src", "app", "configs", "scripts", "tests", "data", "outputs/reports", ".streamlit"]
    include_files = ["streamlit_app.py", "README.md", "ARCHITECTURE.md", "DEPLOY.md",
                     "requirements.txt", "requirements-dev.txt", "run.ps1",
                     ".gitignore", "outputs/metrics.json", "figs/architecture.png"]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name in include_files:
            p = ROOT / name
            if p.exists():
                z.write(p, Path(name))
        for d in include_dirs:
            for p in (ROOT / d).rglob("*"):
                if not p.is_file():
                    continue
                if any(part in SKIP_DIRS for part in p.parts):
                    continue
                # 模型二进制约 1.8 MB，重跑 train 一条命令即可重建，不塞进源码包
                if "outputs" in p.parts and "models" in p.parts:
                    continue
                z.write(p, p.relative_to(ROOT))
    return path


if __name__ == "__main__":
    md = build_source_md()
    zp = build_zip()
    print(f"{md}  ({md.stat().st_size / 1024:.0f} KB)")
    print(f"{zp}  ({zp.stat().st_size / 1024:.0f} KB)")
