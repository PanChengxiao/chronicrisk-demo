"""配置读取：TOML（标准库 tomllib）+ 相对路径解析。"""
from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "config.toml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """读取配置，并把所有相对路径转成基于项目根目录的绝对路径。"""
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    with open(cfg_path, "rb") as f:
        cfg = tomllib.load(f)

    cfg["_path"] = str(cfg_path)
    cfg["_root"] = str(PROJECT_ROOT)
    cfg["output_dir"] = str(_abs(cfg["project"]["output_dir"]))
    for d in cfg["diseases"].values():
        d["dataset"] = str(_abs(d["dataset"]))
    return cfg


def _abs(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def disease_keys(cfg: dict) -> list[str]:
    return list(cfg["diseases"].keys())


def get_disease(cfg: dict, key: str) -> dict:
    if key not in cfg["diseases"]:
        raise KeyError(f"未知病种 {key!r}，可选：{list(cfg['diseases'])}")
    return cfg["diseases"][key]
