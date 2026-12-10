                       
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

PKG_ROOT = Path(__file__).resolve().parents[1]                     
DEFAULT_CONFIG = PKG_ROOT / "configs" / "default.yaml"


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _parse_value(raw: str) -> Any:
    try:
        return yaml.safe_load(raw)
    except yaml.YAMLError:
        return raw


def _apply_set(cfg: dict, key: str, value: Any) -> None:
    parts = key.split(".")
    node = cfg
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = value


def load_config(config_files: list[str] | None = None,
                overrides: list[str] | None = None) -> dict:
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    for f in config_files or []:
        path = Path(f)
        if not path.is_absolute():
            cand = PKG_ROOT / path
            path = cand if cand.exists() else path
        extra = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        cfg = _deep_merge(cfg, extra)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got: {item}")
        k, v = item.split("=", 1)
        _apply_set(cfg, k.strip(), _parse_value(v.strip()))
    return cfg


def add_config_args(parser) -> None:
    parser.add_argument(
        "--config", action="append", default=[],
        help="Extra yaml overlays (repeatable; merged in order)",
    )
    parser.add_argument(
        "--set", dest="overrides", action="append", default=[],
        metavar="KEY=VALUE", help="Override config, e.g. train.lr=5e-5",
    )


def config_from_args(args) -> dict:
    return load_config(args.config, args.overrides)
