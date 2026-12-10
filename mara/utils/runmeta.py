                       
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

from .io import write_json


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _git_info(repo_dir: Path) -> dict:
    def run(*args):
        try:
            return subprocess.run(
                ["git", *args], cwd=repo_dir, capture_output=True,
                text=True, timeout=10,
            ).stdout.strip()
        except Exception:
            return ""
    return {"commit": run("rev-parse", "HEAD"),
            "status": run("status", "--short")[:2000]}


def _code_digest(pkg_dir: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(pkg_dir.rglob("*.py")):
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def save_run_meta(run_dir: str | Path, cfg: dict, extra: dict | None = None) -> Path:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    pkg_dir = Path(__file__).resolve().parents[1]
    meta = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "argv": sys.argv,
        "python": sys.version,
        "platform": platform.platform(),
        "hostname": platform.node(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "git": _git_info(pkg_dir),
        "code_digest": _code_digest(pkg_dir),
        "config": cfg,
        "extra": extra or {},
    }
    try:
        import torch
        meta["torch"] = torch.__version__
        meta["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            meta["gpus"] = [
                torch.cuda.get_device_name(i)
                for i in range(torch.cuda.device_count())
            ]
    except ImportError:
        pass
    try:
        import transformers
        meta["transformers"] = transformers.__version__
    except ImportError:
        pass
    out = run_dir / "run_meta.json"
    if out.exists():
        i = 1
        while (run_dir / f"run_meta.{i}.json").exists():
            i += 1
        out = run_dir / f"run_meta.{i}.json"
    write_json(out, meta)
    return out


def make_run_dir(cfg: dict, stage: str, name: str) -> Path:
    root = Path(cfg["paths"]["output_root"])
    run_dir = root / stage / name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir
