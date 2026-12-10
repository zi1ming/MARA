                       
from __future__ import annotations

import functools
import os
import subprocess
from pathlib import Path

from ..utils.io import read_json, read_jsonl


@functools.lru_cache(maxsize=None)
def video_has_audio_track(path: str | None) -> bool:
    if not path or not os.path.exists(path):
        return False
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "a",
             "-show_entries", "stream=codec_type", "-of", "csv=p=0", path],
            text=True, stderr=subprocess.DEVNULL, timeout=60,
        ).strip()
        return bool(out)
    except Exception:
        return False


def _remap_cmm(path: str, cfg: dict) -> str:
    for old, new in (cfg["paths"].get("cmm_path_remap") or {}).items():
        if path.startswith(old):
            return new + path[len(old):]
    return path


def resolve_media(sample: dict, cfg: dict) -> dict:
    m = sample["media"]
    src = sample["source_dataset"]
    video, audio = m.get("video_path") or "", m.get("audio_path") or ""
    ws = cfg["paths"]["workspace"]
    if src == "AVHBench":
        v = os.path.join(cfg["paths"].get("avh_video_dir") or os.path.join(ws, "AVHBench_datasets", "videos"),
                         Path(video).name) if video else None
                                                                               
        if audio:
            ar = cfg["paths"].get("avh_audio_root") or ws
            a = audio if os.path.isabs(audio) else os.path.join(ar, audio)
        else:
            a = None
    elif src == "CMM":
        def fix(p):
            if not p:
                return None
            p = _remap_cmm(p, cfg)
            if not os.path.isabs(p):
                root = cfg["paths"].get("cmm_media_root") or ws
                                                           
                if p.startswith("media/"):
                    p = os.path.join(root, "reorg_raw_files", p[len("media/"):])
                else:
                    p = os.path.join(root, p.lstrip("./"))
            return p
        v, a = fix(video), fix(audio)
    else:
        raise ValueError(f"unknown source_dataset: {src}")
    return {"video": v, "audio": a}


def load_annotations(cfg: dict, dataset: str) -> list[dict]:
    if dataset == "avhbench":
        path = cfg["paths"]["avh_annotations"]
    elif dataset == "cmm":
        path = cfg["paths"]["cmm_annotations"]
    else:
        raise ValueError(dataset)
    path = Path(path)
    if not path.is_absolute():
                                               
        root = Path(__file__).resolve().parents[2]
        path = (root / path).resolve()
    return list(read_jsonl(path))


def load_avh_raw(cfg: dict) -> list[dict]:
    rows = read_json(cfg["paths"]["avh_raw_qa"])
    out = []
    for i, r in enumerate(rows):
        r = dict(r)
        r["qa_index"] = i
        r["video_abs"] = os.path.join(cfg["paths"]["avh_video_dir"], f"{r['video_id']}.mp4")
        out.append(r)
    return out


def load_cmm_raw(cfg: dict) -> list[dict]:
    rows = read_json(cfg["paths"]["cmm_raw_json"])
    if isinstance(rows, dict):
        rows = rows.get("data") or rows.get("samples") or list(rows.values())
    root = cfg["paths"]["cmm_media_root"]
    out = []
    for i, r in enumerate(rows):
        r = dict(r)
        r["qa_index"] = i
        vp, ap = r.get("video_path"), r.get("audio_path")
        r["video_abs"] = os.path.join(root, vp.lstrip("./")) if vp else None
        r["audio_abs"] = os.path.join(root, ap.lstrip("./")) if ap else None
        out.append(r)
    return out


def media_group_key(sample: dict) -> str:
    m = sample["media"]
    v = m.get("video_path") or m.get("audio_path") or sample["source_sample_id"]
    return os.path.basename(v)
