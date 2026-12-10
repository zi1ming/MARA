from __future__ import annotations

import argparse
import logging
import subprocess
import time

import torch

from ..config import add_config_args, config_from_args
from ..data.loaders import load_annotations, load_avh_raw, load_cmm_raw, resolve_media
from ..data.prompts import question_for_style
from ..utils.io import append_jsonl, read_jsonl
from ..utils.runmeta import make_run_dir, save_run_meta, set_seed
from .generate import greedy_generate
from .model_io import load_thinker

logger = logging.getLogger("mara.infer")


def video_has_audio_track(path: str | None) -> bool:
    if not path:
        return False
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "a",
             "-show_entries", "stream=codec_type", "-of", "csv=p=0", path],
            text=True, stderr=subprocess.DEVNULL, timeout=60,
        ).strip()
        return bool(out)
    except (subprocess.SubprocessError, OSError):
        return False


def official_cmm_media(record: dict, av_src: str = "separate") -> dict:
    modality = (record.get("modality") or "").lower()
    video = record.get("video_abs") if "video_abs" in record else record.get("video")
    audio = record.get("audio_abs") if "audio_abs" in record else record.get("audio")
    has_video, has_audio = bool(video), bool(audio)
    if has_audio and not has_video:
        return {"video": None, "audio": audio, "use_audio_in_video": False}
    if has_video and has_audio:
        if av_src == "video" and video_has_audio_track(video):
            return {"video": video, "audio": None, "use_audio_in_video": True}
        return {"video": video, "audio": audio, "use_audio_in_video": False}
    if has_video and modality in ("visual+audio", "audio+visual", "av") and video_has_audio_track(video):
        return {"video": video, "audio": None, "use_audio_in_video": True}
    if has_video:
        return {"video": video, "audio": None, "use_audio_in_video": False}
    return {"video": None, "audio": audio, "use_audio_in_video": False}


def build_eval_items(cfg: dict, eval_set: str) -> list[dict]:
    name, _, _ = eval_set.partition(":")
    items = []
    if name == "avhbench_official":
        for record in load_avh_raw(cfg):
            items.append({
                "sample_id": f"avh_official_{record['qa_index']}",
                "question": record["text"],
                "media": {"video": record["video_abs"], "audio": None, "use_audio_in_video": True},
                "meta": {
                    "task": record["task"],
                    "label": record["label"],
                    "video_id": record["video_id"],
                    "protocol": "avhbench",
                },
            })
    elif name == "cmm_official":
        av_src = (cfg.get("media") or {}).get("cmm_av_audio_source", "separate")
        for record in load_cmm_raw(cfg):
            items.append({
                "sample_id": f"cmm_official_{record['qa_index']}",
                "question": record["question"],
                "media": official_cmm_media(record, av_src=av_src),
                "meta": {
                    "category": record["category"],
                    "sub_category": record["sub_category"],
                    "modality": record["modality"],
                    "granularity": record["granularity"],
                    "answer": record["answer"],
                    "protocol": "cmm",
                },
            })
    elif name in ("avhbench_annotations", "cmm_annotations"):
        dataset = "avhbench" if name.startswith("avh") else "cmm"
        for sample in load_annotations(cfg, dataset):
            resolved = resolve_media(sample, cfg)
            if dataset == "cmm":
                media = official_cmm_media(
                    {"video": resolved["video"], "audio": resolved["audio"], "modality": ""})
            else:
                media = {
                    "video": resolved["video"],
                    "audio": resolved["audio"],
                    "use_audio_in_video": bool(resolved["video"]) and not resolved["audio"],
                }
            items.append({
                "sample_id": sample["id"],
                "question": sample.get("original_question") or sample.get("question"),
                "media": media,
                "meta": {
                    "protocol": "annotations",
                    "dataset": dataset,
                    "raw_answer": sample.get("raw_answer", ""),
                    "benchmark_format_answer": sample.get("benchmark_format_answer", ""),
                    "grounded_answer": sample.get("grounded_answer", ""),
                    "source_task_label": sample.get("source_task_label", ""),
                },
            })
    else:
        raise ValueError(
            "unknown eval-set: "
            f"{eval_set}. Use avhbench_official, cmm_official, avhbench_annotations, or cmm_annotations"
        )
    return items


def decode_budget(cfg: dict, style: str) -> int:
    if style == "explanatory":
        return int(cfg["infer"]["explanatory_max_new_tokens"])
    return int(cfg["infer"]["max_new_tokens"])


def main() -> None:
    parser = argparse.ArgumentParser()
    add_config_args(parser)
    parser.add_argument("--eval-set", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--adapter", default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--shard", default="")
    args = parser.parse_args()
    cfg = config_from_args(args)
    set_seed(cfg["run"]["seed"])
    run_dir = make_run_dir(cfg, "inference", args.run_name)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(run_dir / "infer.log")],
    )
    save_run_meta(run_dir, cfg, extra={"eval_set": args.eval_set, "adapter": args.adapter, "shard": args.shard})
    items = build_eval_items(cfg, args.eval_set)
    if args.limit:
        items = items[: args.limit]
    if args.shard:
        index, count = map(int, args.shard.split("/"))
        items = items[index::count]
    pred_file = run_dir / (
        "predictions.jsonl" if not args.shard else f"predictions.shard{args.shard.replace('/', '_')}.jsonl")
    done_ids = set()
    if pred_file.exists():
        done_ids = {row["sample_id"] for row in read_jsonl(pred_file)}
    device = torch.device(cfg["run"]["device"] if torch.cuda.is_available() else "cpu")
    model, processor = load_thinker(cfg["paths"]["model_path"], device_map={"": 0})
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
        model = model.merge_and_unload()
    model.eval()
    style = cfg["infer"]["prompt_style"]
    max_new = decode_budget(cfg, style)
    failures = 0
    started = time.time()
    for index, item in enumerate(items):
        if item["sample_id"] in done_ids:
            continue
        question = question_for_style(item["question"], style)
        item_started = time.time()
        try:
            text = greedy_generate(
                model, processor, question, item["media"], cfg["media"], device, max_new)
            append_jsonl(pred_file, {
                "sample_id": item["sample_id"],
                "question_raw": item["question"],
                "question_final": question,
                "prompt_style": style,
                "decoding": "greedy",
                "media": item["media"],
                "meta": item["meta"],
                "output": text,
                "latency_s": round(time.time() - item_started, 3),
            })
        except Exception as exc:
            failures += 1
            append_jsonl(run_dir / "failures.jsonl", {
                "sample_id": item["sample_id"],
                "error": str(exc),
            })
            logger.warning("fail %s: %s", item["sample_id"], exc)
        if (index + 1) % 50 == 0:
            logger.info("progress %d/%d fail %d", index + 1, len(items), failures)
    append_jsonl(run_dir / "infer_summary.jsonl", {
        "eval_set": args.eval_set,
        "shard": args.shard,
        "n_items": len(items),
        "n_failures": failures,
        "elapsed_s": round(time.time() - started, 1),
        "max_new_tokens": max_new,
        "prompt_style": style,
    })
    logger.info("done %d items, %d failures -> %s", len(items), failures, pred_file)


if __name__ == "__main__":
    main()
