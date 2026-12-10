from __future__ import annotations

import argparse
import random

from ..config import add_config_args, config_from_args
from ..utils.io import write_json, write_jsonl
from ..utils.runmeta import make_run_dir, save_run_meta, set_seed
from .loaders import load_annotations, resolve_media, video_has_audio_track
from .prompts import (
    benchmark_format_answer,
    build_trace_target,
    grounded_answer,
    is_yes_no,
    negative_answers,
    question_for_style,
    format_short_answer,
)


def media_entry(sample: dict, cfg: dict) -> dict:
    resolved = resolve_media(sample, cfg)
    video, audio = resolved["video"], resolved["audio"]
    use_audio_in_video = (
        bool(cfg["media"]["use_audio_in_video"])
        and video is not None
        and audio is None
        and video_has_audio_track(video)
    )
    return {"video": video, "audio": audio, "use_audio_in_video": use_audio_in_video}


def flags_of(cfg: dict) -> dict:
    train = cfg["train"]
    return {
        "use_trace": bool(train.get("use_trace", True)),
        "use_grounded": bool(train.get("use_grounded", True)),
        "use_benchmark": bool(train.get("use_benchmark", True)),
        "use_pref": bool(train.get("use_pref", True)),
    }


def benchmark_only(flags: dict) -> bool:
    return (
        flags["use_benchmark"]
        and not flags["use_trace"]
        and not flags["use_grounded"]
        and not flags["use_pref"]
    )


def benchmark_keep(sample: dict, rng: random.Random, flags: dict, yes_no_fraction: float):
    short_answer = benchmark_format_answer(sample)
    if not (flags["use_benchmark"] and short_answer):
        return None
    if not is_yes_no(short_answer):
        if benchmark_only(flags):
            return None
        return short_answer
    if benchmark_only(flags) or rng.random() < yes_no_fraction:
        return short_answer
    return None


def sampled_negatives(sample: dict, rng: random.Random, max_pairs: int) -> tuple[str, list[dict]]:
    grounded = grounded_answer(sample)
    pool = [item for item in negative_answers(sample) if (item.get("text") or "").strip()]
    if not grounded or not pool:
        return grounded, []
    rng.shuffle(pool)
    selected = []
    for item in pool[: int(max_pairs)]:
        rejected = (item.get("text") or "").strip()
        if rejected and rejected != grounded:
            selected.append(item)
    return grounded, selected


def iter_preference_pairs(cfg: dict, samples: list[dict]):
    train = dict(cfg["train"])
    flags = flags_of(cfg)
    keep_all_yes_no = benchmark_only(flags)
    yes_no_fraction = 1.0 if keep_all_yes_no else float(train.get("benchmark_fraction", 0.5))
    max_pairs = int(train.get("max_pref_pairs_per_sample", 2))
    rng = random.Random(int(cfg["run"]["seed"]))
    for sample in samples:
        benchmark_keep(sample, rng, flags, yes_no_fraction)
        grounded, selected = sampled_negatives(sample, rng, max_pairs)
        if not flags["use_pref"]:
            continue
        for item in selected:
            yield sample, grounded, item


def preference_uid(sample: dict, item: dict) -> str:
    negatives = sample.get("negative_answers") or []
    index = next((i for i, neg in enumerate(negatives) if neg is item), None)
    if index is None:
        text = (item.get("text") or "").strip()
        kind = item.get("error_type", "")
        index = next((
            i for i, neg in enumerate(negatives)
            if neg.get("error_type") == kind and (neg.get("text") or "").strip() == text
        ), 0)
    return f"{sample['id']}::pref::{item.get('error_type', 'UNK')}::{index}"


def build_entries(cfg: dict, samples: list[dict], seed: int) -> list[dict]:
    train = dict(cfg["train"])
    flags = flags_of(cfg)
    keep_all_yes_no = benchmark_only(flags)
    yes_no_fraction = 1.0 if keep_all_yes_no else float(train.get("benchmark_fraction", 0.5))
    max_pairs = int(train.get("max_pref_pairs_per_sample", 2))
    rng = random.Random(seed)
    entries = []
    for sample in samples:
        base = {
            "source_id": sample["id"],
            "question_intent": sample.get("question_intent", ""),
            "source_dataset": sample.get("source_dataset", ""),
            "source_task_label": sample.get("source_task_label", ""),
        }
        media = media_entry(sample, cfg)
        question = sample.get("original_question") or sample.get("question") or ""
        grounded = grounded_answer(sample)
        short_answer = benchmark_keep(sample, rng, flags, yes_no_fraction)
        _, pref_selected = sampled_negatives(sample, rng, max_pairs)
        if flags["use_trace"]:
            entries.append({
                **base,
                "uid": f"{sample['id']}::trace",
                "kind": "trace",
                "media": media,
                "question": question_for_style(question, "trace"),
                "target": build_trace_target(sample),
                "weight_key": "w_trace",
            })
        if flags["use_grounded"] and grounded:
            entries.append({
                **base,
                "uid": f"{sample['id']}::grounded",
                "kind": "grounded",
                "media": media,
                "question": question_for_style(question, "grounded"),
                "target": grounded,
                "weight_key": "w_grounded",
            })
        if short_answer:
            style = "benchmark" if is_yes_no(short_answer) else "grounded"
            entries.append({
                **base,
                "uid": f"{sample['id']}::benchmark",
                "kind": "benchmark",
                "media": media,
                "question": question_for_style(question, style),
                "target": format_short_answer(short_answer),
                "weight_key": "w_benchmark",
            })
        if flags["use_pref"]:
            for item in pref_selected:
                entries.append({
                    **base,
                    "uid": preference_uid(sample, item),
                    "kind": "pref",
                    "media": media,
                    "question": question_for_style(question, "grounded"),
                    "chosen": grounded,
                    "rejected": (item.get("text") or "").strip(),
                    "error_type": item.get("error_type", ""),
                    "weight_key": "w_pref",
                })
    return entries


def ablation_tag(cfg: dict) -> str:
    flags = flags_of(cfg)
    named = {
        (True, True, True, True): "mara",
        (False, False, True, False): "benchmark_format_only",
        (False, True, True, True): "no_trace",
        (True, False, True, True): "no_grounded",
        (True, True, True, False): "no_pref",
    }
    key = (
        flags["use_trace"],
        flags["use_grounded"],
        flags["use_benchmark"],
        flags["use_pref"],
    )
    return named.get(key, "custom")


def main() -> None:
    parser = argparse.ArgumentParser()
    add_config_args(parser)
    parser.add_argument("--dataset", required=True, choices=("avhbench", "cmm"))
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args()
    cfg = config_from_args(args)
    seed = int(cfg["run"]["seed"])
    set_seed(seed)
    samples = load_annotations(cfg, args.dataset)
    entries = build_entries(cfg, samples, seed)
    tag = ablation_tag(cfg)
    run_name = args.run_name or f"{args.dataset}_{tag}_seed{seed}"
    out_dir = make_run_dir(cfg, "train_data", run_name)
    write_jsonl(out_dir / "entries.jsonl", entries)
    write_json(out_dir / "meta.json", {
        "dataset": args.dataset,
        "ablation": tag,
        "n_samples": len(samples),
        "n_entries": len(entries),
        "by_kind": {
            kind: sum(1 for entry in entries if entry["kind"] == kind)
            for kind in sorted({entry["kind"] for entry in entries})
        },
        "flags": flags_of(cfg),
        "seed": seed,
    })
    save_run_meta(out_dir, cfg)
    print(f"Wrote {len(entries)} entries from {len(samples)} samples [{tag}] -> {out_dir}")


if __name__ == "__main__":
    main()
