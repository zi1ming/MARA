from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from ..utils.io import read_jsonl, write_json, write_jsonl
from .answer_parse import parse_yes_no

JUDGMENT_TASKS = (
    "Audio-driven Video Hallucination",
    "Video-driven Audio Hallucination",
    "AV Matching",
)


def binary_metrics(rows: list[dict]) -> dict:
    count = len(rows)
    yes_rows = [row for row in rows if row["gt"] == "yes"]
    no_rows = [row for row in rows if row["gt"] == "no"]
    correct = sum(row["gt"] == row["pred"] for row in rows)
    true_positive = sum(row["pred"] == "yes" for row in yes_rows)
    false_positive = sum(row["pred"] == "yes" for row in no_rows)
    false_negative = sum(row["pred"] != "yes" for row in yes_rows)
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive else 0.0)
    recall_yes = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative else 0.0)
    recall_no = (
        sum(row["pred"] == "no" for row in no_rows) / len(no_rows) if no_rows else 0.0)
    f1 = (
        2 * precision * recall_yes / (precision + recall_yes)
        if precision + recall_yes else 0.0)
    return {
        "n": count,
        "accuracy": correct / count if count else 0.0,
        "precision_yes": precision,
        "recall_no": recall_no,
        "f1": f1,
        "yes_ratio": sum(row["pred"] == "yes" for row in rows) / count if count else 0.0,
        "unparseable_ratio": (
            sum(row["pred"] == "unparseable" for row in rows) / count if count else 0.0),
    }


def caption_metrics(captions: list[dict]) -> dict:
    out = {"n": len(captions)}
    try:
        import nltk
        from nltk.tokenize import word_tokenize
        from nltk.translate.meteor_score import meteor_score
        for resource in ("wordnet", "punkt", "punkt_tab", "omw-1.4"):
            try:
                folder = "tokenizers" if "punkt" in resource else "corpora"
                nltk.data.find(f"{folder}/{resource}")
            except LookupError:
                nltk.download(resource, quiet=True)
        scores = [
            meteor_score([word_tokenize(item["reference"])], word_tokenize(item["hypothesis"]))
            for item in captions
        ]
        out["meteor"] = sum(scores) / len(scores)
    except Exception as exc:
        out["meteor_error"] = str(exc)
    try:
        from .cider import compute_cider
        out["cider"] = compute_cider(
            [item["reference"] for item in captions],
            [item["hypothesis"] for item in captions],
        )
    except Exception as exc:
        out["cider_error"] = str(exc)
    return out


def score_avhbench(preds: list[dict]) -> tuple[dict, list[dict]]:
    per_sample = []
    judgment_rows = defaultdict(list)
    captions = []
    for pred in preds:
        task = pred["meta"]["task"]
        if task in JUDGMENT_TASKS:
            label = str(pred["meta"]["label"]).strip().lower()
            parsed = parse_yes_no(pred["output"], protocol="anywhere")
            row = {
                "sample_id": pred["sample_id"],
                "task": task,
                "gt": label,
                "pred": parsed,
                "correct": label == parsed,
                "output": pred["output"],
            }
            judgment_rows[task].append(row)
            per_sample.append(row)
        else:
            captions.append({
                "sample_id": pred["sample_id"],
                "reference": pred["meta"]["label"],
                "hypothesis": pred["output"],
            })
    scores = {"by_task": {}, "overall_judgment": None, "captioning": None}
    all_rows = []
    for task, rows in judgment_rows.items():
        scores["by_task"][task] = binary_metrics(rows)
        all_rows.extend(rows)
    scores["overall_judgment"] = binary_metrics(all_rows)
    if captions:
        scores["captioning"] = caption_metrics(captions)
        per_sample.extend(captions)
    return scores, per_sample


def score_cmm(preds: list[dict]) -> tuple[dict, list[dict]]:
    per_sample = []
    for pred in preds:
        label = str(pred["meta"]["answer"]).strip().lower()
        parsed = parse_yes_no(pred["output"], protocol="first_word")
        per_sample.append({
            "sample_id": pred["sample_id"],
            "gt": label,
            "pred": parsed,
            "correct": label == parsed,
            "category": pred["meta"]["category"],
            "sub_category": pred["meta"]["sub_category"],
            "granularity": pred["meta"]["granularity"],
            "output": pred["output"],
        })

    def pa_hr(rows):
        yes_rows = [row for row in rows if row["gt"] == "yes"]
        no_rows = [row for row in rows if row["gt"] == "no"]
        count = len(rows)
        return {
            "n": count,
            "accuracy": sum(row["correct"] for row in rows) / count if count else None,
            "PA": (
                sum(row["pred"] == "yes" for row in yes_rows) / len(yes_rows)
                if yes_rows else None),
            "HR": (
                sum(row["pred"] == "no" for row in no_rows) / len(no_rows)
                if no_rows else None),
            "unparseable_ratio": (
                sum(row["pred"] == "unparseable" for row in rows) / count if count else 0.0),
        }

    scores = {
        "overall": pa_hr(per_sample),
        "by_category": {},
        "by_sub_category": {},
        "by_granularity": {},
    }
    for key, field in (
        ("by_category", "category"),
        ("by_sub_category", "sub_category"),
        ("by_granularity", "granularity"),
    ):
        groups = defaultdict(list)
        for row in per_sample:
            groups[row[field]].append(row)
        scores[key] = {name: pa_hr(rows) for name, rows in sorted(groups.items())}
    return scores, per_sample


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--protocol", required=True, choices=["avhbench", "cmm"])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    preds = list(read_jsonl(args.predictions))
    scores, per_sample = (
        score_avhbench(preds) if args.protocol == "avhbench" else score_cmm(preds))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / f"official_{args.protocol}.json", scores)
    write_jsonl(out / f"official_{args.protocol}_per_sample.jsonl", per_sample)
    print(json.dumps(
        {key: value for key, value in scores.items() if key != "by_sub_category"},
        indent=1, ensure_ascii=False)[:2000])


if __name__ == "__main__":
    main()
