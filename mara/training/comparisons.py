from __future__ import annotations

import argparse
import logging
import math
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from ..config import add_config_args, config_from_args
from ..data.build_training import iter_preference_pairs
from ..data.loaders import load_annotations
from ..data.prompts import question_for_style
from ..inference.model_io import load_thinker
from ..utils.io import append_jsonl, write_json
from ..utils.runmeta import make_run_dir, save_run_meta, set_seed
from .corrupt import ensure_corruption_media, relevant_stream
from .dataset import MaraDataset, collate_passthrough
from .runtime import (
    broadcast_trainable,
    build_lora,
    cosine_scheduler,
    is_main,
    reference_logprob,
    save_checkpoint,
    seq_logprob,
    setup_ddp,
    shard_entries,
    sync_grads,
    to_device,
)

logger = logging.getLogger("mara.comparisons")

BETA = 0.1
INVARIANCE = 0.02
SENSITIVITY = 0.05
LANGUAGE_PRIOR = 0.05


class PairDataset(Dataset):
    def __init__(self, pairs: list[tuple], processor, cfg: dict, black: str, silence: str):
        self.pairs = pairs
        self.encoder = MaraDataset([], processor, cfg)
        self.black = black
        self.silence = silence

    def __len__(self) -> int:
        return len(self.pairs)

    def _full_media(self, sample: dict) -> dict:
        from ..data.build_training import media_entry
        return media_entry(sample, self.encoder.cfg)

    def _put(self, packed: dict, key: str, media: dict, question: str, text: str) -> None:
        encoded = self.encoder.encode(media, question, text)
        if encoded is not None:
            packed[key] = encoded

    def __getitem__(self, idx: int):
        sample, chosen, negative = self.pairs[idx]
        rejected = (negative.get("text") or "").strip()
        if not chosen or not rejected or chosen == rejected:
            return None
        question = question_for_style(
            sample.get("original_question") or sample.get("question") or "", "grounded")
        full = self._full_media(sample)
        packed = {}
        self._put(packed, "full_pos", full, question, chosen)
        self._put(packed, "full_neg", full, question, rejected)
        if "full_pos" not in packed or "full_neg" not in packed:
            return None
        if full.get("video"):
            no_video = dict(full, video=self.black)
            if full.get("use_audio_in_video"):
                no_video["use_audio_in_video"] = False
            self._put(packed, "black_pos", no_video, question, chosen)
            self._put(packed, "black_neg", no_video, question, rejected)
        if full.get("audio") or full.get("use_audio_in_video"):
            no_audio = dict(full, audio=self.silence, use_audio_in_video=False)
            self._put(packed, "silent_pos", no_audio, question, chosen)
            self._put(packed, "silent_neg", no_audio, question, rejected)
        text_only = {"video": None, "audio": None, "use_audio_in_video": False}
        self._put(packed, "text_pos", text_only, question, chosen)
        self._put(packed, "text_neg", text_only, question, rejected)
        return {
            "uid": f"{sample['id']}::pref::{negative.get('error_type', 'UNK')}",
            "rel": relevant_stream(sample),
            "packed": packed,
        }


def _pair_logprob(model, pair, device) -> torch.Tensor:
    inputs, labels = pair
    return seq_logprob(model, to_device(inputs, device), labels.to(device))


def _reference_pair(model, pair, device) -> torch.Tensor:
    inputs, labels = pair
    return reference_logprob(model, to_device(inputs, device), labels.to(device))


def _dpo_term(model, chosen, rejected, device) -> torch.Tensor:
    policy_chosen = _pair_logprob(model, chosen, device)
    policy_rejected = _pair_logprob(model, rejected, device)
    reference_chosen = _reference_pair(model, chosen, device)
    reference_rejected = _reference_pair(model, rejected, device)
    logit = BETA * ((policy_chosen - reference_chosen) - (policy_rejected - reference_rejected))
    return -F.logsigmoid(logit)


def omnidpo_losses(model, batch, device):
    packed = batch["packed"]
    yield _dpo_term(model, packed["full_pos"], packed["full_neg"], device)
    if "black_pos" in packed:
        yield _dpo_term(model, packed["full_pos"], packed["black_pos"], device)
    if "silent_pos" in packed:
        yield _dpo_term(model, packed["full_pos"], packed["silent_pos"], device)


def moddpo_loss(model, batch, device) -> torch.Tensor:
    packed = batch["packed"]
    relation = batch["rel"]
    policy_chosen = _pair_logprob(model, packed["full_pos"], device)
    policy_rejected = _pair_logprob(model, packed["full_neg"], device)
    reference_chosen = _reference_pair(model, packed["full_pos"], device)
    reference_rejected = _reference_pair(model, packed["full_neg"], device)
    logit = BETA * ((policy_chosen - reference_chosen) - (policy_rejected - reference_rejected))
    irrelevant = relevant = None
    if relation == "video":
        irrelevant, relevant = "silent", "black"
    elif relation == "audio":
        irrelevant, relevant = "black", "silent"
    if irrelevant is not None and f"{irrelevant}_pos" in packed and f"{irrelevant}_neg" in packed:
        irrelevant_margin = (
            _pair_logprob(model, packed[f"{irrelevant}_pos"], device)
            - _pair_logprob(model, packed[f"{irrelevant}_neg"], device)
        )
        logit = logit - INVARIANCE * irrelevant_margin
    if relevant is not None and f"{relevant}_pos" in packed and f"{relevant}_neg" in packed:
        relevant_margin = (
            _pair_logprob(model, packed[f"{relevant}_pos"], device)
            - _pair_logprob(model, packed[f"{relevant}_neg"], device)
        )
        logit = logit + SENSITIVITY * relevant_margin
    if "text_pos" in packed and "text_neg" in packed:
        text_gap = _reference_pair(model, packed["text_pos"], device) - _reference_pair(
            model, packed["text_neg"], device)
        logit = logit - LANGUAGE_PRIOR * text_gap
    return -F.logsigmoid(logit)


def main() -> None:
    parser = argparse.ArgumentParser()
    add_config_args(parser)
    parser.add_argument("--method", required=True, choices=("omnidpo", "moddpo"))
    parser.add_argument("--dataset", required=True, choices=("avhbench", "cmm"))
    parser.add_argument("--run-name", required=True)
    args = parser.parse_args()
    cfg = config_from_args(args)
    train_cfg = cfg["train"]
    rank, world = setup_ddp()
    device = torch.device(
        f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu")
    set_seed(int(cfg["run"]["seed"]) + rank)
    black, silence = ensure_corruption_media()
    run_dir = make_run_dir(cfg, "train", args.run_name)
    if is_main():
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(message)s",
            handlers=[logging.StreamHandler(), logging.FileHandler(run_dir / "train.log")],
        )
        save_run_meta(run_dir, cfg, extra={"method": args.method, "dataset": args.dataset})
    model, processor = load_thinker(
        cfg["paths"]["model_path"], device_map={"": device.index or 0})
    model = build_lora(model, train_cfg)
    if is_main():
        model.print_trainable_parameters()
    samples = load_annotations(cfg, args.dataset)
    pairs = list(iter_preference_pairs(cfg, samples))
    shard = shard_entries(pairs, rank, world, int(cfg["run"]["seed"]))
    loader = DataLoader(
        PairDataset(shard, processor, cfg, black, silence),
        batch_size=1, shuffle=False, num_workers=2, collate_fn=collate_passthrough)
    total_steps = math.ceil(len(shard) / int(train_cfg["grad_accum"])) * int(train_cfg["epochs"])
    optimizer = torch.optim.AdamW(
        [param for param in model.parameters() if param.requires_grad],
        lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"])
    scheduler = cosine_scheduler(optimizer, total_steps, float(train_cfg["warmup_ratio"]))
    trainable = broadcast_trainable(model, world)
    step, micro, accum, skipped = 0, 0, 0.0, 0
    for _epoch in range(int(train_cfg["epochs"])):
        for batch in loader:
            micro += 1
            if batch is None:
                skipped += 1
            elif args.method == "omnidpo":
                for term in omnidpo_losses(model, batch, device):
                    scaled = term / train_cfg["grad_accum"]
                    scaled.backward()
                    accum += float(scaled.detach())
            else:
                loss = moddpo_loss(model, batch, device) / train_cfg["grad_accum"]
                loss.backward()
                accum += float(loss.detach())
            if micro % int(train_cfg["grad_accum"]) == 0:
                sync_grads(trainable, world)
                torch.nn.utils.clip_grad_norm_(trainable, train_cfg["max_grad_norm"])
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if is_main() and step % int(train_cfg["log_every"]) == 0:
                    logger.info("step %d/%d loss %.4f skipped %d", step, total_steps, accum, skipped)
                    append_jsonl(run_dir / "train_metrics.jsonl", {
                        "step": step, "loss": accum, "lr": scheduler.get_last_lr()[0]})
                accum = 0.0
                if is_main() and step % int(train_cfg["save_every"]) == 0:
                    save_checkpoint(run_dir, model, optimizer, scheduler, step, 0, micro)
    if is_main():
        save_checkpoint(run_dir, model, optimizer, scheduler, step, 0, micro)
        write_json(run_dir / "done.json", {"final_step": step, "skipped": skipped, "method": args.method})
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
