from __future__ import annotations

import argparse
import logging
import math
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from ..config import add_config_args, config_from_args
from ..inference.model_io import load_thinker
from ..utils.io import append_jsonl, read_jsonl, write_json
from ..utils.runmeta import make_run_dir, save_run_meta, set_seed
from .dataset import MaraDataset, collate_passthrough
from .runtime import (
    broadcast_trainable,
    build_lora,
    cosine_scheduler,
    dpo_loss,
    is_main,
    load_trainer_state,
    read_latest,
    save_checkpoint,
    setup_ddp,
    shard_entries,
    sft_loss,
    sync_grads,
    to_device,
)

logger = logging.getLogger("mara.train")

WEIGHTS = ("w_trace", "w_grounded", "w_benchmark", "w_pref")


def main() -> None:
    parser = argparse.ArgumentParser()
    add_config_args(parser)
    parser.add_argument("--train-entries", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg = config_from_args(args)
    train_cfg = cfg["train"]
    rank, world = setup_ddp()
    device = torch.device(
        f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu")
    set_seed(int(cfg["run"]["seed"]) + rank)
    run_dir = make_run_dir(cfg, "train", args.run_name)
    if is_main():
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(message)s",
            handlers=[logging.StreamHandler(), logging.FileHandler(run_dir / "train.log")],
        )
        save_run_meta(run_dir, cfg, extra={"train_entries": args.train_entries})

    model, processor = load_thinker(
        cfg["paths"]["model_path"], device_map={"": device.index or 0})
    model = build_lora(model, train_cfg)
    if is_main():
        model.print_trainable_parameters()

    entries = shard_entries(list(read_jsonl(args.train_entries)), rank, world, int(cfg["run"]["seed"]))
    loader = DataLoader(
        MaraDataset(entries, processor, cfg),
        batch_size=1, shuffle=False, num_workers=2,
        collate_fn=collate_passthrough, pin_memory=False)
    steps_per_epoch = math.ceil(len(entries) / train_cfg["grad_accum"])
    total_steps = steps_per_epoch * int(train_cfg["epochs"])
    optimizer = torch.optim.AdamW(
        [param for param in model.parameters() if param.requires_grad],
        lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"])
    scheduler = cosine_scheduler(optimizer, total_steps, float(train_cfg["warmup_ratio"]))

    start_step, start_cursor, start_epoch = 0, 0, 0
    if args.resume:
        latest = read_latest(run_dir)
        if latest:
            state = load_trainer_state(model, optimizer, scheduler, Path(latest["path"]))
            start_step = state["step"]
            start_cursor = state["cursor"]
            start_epoch = state["epoch"]

    trainable = broadcast_trainable(model, world)
    weights = {key: float(train_cfg.get(key, 0.0)) for key in WEIGHTS}
    step, cursor = start_step, start_cursor
    micro_count, accum_loss, skipped = 0, 0.0, 0
    started = time.time()

    for epoch in range(start_epoch, int(train_cfg["epochs"])):
        for index, batch in enumerate(loader):
            if epoch == start_epoch and index < start_cursor:
                continue
            if batch is None:
                skipped += 1
            else:
                weight = weights.get(batch["weight_key"], 1.0)
                if batch["kind"] == "pref":
                    loss = dpo_loss(
                        model, batch["chosen"], batch["rejected"],
                        float(train_cfg["dpo_beta"]), device)
                else:
                    loss = sft_loss(
                        model, to_device(batch["inputs"], device), batch["labels"].to(device))
                loss = loss * weight / train_cfg["grad_accum"]
                loss.backward()
                accum_loss += float(loss.detach())
            micro_count += 1
            if micro_count % int(train_cfg["grad_accum"]) == 0:
                sync_grads(trainable, world)
                torch.nn.utils.clip_grad_norm_(trainable, train_cfg["max_grad_norm"])
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if is_main() and step % int(train_cfg["log_every"]) == 0:
                    logger.info(
                        "step %d/%d loss %.4f lr %.2e skipped %d",
                        step, total_steps, accum_loss, scheduler.get_last_lr()[0], skipped)
                    append_jsonl(run_dir / "train_metrics.jsonl", {
                        "step": step,
                        "loss": accum_loss,
                        "lr": scheduler.get_last_lr()[0],
                        "time": time.time(),
                    })
                accum_loss = 0.0
                if is_main() and step % int(train_cfg["save_every"]) == 0:
                    save_checkpoint(run_dir, model, optimizer, scheduler, step, epoch, index + 1)
        start_cursor = 0

    if is_main():
        save_checkpoint(run_dir, model, optimizer, scheduler, step, int(train_cfg["epochs"]) - 1, 0)
        write_json(run_dir / "done.json", {"final_step": step, "skipped": skipped, "elapsed_s": time.time() - started})
        logger.info("training done final_step=%d -> %s", step, run_dir)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
