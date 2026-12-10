from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

from ..utils.io import write_json

LORA_TARGET_REGEX = r"model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"


def is_main() -> bool:
    return (not dist.is_initialized()) or dist.get_rank() == 0


def setup_ddp() -> tuple[int, int]:
    if "RANK" in os.environ:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.cuda.set_device(rank % torch.cuda.device_count())
    else:
        rank, world = 0, 1
    return rank, world


def to_device(obj, device):
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, dict):
        return {key: to_device(value, device) for key, value in obj.items()}
    return obj


def sft_loss(model, inputs: dict, labels: torch.Tensor) -> torch.Tensor:
    logits = model(**inputs).logits[:, :-1]
    target = labels[:, 1:]
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)).float(),
        target.reshape(-1),
        ignore_index=-100,
    )


def seq_logprob(model, inputs: dict, labels: torch.Tensor) -> torch.Tensor:
    logits = model(**inputs).logits[:, :-1].float()
    target = labels[:, 1:]
    mask = target != -100
    gathered = torch.log_softmax(logits, dim=-1).gather(
        -1, target.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    return (gathered * mask).sum()


def dpo_loss(model, chosen, rejected, beta: float, device) -> torch.Tensor:
    chosen_inputs, chosen_labels = chosen
    rejected_inputs, rejected_labels = rejected
    chosen_inputs = to_device(chosen_inputs, device)
    rejected_inputs = to_device(rejected_inputs, device)
    chosen_labels = chosen_labels.to(device)
    rejected_labels = rejected_labels.to(device)
    policy_chosen = seq_logprob(model, chosen_inputs, chosen_labels)
    policy_rejected = seq_logprob(model, rejected_inputs, rejected_labels)
    base = model.module if hasattr(model, "module") else model
    with torch.no_grad(), base.disable_adapter():
        reference_chosen = seq_logprob(model, chosen_inputs, chosen_labels)
        reference_rejected = seq_logprob(model, rejected_inputs, rejected_labels)
    logit = beta * (
        (policy_chosen - reference_chosen) - (policy_rejected - reference_rejected)
    )
    return -F.logsigmoid(logit)


def reference_logprob(model, inputs: dict, labels: torch.Tensor) -> torch.Tensor:
    base = model.module if hasattr(model, "module") else model
    with torch.no_grad(), base.disable_adapter():
        return seq_logprob(model, inputs, labels)


def save_checkpoint(run_dir: Path, model, optimizer, scheduler, step: int,
                    epoch: int, cursor: int, keep: int = 3) -> None:
    base = model.module if hasattr(model, "module") else model
    ckpt_dir = run_dir / "checkpoints" / f"step_{step:06d}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    base.save_pretrained(ckpt_dir / "adapter")
    torch.save({
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "step": step,
        "epoch": epoch,
        "cursor": cursor,
        "rng_python": random.getstate(),
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }, ckpt_dir / "trainer_state.pt")
    write_json(run_dir / "checkpoints" / "latest.json", {"step": step, "path": str(ckpt_dir)})
    all_ckpts = sorted((run_dir / "checkpoints").glob("step_*"))
    for old in all_ckpts[:-keep]:
        import shutil
        shutil.rmtree(old, ignore_errors=True)


def build_lora(model, train_cfg: dict, dropout: float | None = None):
    from peft import LoraConfig, get_peft_model
    lora = LoraConfig(
        r=train_cfg["lora_r"],
        lora_alpha=train_cfg["lora_alpha"],
        lora_dropout=train_cfg["lora_dropout"] if dropout is None else dropout,
        bias="none",
        target_modules=LORA_TARGET_REGEX,
        task_type=None,
    )
    model = get_peft_model(model, lora)
    if train_cfg["gradient_checkpointing"]:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    return model


def cosine_scheduler(optimizer, total_steps: int, warmup_ratio: float):
    from transformers import get_cosine_schedule_with_warmup
    warmup = int(total_steps * warmup_ratio)
    return get_cosine_schedule_with_warmup(optimizer, warmup, max(total_steps, 1))


def shard_entries(entries: list, rank: int, world: int, seed: int) -> list:
    rng = random.Random(seed)
    ordered = list(entries)
    rng.shuffle(ordered)
    shard = ordered[rank::world]
    if world > 1 and shard:
        width = math.ceil(len(ordered) / world)
        while len(shard) < width:
            shard.append(shard[len(shard) % len(shard)])
    return shard


def load_trainer_state(model, optimizer, scheduler, ckpt_dir: Path) -> dict:
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    set_peft_model_state_dict(model, load_file(ckpt_dir / "adapter" / "adapter_model.safetensors"))
    state = torch.load(ckpt_dir / "trainer_state.pt", weights_only=False)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    random.setstate(state["rng_python"])
    torch.set_rng_state(state["rng_torch"])
    return state


def broadcast_trainable(model, world: int) -> list:
    trainable = [param for param in model.parameters() if param.requires_grad]
    if world > 1:
        for param in trainable:
            dist.broadcast(param.data, src=0)
    return trainable


def sync_grads(trainable: list, world: int) -> None:
    if world == 1:
        return
    for param in trainable:
        if param.grad is None:
            param.grad = torch.zeros_like(param)
        dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
        param.grad /= world


def read_latest(run_dir: Path) -> dict | None:
    path = run_dir / "checkpoints" / "latest.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())
