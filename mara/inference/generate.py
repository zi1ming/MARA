from __future__ import annotations

import torch

from ..data.prompts import SYSTEM_PROMPT
from .model_io import build_conversation, prepare_inputs


def stop_token_ids(processor) -> list[int]:
    eos_id = getattr(processor.tokenizer, "eos_token_id", None)
    im_end = processor.tokenizer.get_vocab().get("<|im_end|>")
    return [item for item in (eos_id, im_end) if item is not None]


@torch.no_grad()
def greedy_generate(model, processor, question: str, media: dict, media_cfg: dict,
                    device, max_new_tokens: int) -> str:
    conversation = build_conversation(question, media, SYSTEM_PROMPT, media_cfg)
    inputs = prepare_inputs(
        processor, conversation, media_cfg,
        use_audio_in_video=media.get("use_audio_in_video", False),
        add_generation_prompt=True)
    inputs = {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in inputs.items()
    }
    stop = stop_token_ids(processor)
    output = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_audio_in_video=media.get("use_audio_in_video", False),
        eos_token_id=stop or None,
    )
    new_tokens = output[0][inputs["input_ids"].shape[1]:]
    return processor.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
