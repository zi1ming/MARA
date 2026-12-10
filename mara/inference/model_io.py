from __future__ import annotations

import hashlib
from pathlib import Path

import torch

AUDIO_CACHE = Path(__file__).resolve().parents[2] / "outputs" / "_audio_cache"


def bounded_audio(path: str, media_cfg: dict | None) -> str:
    if not path or not media_cfg:
        return path
    sample_rate = int(media_cfg.get("audio_sr") or 16000)
    max_seconds = float(media_cfg.get("audio_max_seconds") or 30)
    import soundfile as sf
    info = sf.info(path)
    if info.samplerate == sample_rate and info.duration <= max_seconds + 1e-3:
        return path
    AUDIO_CACHE.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(f"{path}|{sample_rate}|{max_seconds}".encode()).hexdigest()
    dest = AUDIO_CACHE / f"{key}.wav"
    if dest.exists():
        return str(dest)
    data, file_rate = sf.read(path, always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if file_rate != sample_rate:
        import numpy as np
        duration = len(data) / float(file_rate)
        count = max(1, int(round(duration * sample_rate)))
        positions = np.linspace(0, len(data) - 1, count)
        data = np.interp(positions, np.arange(len(data)), data).astype("float32")
    limit = int(sample_rate * max_seconds)
    data = data[:limit]
    sf.write(str(dest), data, sample_rate)
    return str(dest)


def load_thinker(model_path: str, device_map: str | dict = "auto",
                 attn_implementation: str = "sdpa", dtype=torch.bfloat16):
    from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration
    processor = Qwen2_5OmniProcessor.from_pretrained(model_path)
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        model_path, torch_dtype=dtype, device_map=device_map,
        attn_implementation=attn_implementation)
    model.eval()
    return model, processor


def build_conversation(question: str, media: dict, system_prompt: str,
                       media_cfg: dict | None = None) -> list[dict]:
    content = []
    if media.get("video"):
        video = {"type": "video", "video": media["video"]}
        if media_cfg:
            video["fps"] = float(media_cfg["video_fps"])
            video["min_frames"] = int(media_cfg["video_min_frames"])
            video["max_frames"] = int(media_cfg["video_max_frames"])
            max_pixels = int(media_cfg.get("video_max_pixels") or 0)
            if max_pixels > 0:
                video["max_pixels"] = max_pixels
        content.append(video)
    if media.get("audio"):
        content.append({"type": "audio", "audio": bounded_audio(media["audio"], media_cfg)})
    content.append({"type": "text", "text": question})
    return [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": content},
    ]


def prepare_inputs(processor, conversation: list[dict], media_cfg: dict,
                   use_audio_in_video: bool, add_generation_prompt: bool = True,
                   target_text: str | None = None):
    from qwen_omni_utils import process_mm_info

    text = processor.apply_chat_template(
        conversation, add_generation_prompt=add_generation_prompt, tokenize=False)
    if isinstance(text, list):
        text = text[0]
    audios, images, videos = process_mm_info(conversation, use_audio_in_video=use_audio_in_video)
    if target_text is None:
        return processor(
            text=text, audio=audios, images=images, videos=videos,
            return_tensors="pt", padding=True, use_audio_in_video=use_audio_in_video)
    full_text = text + target_text + "<|im_end|>\n"
    inputs = processor(
        text=full_text, audio=audios, images=images, videos=videos,
        return_tensors="pt", padding=True, use_audio_in_video=use_audio_in_video)
    prompt_only = processor(
        text=text, audio=audios, images=images, videos=videos,
        return_tensors="pt", padding=True, use_audio_in_video=use_audio_in_video)
    labels = inputs["input_ids"].clone()
    prompt_len = prompt_only["input_ids"].shape[1]
    labels[:, :prompt_len] = -100
    if "attention_mask" in inputs:
        labels[inputs["attention_mask"] == 0] = -100
    return inputs, labels


def train_media_cfg(cfg: dict) -> dict:
    media_cfg = dict(cfg["media"])
    for key in ("video_fps", "video_max_frames", "video_min_frames", "video_max_pixels"):
        value = cfg["train"].get(key)
        if value:
            media_cfg[key] = value
    return media_cfg
