from __future__ import annotations

from torch.utils.data import Dataset

from ..data.prompts import SYSTEM_PROMPT
from ..inference.model_io import build_conversation, prepare_inputs, train_media_cfg


class MaraDataset(Dataset):
    def __init__(self, entries: list[dict], processor, cfg: dict):
        self.entries = entries
        self.processor = processor
        self.cfg = cfg
        self.max_seq_len = int(cfg["train"]["max_seq_len"])
        self.media_cfg = train_media_cfg(cfg)

    def __len__(self) -> int:
        return len(self.entries)

    def encode(self, media: dict, question: str, target: str):
        conversation = build_conversation(question, media, SYSTEM_PROMPT, self.media_cfg)
        inputs, labels = prepare_inputs(
            self.processor, conversation, self.media_cfg,
            use_audio_in_video=bool(media.get("use_audio_in_video", False)),
            add_generation_prompt=True, target_text=target)
        if inputs["input_ids"].shape[1] > self.max_seq_len:
            return None
        return dict(inputs), labels

    def __getitem__(self, idx: int):
        entry = self.entries[idx]
        media = dict(entry["media"])
        if entry["kind"] == "pref":
            chosen = self.encode(media, entry["question"], entry["chosen"])
            rejected = self.encode(media, entry["question"], entry["rejected"])
            if chosen is None or rejected is None:
                return None
            return {
                "kind": "pref",
                "weight_key": entry["weight_key"],
                "uid": entry["uid"],
                "chosen": chosen,
                "rejected": rejected,
            }
        encoded = self.encode(media, entry["question"], entry["target"])
        if encoded is None:
            return None
        inputs, labels = encoded
        return {
            "kind": "sft",
            "weight_key": entry["weight_key"],
            "uid": entry["uid"],
            "inputs": inputs,
            "labels": labels,
        }


def collate_passthrough(batch):
    return batch[0] if batch else None
