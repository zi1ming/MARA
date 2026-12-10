from __future__ import annotations

import subprocess
import wave
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[2] / "assets"
BLACK_MP4 = ASSETS / "black.mp4"
SILENCE_WAV = ASSETS / "silence.wav"


def ensure_corruption_media() -> tuple[str, str]:
    ASSETS.mkdir(parents=True, exist_ok=True)
    if not SILENCE_WAV.exists():
        with wave.open(str(SILENCE_WAV), "w") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(16000)
            handle.writeframes(b"\x00\x00" * 16000)
    if not BLACK_MP4.exists():
        subprocess.check_call([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=black:s=256x256:r=1",
            "-t", "1", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(BLACK_MP4),
        ])
    return str(BLACK_MP4), str(SILENCE_WAV)


def _stream_from_path(sample: dict) -> str:
    task = (sample.get("source_task_label") or "").lower()
    path = " ".join([
        (sample.get("media") or {}).get("video_path") or "",
        (sample.get("media") or {}).get("audio_path") or "",
    ]).lower()
    if "language" in path:
        return "language"
    if "ignore_audio" in path or "audio-driven video" in task:
        return "video"
    if "ignore_visual" in path or "video-driven audio" in task:
        return "audio"
    return "both"


def relevant_stream(sample: dict) -> str:
    intent = (sample.get("question_intent") or "").upper()
    if intent == "AUDIO_OBSERVATION_QUERY":
        return "audio"
    if intent == "VISUAL_OBSERVATION_QUERY":
        return "video"
    asked = (sample.get("relevant_modality") or "").strip().lower()
    if asked in ("audio", "video", "both", "language"):
        return asked
    return _stream_from_path(sample)
