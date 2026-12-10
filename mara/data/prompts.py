from __future__ import annotations

SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating text and speech."
)

PROTOCOL_SUFFIX = " Answer only Yes/No."

EXPLANATORY_INSTRUCTION = (
    "Answer the question about the video and audio. Give a concise explanatory answer. "
    "For a yes/no question, begin with Yes or No."
)

TRACE_INSTRUCTION = (
    "List the visual parts and the audio parts separately with their states and times, "
    "then the relations between the streams, including their order when it is known, "
    "a combined description, the supported statements, and the final answer."
)

STATUS_PHRASE = {
    "observed": "observed",
    "not_observed": "not observed",
    "possible": "possible",
    "unavailable": "unavailable",
}


def modality_status(sample: dict) -> dict:
    return sample.get("modality_status") or {}


def grounded_answer(sample: dict) -> str:
    return (sample.get("grounded_answer") or "").strip()


def benchmark_format_answer(sample: dict) -> str:
    return (sample.get("benchmark_format_answer") or "").strip()


def raw_answer(sample: dict) -> str:
    return (sample.get("raw_answer") or "").strip()


def statements(sample: dict) -> list:
    return sample.get("statements") or []


def negative_answers(sample: dict) -> list:
    return sample.get("negative_answers") or []


def is_yes_no(text: str) -> bool:
    return text.strip().lower() in ("yes", "no")


def format_short_answer(text: str) -> str:
    value = text.strip()
    if is_yes_no(value):
        return value.capitalize()
    return value


def _fmt_sec(value) -> str:
    number = float(value)
    if abs(number - round(number)) < 0.05:
        return str(int(round(number)))
    return f"{number:.1f}"


def _span_phrase(spans) -> str:
    parts = []
    for span in spans or []:
        start, end = span.get("start_sec"), span.get("end_sec")
        if start is None or end is None:
            continue
        parts.append(f"from {_fmt_sec(start)} s to {_fmt_sec(end)} s")
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def _times_by_concept(sample: dict, modality: str) -> dict:
    evidence = (sample.get("evidence") or {}).get(modality) or {}
    key = "entities" if modality == "visual" else "events"
    found = {}
    for unit in evidence.get(key) or []:
        phrase = _span_phrase(unit.get("time_spans"))
        concept = unit.get("concept")
        if phrase and concept:
            found[concept] = phrase
    return found


def _status_lines(mapping: dict, times: dict) -> list[str]:
    lines = []
    for concept, status in (mapping or {}).items():
        if isinstance(status, dict):
            status = status.get("status", status.get("state", ""))
        line = f"{concept}: {STATUS_PHRASE.get(status, status)}"
        phrase = (times or {}).get(concept)
        if phrase:
            line += ", " + phrase
        lines.append(line)
    return lines


def _relation_lines(sample: dict) -> list[str]:
    rel = (sample.get("evidence") or {}).get("cross_modal_relation") or {}
    status = str(rel.get("related") or "").strip().lower()
    label = {
        "yes": "established",
        "no": "contradicted",
        "uncertain": "unresolved",
    }.get(status, status or "unresolved")
    description = (rel.get("description") or "").strip()
    if not description and not status:
        return ["(no relation)"]
    return [f"{label}: {description}".strip()]


def _temporal_lines(sample: dict) -> list[str]:
    lines = []
    order_phrase = {
        "visual_before_audio": "visual before audio",
        "audio_before_visual": "audio before visual",
        "simultaneous": "simultaneous",
    }
    for relation in (sample.get("evidence") or {}).get("temporal_relations") or []:
        visual = relation.get("visual_part") or ""
        audio = relation.get("audio_part") or ""
        order = order_phrase.get(relation.get("order"), relation.get("order") or "")
        if visual or audio:
            lines.append(f"{visual} / {audio}: {order}".strip())
    return lines


def build_trace_target(sample: dict) -> str:
    ms = modality_status(sample)
    parts = ["[Visual elements]"]
    parts += _status_lines(ms.get("visual") or {}, _times_by_concept(sample, "visual")) or ["(no visual element)"]
    parts.append("[Audio elements]")
    parts += _status_lines(ms.get("audio") or {}, _times_by_concept(sample, "audio")) or ["(no audio element)"]
    parts.append("[Relations]")
    parts += _relation_lines(sample)
    parts += _temporal_lines(sample)
    parts.append("[Description]")
    parts.append((sample.get("description") or "").strip() or "(no description)")
    parts.append("[Supported statements]")
    stmt_lines = []
    for statement in statements(sample):
        text = statement.get("text") if isinstance(statement, dict) else str(statement)
        if text:
            stmt_lines.append(f"- {text}")
    parts += stmt_lines or ["- (no supported statement)"]
    parts.append("[Answer]")
    final = grounded_answer(sample) or benchmark_format_answer(sample)
    parts.append(format_short_answer(final))
    return "\n".join(parts)


def question_for_style(question: str, style: str) -> str:
    if style in ("benchmark", "protocol"):
        text = (question or "").rstrip()
        if text.lower().startswith("describe"):
            return text
        if not text.lower().rstrip(".?! ").endswith("yes or no"):
            text = text + PROTOCOL_SUFFIX
        return text
    if style == "explanatory":
        return EXPLANATORY_INSTRUCTION + "\n\nQuestion: " + question
    if style == "trace":
        return TRACE_INSTRUCTION + "\n\nQuestion: " + question
    return question
