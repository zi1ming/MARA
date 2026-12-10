                       
from __future__ import annotations

import re

YES = {
    "yes", "y", "true",
    "\u662f", "\u5bf9", "\u6b63\u786e",
}
NO = {
    "no", "n", "false",
    "\u5426", "\u4e0d", "\u4e0d\u662f", "\u4e0d\u5bf9", "\u9519\u8bef",
}


def parse_yes_no(text: str, protocol: str = "anywhere") -> str:
    t = (text or "").strip()
    if not t:
        return "unparseable"
    if protocol == "first_word":
        first = re.split(r"[\s,.;:!?\u3002\uff01\uff1f\u3001]+", t, maxsplit=1)[0]
        first = first.strip("\"'`*\uff08\uff09()[]").lower()
        if first in YES:
            return "yes"
        if first in NO:
            return "no"
        return "unparseable"

    first = re.split(r"[.!?\u3002\uff01\uff1f\n]", t)[0].lower()
    tokens = re.findall(r"[a-zA-Z\u4e00-\u9fff]+", first)
    for tok in tokens[:8]:
        tl = tok.lower()
        if tl in YES:
            return "yes"
        if tl in NO:
            return "no"
    low = t.lower()
    if re.search(r"\byes\b", low):
        return "yes"
    if re.search(r"\bno\b", low):
        return "no"
    return "unparseable"
