"""
src/daemon/learn/videonotes.py

S7 of documentation/plan-2026-11-30-remaining.md: notes from the video in front. "Take notes from this video" / "save what he said about stacks as a note": the key sentences of the video's captions (or, when
YouTube withholds them, its title and description), or the sentences about the topic named, kept as one note under the video's title, readable later with the ordinary "what did I note about ...".

    topic_of(text)                          the thing after "about" ("what he said about stacks") or ""
    body(title, text, topic, n)             the note's text, or "" when there is nothing to keep
"""

from __future__ import annotations

import re
from typing import List

from ..companion import thinking

_TOPIC = re.compile(r"\b(?:about|on|regarding|covering)\s+(?:the\s+|a\s+|an\s+)?(?P<t>[\w' -]{2,40}?)(?:\s+(?:as|in|for|into)\s+(?:a\s+)?(?:note|notes))?\W*$", re.I)


def topic_of(text: str) -> str:
    m = _TOPIC.search((text or "").strip())
    t = (m.group("t").strip(" .") if m else "")
    return "" if re.fullmatch(r"(?:this|that|it|the\s+video|this\s+video)", t, re.I) else t


def body(title: str, text: str, topic: str = "", n: int = 3) -> str:
    sents = thinking.sentences(text or "")
    if topic:
        ws = [w for w in re.findall(r"[a-z0-9']{3,}", topic.lower())]
        hit = [s for s in sents if ws and all(w[:max(3, len(w) - 1)] in s.lower() for w in ws)] or [s for s in sents if any(w[:max(3, len(w) - 1)] in s.lower() for w in ws)]
        pts = hit[:n]
    else:
        pts = thinking.points([text or ""], n)
    if not pts:
        return ""
    head = f"From “{title}”" + (f" about {topic}" if topic else "") + ": "
    return head + " / ".join(p.strip() for p in pts)
