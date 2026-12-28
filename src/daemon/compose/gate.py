"""
src/daemon/compose/gate.py

Before the model is asked to plan, a cheap look at whether the line could be a task at all: something to watch for, to do when something happens, to do at a time or every so often, or a question
about what was observed. This is only a gate -- what the task IS is decided by the planner, against the blocks -- so it is generous, and gets its bar from examples, not from words.
"""

from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger("ash.daemon.compose.gate")

SEEDS = [
    "I'll be away until 7, tell me if anyone comes into the room",
    "let me know if you hear a knock while I'm out",
    "tell me when my battery drops below 20 percent",
    "when the download finishes close the browser and tell me",
    "every hour remind me to stretch until six",
    "at 8 summarize my new email and read it to me",
    "tell me if anyone uses this computer while I'm gone",
    "keep an eye on the door for two hours",
    "if the CPU stays above 90 percent for a while, tell me",
    "when chrome closes let me know",
    "text me if the room gets noisy tonight",
    "after the render finishes close the app",
    "tell me who came into the room last night",
    "did anything happen while I was out",
    "remind me every 30 minutes to drink water until noon",
    "if my battery gets low while I'm out, message my phone",
    "when report.docx changes, tell me",
    "watch the folder for new files and tell me when one arrives",
    "check the weather every morning at 7 and tell me if it will rain",
    "if I've been idle for ten minutes tell me",
    "copy the total from this page into my notes",
    "find the lease, pull out the pet rules and copy them",
    "open my timetable file, pick out the friday classes and copy them",
]
_WHEN = re.compile(r"\b(?:until|till|when|whenever|if|every|after|once|while|before|by)\b|\bat\s+\d", re.I)
_CHAIN = re.compile(r"\b(?:find|open|read|get)\b.{3,}(?:,|\band\b|\bthen\b).{0,80}\b(?:copy|pull\s+out|pick\s+out|extract|send|tell)\b", re.I)
_INTO = re.compile(r"\b(?:copy|put|add|save)\b.{3,}\b(?:in|into|to)\s+my\s+notes\b.*|\b(?:copy|put|add|save)\b.{3,}\bfrom\s+(?:this|the)\s+(?:page|screen|file)\b", re.I)
_DO = re.compile(r"\b(?:tell|let\s+me\s+know|notify|remind|alert|warn|text|message|ping|close|open|turn|watch|report|summari[sz]e|read|check|keep\s+an\s+eye|look\s+out)\b", re.I)


def looks_like_task(rt: Any, text: str) -> bool:
    t = (text or "").strip()
    if len(t.split()) < 4 or len(t) > 240:
        return False
    if getattr(rt.cfg, "chooser_embed", None) is not None:
        try:
            from ..nlu.chooser import NONE
            from ..nlu.meaning import NONE as ORDINARY
            ch = rt.chooser("compose_gate", {"task": list(SEEDS), NONE: list(ORDINARY)}, accept=rt.cfg.route_accept, margin=0.0)
            if ch is not None:
                scores = dict(ch.classify(t).scores)
                return scores.get("task", 0.0) >= max(0.55, scores.get(NONE, 0.0))
        except Exception:
            logger.debug("compose gate failed", exc_info=True)
    return bool(_INTO.search(t) or _CHAIN.search(t) or (_WHEN.search(t) and _DO.search(t)))
