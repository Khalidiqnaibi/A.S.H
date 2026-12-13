"""
src/daemon/agenda/askother.py

"Ask that to Gemini" (1 Dec 15:16, went to the model, which could not do it): hand the last question to another assistant. ASH never sends anything itself -- it opens that assistant's page in the person's own browser
with the question in the address where the site takes one, and ALWAYS puts the question on the clipboard too, so a site that ignores the address is one paste away. Because it sends the person's words to a third party,
it says exactly what it will open and what it will pass on, and does nothing until a yes (jarvis.pending_set).

    assistant(text)            "ask that to Gemini" -> "gemini" (None when none is named)
    last_question(lines)       the last thing the person asked that is not itself about asking another assistant
    url_for(key, question)     the page to open
    NAMES                      key -> how it is said
"""

from __future__ import annotations

import re
import urllib.parse
from typing import Iterable, Optional

NAMES = {"gemini": "Gemini", "chatgpt": "ChatGPT", "claude": "Claude", "copilot": "Copilot", "perplexity": "Perplexity"}
_ALIAS = {"gemini": "gemini", "bard": "gemini", "chatgpt": "chatgpt", "chat gpt": "chatgpt", "chat g p t": "chatgpt", "gpt": "chatgpt", "claude": "claude", "cloud": "claude", "copilot": "copilot",
          "co pilot": "copilot", "perplexity": "perplexity"}
_URLS = {"gemini": "https://gemini.google.com/app", "chatgpt": "https://chatgpt.com/?q=", "claude": "https://claude.ai/new?q=", "copilot": "https://copilot.microsoft.com/?q=",
         "perplexity": "https://www.perplexity.ai/?q="}
_ASKING = re.compile(r"\b(?:ask|put|send|give|pass|see\s+what|check\s+with|run)\b.{0,40}\b(?:gemini|bard|chat\s*gpt|chat\s+g\s+p\s+t|gpt|claude|cloud|co\s*pilot|perplexity)\b", re.I)
_QUESTION = re.compile(r"^\W*(?:(?:and|so|ok(?:ay)?)[,\s]+)*(?:ash[,\s]+)?(?:what|who|whom|whose|which|how|why|when|where|is|are|can|could|do|does|did|would|should|explain|tell\s+me)\b", re.I)


_NOT_AN_ASK = re.compile(r"\b(?:switch|go|jump|change|swap|alt[- ]?tab)\s+(?:over\s+)?to\b|\b(?:open|close|launch|start|quit|exit|shut\s*(?:it\s+)?down|minimi[sz]e|maximi[sz]e|focus)\b|\bthen\b", re.I)


def is_ask(text: str) -> bool:
    """The line asks for something to be handed to an assistant ('ask that to Gemini', 'put that question to ChatGPT'), and is not a command that happens to name one ('tell me the time then switch to Claude then shut down' --
    5 Dec 15:29 and 15:30, the new label took it twice)."""
    t = str(text or "")
    return bool(_ASKING.search(t)) and not _NOT_AN_ASK.search(t)


def assistant(text: str) -> Optional[str]:
    t = " ".join(str(text or "").lower().split())
    for alias in sorted(_ALIAS, key=len, reverse=True):
        if re.search(r"\b" + re.escape(alias) + r"\b", t):
            if alias == "cloud" and not re.search(r"\b(?:ask|to|with|put|send|see\s+what)\s+(?:\w+\s+){0,3}cloud\b", t):
                continue                                          # "switch to cloud" is Claude misheard, but a plain 'cloud' (the weather, storage) is not an assistant
            return _ALIAS[alias]
    return None


def last_question(lines: Iterable[str]) -> str:
    """The last line that was a question (or ended with one), skipping the request to ask another assistant itself and questions about ASH."""
    for ln in reversed([str(x).strip() for x in lines if str(x).strip()]):
        if _ASKING.search(ln) or re.search(r"\b(?:you|your|yourself|ash)\b", ln, re.I) and re.search(r"\b(?:memory|code|mind|learn|know|remember)\b", ln, re.I):
            continue
        if ln.endswith("?") or _QUESTION.match(ln):
            return " ".join(ln.split())[:400]
    return ""


def url_for(key: str, question: str) -> str:
    base = _URLS[key]
    return base + urllib.parse.quote(question) if base.endswith("=") else base
