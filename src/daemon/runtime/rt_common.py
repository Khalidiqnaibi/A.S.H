"""Module-level helpers and constants shared by the runtime and its mixins (rt_*.py)."""

from __future__ import annotations

import logging
import re


try:
    from src.brain.memory_engine import is_failure_text
except Exception:                                        # pragma: no cover
    def is_failure_text(text) -> bool:
        return isinstance(text, str) and text.strip().startswith(("[LLM]", "Error calling"))

logger = logging.getLogger("ash.daemon.ambient")

def clip_reply(text: str, limit: int) -> str:
    """Cut a reply to `limit` characters at the end of a sentence.

    This used to be text[:limit], which ended a long answer in the middle of
    a word -- "...represent the en" -- and that string was then spoken aloud.
    A sentence boundary if one falls in the back half of the allowance, else
    the last space with an ellipsis, so it never stops mid-word.
    """
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    head = text[:limit]
    # A list marker ("1.") is a full stop that is not the end of anything.
    ends = [m.end() for m in re.finditer(r"[.!?](?:[\"')\]]*)(?=\s|$)", head)
            if not re.search(r"(?:^|\s)\d{1,2}$", head[:m.start()])]
    if ends and ends[-1] >= limit * 0.4:
        return head[:ends[-1]].rstrip()
    return head.rsplit(" ", 1)[0].rstrip(" ,;:") + "..."

NO_MODEL_TEXT = "My brain's not answering right now. Give it a minute and ask me again."

class _Cues:
    """The thinking cue and the 'still working on it' after it: one cancel() stops both."""

    def __init__(self):
        self.cancelled = False
        self._timers = []

    def add(self, t):
        if self.cancelled:
            return
        t.daemon = True
        self._timers.append(t)
        t.start()

    def cancel(self):
        self.cancelled = True
        for t in self._timers:
            t.cancel()

_ON_THIS_PC = r"(?:\s+on\s+(?:my\s+|the\s+|this\s+)?(?:disk|drive|pc|computer|laptop|ssd|c:))"

_STORAGE = re.compile(r"\b(?:free\s+up|clean\s+up|clear\s+(?:up\s+)?)\s*(?:some\s+|more\s+)?"
                      r"(?:disk\s+|drive\s+|storage\s+)?space\b"
                      # "make some space on the shelf" is not about the disk: "make" / "get back" need the disk named
                      r"|\b(?:make|get\s+(?:back\s+)?)\s*(?:some\s+|more\s+)?(?:(?:disk|drive|storage)\s+space\b|space" + _ON_THIS_PC + r")"
                      r"|\b(?:storage|disk|drive)\s+(?:space\s+)?(?:recommendations?|advice|tips|suggestions?)\b"
                      r"|\bwhat(?:'s|\s+is)\s+(?:using|taking\s+up|eating(?:\s+up)?)\s+(?:all\s+)?(?:my\s+|the\s+)?"
                      r"(?:disk|storage|space|drive)\b"
                      r"|\b(?:running|low)\s+(?:out\s+of|on)\s+(?:(?:disk|storage)\s+space\b|space" + _ON_THIS_PC + r")"
                      # "what's your recommendation for the storage allocation in this system?"
                      r"|\b(?:recommend\w*|advice|advise|suggest\w*|tips?)\b[^.?!]{0,30}\b(?:storage|disk\s+space|"
                      r"drive\s+space|hard\s+drive|ssd)\b"
                      r"|\b(?:storage|disk)\s+(?:allocation|usage|situation|status)\b", re.I)

_ADVICE = re.compile(r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:so\s+|ok(?:ay)?\s+|then\s+)?"
                     r"(?:what\s+(?:do|would)\s+you\s+(?:recommend|suggest|advise)|what\s+should\s+i\s+do"
                     r"|what\s+can\s+i\s+do|any\s+(?:recommendations?|suggestions?|ideas|advice|tips)"
                     r"|(?:your\s+)?recommendations?|how\s+(?:do|can)\s+i\s+fix\s+(?:it|that|this))"
                     r"(?:\s+(?:about\s+(?:it|that|this)|then|now|ash))*\s*[?.!]*\s*$", re.I)

REPHRASED = 0.5            # word overlap that makes a later line a rewording of an earlier one

def _similar(a: str, b: str) -> float:
    from src.brain.corrections import similarity
    return similarity(a, b)

def _as_you(sentence: str) -> str:
    """'Omar is the user's cousin.' as said back to the user."""
    s = re.sub(r"\bThe user's\b", "Your", sentence)
    s = re.sub(r"\bthe user's\b", "your", s)
    s = re.sub(r"\bthe user\b", "you", s, flags=re.I)
    return re.sub(r"\byou (loves|likes|hates|dislikes)\b", lambda m: "you " + m.group(1)[:-1], s)

_WAIT_FILLERS = frozenset(("let me see.", "give me a second.", "one moment.", "hmm.", "let me think.", "just a second.", "let me check.", "one sec."))
