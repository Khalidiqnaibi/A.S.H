"""
src/daemon/voice/lexicon.py

C1 of documentation/plan-2026-11-30-remaining.md: a pronunciation dictionary. "Say Iqnaibi as ick-nay-bee" / "pronounce Khalid like kah-leed" / "Immortal is pronounced im-mor-tal" keeps the respelling; every line ASH
SPEAKS (not the text on screen, which stays as written) has the word swapped for it before it reaches the voice. Whole words only, any case. Kept in state/lexicon.json, listed by "which words have you
learned to pronounce", dropped by "forget how to pronounce X".

    Lexicon(path).add(word, say_as) / .remove(word) / .apply(text) / .rows()
    parse(text) -> (word, say_as) | None
    asks_list(text) / forget_word(text)
"""

from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional, Tuple

_LEAD = r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:so|and|also|okay|ok|no)[,\s]+)*(?:please\s+)?"
_FRAMES = [
    re.compile(_LEAD + r"(?:pronounce|say|read|spell\s+out)\s+[\"“']?(?P<w>[\w'-]{2,30})[\"”']?\s+(?:as|like)\s+[\"“']?(?P<s>[\w' -]{2,40}?)[\"”']?\W*$", re.I),
    re.compile(_LEAD + r"(?:it's|it\s+is|that's|that\s+is)?\s*[\"“']?(?P<w>[\w'-]{2,30})[\"”']?\s+(?:is|are)\s+(?:actually\s+)?(?:pronounced|said|read)\s+(?:as\s+|like\s+)?[\"“']?(?P<s>[\w' -]{2,40}?)[\"”']?\W*$", re.I),
    re.compile(_LEAD + r"(?:the\s+)?(?:right\s+|correct\s+|proper\s+)?pronunciation\s+of\s+[\"“']?(?P<w>[\w'-]{2,30})[\"”']?\s+is\s+[\"“']?(?P<s>[\w' -]{2,40}?)[\"”']?\W*$", re.I),
]
_LIST = re.compile(_LEAD + r"(?:which|what)\s+words\s+(?:have\s+you\s+learned\s+to\s+pronounce|do\s+you\s+(?:pronounce|say)\s+(?:differently|specially))\W*$|" + _LEAD + r"(?:show|list)\s+(?:me\s+)?(?:my\s+)?pronunciations?\W*$", re.I)
_FORGET = re.compile(_LEAD + r"(?:forget|drop|stop\s+using)\s+(?:how\s+(?:to|i|you)\s+(?:pronounce|say)\s+|the\s+pronunciation\s+of\s+)[\"“']?(?P<w>[\w'-]{2,30})[\"”']?\W*$", re.I)


def parse(text: str) -> Optional[Tuple[str, str]]:
    t = (text or "").strip()
    if len(t) > 140:
        return None
    for rx in _FRAMES:
        m = rx.match(t)
        if m:
            w, s = m.group("w").strip(), re.sub(r"\s+", " ", m.group("s")).strip()
            if w.lower() != s.lower() and not re.fullmatch(r"(?:it|that|this|them|something|nothing|you|me)", w, re.I):
                return w, s
    return None


def asks_list(text: str) -> bool:
    return bool(_LIST.match((text or "").strip()))


def forget_word(text: str) -> Optional[str]:
    m = _FORGET.match((text or "").strip())
    return m.group("w") if m else None


class Lexicon:
    def __init__(self, path: Optional[str] = None):
        self.path = path
        self.words: Dict[str, str] = {}
        if path and os.path.exists(path):
            try:
                self.words = json.load(open(path, encoding="utf-8"))
            except (OSError, ValueError):
                self.words = {}

    def save(self) -> None:
        if not self.path:
            return
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            tmp = self.path + ".tmp"
            json.dump(self.words, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
            os.replace(tmp, self.path)
        except OSError:
            pass

    def add(self, word: str, say_as: str) -> None:
        self.words[word.lower()] = say_as
        self.save()

    def remove(self, word: str) -> bool:
        gone = self.words.pop(word.lower(), None) is not None
        if gone:
            self.save()
        return gone

    def apply(self, text: str) -> str:
        if not self.words or not text:
            return text
        out = text
        for w, s in self.words.items():
            out = re.sub(r"(?<![\w'-])" + re.escape(w) + r"(?:'s)?(?![\w-])", lambda m, s=s: s + ("'s" if m.group(0).lower().endswith("'s") else ""), out, flags=re.I)
        return out

    def rows(self) -> List[Tuple[str, str]]:
        return sorted(self.words.items())
