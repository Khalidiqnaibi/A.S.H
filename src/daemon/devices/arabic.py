"""
src/daemon/devices/arabic.py

C2b (documentation/ideas-2026-11-30b.md, item 27): mixed Arabic and English. People in Palestine say "yalla", "inshallah", "habibi", "shukran" in the middle of an English sentence, and say yes and no in Arabic. Two small things, both
opt-in for the recogniser and harmless for the rest:

    hints(n)            the words (Latin transliteration and Arabic script) worth leaning the recogniser towards, most common first -- added to the vocabulary hint only when cfg.arabic_hints is on
    yes_no(text)        "اه", "ايوه", "aywa", "yalla", "تمام" -> "yes"; "لا", "لأ" -> "no" (so the confirmation questions understand them); anything else is returned unchanged

Not done: a second recognition pass in Arabic when the first is unsure (it needs the recogniser, which this layer does not own).
"""

from __future__ import annotations

import re
from typing import List

# canonical (as said in Latin letters) -> Arabic script
WORDS = [("yalla", "يلا"), ("inshallah", "إن شاء الله"), ("habibi", "حبيبي"), ("shukran", "شكراً"), ("khalas", "خلص"), ("marhaba", "مرحبا"), ("wallah", "والله"), ("mashallah", "ما شاء الله"),
         ("ahlan", "أهلاً"), ("tamam", "تمام"), ("aywa", "ايوه"), ("afwan", "عفواً"), ("sabah el kheir", "صباح الخير"), ("masaa el kheir", "مساء الخير"), ("tfaddal", "تفضل")]
_YES = {"اه", "آه", "ايوه", "أيوه", "ايوة", "نعم", "تمام", "يلا", "aywa", "aiwa", "ayowa", "yalla", "tamam"}
_NO = {"لا", "لأ", "لاء", "la2", "laa"}


def hints(n: int = 8) -> List[str]:
    out: List[str] = []
    for latin, script in WORDS[: max(0, n)]:
        out += [latin, script]
    return out


def yes_no(text: str) -> str:
    """The line with an Arabic yes or no (alone, or as the first word) turned into the English word; unchanged otherwise."""
    t = str(text or "").strip()
    if not t:
        return t
    m = re.match(r"^\W*(\S+)(.*)$", t, re.S)
    if not m:
        return t
    first = m.group(1).strip(".,!?؟،").lower()
    if first in _YES:
        return "yes" + m.group(2)
    if first in _NO:
        return "no" + m.group(2)
    return t
