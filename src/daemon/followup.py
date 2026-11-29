"""
src/daemon/followup.py

The short lines that only make sense after the last answer -- 28-29 Nov, real ones that reached the language model (which made up a story about them):

    "what about now" / "and now?" / "how is it now"      the last question again, asked now
    "what does that mean" / "what does that eman"       the terms in the last answer, looked up in what ASH learned and its knowledge pack

    kind(text)                       "again" | "meaning" | None
    terms(reply)                     the words in a reply worth looking up, rarest first
"""

from __future__ import annotations

import re
from typing import List, Optional

_Q = r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:so|and|ok(?:ay)?|but)[,\s]+)*"
_AGAIN = re.compile(_Q + r"(?:(?:what|how)(?:'s|\s+is|\s+about|\s+are)?\s+(?:it\s+|that\s+|things\s+|they\s+)?(?:about\s+)?now|now\s+then|and\s+now|now)\W*$", re.I)
_MEANING = re.compile(_Q + r"(?:what\s+(?:does|do)\s+(?:that|it|this|they)\s+(?:mean|eman|meen|men)|what\s+do\s+you\s+mean(?:\s+by\s+(?:that|it))?|(?:explain|clarify)\s+(?:that|it|this)(?:\s+(?:to\s+me|please))?|what\s+does\s+that\s+word\s+mean)\W*$", re.I)
_COMMON = set("""about after again against because before between could during every first from having into other should there these those through under until where which while would your their theirs
something someone anything everything nothing really actually already always never might maybe""".split())


def kind(text: str) -> Optional[str]:
    t = (text or "").strip()
    if not t or len(t) > 60:
        return None
    if _MEANING.match(t):
        return "meaning"
    if _AGAIN.match(t):
        return "again"
    return None


def terms(reply: str, limit: int = 6) -> List[str]:
    """Words in a reply that could be looked up: five letters or more, not everyday, longest first."""
    seen, out = set(), []
    for w in re.findall(r"[A-Za-z][A-Za-z+#-]{4,}", reply or ""):
        k = w.lower()
        if k in _COMMON or k in seen:
            continue
        seen.add(k)
        out.append(w)
    return sorted(out, key=lambda x: -len(x))[:limit]
