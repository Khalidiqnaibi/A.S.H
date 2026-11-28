"""
src/concepts/naming.py

A concept is named by what it is about, not by the whole sentence that first made it ("c35<What do you see?>", "c201<I can see you look tired today>"). `noun_phrase` keeps the few content words
that carry the topic -- "linux pipes", "chrome tabs", "lease agreement" -- with no model and no tagger: the sentence's function words, its question and order words and its pronouns are dropped,
and the longest run of what is left is the name.
"""

from __future__ import annotations

import re
from typing import List

_FUNCTION = set("""a an the and or but if so then than that this these those it its it's i me my mine you your yours we us our they them their he she him her his hers is am are was were be been being do does did
done have has had having can could will would shall should may might must to of in on at by for with from into onto over under about as not no yes ok okay please just really very also too again still now
what when where who whom whose which why how there here any some more most much many other such only own same""".split())
_ORDER = set("""tell show open close play pause stop start switch look find search learn teach remember remind set turn check clean undo run call try test make give use go take read say list forget mute unmute
see hear know think want need like get let""".split())


def _words(text: str) -> List[str]:
    return re.findall(r"[A-Za-z0-9+#][A-Za-z0-9+#'.-]*", text or "")


def noun_phrase(text: str, max_words: int = 3) -> str:
    """The topic of a sentence in up to `max_words` words; the sentence itself (clipped) when nothing is left to keep."""
    ws = _words(text)
    runs: List[List[str]] = []
    cur: List[str] = []
    for w in ws:
        k = w.lower().strip(".'-")
        if k in _FUNCTION or k in _ORDER or len(k) < 2:
            if cur:
                runs.append(cur)
                cur = []
        else:
            cur.append(w)
    if cur:
        runs.append(cur)
    if not runs:
        return (text or "").strip()[:32]
    best = max(runs, key=lambda r: (len(r), sum(len(x) for x in r)))
    return " ".join(best[:max_words])
