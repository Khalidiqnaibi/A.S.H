"""
src/daemon/learn/compare.py

"How are linux pipes similar to your pipe tool?" -- a learned concept set beside one of ASH's own features: what they share, what each is, and how close they are. 29 Nov, three attempts at this
("how does that map to what you have", "what are the similarity between them and your pipe tool") named the closest feature and nothing more. No model: the words they have in common, the first
thing each says, and (when the sentence encoder is there) how close they are in meaning.

    compare(name, summary, feature, says, embed=None)    one honest paragraph
"""

from __future__ import annotations

import re
from typing import Callable, List, Optional

_STOP = set("""a an the and or but of to in on at for with from by is are was were be been it its this that these those as not no so if then than which who what when where why how i you he she we they me him her
them my your our their his can could will would should may might do does did have has had also very just about into over under again yes say says said like use used using one two each any all more most
other such only own same""".split())


def _words(text: str) -> List[str]:
    out = []
    for w in re.findall(r"[a-z][a-z0-9+#-]{2,}", (text or "").lower()):
        w = re.sub(r"(?:ies)$", "y", w) if len(w) > 5 else w
        w = w[:-1] if w.endswith("s") and not w.endswith("ss") and len(w) > 4 else w
        if w not in _STOP:
            out.append(w)
    return out


def _first(text: str, n: int = 200) -> str:
    t = " ".join(str(text or "").split())
    t = re.sub(r"^Yes[.,]?\s*(?:--\s*)?", "", t)
    return re.split(r"(?<=[.!?])\s+", t)[0][:n]


def similarity(a: str, b: str, embed: Optional[Callable[[List[str]], object]] = None) -> float:
    if embed is not None:
        try:
            v = embed([a[:400], b[:400]])
            return float((v[0] * v[1]).sum())
        except Exception:
            pass
    wa, wb = set(_words(a)), set(_words(b))
    return len(wa & wb) / max(1, len(wa | wb))


def compare(name: str, summary: str, feature: str, says: str, embed: Optional[Callable[[List[str]], object]] = None) -> str:
    shared = [w for w in dict.fromkeys(_words(summary)) if w in set(_words(says))]
    sim = similarity(summary, says, embed)
    level = "closely related" if sim >= 0.55 else "somewhat related" if sim >= 0.3 else "only loosely related"
    s = f"{name} and my {feature} are {level}."
    s += f" What they share: {', '.join(shared[:6])}." if shared else " I can't find words they share, so the likeness is in the idea, not the wording."
    s += f" {name}: {_first(summary)}"
    s += f" Mine: {_first(says)}"
    return s
