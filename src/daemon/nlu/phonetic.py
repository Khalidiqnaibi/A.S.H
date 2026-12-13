"""
src/daemon/nlu/phonetic.py

How a word sounds, roughly -- so a name the microphone got wrong still finds the thing that was meant.

"Obra" for Opera, "chorme" for Chrome, "cloud" for Claude, "calude" for Claude. The desktop rules had this for the apps they know (a skeleton with voiced and unvoiced letters
folded together); the installed-apps list, which now holds Store apps and games, did not -- "switch to cloud" had no way to reach "Claude". Both use this one definition.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Optional


def skeleton(word: str) -> str:
    """Vowels and soft letters dropped, voiced/unvoiced pairs folded (b~p, d~t, g~k, v~f, z~s, c/q~k/s), repeats collapsed."""
    w = re.sub(r"[^a-z]", "", (word or "").lower())
    w = w.translate(str.maketrans("bdgvzcq", "ptkfssk"))
    w = re.sub(r"[aeiouyhw]", "", w)
    return re.sub(r"(.)\1+", r"\1", w)


def sounds_like(a: str, b: str) -> bool:
    """One word each, four letters or more, the same first letter, about the same length, the same skeleton."""
    a, b = (a or "").lower(), (b or "").lower()
    if " " in a or " " in b or len(a) < 4 or len(b) < 4 or a[0] != b[0] or abs(len(a) - len(b)) > 2:
        return False
    sk = skeleton(a)
    return len(sk) >= 2 and sk == skeleton(b)


def nearest(word: str, names: Iterable[str]) -> Optional[str]:
    """The one name that sounds like `word` (any of its own words, for a multi-word name); None when none does or when two do."""
    found: List[str] = []
    for n in names:
        if any(sounds_like(word, part) for part in re.findall(r"[A-Za-z]+", n)) and n not in found:
            found.append(n)
    return found[0] if len(found) == 1 else None


def sounds_like_loose(a: str, b: str) -> bool:
    """For a short command word (verb, key, page noun): three letters or more, the same skeleton (so brush~press, boss~pause, lift~left, beige~page), about the same length; the first letter need not match."""
    a, b = (a or "").lower(), (b or "").lower()
    if " " in a or " " in b or a == b or len(a) < 3 or len(b) < 3 or abs(len(a) - len(b)) > 2:
        return False
    sa = skeleton(a)
    return len(sa) >= 2 and sa == skeleton(b)


def candidates(word: str, vocab: Iterable[str]) -> List[str]:
    """Every word of `vocab` that `word` could be a mishearing of (sorted, no duplicates); empty when `word` is already one of them."""
    vocab = list(vocab)
    if (word or "").lower() in vocab:
        return []
    return sorted({v for v in vocab if sounds_like_loose(word, v)})
