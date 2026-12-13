"""
src/daemon/memory/knowing.py

The knowing gate: before a question that no rule took goes to the language model, find the concepts it is about; if one is unknown and ASH can learn it, learn it first, show what it learned, and answer with it.

28-30 Nov: "What's the difference between it and the pushdown automata?" -- ASH had WiFi and the learn tool and said it didn't know; the model answered about something else. The learn tool existed and was used
only when asked by name ("learn about X"). The rule here: the concepts of a question are looked up in everything ASH holds (what it learned, its notes, the people and terms it was told, its concept graph, the
offline knowledge pack); an unknown, learnable one is learned (by the existing method, learnweb.learn: your own history, the web with a relevance check, the pack) before the answer, and what was learned goes into the answer.

Budget, so it is never a flood: at most two concepts a turn, six an hour, the same concept never retried within an hour, only online (offline it is queued by learnweb and said), never with privacy on, never for
people or private things, never for a question about ASH itself, never for a single everyday word. This module is pure: the checks and the learner are handed in, so tests use fakes.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

MAX_PER_TURN = 2
MAX_PER_HOUR = 6
RETRY_S = 3600.0

_ARTICLES = re.compile(r"^(?:a|an|the|some|this|that|these|those|your|my|its|their)\s+", re.I)
_PRONOUN = re.compile(r"^(?:it|that|this|these|those|he|she|they|them|him|her|you|your|yours|yourself|me|myself|i|we|us|one|ones|something|anything|everything|nothing|stuff|things?|way|time|idea|example|difference|"
                      r"similarity|relationship|what|which|who|how|why|when|where)$", re.I)
_ABOUT_ASH = re.compile(r"\b(?:you|your|yourself|ash|a\.s\.h|assistant|memory|model|brain)\b", re.I)

# The frames a question about a concept takes. (The first choice is the language of the sentence -- spaCy's noun chunks, when it is loaded; these are the fall back, per the coverage rule.)
_FRAME = re.compile(
    r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:so|and|ok(?:ay)?|but|please)[,\s]+)*(?:can\s+you\s+|could\s+you\s+)?"
    r"(?:what(?:'s|\s+is|\s+are|\s+was|\s+were)(?:\s+the\s+(?:difference|similarit(?:y|ies)|relationship|connection)\s+between)?|who(?:'s|\s+is)|explain(?:\s+to\s+me)?|define|describe|"
    r"tell\s+me\s+(?:more\s+)?about|teach\s+me\s+(?:about\s+)?|how\s+(?:does|do|is|are|did)|why\s+(?:does|do|is|are)|what\s+does|i\s+(?:want|need)\s+to\s+(?:know|understand)(?:\s+about)?|"
    r"(?:the\s+)?difference\s+between|compare|how\s+(?:are|is)\s+.+?\s+(?:different|similar)\s+(?:from|to)|what(?:'s|\s+is)\s+the\s+point\s+of)\s+(?P<x>.+?)"
    r"(?:\s+(?:work|works|mean|means|do|does|used\s+for|for))?\s*[?.!]*\s*$", re.I)
_SPLIT = re.compile(r"\s+(?:and|vs\.?|versus|or|with|from|to)\s+", re.I)


_MATH = re.compile(r"^[\d\s.,+\-*/x%^()=]*(?:\d[\d\s.,]*)(?:\s*(?:plus|minus|times|divided\s+by|over|multiplied\s+by|percent|squared|cubed|to\s+the\s+power\s+of|x)\s*[\d\s.,]+)*$", re.I)


_FILLER = re.compile(r"^(?:no|nope|yes|yeah|yep|ok|okay|well|hmm+|um+|uh+|oh|so|and|but|right|sure|please)\b[,.\s]*", re.I)
_QWORDS = {"what", "which", "who", "whom", "whose", "how", "why", "when", "where", "this", "that", "there", "here", "then", "than", "some", "any", "just", "like", "not", "yes", "nope", "okay", "yeah", "well",
           "tell", "show", "does", "mean", "means", "thing", "stuff", "about", "really", "actually"}


def has_content(c: str) -> bool:
    """A concept has a word that is not a question word or a filler: "what" and "no, what" are fragments, not subjects (5 Dec 15:24: they were looked up and a lesson 'what' was kept)."""
    return any(len(w) >= 3 and w not in _QWORDS and not _PRONOUN.match(w) for w in re.findall(r"[a-z0-9+#.]+", (c or "").lower()))


def clean(c: str) -> str:
    c = re.sub(r"\s+", " ", (c or "").strip(" .,?!'\""))
    for _ in range(3):
        c = _FILLER.sub("", c).strip()
    c = re.sub(r"^(?:what|who|how|why|when|where|which)(?:\s+(?:does|do|is|are|did|was|were|can|could|would))?\s+", "", c, flags=re.I)      # a noun chunk can carry the question word
    c = re.sub(r"^(?:i|we|you|he|she|they)\s+(?:\w+\s+)?(?=(?:a|an|the|some)\s+|\S)", "", c, flags=re.I) if re.match(r"^(?:i|we|you|he|she|they)\s+\w+\s+\S", c, re.I) else c
    for _ in range(2):
        c = _ARTICLES.sub("", c)
    c = re.sub(r"\s+(?:work|works|mean|means|used|for|about)$", "", c, flags=re.I)
    return c.strip()


# The person's OWN data and ASH's own parts are never a concept to look up on the web: "latest notification", "my messages", "youtube.py", "your predictive model" (5 Dec: looked up four times, junk kept once).
_OWN_DATA = re.compile(r"\b(?:notifications?|notif|messages?|texts?|emails?|inbox|my\s+(?:files?|folder|notes|screen|clipboard|battery|disk|drive)|your\s+\w+\s+(?:model|module|code|memory|mind)|(?:the\s+)?(?:ash|a\.s\.h)\b)|\w+\.(?:py|js|json|md|txt|pdf|docx|exe|bat)\b", re.I)


def candidates(text: str, noun_chunks: Optional[Callable[[str], List[str]]] = None) -> List[str]:
    """The concepts a question is about, most specific first: noun chunks when a parser is given, else what follows the question's frame ('what is X', 'explain X', 'difference between X and Y')."""
    t = (text or "").strip()
    for _ in range(3):
        t = _FILLER.sub("", t).strip()                      # "no, what is a pushdown automaton"
    out: List[str] = []
    if noun_chunks is not None:
        try:
            for c in noun_chunks(t):
                c = clean(c)
                if c and not _PRONOUN.match(c) and not _MATH.match(c) and not _OWN_DATA.search(c):
                    out.append(c)
        except Exception:
            out = []
    m = _FRAME.match(t)
    if m:
        for part in _SPLIT.split(m.group("x")):
            c = clean(part)
            if c and not _PRONOUN.match(c) and not _MATH.match(c) and not _OWN_DATA.search(c):
                out.append(c)
    seen, uniq = set(), []
    for c in sorted(out, key=lambda x: -len(x.split())):
        k = c.lower()
        if k not in seen and not any(k in s and k != s for s in seen):
            seen.add(k)
            uniq.append(c)
    return [c for c in uniq if 1 <= len(c.split()) <= 5 and len(c) >= 3 and has_content(c)]


class Gate:
    def __init__(self, known: Callable[[str], bool], everyday: Callable[[str], bool] = lambda w: False, clock: Callable[[], float] = lambda: 0.0):
        self.known = known
        self.everyday = everyday                      # a single common English word is not something to look up
        self.clock = clock
        self.tried: Dict[str, float] = {}
        self.hour: List[float] = []

    def unknown(self, text: str, noun_chunks: Optional[Callable[[str], List[str]]] = None, private: bool = False, online: bool = True,
                people: Callable[[str], bool] = lambda c: False) -> List[str]:
        """The concepts to learn before answering `text` (at most MAX_PER_TURN), or []: the gate and its budget."""
        if private or not online or not text or _ABOUT_ASH.search(text):
            return []
        now = self.clock()
        self.hour = [t for t in self.hour if now - t < 3600.0]
        room = MAX_PER_HOUR - len(self.hour)
        picked: List[str] = []
        for c in candidates(text, noun_chunks):
            if room <= 0 or len(picked) >= MAX_PER_TURN:
                break
            k = c.lower()
            if now - self.tried.get(k, -1e12) < RETRY_S:
                continue
            if len(c.split()) == 1 and (self.everyday(c) or c[:1].isupper() and people(c)):
                continue
            if people(c) or self.known(c):
                continue
            picked.append(c)
            room -= 1
        for c in picked:
            self.tried[c.lower()] = now
            self.hour.append(now)
        return picked


def note_for(out: Dict[str, Any]) -> str:
    """What the answer is told it just learned (the prompt), from learnweb.learn's result: 'pushdown automaton: <gist> (the web)'."""
    gists = (out or {}).get("gists") or {}
    return " ".join(f"[You just learned {c}: {re.sub(chr(10), ' ', s)[:300]} (from {src}). Use it; do not say you don't know it.]" for c, (s, src) in gists.items())
