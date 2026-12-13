"""
src/daemon/learn/docask.py

Asking what a learned document says: "what does the book say about making a wheel", "according to my documents how do I make paper", "look in the book for glass". The question's subject is pulled out of the frame, matched
against the passages (passages.py), and the answer is the passage itself -- the sentences that carry the subject, with the document's title and the page -- not a paraphrase and not a list of everything learned. A match counts
only when most of the subject's words are in the passage; otherwise ASH says it looked in what it read and found nothing about it.

    topic_of(text)                    the subject, or ""
    has_doc_cue(text)                 the line names a document (book, pdf, notes, folder, documents ...)
    excerpt(passage, topic, limit)    the sentences of the passage that carry the subject
    answer(store, text) -> (say, more)   say = the answer; more = the next passage (said on "more"), or ""
"""

from __future__ import annotations

import re
from typing import Optional, Tuple

from . import passages as P

_FRAME = re.compile(
    r"^\W*(?:(?:and|so|ok(?:ay)?|hey)[,\s]+)*(?:ash[,\s]+)?(?:please\s+)?"
    r"(?:what\s+(?:does|did|do)\s+(?:the\s+|that\s+|this\s+|my\s+|your\s+)?(?:\w+\s+)?(?:book|pdf|document|documents|file|files|notes|folder|manual|guide|article|paper|it|they)\s+(?:say|says|said|teach|teaches|taught|tell|tells|explain|explains|cover|covers|have|mention|mentions)\s+(?:about|on|regarding)\s+|"
    r"(?:according\s+to|from|in|using)\s+(?:the\s+|that\s+|this\s+|my\s+)?(?:\w+\s+)?(?:book|pdf|documents?|files?|notes|folder|manual|guide|article|paper)[,:]?\s+|"
    r"(?:look|search|find|check|dig)\s+(?:(?:up|in|through|into)\s+)?(?:the\s+|that\s+|this\s+|my\s+)?(?:book|pdf|documents?|files?|notes|folder|manual|guide|article|paper|what\s+i\s+learned)?\s*(?:for|about|where\s+(?:it|they)\s+(?:explains?|says?|covers?))?\s*|"
    r"(?:find|show|tell)\s+me\s+where\s+(?:the\s+|my\s+)?(?:book|documents?|notes|pdf)\s+(?:explains?|says?|covers?|mentions?)\s+|"
    r"search\s+(?:my\s+)?(?:documents?|files?|notes|folder)\s+for\s+)", re.I)
_CUE = re.compile(r"\b(?:book|pdf|documents?|files?|notes|folder|manual|guide|article|paper|what\s+i\s+(?:learned|read)|you\s+(?:read|learned))\b", re.I)


def has_doc_cue(text: str) -> bool:
    return bool(_CUE.search(text or ""))


def is_doc_question(text: str) -> bool:
    """A line that asks what a document says, by its frame and a named document ("what does the book say about X", "look in my notes for X"); the fallback when the encoder is not sure which feature a new subject belongs to."""
    t = (text or "").strip()
    return bool(_FRAME.match(t)) and has_doc_cue(t) and bool(topic_of(t))


def topic_of(text: str) -> str:
    t = (text or "").strip()
    m = _FRAME.match(t)
    rest = t[m.end():] if m else t
    rest = re.sub(r"\b(?:in|from)\s+(?:the|that|this|my)\s+(?:\w+\s+)?(?:book|pdf|documents?|files?|notes|folder)\b.*$", "", rest, flags=re.I)
    rest = re.sub(r"^(?:how\s+(?:do|can|did|would)\s+(?:i|you|we|they|one)\s+|how\s+to\s+|what\s+is\s+|what\s+are\s+|about\s+)", "", rest, flags=re.I)
    rest = rest.strip(" ?.!,")
    return rest if P.content_words(rest) else ""


def excerpt(passage: str, topic: str, limit: int = 380) -> str:
    text = re.sub(r"\s+", " ", str(passage or "")).strip()
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    stems = {w[:-1] if w.endswith("s") and len(w) > 3 else w for w in P.content_words(topic)}
    scored = []
    for i, s in enumerate(sents):
        low = s.lower()
        scored.append((sum(1 for w in stems if w in low), i, s))
    if not scored or not any(sc for sc, _i, _s in scored):
        return text[:limit]
    best = max(scored, key=lambda x: (x[0], -x[1]))
    lo = best[1]
    out = sents[lo]
    j = lo + 1
    while j < len(sents) and (len(out) + len(sents[j]) + 1 <= limit or (len(out) < 160 and len(out) + len(sents[j]) + 1 <= limit + 160)):
        out += " " + sents[j]                    # a short best sentence ("First rule of soapmaking: don't talk about soapmaking.") is not an answer: the next sentences come with it
        j += 1
    return out[:limit + 160]


def answer(store, text: str) -> Tuple[Optional[str], str]:
    q = topic_of(text)
    if not q or not store.count():
        return None, ""
    hits = store.search(q, 3)
    titles = ", ".join(f"“{d['title'][:50]}”" for d in store.docs()[:2])
    if not hits or hits[0]["covers"] < P.MIN_COVER:
        return (f"I looked in {titles} and found nothing about {' '.join(P.content_words(q)) or q}." if has_doc_cue(text) else None), ""
    top = hits[0]
    say = f"From “{top['doc'][:60]}”, page {top['page']}: {excerpt(top['text'], q)}"
    more = ""
    if len(hits) > 1 and hits[1]["covers"] >= P.MIN_COVER:
        sec = hits[1]
        more = f"Also in “{sec['doc'][:60]}”, page {sec['page']}: {excerpt(sec['text'], q)}"
        say += " (There is more -- say “more”.)"
    return say, more
