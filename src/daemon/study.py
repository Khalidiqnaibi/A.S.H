"""
src/daemon/study.py

S2 (quiz me) and S5 (a glossary that builds itself) of documentation/plan-2026-11-30-remaining.md, from the lessons ASH has already learned -- no model, no network.

Quiz: one lesson at a time, least recently asked and most often missed first. The question is a fill-in-the-blank made from the lesson's first sentence (its most telling word is blanked); the answer is right
when it names that word (a close spelling counts) or, with the sentence encoder, says the same thing as the sentence. A wrong or "I don't know" shows the sentence. Scores are kept on the lesson itself
("quiz": right, wrong, last asked), so spaced review (S6) can use them later.

    pick(store, now)                       -> lesson name | None
    make_question(name, summary)           -> {"name", "blank", "text", "answer"}
    judge(q, said, embed=None)             -> "right" | "wrong" | "skip"
    record(store, name, verdict, now)
    glossary(store, limit)                 -> text: "term -- first sentence" for each lesson, alphabetical
"""

from __future__ import annotations

import difflib
import re
from typing import Any, Callable, Dict, List, Optional

_STOP = set("""a an the of to in on for and or but is are was were be been being it its this that these those with as by from at into than then so such can could will would may might shall should do does did has have had
not no only also very more most some any each every both other another which who whom whose what when where why how their there they them you your we our i me my he she his her""".split())
_SKIP = re.compile(r"^\W*(?:i\s+(?:don'?t|do\s+not)\s+know|no\s+idea|not\s+sure|skip(?:\s+(?:it|this|that))?|pass|next|give\s+up|tell\s+me|what\s+is\s+it|show\s+me|dunno|idk)\W*$", re.I)
_END = re.compile(r"^\W*(?:stop|end|quit|exit|that'?s\s+enough|no\s+more)(?:\s+(?:the\s+)?(?:quiz|quizzing|questions))?\W*$", re.I)


def ends(text: str) -> bool:
    return bool(_END.match((text or "").strip()))


def first_sentence(summary: str) -> str:
    s = re.sub(r"\s+", " ", summary or "").strip()
    m = re.match(r"(.{25,260}?[.!?])(?:\s|$)", s)
    return m.group(1) if m else s[:200]


def pick(store, now: float) -> Optional[str]:
    best, best_key = None, None
    for name, v in store.items.items():
        if len(first_sentence(str(v.get("summary", ""))).split()) < 5:
            continue
        q = v.get("quiz") or {}
        key = (float(q.get("at", 0)) - 3600.0 * float(q.get("wrong", 0)) + 60.0 * float(q.get("right", 0)), name)      # long ago and often missed first
        if best_key is None or key < best_key:
            best, best_key = name, key
    return best


def make_question(name: str, summary: str) -> Optional[Dict[str, Any]]:
    sent = first_sentence(summary)
    words = re.findall(r"[A-Za-z][A-Za-z'-]{3,}", sent)
    name_words = {w.lower() for w in re.findall(r"[A-Za-z]+", name)}
    cands = [w for w in words if w.lower() not in _STOP and w.lower() not in name_words]
    if not cands:
        return None
    blank = max(cands, key=lambda w: (len(w), -sent.lower().index(w.lower())))          # the longest telling word
    text = re.sub(r"\b" + re.escape(blank) + r"\b", "_____", sent, count=1, flags=re.I)
    return {"name": name, "blank": blank, "text": f"About “{name}”: {text}", "answer": sent}


def judge(q: Dict[str, Any], said: str, embed: Optional[Callable] = None) -> str:
    t = (said or "").strip()
    if _SKIP.match(t):
        return "skip"
    low = t.lower()
    target = q["blank"].lower()
    if target in re.findall(r"[a-z][a-z'-]*", low):
        return "right"
    for w in re.findall(r"[a-z][a-z'-]*", low):
        if len(w) >= 4 and difflib.SequenceMatcher(None, w, target).ratio() >= 0.84:
            return "right"
    if embed is not None and len(t.split()) >= 3:
        try:
            a, b = embed([t, q["answer"]])
            if float(sum(x * y for x, y in zip(a, b))) >= 0.62:
                return "right"
        except Exception:
            pass
    return "wrong"


def record(store, name: str, verdict: str, now: float) -> None:
    v = store.items.get(name)
    if v is None or verdict == "skip":
        return
    q = dict(v.get("quiz") or {"right": 0, "wrong": 0})
    q["right" if verdict == "right" else "wrong"] = int(q.get("right" if verdict == "right" else "wrong", 0)) + 1
    q["at"] = now
    v["quiz"] = q
    store.save()


def score(store) -> str:
    r = sum(int((v.get("quiz") or {}).get("right", 0)) for v in store.items.values())
    w = sum(int((v.get("quiz") or {}).get("wrong", 0)) for v in store.items.values())
    return f"{r} right, {w} wrong so far" if r + w else "no answers yet"


def glossary(store, limit: int = 20) -> str:
    items = sorted(store.items.items(), key=lambda kv: kv[0].lower())
    if not items:
        return "My glossary is empty -- it fills itself as I learn things. Try “learn how a stack works”."
    lines = [f"{name} -- {first_sentence(str(v.get('summary', '')))[:140]}" for name, v in items[:limit]]
    more = f"\n...and {len(items) - limit} more." if len(items) > limit else ""
    return f"Your glossary ({len(items)} terms):\n" + "\n".join(lines) + more
