"""
src/daemon/learn/study.py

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


def pick(store, now: float, only_due: bool = False) -> Optional[str]:
    best, best_key = None, None
    dues = set(due(store, now)) if only_due else None
    for name, v in store.items.items():
        if dues is not None and name not in dues:
            continue
        if len(first_sentence(str(v.get("summary", ""))).split()) < 5:
            continue
        q = v.get("quiz") or {}
        key = (float(q.get("at", 0)) - 3600.0 * float(q.get("wrong", 0)) + 60.0 * float(q.get("right", 0)), name)      # long ago and often missed first
        if best_key is None or key < best_key:
            best, best_key = name, key
    return best


INTERVALS_DAYS = (1, 3, 7, 14, 30)


def due(store, now: float) -> List[str]:
    """S6, spaced review: the lessons whose turn has come -- a lesson never asked is due a day after it was learned; each right answer in a row pushes the next one further out (1, 3, 7, 14, 30 days);
    a wrong one brings it back to the next day. Most overdue first."""
    out = []
    for name, v in store.items.items():
        if len(first_sentence(str(v.get("summary", ""))).split()) < 5:
            continue
        q = v.get("quiz") or {}
        streak = int(q.get("streak", 0))
        since = float(q.get("at", 0)) or float(v.get("at", 0) or 0)
        gap = INTERVALS_DAYS[min(streak, len(INTERVALS_DAYS) - 1)] * 86400.0
        if since and now - since >= gap:
            out.append((now - since - gap, name))
    return [n for _, n in sorted(out, reverse=True)]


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
    q["streak"] = int(q.get("streak", 0)) + 1 if verdict == "right" else 0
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


# ---- S3: "what's the difference between X and Y" from two learned concepts ---------------------------------------------------------------------------------------------------------------------
_DIFF_RX = [
    r"(?:separates|distinguishes|sets)\s+(?:an?\s+|the\s+)?(?P<a>.+?)\s+(?:apart\s+)?from\s+(?:an?\s+|the\s+)?(?P<b>.+)",
    r"(?:difference|differences|distinction|contrast)\s+(?:is\s+there\s+)?between\s+(?P<a>.+?)\s+(?:and|vs\.?|versus|&)\s+(?P<b>.+)",
    r"(?:compare|contrast)\s+(?P<a>.+?)\s+(?:and|with|to|against|vs\.?|versus)\s+(?P<b>.+)",
    r"how\s+(?:is|are|does|do)\s+(?:an?\s+|the\s+)?(?P<a>.+?)\s+(?:differ(?:ent)?|unlike|compare)\s+(?:from|to|with|than)\s+(?P<b>.+)",
    r"(?P<a>[\w'-]+(?:\s+[\w'-]+){0,3})\s+(?:vs\.?|versus)\s+(?P<b>.+)",
    r"(?:is|are)\s+(?:an?\s+|the\s+)?(?P<a>.+?)\s+(?:the\s+same\s+as|different\s+from|the\s+same\s+thing\s+as|like)\s+(?:an?\s+|the\s+)?(?P<b>.+)",
]


def _tidy(x: str) -> str:
    x = re.sub(r"^(?:an?|the)\s+", "", re.sub(r"\s+", " ", x or "").strip(" .?!,'\""), flags=re.I)
    return re.sub(r"\s+(?:please|for me|then|exactly)$", "", x, flags=re.I)


def diff_terms(text: str) -> Optional[tuple]:
    t = re.sub(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:so|and|okay|ok)[,\s]+)*(?:can\s+you\s+|could\s+you\s+|please\s+)*(?:tell\s+me\s+|explain\s+|what(?:'s|\s+is|s)\s+|what\s+are\s+)?(?:the\s+)?", "", (text or "").strip(), flags=re.I)
    for rx in _DIFF_RX:
        m = re.search(rx, t, re.I)
        if m:
            a, b = _tidy(m.group("a")), _tidy(m.group("b"))
            if a and b and a.lower() != b.lower() and len(a.split()) <= 5 and len(b.split()) <= 5 and not re.fullmatch(r"(?:it|that|this|them|those)", b, re.I) and not re.fullmatch(r"(?:it|that|this|them|those)", a, re.I):
                return a, b
    return None


def _terms(summary: str) -> set:
    return {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z-]{4,}", summary or "") if w.lower() not in _STOP}


def _find(store, topic: str, find: Callable[[Any, str], Any]):
    """A lesson for `topic`, also under its singular ("automata" -> "automaton", "gates" -> "gate")."""
    for t in dict.fromkeys([topic, re.sub(r"automata\b", "automaton", topic, flags=re.I), re.sub(r"(?<=[a-z])es\b", "", topic), re.sub(r"(?<=[a-z])s\b", "", topic)]):
        h = find(store, t)
        if h is not None:
            return h
    return None


def compare(store, a: str, b: str, find: Callable[[Any, str], Any]) -> str:
    ha, hb = _find(store, a, find), _find(store, b, find)
    miss = [x for x, h in ((a, ha), (b, hb)) if h is None]
    if miss:
        return (f"I haven't learned {' or '.join(miss)} yet, so I can't compare them. Say “learn how {miss[0]} works” and ask again." if len(miss) == 1
                else f"I haven't learned either of them yet. Say “learn how {a} works” and “learn how {b} works”, then ask again.")
    (ka, va), (kb, vb) = ha, hb
    if ka == kb:
        return f"Both of those are what I know as “{ka}”: {first_sentence(str(va.get('summary', '')))}"
    sa, sb = first_sentence(str(va.get("summary", ""))), first_sentence(str(vb.get("summary", "")))
    ta, tb = _terms(str(va.get("summary", ""))), _terms(str(vb.get("summary", "")))
    both, only_a, only_b = sorted(ta & tb), sorted(ta - tb), sorted(tb - ta)
    out = [f"{ka}: {sa}", f"{kb}: {sb}"]
    if both:
        out.append("They share: " + ", ".join(both[:6]) + ".")
    else:
        out.append("What I've kept about them shares no terms.")
    if only_a:
        out.append(f"Only in {ka}: " + ", ".join(only_a[:6]) + ".")
    if only_b:
        out.append(f"Only in {kb}: " + ", ".join(only_b[:6]) + ".")
    return "\n".join(out)


# ---- S4: a reading order --------------------------------------------------------------------------------------------------------------------------------------------------------------------------
_PRE_RX = [
    r"(?:before|prior\s+to)\s+(?:learning|studying|starting|understanding|reading\s+(?:about|up\s+on)|i\s+(?:learn|study|start))?\s*(?:about\s+)?(?:an?\s+|the\s+)?(?P<t>[\w' -]{2,50}?)\W*$",
    r"(?:prerequisites?|prereqs?|background)\s+(?:for|of|to|needed\s+for)\s+(?:an?\s+|the\s+)?(?P<t>[\w' -]{2,50}?)\W*$",
    r"(?:where\s+(?:do\s+i|should\s+i)\s+(?:start|begin)\s+(?:with|on)|what\s+(?:do\s+i|should\s+i)\s+(?:need\s+to\s+)?(?:know|learn|read)\s+(?:for|to\s+understand|to\s+learn))\s+(?:an?\s+|the\s+)?(?P<t>[\w' -]{2,50}?)\W*$",
    r"(?:reading|study|learning)\s+order\s+(?:for|of)\s+(?:an?\s+|the\s+)?(?P<t>[\w' -]{2,50}?)\W*$",
]


def prereq_topic(text: str) -> Optional[str]:
    t = (text or "").strip()
    for rx in _PRE_RX:
        m = re.search(rx, t, re.I)
        if m:
            x = _tidy(m.group("t"))
            if x and not re.fullmatch(r"(?:it|that|this|them|then|i\s+start|we\s+go)", x, re.I) and len(x.split()) <= 5:
                return x
    return None


def reading_order(store, topic: str, find: Callable[[Any, str], Any]) -> str:
    """The lessons whose names are mentioned in the topic's own lesson, and in theirs in turn, deepest first: what to read before it, from what was learned (no model)."""
    hit = _find(store, topic, find)
    if hit is None:
        return f"I haven't learned {topic} yet, so I can't tell what comes before it. Say “learn how {topic} works” and ask again."
    root = hit[0]
    order: List[str] = []
    seen = {root}

    def visit(name: str, depth: int) -> None:
        if depth > 4:
            return
        text = (name + " " + str(store.items[name].get("summary", ""))).lower()
        for other in sorted(store.items, key=len, reverse=True):
            if other in seen or other.lower() == name.lower():
                continue
            if re.search(r"\b" + re.escape(other.lower()) + r"s?\b", str(store.items[name].get("summary", "")).lower()):
                seen.add(other)
                visit(other, depth + 1)
                order.append(other)
    visit(root, 0)
    if not order:
        return f"What I've learned about {root} doesn't name anything I've learned that comes first. Say “learn how <the basics> works” for the pieces you want, and I'll place them."
    return f"Before {root}, in this order: " + ", then ".join(order) + f". Then {root}."
