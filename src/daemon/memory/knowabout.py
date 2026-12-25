"""
src/daemon/memory/knowabout.py

"What do you know about X?" -- one answer from everything ASH keeps, with the source of each part: what it learned (from the web, from a folder, from your history), the people it was told about, your
notes, what you said that mentions it, and the concepts that grew around it. "What did you learn about X" only read the learned store; the rest was a separate question each.

    topic_of(text)            "what do you know about X", "tell me everything about X", "everything you know about X" -> X ("" for me / yourself, which have their own answers)
    gather(rt, topic)         [(source, text), ...]
    say(topic, parts)         one answer ("" when nothing is known: the caller falls through)
"""

from __future__ import annotations

import re
from typing import Any, List, Tuple

_Q = r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:so|and|ok(?:ay)?|but)[,\s]+)*"
_RX = [re.compile(_Q + r"(?:what|which)\s+(?:all\s+)?(?:do|did|can)\s+you\s+(?:know|tell\s+me|remember)\s+(?:about|of|on)\s+(?P<t>.{2,60}?)\W*$", re.I),
       re.compile(_Q + r"tell\s+me\s+(?:everything|all|anything)\s+(?:you\s+(?:know|have)\s+)?(?:about|on)\s+(?P<t>.{2,60}?)\W*$", re.I),
       re.compile(_Q + r"everything\s+you\s+(?:know|have)\s+(?:about|on)\s+(?P<t>.{2,60}?)\W*$", re.I)]
_SELF = {"me", "myself", "yourself", "you", "ash", "a.s.h", "the user", "us", "my life", "it", "that", "this", "them", "him", "her", "everything", "anything"}
_STOP = {"the", "and", "for", "with", "about", "from", "that", "this", "what", "how", "your", "you", "are", "was", "were", "have", "has"}


def topic_of(text: str) -> str:
    t = (text or "").strip()
    for rx in _RX:
        m = rx.match(t)
        if m:
            topic = m.group("t").strip(" .?!")
            low = topic.lower()
            if low in _SELF or re.match(r"^(?:me|myself|yourself|you)\b", low) or re.match(r"^(?:my|your)\s+(?:self|life|day)\b", low):
                return ""
            return topic
    return ""


def _words(topic: str) -> List[str]:
    ws = [w for w in re.findall(r"[a-z0-9+#]{3,}", topic.lower()) if w not in _STOP]
    return ws or re.findall(r"[a-z0-9+#]+", topic.lower())


def _stem(w: str) -> str:
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w


def gather(rt: Any, topic: str) -> List[Tuple[str, str]]:
    ws = [_stem(w) for w in _words(topic)]          # "arm chips" finds "I have an ARM chip" (2 Dec 13:35)
    if not ws:
        return []
    parts: List[Tuple[str, str]] = []
    hit = None
    try:
        from ..learn import learnweb
        hit = learnweb.find_learned(rt._learn_store(), topic)
    except Exception:
        hit = None
    if hit:
        k, v = hit
        try:
            rt._learn_store().used(k)
        except Exception:
            pass
        s = " ".join(str(v.get("summary", "")).split())
        parts.append((f"learned, from {v.get('source', 'what I read')}", f"{k}: {s[:200]}"))
    try:                                                    # a word the person defined (the question queue: 'CBU is CPU', 'ARM is a type of architecture for CPUs')
        kb = getattr(getattr(rt, "wonder", None), "kb", None)
        if kb is not None:
            with kb._lock:
                for key, t in list(kb.terms.items()):
                    kw = [_stem(w) for w in re.findall(r"[a-z0-9+#]+", key.lower())]
                    if kw and all(w in ws or any(w == x for x in ws) for w in kw):
                        parts.append(("what you told me, as a term", f"{t.get('term', key)} is {str(t.get('definition', ''))[:160]}"))
    except Exception:
        pass
    try:                                                    # what a document SAYS, not only its title page: the passage that answers, with the document and the page (passages.py)
        ps = rt._passages()
        if ps.count() and ps.confident(topic):
            top = ps.search(topic, 1)[0]
            from ..learn.docask import excerpt
            parts.append((f"learned, from the document “{top['doc'][:50]}”, page {top['page']}", excerpt(top["text"], topic, 300)))
    except Exception:
        pass
    try:
        for p in list((getattr(getattr(getattr(rt, "wonder", None), "kb", None), "people", {}) or {}).values()):
            name = str((p or {}).get("name") or "")
            if name and all(w in name.lower() for w in ws[:1]):
                rel = str(p.get("relation") or p.get("desc") or "")
                parts.append(("people I was told about", f"{name}" + (f" is your {rel}" if rel and not rel.lower().startswith(("your", "my")) else (f" ({rel})" if rel else ""))))
                break
    except Exception:
        pass
    try:
        notes = [str(getattr(n, "said", "")) for n in (getattr(getattr(rt, "notes", None), "items", None) or [])]
        found = [n for n in notes if all(w in n.lower() for w in ws)]
        if found:
            parts.append(("your notes", "; ".join(f.strip()[:90] for f in found[-2:])))
    except Exception:
        pass
    try:
        mine = rt._claims().for_topic(topic) if hasattr(rt, "_claims") else []
        if mine:
            from .claims import Claims
            parts.append(("what you told me", " | ".join(Claims.describe(c) for c in mine[:3])))
    except Exception:
        pass
    try:
        said = [s for s in rt._user_sentences() if all(w in s.lower() for w in ws) and not s.lower().startswith(("what do you know", "tell me")) and not s.strip().endswith("?")
                and not re.match(r"^\W*(?:ash[,\s]+)?(?:what|who|whom|how|why|when|where|which|tell|do\s+you|can\s+you|could\s+you|did\s+you|have\s+you|is\s|are\s|remember|note|forget|save|learn|teach|keep)\b", s, re.I)]
        # 6 Dec live run: "from google learn how to make sourdough bread" and "explain how a stack works" were quoted back as what the person had said
        # on the subject, twice each. A request tells ASH nothing about the subject: only lines read as something said about it are kept, once.
        from ..nlu import comprehend
        said = [s for s in dict.fromkeys(x.strip() for x in said) if comprehend.read(s, addressed=True).act != "command"]
        if said:
            parts.append(("what you said", "; ".join(f"“{x.strip()[:90]}”" for x in said[-2:])))
    except Exception:
        pass
    try:
        net = rt.brain.concepts.net
        near = []
        for c in list(net.concepts.values()):
            nm = (c.exemplars[0][1] if getattr(c, "exemplars", None) else getattr(c, "seed_text", "")) or ""
            if nm and all(w in nm.lower() for w in ws):
                near += [net.describe(d) for d, _ in net.neighbours(c.id, 3) if d in net.concepts]
        if near:
            parts.append(("concepts that grew around it", ", ".join(dict.fromkeys(near))[:140]))
    except Exception:
        pass
    return parts


def say(topic: str, parts: List[Tuple[str, str]]) -> str:
    if not parts:
        return ""
    return f"About {topic}: " + " | ".join(f"{src} -- {txt}" for src, txt in parts) + "."
