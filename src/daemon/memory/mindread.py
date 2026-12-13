"""
src/daemon/memory/mindread.py

The mind read back. Before the model is asked, the questions that are about what ASH HOLDS are answered from the Knowledge Base (KnowledgeBase.py) with where each part came from:

    parse(text)                     (kind, arg) or None. kinds:
                                      "profile"  "what's your profile on me", "what do you think of me", "describe me"
                                      "notes"    "what notes do I have", "list my notes", "show me my notes"
                                      "example"  "give me an example (of X)", "for example?"
                                      "explain"  "explain X", "what is X", "tell me about X" (only answered when something is held on X)
                                      "howdo"    "how do you X" / "how does X work" (only answered when a held lesson or note covers X)
    profile(rt)                     what is held about the person, by source ("" when nothing)
    notes_listing(rt)               the notes, or the plain fact that there are none
    from_held(rt, kind, topic)      (answer, parts) for example/explain/howdo, or ("", parts): with parts the caller hands the model a note instead
    provenance(parts)               [{"source", "kind", "text"}] with kind held | told | general: the speech-act layer's structure for a reply

No model is used. Pure reading: nothing is written.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from . import knowledge_base

_Q = r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:so|and|ok(?:ay)?|but|now|please)[,\s]+)*"
_PROFILE = re.compile(_Q + r"(?:what(?:'s|s|\s+is|\s+are)\s+(?:your\s+|the\s+)?(?:profile|picture|read|summary|impression|take)\s+(?:on|of|about)\s+me|"
                      r"what(?:'s|s|\s+is)\s+my\s+profile|(?:give|show|tell)\s+me\s+(?:my|a|your)\s+profile(?:\s+(?:of|on)\s+me)?|"
                      r"(?:describe|summari[sz]e)\s+me|what\s+kind\s+of\s+person\s+(?:am\s+i|do\s+you\s+think\s+i\s+am)|"
                      r"what\s+(?:do\s+you\s+)?(?:think|reckon)\s+(?:of|about)\s+me|who\s+(?:am\s+i|do\s+you\s+think\s+i\s+am)\s+to\s+you)\W*$", re.I)
_NOTES = re.compile(_Q + r"(?:what|which)\s+(?:notes?|reminders?\s+notes?)\s+(?:do\s+i|have\s+i|did\s+i)\s+(?:have|got|made|saved|kept|written|taken)\W*$|"
                    + _Q + r"(?:list|show|read|give)\s+(?:me\s+)?(?:all\s+)?(?:of\s+)?(?:my|the)\s+notes\W*$|"
                    + _Q + r"(?:do\s+i|have\s+i)\s+(?:have|got|made)\s+(?:any\s+)?notes\W*$|"
                    + _Q + r"how\s+many\s+notes\s+(?:do\s+i|have\s+i)\s+(?:have|got|made)\W*$", re.I)
_EXAMPLE = re.compile(_Q + r"(?:(?:can|could)\s+you\s+)?(?:give|show|tell)\s+(?:me\s+)?(?:an?|one|another|some)\s+(?:ex[a-z]*p?l[a-z]*|instance|sample|illustration)(?:\s+(?:of|for|on)\s+(?P<t>.{2,70}?))?\W*$|"
                      + _Q + r"(?:for\s+(?:an?\s+)?ex[a-z]*p?l[a-z]*|e\.?g\.?|such\s+as\s+what|like\s+what)\W*$", re.I)
_EXPLAIN = re.compile(_Q + r"(?:(?:can|could)\s+you\s+)?explain\s+(?:to\s+me\s+)?(?:what\s+|how\s+)?(?P<t>.{2,70}?)(?:\s+(?:is|are|means?|works?))?\W*$|"
                      + _Q + r"what\s+(?:is|are|does)\s+(?:an?\s+|the\s+)?(?P<t2>[a-z0-9][a-z0-9 +#\-]{1,50}?)(?:\s+mean)?\W*$", re.I)
_HOWDO = re.compile(_Q + r"how\s+(?:do|does|would|can|should)\s+(?:you|i|we|one)\s+(?P<t>.{3,70}?)\W*$|" + _Q + r"how\s+does\s+(?P<t2>.{3,60}?)\s+work\W*$", re.I)
_SKIP_TOPIC = re.compile(r"^(?:you|your|yourself|me|my|i|it|that|this|they|them|he|she|the\s+time|time|the\s+weather|weather|you\s+do|your\s+code|ash|a\.s\.h|up|down|new|old)\b", re.I)


def parse(text: str) -> Optional[Tuple[str, str]]:
    t = (text or "").strip()
    if not t or len(t.split()) > 16:
        return None
    if _PROFILE.match(t):
        return "profile", ""
    if _NOTES.match(t):
        return "notes", ""
    m = _EXAMPLE.match(t)
    if m:
        return "example", (m.groupdict().get("t") or "").strip(" .?!")
    m = _EXPLAIN.match(t)
    if m:
        topic = (m.group("t") or m.group("t2") or "").strip(" .?!")
        if topic and not _SKIP_TOPIC.match(topic):
            return "explain", topic
        return None
    m = _HOWDO.match(t)
    if m:
        topic = (m.group("t") or m.group("t2") or "").strip(" .?!")
        if topic and len(topic.split()) >= 2 and not re.match(r"^(?:you\s+(?:feel|know|do|work|learn|see|hear|think|decide|sleep|dream)\b|i\s+(?:get|go|do|make)\b)", topic, re.I):
            return "howdo", topic
    return None


def provenance(parts: List[Tuple[str, str]]) -> List[Dict[str, str]]:
    """Each part of an answer with how it is held: `held` (learned or grown here), `told` (the person said it) or, with no parts, a single `general` entry (nothing held: the model's own knowledge)."""
    out: List[Dict[str, str]] = []
    for src, txt in parts or []:
        s = src.lower()
        kind = "told" if s.startswith(("what you", "your notes", "people", "what i was told")) else "held"
        out.append({"source": src, "kind": kind, "text": txt})
    if not out:
        out.append({"source": "general knowledge", "kind": "general", "text": ""})
    return out


def sources_phrase(prov: List[Dict[str, str]]) -> str:
    kinds = {p["kind"] for p in prov}
    if kinds == {"general"}:
        return "general knowledge, nothing I hold"
    told = sorted({p["source"].split(",")[0] for p in prov if p["kind"] == "told"})
    held = sorted({p["source"].split(",")[0] for p in prov if p["kind"] == "held"})
    bits = []
    if held:
        bits.append("what I hold (" + ", ".join(held) + ")")
    if told:
        bits.append("what you told me (" + ", ".join(told) + ")")
    return " and ".join(bits)


def _origin(src: str) -> str:
    m = re.match(r"learned,?\s+from\s+(.+)", src)
    return m.group(1) if m else src.split(",")[0]


def _notes(rt: Any) -> List[str]:
    try:
        return [str(getattr(n, "said", "")) for n in (getattr(getattr(rt, "notes", None), "items", None) or [])]
    except Exception:
        return []


def notes_listing(rt: Any) -> str:
    ns = _notes(rt)
    if not ns:
        return "You have no notes yet. Say “note that ...” and I keep it."
    if len(ns) == 1:
        return "You have one note: " + ns[0][:120] + "."
    shown = "; ".join(f"{i}. {n[:80]}" for i, n in enumerate(ns[-6:], 1))
    return f"You have {len(ns)} notes. The latest: {shown}" + ("." if not shown.endswith(".") else "")


def profile(rt: Any) -> str:
    """What is held about the person, grouped by where it came from. Nothing is guessed: a thin profile says it is thin."""
    w = knowledge_base.KnowledgeBase(rt)
    bits: List[str] = []
    user = str(getattr(getattr(rt, "brain", None), "user", "") or "")
    if user.strip().lower() == "user":
        user = ""                                     # the placeholder when no name is set (identity.default_user), not their name
    if user:
        bits.append(f"your name is {user}")
    claims = [c for c in w._claim_texts() if c][-5:]
    if claims:
        bits.append("you told me: " + "; ".join(c[:90] for c in claims))
    try:
        people = [str((p or {}).get("name") or "") for p in list((getattr(getattr(getattr(rt, "wonder", None), "kb", None), "people", {}) or {}).values())]
        people = [p for p in people if p]
    except Exception:
        people = []
    if people:
        bits.append("people you mentioned: " + ", ".join(people[:5]))
    ns = _notes(rt)
    if ns:
        bits.append(f"{len(ns)} note{'s' if len(ns) != 1 else ''} (latest: {ns[-1][:70]})")
    try:
        likes = [str(x) for x in list(getattr(getattr(rt, "taste", None), "top", lambda n: [])(3) or [])]
    except Exception:
        likes = []
    if likes:
        bits.append("what you tend to like: " + ", ".join(likes))
    if not bits or (len(bits) == 1 and user):
        return (f"Not much yet" + (f", {user}" if user else "") + ": I hold nothing you told me beyond your name. Tell me things (“remember that ...”, “I like ...”) and the picture fills in.") if user else \
               "I hold nothing about you yet. Tell me things (“remember that ...”, “I like ...”) and the picture fills in."
    return "What I hold about you, only from what you told me: " + "; ".join(bits) + "."


def from_held(rt: Any, kind: str, topic: str) -> Tuple[str, List[Tuple[str, str]]]:
    """(answer, parts): the answer is said when what is held answers the question on its own; `parts` are always returned so the caller can hand the model a note when the answer is ''."""
    w = knowledge_base.KnowledgeBase(rt)
    parts = w.about(topic) if topic else []
    if not parts:
        return "", parts
    if kind == "example":
        for src, txt in parts:
            m = re.search(r"(?:for example|e\.g\.|such as|for instance)[,:]?\s+([^.]{6,200})", txt, re.I)
            if m:
                return f"An example from what I hold on {topic}: {m.group(1).strip()}. (from {_origin(src)})", parts
        told = [p for p in parts if provenance([p])[0]["kind"] == "told"]
        if told:
            return f"The nearest I hold is what you gave me on {topic}: {told[0][1][:160]} (from {told[0][0]})", parts
        return "", parts
    # explain / howdo: the learned part leads when there is one; with only one thin source the model still gets a say
    lead = [p for p in parts if p[0].startswith("learned")]
    if lead:
        src, txt = lead[0]
        extra = [p for p in parts if p is not lead[0]]
        line = f"{txt[:260]} (from {_origin(src)}, which I read)"
        if extra:
            line += " Also, " + extra[0][0] + ": " + extra[0][1][:100] + "."
        return line, parts
    return "", parts
