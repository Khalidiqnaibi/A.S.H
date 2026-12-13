"""
src/daemon/memory/mindbrief.py

M3 of documentation/design-2026-12-01-mind-as-the-driver.md: what the language model is told. The model is the filler of the sentence, so it is handed what the mind holds, in a fixed shape, and told not to invent what the mind lacks.
At 14:54 it was given a bare sentence and answered "I don't know how to change your conspiracy theory" and "Let's focus on refining your ideas"; with a Briefing it knows the user is thinking aloud about a claim, which claim, what ASH holds
about its subject, what it does not hold (and so must not pretend to), and to name one point for and one against and ask at most one question.

    build(reading, topics, claim, parts, gaps) -> str     "" when the line needs no briefing (a plain question, a command)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple


def _short(parts: Sequence[Tuple[str, str]], limit: int = 3) -> str:
    out = []
    for label, text in list(parts)[:limit]:
        t = " ".join(str(text).split())
        out.append(f"{label}: {t[:140]}")
    return "; ".join(out)


def terms_note(pairs: Sequence[Tuple[str, str]]) -> str:
    """What the person TOLD ASH a word means ('ARM = a type of architecture for CPUs'): handed to the model for the line that uses the word, as theirs, so it does not make up 'Advanced Micro Devices' (5 Dec 10:44)."""
    import re
    out = []
    for term, definition in list(pairs)[:4]:
        d = re.sub(r",?\s*(?:i|you)\s+(?:was|were|am)\s+wrong\b.*$", "", " ".join(str(definition).split()), flags=re.I).strip(" .,")
        if d:
            out.append(f"{term} = {d}")
    if not out:
        return ""
    return "[Words the person defined for you: " + "; ".join(out) + ". Use these meanings exactly; do not replace them with your own guess.]"


def documents_note(hits: Sequence[Dict[str, Any]]) -> str:
    """What the documents ASH read say about this line: the best passages with their title and page, and an instruction to use them and not go beyond them."""
    from ..learn.docask import excerpt
    parts = []
    for h in list(hits)[:2]:
        parts.append(f"“{str(h.get('doc', ''))[:50]}”, page {h.get('page')}: {excerpt(str(h.get('text', '')), str(h.get('query', '')), 280)}")
    if not parts:
        return ""
    return "[From the documents you read: " + " | ".join(parts) + ". Answer from this when it answers the question, say which document and page it is from, and do not add facts that are not in it.]"


def build_plain(reading: Any, topics: Sequence[str] = (), parts: Sequence[Tuple[str, str]] = (), gaps: Sequence[str] = ()) -> str:
    """The briefing for a line the model has to answer that is NOT a belief or an opinion (a plain question, a statement): the subject, what is held on it, what is not, and not to invent the rest.
    Used for the acts the evidence says mostly go to the model (routing.model_acts); "" when there is no subject to brief."""
    focus = str(getattr(reading, "focus", "") or "")
    if not focus:
        return ""
    bits = [f"[The line is about {focus}" + (f" (before that: {', '.join(list(topics)[1:3])})" if len(topics) > 1 else "") + ".]"]
    bits.append(f"[What I hold on {focus}: {_short(parts)}.]" if parts else f"[I hold nothing yet on {focus}: say so plainly instead of guessing.]")
    gaps = [g for g in gaps if g]
    if gaps:
        bits.append(f"[What I do not hold: {', '.join(gaps[:4])}. Do not claim to know them or invent details about them.]")
    return " ".join(bits)


def build(reading: Any, topics: Sequence[str] = (), claim: Optional[Dict[str, Any]] = None, parts: Sequence[Tuple[str, str]] = (),
          gaps: Sequence[str] = ()) -> str:
    act = getattr(reading, "act", "")
    focus = str(getattr(reading, "focus", "") or "")
    refers = bool(getattr(reading, "refers_to_claim", False))
    if act not in ("hypothesis", "opinion") and not (act == "question" and refers):
        return ""
    bits: List[str] = []
    if act == "hypothesis":
        st = getattr(reading, "stance", {}) or {}
        strength = "strong belief" if st.get("strength", 0) >= 0.8 else "tentative idea" if st.get("strength", 0) < 0.5 else "belief"
        bits.append("[Conversation: the user is thinking aloud about an idea of their own. Engage with the idea itself; it is not a request, so do not try to act on it, change it, or say you cannot.]")
        bits.append(f"[The user's {strength}, about {focus or 'this'}: \"{st.get('claim', getattr(reading, 'text', ''))}\".]")
    else:
        c = claim or {}
        if c.get("claim"):
            bits.append(f"[Conversation: the user asks what you think of the idea they put forward: about {c.get('topic') or focus}, \"{c['claim']}\". Answer about that idea, not about anything else you hold.]")
        elif focus:
            bits.append(f"[Conversation: the user asks what you think, and the last minutes were about {focus} (before that: {', '.join(list(topics)[1:3]) or 'nothing'}). Answer about {focus}.]")
        else:
            return ""
    if parts:
        bits.append(f"[What I hold on {focus or 'it'}: {_short(parts)}.]")
    else:
        bits.append(f"[I hold nothing yet on {focus or 'it'}: say so plainly instead of guessing.]")
    gaps = [g for g in gaps if g]
    if gaps:
        bits.append(f"[What I do not hold: {', '.join(gaps[:4])}. I may offer to look these up; I must not claim to know them or invent details about them.]")
    bits.append("[Name one thing that supports the idea and one that cuts against it, tagged with where it comes from if it is something I hold. Ask at most one question.]")
    return " ".join(bits)
