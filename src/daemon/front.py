"""
src/daemon/front.py

The front of the router: what the Reading (comprehend.py) lets ASH do BEFORE any handler is tried. Yesterday's mind work computed a Reading and then nothing decided by it; this is the first place that does
(2 Dec 13:14-13:39: "how to use them" went to the model, "I meant CPU" became a CPU status, "Ash, shut down, this is awful" was answered with a feeling, "what did I tell you about my ARM chips" said nothing).

    resolve(text, focus)        "how to use them" + focus "fpgas" -> "how to use fpgas": a pointing-back word at the end of a LEARN or EXPLAIN line is the thing being talked about (never "turn it off")
    correction(prev, said)      "I meant CPU" + previous "I have a CBU on ..." -> the previous line with CBU replaced by CPU (the word that sounds most like it), else None
    command_tail(text)          "Ash, shut down, this is awful." -> "Ash, shut down." (the feeling after a command is not part of the command)
    told_about(text)            "what did I tell you about my ARM chips and CPU" -> ["arm chips", "cpu"]
    Front(rt).handle(ev, now)   the above, in the runtime: True when it answered or resubmitted the line
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import List, Optional

_LEAD = r"^\W*(?:(?:ok(?:ay)?|so|and|well|but|then)[,\s]+)*(?:ash[,\s]+)?(?:(?:ok(?:ay)?|so|and)[,\s]+)*"
_POINT = r"(?:them|it|those|these|that|this\s+one)"
_LEARN_OR_EXPLAIN = re.compile(_LEAD + r"(?:from\s+(?:google|the\s+web|youtube)[,\s]+)?(?:learn\s+)?(?:how\s+(?:to|do\s+(?:i|you|we)|can\s+(?:i|we))\b|what\s+(?:is|are|were|was)\b|"
                               r"tell\s+me\s+(?:more\s+)?about\b|explain\b|teach\s+me\b|learn\s+about\b|what\s+does\b)", re.I)
_END_POINT = re.compile(r"\b(" + _POINT + r")(\s*[?.!]*\s*)$", re.I)


def resolve(text: str, focus: str) -> Optional[str]:
    """The line with its closing pointing-back word replaced by `focus`, for a line that learns or explains; None when nothing is to be replaced."""
    t = (text or "").strip()
    f = (focus or "").strip()
    if not t or not f or len(t.split()) > 14 or not _LEARN_OR_EXPLAIN.match(t):
        return None
    if len(_END_POINT.findall(t)) != 1 or re.search(r"\b" + _POINT + r"\b", _END_POINT.sub("", t), re.I):
        return None                                           # one pointing word, at the end: nothing else the line could be about
    m = _END_POINT.search(t)
    if m.group(1).lower() in ("that", "this one") and re.search(r"\b(?:mean|means|say|said)\s+" + _POINT + r"\s*[?.!]*$", t, re.I):
        return None                                           # "what does that mean" is the previous answer, not a topic
    return t[:m.start()] + f + m.group(2)


_CORR = re.compile(r"^\W*(?:(?:no|nope|nah)[,.!]?\s+)?(?:ash[,\s]+)?(?:i\s+(?:said|meant)|it\s+was|i\s+meant\s+to\s+say|not\s+\w+[,\s]+(?:but\s+)?)\s*(?P<new>[A-Za-z0-9'+#-]+(?:\s+[A-Za-z0-9'+#-]+)?)\W*$", re.I)
_SKIP = {"the", "a", "an", "and", "or", "on", "for", "to", "of", "in", "is", "it", "my", "i", "have", "that", "this", "with", "how", "can", "use", "as", "extend"}


def _like(a: str, b: str) -> float:
    a, b = a.lower(), b.lower()
    r = SequenceMatcher(None, a, b).ratio()
    try:
        from . import phonetic
        if phonetic.sounds_like(a, b):
            r = max(r, 0.8)
    except Exception:
        pass
    return r


def correction(prev: str, said: str) -> Optional[str]:
    """`prev` with the word that sounds most like what was meant replaced by it ("I meant CPU": CBU -> CPU); None when the line is not a correction or nothing in `prev` is close."""
    m = _CORR.match(said or "")
    if not m or not (prev or "").strip():
        return None
    new = m.group("new").strip()
    if len(new.split()) > 2 or re.search(r"\b(?:you|your|me|did|do|was|were)\b", new, re.I):
        return None                                           # "I meant you did well" is praise, not a substitution
    toks = re.findall(r"[A-Za-z0-9'+#-]+", prev)
    best, score = None, 0.0
    for w in toks:
        if w.lower() in _SKIP or w.lower() == new.lower():
            continue
        s = _like(w, new)
        if s > score:
            best, score = w, s
    if best is None or score < 0.5:
        return None
    return re.sub(r"\b" + re.escape(best) + r"\b", new, prev, count=1)


_TAIL = re.compile(r"^(?P<cmd>.+?)[,.;!]?\s+(?:this|it|that|you|everything)(?:'s|'re|\s+is|\s+are)?\s+(?:so\s+|really\s+|just\s+|totally\s+|such\s+a\s+)?"
                   r"(?:awful|terrible|useless|stupid|dumb|horrible|garbage|trash|a\s+mess|bad|broken|annoying|pathetic|a\s+joke|hopeless)\W*$", re.I)
_CMDHEAD = re.compile(_LEAD + r"(?:shut\s*(?:it\s+)?down|shutdown|stop|pause|mute|quit|exit|close|open|play|resume|turn\s+off|go\s+to\s+sleep|be\s+quiet|cancel|undo)\b", re.I)


def command_tail(text: str) -> Optional[str]:
    """The command without a feeling said after it; None when there is no such tail."""
    m = _TAIL.match((text or "").strip())
    if not m:
        return None
    cmd = m.group("cmd").strip(" ,.;!")
    return (cmd + ".") if _CMDHEAD.match(cmd) and len(cmd.split()) >= 1 else None


_TOLD = re.compile(r"^\W*(?:ash[,\s]+)?what\s+(?:did|have)\s+i\s+(?:tell|told|say|said)\s+(?:you|ash)\s+(?:about|on|of)\s+(?P<t>.+?)\W*$", re.I)


def told_about(text: str) -> List[str]:
    m = _TOLD.match(text or "")
    if not m:
        return []
    out = []
    for part in re.split(r"\s*(?:,|\band\b|\bor\b|&)\s*", m.group("t")):
        p = re.sub(r"^(?:my|the|our|your)\s+", "", part.strip(), flags=re.I).strip(" .")
        if p and p.lower() not in ("it", "that", "this", "them"):
            out.append(p.lower())
    return out


class Front:
    def __init__(self, rt):
        self.rt = rt

    def _say(self, ev, line: str, outcome: str = "desktop") -> bool:
        self.rt._wonder_say(ev, type("R", (), {"say": line, "outcome": outcome})())
        return True

    def _resubmit(self, ev, text: str, **meta) -> None:
        from src.senses.base import SensorEvent
        m = dict(getattr(ev, "meta", None) or {}, **meta)
        self.rt.submit(SensorEvent(source=ev.source, modality=ev.modality, text=text, addressed=True, salience=getattr(ev, "salience", 0.9), urgency=getattr(ev, "urgency", 0.6), meta=m))

    def handle(self, ev, now: float) -> bool:
        rt = self.rt
        meta = getattr(ev, "meta", None) or {}
        text = str(getattr(ev, "text", "") or "").strip()
        if not text or meta.get("fronted") or not rt._user_source(ev) or rt._is_guest(ev) or rt.privacy.paused:
            return False
        said_to_ash = rt._meant_for_ash(ev) or (now - float(getattr(rt, "_last_out_at", 0.0) or 0.0) <= 90.0)      # ASH spoke a moment ago: the line is part of that conversation even when the microphone doubted it
        # 1. a command with a feeling after it is the command ("Ash, shut down, this is awful.")
        cmd = command_tail(text)
        if cmd and (said_to_ash or re.match(r"^\W*ash\b", text, re.I)):
            self._resubmit(ev, cmd, fronted="tail", heard_as=text)
            return True
        if not said_to_ash:
            return False
        # 1b. praise and bare insults never reach the model: praise gets a thank-you, an insult gets quiet (the repair mode already counted it)
        rd = getattr(rt, "_last_reading", None)
        if rd is not None and getattr(rd, "text", "") == text:
            if rd.act == "praise" and not meta.get("question"):
                return self._say(ev, "Thanks.", "answer")
            if rd.act == "feeling" and len(text.split()) <= 3:
                rt.gate.note_user_turn()
                return True
        # 2. "I meant CPU": the last line, corrected, run again
        prev = getattr(rt, "_prev_line_before", None)
        if prev and now - prev[1] <= 240.0:
            fixed = correction(prev[0], text)
            if fixed:
                self._say(ev, f"Taking that as: {fixed}", "followup")
                self._resubmit(ev, fixed, fronted="correction", heard_as=text)
                return True
        # 3. "how to use them": the thing being talked about
        stack = list(getattr(rt, "_topic_stack", ()) or ())
        if stack:
            line = resolve(text, stack[0])
            if line:
                self._resubmit(ev, line, fronted="pronoun", heard_as=text)
                return True
        # 4. "what did I tell you about X and Y": what the user said, by topic
        topics = told_about(text)
        if topics:
            from . import knowabout
            sentences = []
            try:
                sentences = list(rt._user_sentences())
            except Exception:
                pass
            hits, seen = [], set()
            pieces = [p.strip() for line in sentences for p in re.split(r"(?<=[.!?])\s+", str(line)) if p.strip() and not p.strip().endswith("?")]     # what was SAID, not the questions asked after it
            for tp in topics:
                ws = [knowabout._stem(w) for w in knowabout._words(tp)]
                for s in reversed(pieces):
                    if s in seen or s.lower().startswith(("what did i", "what do you")):
                        continue
                    if ws and all(w in s.lower() for w in ws):
                        hits.append(s)
                        seen.add(s)
                        break
            if hits:
                return self._say(ev, "You told me: " + " / ".join(f"“{h[:160]}”" for h in hits[:3]), "answer")
            return self._say(ev, "You haven't told me anything about " + " or ".join(topics) + ".", "answer")
        return False
