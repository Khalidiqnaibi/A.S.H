"""
src/daemon/nlu/comprehend.py

M1 of documentation/design-2026-12-01-mind-as-the-driver.md: every line becomes a READING before anything is chosen from it. A reading says what the line IS (a question, a command, a belief about something, a feeling, a correction,
an answer, chatter), what it is ABOUT (the topic words, with "my idea" / "that" resolved to the thing talked about before), who holds the claim and how strongly, which topics ASH holds nothing on (the gaps), and what ASH needs
to ask. No model: the act comes from the sentence's shape and the belief/feeling/correction words, the topics from mindnames.name_text, the focus from the topic stack of the conversation.

    read(text, addressed=True, stack=(), knows=None, everyday=None, pending=False) -> Reading
    Reading.act      question | opinion | command | hypothesis | feeling | correction | answer | chatter | statement
    Reading.about    topic phrases, in order of weight ("neural network", "human neurons")
    Reading.focus    the topic the line is mainly about: its own, else the one carried from `stack`
    Reading.stance   {"holder": "user"|"", "polarity": +1|-1, "strength": 0..1, "claim": text} for a belief
    Reading.gaps     topics in `about` that `knows` says ASH does not hold and that are not everyday words (for a claim, a question or a statement alike: what ASH may OFFER to look up; it never looks up a claim by itself)
    Reading.ask      what ASH must ask first ("About what?"), or ""
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

from ..memory import mindnames

_LEAD = r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:so|and|also|well|okay|ok|oh|but|then)[,\s]+)*"
_BELIEF = re.compile(r"\b(?:i\s+(?:really\s+)?(?:believe|think|reckon|suspect|guess|feel\s+like|bet)|my\s+(?:idea|theory|conspiracy\s+theory|hypothesis|belief|opinion|take|guess)\s+is|what\s+if|maybe|perhaps|"
                     r"i(?:'m|\s+am)\s+(?:sure|convinced|certain)|it\s+seems\s+to\s+me|in\s+my\s+(?:opinion|view))\b", re.I)
_STRONG = re.compile(r"\b(?:believe|sure|convinced|certain|definitely|obviously|really)\b", re.I)
_WEAK = re.compile(r"\b(?:maybe|perhaps|guess|what\s+if|might|could\s+be)\b", re.I)
_NEG = re.compile(r"\b(?:doubt|don't\s+believe|do\s+not\s+believe|not\s+convinced|isn't|aren't|not\s+true)\b", re.I)
_CLAIMY = re.compile(r"\b(?:most|more|less|better|worse|best|worst|inefficient|efficient|only|never|always|better\s+than|is\s+the|are\s+the|would\s+be|will\s+be|need\s+(?:a|an|to)|should)\b", re.I)
_QUESTION = re.compile(_LEAD + r"(?:what|who|whom|whose|which|why|how|when|where|is|are|was|were|do|does|did|can|could|will|would|should|may|might|have|has)\b", re.I)
_OPINION = re.compile(r"\bwhat\s+(?:do|did|would)\s+you\s+(?:think|feel|reckon)\b|\bwhat(?:'s|\s+is)\s+your\s+(?:take|opinion|view)\b|\bdo\s+you\s+(?:agree|think\s+so)\b", re.I)
_COMMAND = re.compile(_LEAD + r"(?:from\s+(?:google|the\s+web|youtube)[,\s]+)?(?:please\s+)?(?:open|close|play|pause|stop|start|switch|shut|quit|exit|mute|unmute|resume|cancel|find|search|learn|teach|remember|remind|set|turn|check|clean|undo|run|call|try|test|show|list|forget|read|give|tell|make|take|go|press|click|scroll|type|write|send|save|add|put|put|bring|take|activate|enable|disable|mute|unmute|increase|decrease|raise|lower|record|launch|move|hide|describe|explain|summari[sz]e|compare|define|look|note|do|keep|hold|wake|sleep|print|copy|paste|delete|download|upload)\b", re.I)
_REQUEST = re.compile(r"\b(?:give\s+me|show\s+me|tell\s+me|explain|describe)\b", re.I)
_FEELING = re.compile(r"\b(?:you(?:'re|\s+are)\s+(?:so\s+)?(?:\w+\s+){0,3}?(?:dumb|stupid|useless|annoying|slow|bad|terrible|awful|smart|great|amazing|good)|shut\s+up|i(?:'m|\s+am)\s+(?:so\s+)?(?:tired|sad|angry|happy|bored|stressed|exhausted|upset|excited|anxious|worried)|i\s+feel\s+(?:\w+)|i\s+hate\s+(?:this|that|it)|that(?:'s|\s+is)\s+(?:so\s+)?(?:annoying|great|awesome|terrible))\b", re.I)
_INSULT = re.compile(r"^\W*(?:ash[,\s]+)?(?:you\s+)?(?:dumb\s*ass|dumbass|idiot|stupid|bruh+|ugh+|argh+|useless|moron|trash|garbage|wtf)\W*$", re.I)
_WHY_YOU = re.compile(r"^\W*(?:(?:and|but|so|ok(?:ay)?)[,\s]+)*(?:ash[,\s]+)?why\s+(?:did|do|are|were|would)\s+you\s+(?:say|said|do|did|write|wrote|saying|doing|answer|pick|choose|go|click|press|open|close|make|made|keep)\b", re.I)
_HOW_USE = re.compile(r"^\W*(?:(?:and|so|ok(?:ay)?)[,\s]+)*(?:ash[,\s]+)?(?:how|what)\s+(?:do|can|does|would)\s+(?:you|i|we)\s+(?:use|work|operate|run)\s+(?:your|the)\s+(?P<x>[A-Za-z][\w -]{1,30}?)\W*$", re.I)
_CORRECTION = re.compile(_LEAD + r"(?:no[,.!]?\s|nope|that(?:'s|\s+is)\s+(?:wrong|not\s+(?:right|what))|not\s+what\s+i|you\s+(?:didn't|did\s+not|never|haven't)|wrong|i\s+(?:said|meant)\b)", re.I)
_POINT_BACK = re.compile(r"\b(?:it|that|this|those|these|them|one|the\s+(?:same|first|second|last)\s+one)\b|\b(?:an\s+example|another\s+example|more|why|how\s+so|what\s+about)\b", re.I)
_MY_CLAIM = re.compile(r"\bmy\s+(?:idea|theory|conspiracy\s+theory|hypothesis|belief|opinion|take|guess|claim|point)\b", re.I)
_YOURS = re.compile(r"\b(?:your|yours|yourself|you\s+(?:know|remember|store|hold))\b", re.I)
_META = {"idea", "ideas", "theory", "conspiracy", "hypothesis", "belief", "opinion", "take", "guess", "claim", "point", "way", "example", "examples", "thing", "things", "problem", "answer", "question", "better", "worse", "best", "ever"}
_SPLIT = re.compile(r"\s*(?:[,;:]|\band\b|\bthat\b|\bwhich\b|\bbut\b|\bor\b|\bbecause\b|\bso\b)\s*", re.I)


@dataclass
class Reading:
    text: str
    act: str = "statement"
    about: List[str] = field(default_factory=list)
    focus: str = ""
    stance: Dict[str, Any] = field(default_factory=dict)
    gaps: List[str] = field(default_factory=list)
    ask: str = ""
    about_self: bool = False                 # "your memory structure": about ASH's own, not the machine
    refers_to_claim: bool = False            # "my idea", "my conspiracy theory": the claim made earlier in the thread
    why: str = ""
    fix: str = ""                            # a correction's replacement word ("I meant CPU" -> "CPU")

    def brief(self) -> str:
        bits = [self.act] + ([f"about {', '.join(self.about[:3])}"] if self.about else []) + ([f"focus {self.focus}"] if self.focus else [])
        return "; ".join(bits)


def topics(text: str, limit: int = 4) -> List[str]:
    """The topic phrases of a line, heaviest first: every run of content words, not only the best one."""
    out: Dict[str, float] = {}
    for piece in _SPLIT.split(text or ""):
        n, q = mindnames.name_text(piece)
        if n and q >= 0.45 and n not in out:
            out[n] = q
    ranked = sorted(out.items(), key=lambda kv: (-kv[1], -len(kv[0].split())))
    clean: List[str] = []
    for n, _ in ranked:
        ws = n.split()
        while ws and ws[-1] in _META:
            ws.pop()                                      # "inefficient way" -> "inefficient"; "conspiracy theory" -> nothing: those words name the claim, not its subject
        while ws and ws[0] in _META:
            ws.pop(0)
        if " ".join(ws) and " ".join(ws) not in clean:
            clean.append(" ".join(ws))
    return clean[:limit]


def _stance(text: str) -> Dict[str, Any]:
    pol = -1 if _NEG.search(text) else 1
    strength = 0.9 if _STRONG.search(text) else 0.4 if _WEAK.search(text) else 0.65
    claim = re.sub(r"^.*?\b(?:that|is|believe|think)\b\s*", "", text, count=1, flags=re.I).strip(" .") or text.strip(" .")
    return {"holder": "user", "polarity": pol, "strength": strength, "claim": claim[:160]}


def read(text: str, addressed: bool = True, stack: Sequence[str] = (), knows: Optional[Callable[[str], bool]] = None,
         everyday: Optional[Callable[[str], bool]] = None, pending: bool = False) -> Reading:
    t = (text or "").strip()
    r = Reading(text=t)
    if not t:
        r.act = "chatter"
        return r
    r.about = topics(t)
    m_use = _HOW_USE.match(t)
    if m_use:                                         # "how do you use your mind": the subject is the thing used, not "use"
        r.about = [m_use.group("x").strip().lower()]
    r.about_self = bool(_YOURS.search(t))
    r.refers_to_claim = bool(_MY_CLAIM.search(t))
    words = t.split()
    from . import front, yesno
    from .. import repair
    if repair._PRAISE.search(t) and not t.rstrip().endswith("?") and len(words) <= 10:
        r.act = "praise"                             # "Nice, good shit." / "No, I meant you did well.": praise, swearword or not
    elif yesno.is_keep(t):
        r.act = "keep"                               # "Keep what you learned.": the opposite of forgetting
    elif front.command_tail(t):
        r.act = "command"                            # "Ash, shut down, this is awful.": the command, with a feeling after it
    elif _INSULT.match(t):
        r.act = "feeling"
    elif _WHY_YOU.match(t):
        r.act = "why"                                # about ASH's own last reply or act, never about the topic in front
        r.about_self = True
    elif _OPINION.search(t):
        r.act = "opinion"
    elif _QUESTION.match(t) or t.rstrip().endswith("?"):
        r.act = "question"
    elif _CORRECTION.match(t) and len(words) <= 14:
        r.act = "correction"
        mf = front._CORR.match(t)
        if mf and not re.search(r"\b(?:you|your|me|did|do|was|were)\b", mf.group("new"), re.I):
            r.fix = mf.group("new").strip()          # "I meant CPU" -> CPU
    elif _FEELING.search(t) and not _BELIEF.search(t):
        r.act = "feeling"
    elif _BELIEF.search(t) and (len(r.about) >= 1 and (_CLAIMY.search(t) or len(words) >= 8)):
        r.act = "hypothesis"
        r.stance = _stance(t)
    elif _COMMAND.match(t):
        r.act = "command"
    elif pending and len(words) <= 6:
        r.act = "answer"
    elif not addressed and len(words) <= 6:
        r.act = "chatter"
    else:
        r.act = "statement"
    if r.act == "opinion" and r.refers_to_claim is False and not r.about:
        r.refers_to_claim = bool(stack)               # "what do you think?" with nothing else is about what was just said
    # focus: its own topic, else the conversation's (a pointing-back line, or a topic-less opinion / request)
    own = r.about[0] if r.about else ""
    points_back = bool(_POINT_BACK.search(t)) and (not own or len(words) <= 5)
    if r.act == "why":
        r.focus = ""
        r.why = "about my last reply"
    elif (points_back or not own or r.refers_to_claim) and stack:
        r.focus = stack[0]
        r.why = "carried from the conversation"
    else:
        r.focus = own
    if r.act in ("opinion", "question") and not r.focus and not stack and len(words) <= 5:
        r.ask = "About what?"
    # gaps: the topics ASH holds nothing on and that are not everyday words
    if knows is not None:
        for a in r.about:
            head = a.split()[-1]
            if everyday is not None and all(everyday(w) for w in a.split()):
                continue
            if not knows(a) and not knows(head):
                r.gaps.append(a)
    return r
