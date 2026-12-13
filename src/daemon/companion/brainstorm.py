"""
src/daemon/companion/brainstorm.py

Listening while the person thinks out loud. "Brainstorm" / "let me think out loud" starts a session; from then on what is said is NOT answered line by line. Each line is sorted (an idea, a decision, a
commitment, a question, a fact claimed) and kept in the session note. ASH speaks only when it has a reason, and rarely:

  * what was just said goes against something said earlier in this session or held in memory         (the contradiction test of claims.py, injected)
  * a number or a plain fact in it is checkable and the check disagrees                               (injected: `check(text) -> str | ""`)
  * the person asks ("what do you think", "any ideas") or stops for a while                            (a question gets an answer; a pause gets at most one offer)
  Every interjection is one short line, then a cooldown (90 s and at least five lines) so it never talks over the person, and "quiet" silences it until "you can talk".

A commitment ("let's build the parser first", "I'll call Omar tomorrow", "we should ship on Friday") becomes a step; "maybe", "what if", "could" are ideas and never become plans. At the end the person gets
the note back (ideas, decisions, open questions, corrections made, steps) and a plan is made only after a yes. No model is used here; the runtime may add one for "a better idea" on request.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional

_LEAD = r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:ok(?:ay)?|so|and|well|now)[,\s]+)*"
START = re.compile(_LEAD + r"(?:(?:let(?:'s|\s+us)|can\s+(?:we|i)|i\s+(?:want|wanna|need)\s+to|i(?:'m|\s+am)\s+(?:going\s+to|gonna)|time\s+to)\s+)?(?:brainstorm|think\s+out\s+loud|ramble|bounce\s+(?:some\s+)?ideas)(?:\s+(?:with\s+you|about\s+(?P<topic>.{2,60}?)|on\s+(?P<topic2>.{2,60}?)))?\W*$|"
                   + _LEAD + r"(?:listen\s+(?:to\s+me\s+)?(?:while\s+i|as\s+i)\s+(?:think|ramble|brainstorm))\W*$", re.I)
END = re.compile(_LEAD + r"(?:that(?:'s|\s+is)\s+(?:it|all)|i(?:'m|\s+am)\s+done|(?:done|stop|end|finish)\s+(?:brainstorming|rambling)|(?:summari[sz]e|recap)\s+(?:that|what\s+i\s+said|this|the\s+(?:session|brainstorm))|what\s+did\s+i\s+(?:just\s+)?say|enough\s+brainstorming)\W*$", re.I)
QUIET = re.compile(_LEAD + r"(?:quiet|be\s+quiet|hold\s+on|let\s+me\s+(?:finish|talk)|don't\s+interrupt|stop\s+interrupting|no\s+comments)\W*$", re.I)
TALK = re.compile(_LEAD + r"(?:you\s+can\s+(?:talk|speak|comment|jump\s+in)|go\s+ahead|what\s+do\s+you\s+think)\W*$", re.I)
MAKE_PLAN = re.compile(_LEAD + r"(?:make|build|turn)\s+(?:that|those|it|them|this)?\s*(?:into\s+)?(?:a\s+)?plan\W*$|" + _LEAD + r"(?:make|create)\s+a\s+plan\b.*$", re.I)
ASKED = re.compile(r"\b(?:what\s+do\s+you\s+think|any\s+ideas|any\s+thoughts|your\s+thoughts|got\s+any\s+suggestions|how\s+would\s+you|am\s+i\s+(?:right|wrong)|does\s+that\s+make\s+sense)\b", re.I)

_COMMIT = re.compile(r"\b(?:let(?:'s|\s+us)\s+(?!see|say|think|talk|not\b)(?P<a>\w+(?:\s+\w+){1,10})|we(?:'ll|\s+will|\s+should|\s+need\s+to|\s+have\s+to)\s+(?P<b>\w+(?:\s+\w+){1,10})|"
                     r"i(?:'ll|\s+will|'m\s+going\s+to|\s+am\s+going\s+to|'m\s+gonna|\s+need\s+to|\s+have\s+to|\s+must)\s+(?P<c>\w+(?:\s+\w+){1,10})|"
                     r"the\s+plan\s+is\s+(?:to\s+)?(?P<d>\w+(?:\s+\w+){1,10})|i(?:'ve|\s+have)\s+decided\s+(?:to\s+)?(?P<e>\w+(?:\s+\w+){1,10})|(?:first|next|then|after\s+that)\s+(?:we|i)\s+(?:will\s+)?(?P<f>\w+(?:\s+\w+){1,10}))", re.I)
_HEDGE = re.compile(r"\b(?:maybe|what\s+if|might|could\s+be|perhaps|not\s+sure|i\s+wonder|possibly|if\s+we|would\s+it\s+be\s+cool)\b", re.I)
_DECIDED = re.compile(r"\b(?:i(?:'ve|\s+have)\s+decided|we(?:'re|\s+are)\s+going\s+with|let's\s+go\s+with|settled\s+on|the\s+decision\s+is)\b", re.I)
_FACTY = re.compile(r"\b\d[\d,.]*\s*(?:%|percent|years?|ms|seconds?|minutes?|hours?|gb|mb|kb|km|miles?|people|users|dollars|\$)|\b(?:is|are|was|were)\s+(?:the\s+)?(?:only|first|largest|biggest|fastest|smallest|oldest|capital|same\s+as)\b", re.I)


def kind_of(text: str, act: str = "") -> str:
    """idea | commitment | decision | question | claim | chatter -- by shape alone."""
    t = " ".join((text or "").split())
    if len(t.split()) < 3:
        return "chatter"
    if act == "question" or t.endswith("?"):
        return "question"
    if _DECIDED.search(t) and not _HEDGE.search(t):
        return "decision"
    if _COMMIT.search(t) and not _HEDGE.search(t):
        return "commitment"
    if _HEDGE.search(t) or act == "hypothesis":
        return "idea"
    if _FACTY.search(t):
        return "claim"
    return "idea" if len(t.split()) >= 6 else "chatter"


def step_of(text: str) -> str:
    """The step a commitment says, in its own words ("let's build the parser first" -> "build the parser first")."""
    m = _COMMIT.search(text or "")
    if not m:
        return ""
    s = next((v for v in m.groupdict().values() if v), "")
    return re.sub(r"\s+", " ", s).strip(" .,!")[:90]


class Session:
    def __init__(self, topic: str = "", clock: Callable[[], float] = None, cooldown_s: float = 90.0, min_lines: int = 5, pause_s: float = 25.0,
                 contradict: Optional[Callable[[str], str]] = None, check: Optional[Callable[[str], str]] = None, idea: Optional[Callable[[List[str]], str]] = None):
        import time
        self.topic = topic
        self.clock = clock or time.time
        self.cooldown_s, self.min_lines, self.pause_s = cooldown_s, min_lines, pause_s
        self.contradict, self.check, self.idea = contradict, check, idea
        self.items: List[Dict[str, Any]] = []
        self.quiet = False
        self.said_at = -1e18
        self.lines_since = 99
        self.last_at = self.clock()
        self.offered_pause = False
        self.corrections: List[str] = []
        self.checks: List[str] = []

    # ---- what a line is
    def hear(self, text: str, act: str = "", now: Optional[float] = None) -> Optional[str]:
        """Take one line in. Returns what ASH says (one short line) or None. Nothing is answered unless there is a reason."""
        now = self.clock() if now is None else now
        text = " ".join((text or "").split())
        if not text:
            return None
        self.last_at, self.offered_pause = now, False
        k = kind_of(text, act)
        prior = [i["text"] for i in self.items]
        self.items.append({"kind": k, "text": text, "at": now, "step": step_of(text) if k == "commitment" else ""})
        self.lines_since += 1
        if ASKED.search(text):                                          # asked for: answered even when quiet
            return self._answer(text, prior)
        if self.quiet or now - self.said_at < self.cooldown_s or self.lines_since < self.min_lines:
            self._collect(text, k, prior)
            return None
        r = self._collect(text, k, prior)
        if r:
            self.said_at, self.lines_since = now, 0
        return r

    def _collect(self, text: str, k: str, prior: List[str]) -> Optional[str]:
        from ..memory import claims
        if k in ("claim", "decision", "commitment", "idea"):
            for p in prior[-30:]:                                       # against what was said earlier in THIS session
                if claims.contradicts(p, text):
                    self.corrections.append(f"“{text[:70]}” against “{p[:70]}”")
                    return f"Careful: earlier you said “{p[:80]}”, and this goes against it."
            if self.contradict:
                m = self.contradict(text)
                if m:
                    self.corrections.append(m[:140])
                    return m
        if k == "claim" and self.check:
            m = self.check(text)
            if m:
                self.checks.append(m[:140])
                return m
        return None

    def _answer(self, text: str, prior: List[str]) -> str:
        self.said_at, self.lines_since = self.clock(), 0
        if self.idea:
            out = self.idea([i["text"] for i in self.items][-12:])
            if out:
                return out
        ideas = [i["text"] for i in self.items if i["kind"] in ("idea", "decision", "commitment")][-3:]
        return ("So far: " + "; ".join(x[:70] for x in ideas) + ". Nothing in it contradicts what I know yet.") if ideas else "I haven't heard enough to say anything useful yet -- keep going."

    def tick(self, now: Optional[float] = None) -> Optional[str]:
        """A pause: at most one offer per pause, and only when something was said and not answered."""
        now = self.clock() if now is None else now
        if self.quiet or self.offered_pause or not self.items or now - self.last_at < self.pause_s or now - self.said_at < self.cooldown_s:
            return None
        self.offered_pause = True
        steps = self.steps()
        if len(steps) >= 2:
            self.said_at = now
            return f"That's {len(steps)} steps so far. Want them as a plan?"
        return None

    # ---- what was said
    def steps(self) -> List[str]:
        out: List[str] = []
        for i in self.items:
            if i["kind"] in ("commitment", "decision") and i["step"] and i["step"].lower() not in (s.lower() for s in out):
                out.append(i["step"])
        return out

    def summary(self) -> str:
        by = {k: [i["text"] for i in self.items if i["kind"] == k] for k in ("idea", "decision", "commitment", "question")}
        parts = []
        if by["idea"]:
            parts.append(f"{len(by['idea'])} ideas (" + "; ".join(x[:60] for x in by["idea"][:3]) + ")")
        if by["decision"]:
            parts.append("decided: " + "; ".join(x[:60] for x in by["decision"][:3]))
        if self.steps():
            parts.append("steps: " + "; ".join(self.steps()[:6]))
        if by["question"]:
            parts.append("open questions: " + "; ".join(x[:60] for x in by["question"][:3]))
        if self.corrections:
            parts.append("things that didn't agree: " + "; ".join(self.corrections[:3]))
        if self.checks:
            parts.append("worth checking: " + "; ".join(self.checks[:3]))
        if not parts:
            return "I didn't catch anything worth keeping."
        tail = " Want the steps as a plan?" if self.steps() else ""
        return ("Here's what I heard" + (f" about {self.topic}" if self.topic else "") + ": " + ". ".join(parts) + "." + tail)

    def note_text(self) -> str:
        return (f"Brainstorm{(' on ' + self.topic) if self.topic else ''}: " + " | ".join(f"{i['kind']}: {i['text']}" for i in self.items if i["kind"] != "chatter"))[:1500]
