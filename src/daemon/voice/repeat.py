"""
src/daemon/voice/repeat.py

ASH saying the same thing twice.

In one session the model said "I didn't go to privacy mode because there was
no trigger to activate it" three times in a row, and gave the same
"three interactions" list twice -- the second time to a line that was barely
a question. A model answer is checked against what ASH itself said in the
last ten minutes: any sentence it already said is dropped. If nothing new is
left, it says so in a few words instead.

Only for the model's free-form answers. A rule's answer ("Privacy mode on.")
is meant to be the same every time.
"""

from __future__ import annotations

import re
import time
from collections import deque
from difflib import SequenceMatcher
from typing import Callable, Deque, List, Optional, Tuple

WINDOW_S = 600.0
RECENT_S = 90.0               # "That's what I just said." only for a repeat of something said this minute or so ago
SAME = 0.8                    # share of words two sentences have in common to count as the same
KEEP = 40                     # sentences remembered
NOTHING_NEW = "That's what I just said."
ECHO_MIN_WORDS = 7                   # a long sentence, said again word for word to a line that shares nothing with the one it answered, is the model stuck on its last answer, not an answer
ECHO = "I don't have anything new for that one -- I'd only be repeating what I just said."

_SENT = re.compile(r"(?<=[.!?])\s+")
_STOP = {"the", "a", "an", "and", "or", "to", "of", "is", "it", "i", "you", "in", "on", "for", "that", "this", "my",
         "me", "be", "as", "so"}


def _words(s: str) -> tuple:
    return tuple(w for w in re.findall(r"[a-z0-9']+", (s or "").lower()) if w not in _STOP)


def _same_question(a: tuple, b: tuple) -> bool:
    """Were the two lines that drew the answers (nearly) the same question? An unknown question (a rule's line, an older entry) is the same as
    any: the guard behaves as it did. Different questions may have the same answer -- "That's what I just said." in reply to a question
    nobody had asked before was wrong twice on 22 Nov."""
    if not a or not b:
        return True
    sa, sb = set(a), set(b)
    if sa == sb:
        return True
    jac = len(sa & sb) / max(1, len(sa | sb))
    # Two content words in common is the same thread ("why didn't you do it" / "but I did order you to do it, why not").
    return jac >= 0.5 or len(sa & sb) >= 2 or SequenceMatcher(None, a, b).ratio() >= 0.6


def _same(a: tuple, b: tuple) -> bool:
    """Same sentence, allowing for a word or two. In order: "the microphone is
    off and the camera is on" is not "the camera is off and the microphone is
    on", though they use the same words."""
    if len(a) < 3 or len(b) < 3:
        return False                      # "Okay." / "Sure." may be said twice
    return SequenceMatcher(None, a, b).ratio() >= SAME


class RepeatGuard:
    def __init__(self, clock: Callable[[], float] = time.time):
        self.clock = clock
        self._said: Deque[Tuple[float, tuple, tuple]] = deque(maxlen=KEEP)      # (when, the sentence's words, the question's words)
        self.stats = {"trimmed": 0, "replaced": 0}

    def _recent(self, now: float, question: tuple = ()) -> List[tuple]:
        return [w for t, w, q in self._said if now - t <= WINDOW_S and _same_question(q, question)]

    def check(self, text: str, now: Optional[float] = None, question: str = "") -> str:
        """`text` without the sentences ASH already said lately -- in answer to the same question; remembers what is left."""
        now = self.clock() if now is None else now
        sents = [s.strip() for s in _SENT.split((text or "").strip()) if s.strip()]
        if not sents:
            return text
        qw = _words(question)
        asked = bool(re.match(r"^\W*(?:(?:ash|so|and|but|ok(?:ay)?)[,\s]+)*(?:what|why|how|when|where|who|whom|which|is|are|was|were|do|does|did|can|could|will|would|should)\b", str(question or ""), re.I)) or str(question or "").strip().endswith("?")
        if qw and not asked:
            # 5 Dec 10:45-10:46 (three different lines, one paragraph about "Advanced Micro Devices"): the same long sentence inside RECENT_S to a COMMAND or a STATEMENT that shares no content word with the
            # first line is an echo of the last answer. A real question may well have the same answer as another (22 Nov: tst_session3), and short answers ("Okay.") and the same question again are not touched.
            def again_here(w: tuple) -> bool:                     # said before in answer to THIS thread: the old rules (That's what I just said.) deal with it
                return any(now - t <= RECENT_S and rq and (set(rq) & set(qw)) and _same(w, r) for t, r, rq in self._said)

            def echo(sent: str) -> bool:
                w = _words(sent)
                return len(w) >= ECHO_MIN_WORDS and not again_here(w) and any(now - t <= RECENT_S and rq and not (set(rq) & set(qw)) and _same(w, r) for t, r, rq in self._said)
            def said_before(sent: str) -> bool:
                w = _words(sent)
                return len(w) >= 3 and not again_here(w) and any(now - t <= RECENT_S and rq and not (set(rq) & set(qw)) and _same(w, r) for t, r, rq in self._said)
            echoed = [x for x in sents if echo(x)]
            if echoed:
                rest = [x for x in sents if x not in echoed]
                if all(said_before(x) for x in rest):             # the short tail of the same paragraph ("ARM stands for Advanced Micro Devices.") was said before too: all of it is the echo
                    self.stats["echoed"] = self.stats.get("echoed", 0) + len(sents)
                    return ECHO
                self.stats["echoed"] = self.stats.get("echoed", 0) + len(echoed)
                sents = rest
                text = " ".join(sents)
        recent = self._recent(now, qw)
        fresh, dropped = [], 0
        seen_here: List[tuple] = []                  # one answer saying the same sentence three times (a small model stuck in a loop)
        for s in sents:
            w = _words(s)
            if any(_same(w, r) for r in recent) or any(_same(w, r) for r in seen_here):
                dropped += 1
            else:
                fresh.append(s)
                seen_here.append(w)
        if not dropped:
            for s in sents:
                self._said.append((now, _words(s), qw))
            return text
        if not fresh:
            if not any(now - t <= RECENT_S and _same(_words(s), w) and _same_question(q, qw) for s in sents for t, w, q in self._said):
                return text           # said ten minutes ago, asked again now: an answer, not a stutter
            self.stats["replaced"] += 1
            return NOTHING_NEW
        self.stats["trimmed"] += dropped
        for s in fresh:
            self._said.append((now, _words(s), qw))
        return " ".join(fresh)

    def note(self, text: str, now: Optional[float] = None):
        """Something ASH said that is not a model answer (a rule's line): it
        counts as said, so the model is not allowed to say it again either,
        but it is never trimmed itself."""
        now = self.clock() if now is None else now
        for s in _SENT.split((text or "").strip()):
            if s.strip():
                self._said.append((now, _words(s), ()))
