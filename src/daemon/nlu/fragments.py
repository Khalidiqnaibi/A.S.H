"""
src/daemon/nlu/fragments.py

T1 of documentation/plan-2026-11-30-remaining.md: a thought said in two breaths. A person thinking aloud stops after "so I was wondering whether the" and goes on a second later; the recogniser hands over two lines
and each used to be answered on its own (the first as nonsense). A line that ends HANGING (a comma, or a word that cannot end a sentence: and, but, the, to, with, because, if ...) from the microphone is held for
a few seconds; if the next microphone line comes in time, the two become one; if not, the first is let through as it was. Complete lines ("stop", "what time is it") are never held.

    hanging(text)                  True when the line cannot be the end of a thought
    Joiner(hold_s).feed(events, now, is_mic) -> events to handle now
"""

from __future__ import annotations

import re
from typing import Any, List, Optional

_END_WORDS = set("""and but or so because if then the a an to of for with at in on by from as that which who whose while when where whether than like about into onto over under between among my your his her their our
its this these those some any each every both either neither not no also just even only maybe um uh er hmm well okay""".split())


def hanging(text: str) -> bool:
    t = (text or "").strip()
    if not t or len(t) > 160:
        return False
    if re.search(r"[.?!]\s*$", t):
        return False
    if t.endswith(",") or t.endswith("-") or t.endswith("…") or t.endswith("..."):
        return True
    last = re.findall(r"[A-Za-z']+", t)
    return bool(last) and last[-1].lower() in _END_WORDS and len(t.split()) >= 2


class Joiner:
    def __init__(self, hold_s: float = 3.0):
        self.hold_s = hold_s
        self.held: Optional[Any] = None
        self.held_at = 0.0
        self.joined = 0

    def feed(self, events: List[Any], now: float, is_mic) -> List[Any]:
        """Called every tick with the events drained: what is returned is what to handle now. Only the LAST event of a batch can be held (nothing was said after it yet)."""
        out: List[Any] = []
        if self.held is not None and now - self.held_at > self.hold_s:
            out.append(self.held)                         # nothing came in time: it goes through as it was said
            self.held = None
        for i, ev in enumerate(events):
            text = str(getattr(ev, "text", "") or "")
            if not is_mic(ev) or not text.strip():
                out.append(ev)
                continue
            if self.held is not None:
                a, self.held = self.held, None
                ev.text = (str(a.text).rstrip(" ,-") + " " + text).strip()
                ev.meta = dict(getattr(ev, "meta", None) or {}, heard_as=str(a.text) + " | " + text, joined=True)
                self.joined += 1
                text = ev.text
            if hanging(text) and i == len(events) - 1:
                self.held, self.held_at = ev, now
                continue
            out.append(ev)
        return out
