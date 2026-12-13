"""
src/daemon/nlu/dryrun.py

"How would you search a youtube video?" -- what ASH WOULD do for a request, said without doing it. 28 Nov that went to the language model, which described typing "youtube.com" into a browser's address bar:
a guess about a program it is not. The readers ASH already has -- the pipe stages, the command rules, the sentence encoder's features, its capability list -- are asked about the request instead, and nothing is run.

    parse(text)                         "how would you X", "what would you do if I said X", "what happens if I say X" -> X  ("" for anything else)
    describe(x, pipe, stage, route, closest)     one honest sentence; the readers are passed in, so this module needs no runtime
"""

from __future__ import annotations

import re
from typing import Any, Callable, Optional

_Q = r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:so|and|ok(?:ay)?|but)[,\s]+)*"
_RX = [re.compile(_Q + r"how\s+(?:would|could|might)\s+you\s+(?:go\s+about\s+)?(?P<x>.{3,100}?)\W*$", re.I),
       re.compile(_Q + r"what\s+(?:would|will)\s+you\s+do\s+(?:if\s+i\s+(?:said|asked|told\s+you|wanted)\s+(?:you\s+)?(?:to\s+)?|to\s+|for\s+)(?P<x>.{3,100}?)\W*$", re.I),
       re.compile(_Q + r"what\s+(?:happens|would\s+happen)\s+if\s+i\s+(?:say|said|ask|asked|tell|told)\s+(?:you\s+)?(?:to\s+)?(?P<x>.{3,100}?)\W*$", re.I)]
_NOT = re.compile(r"^(?:feel|think|know|learn|remember|handle|cope|answer|respond|react|help|be|look|sound)\b", re.I)


def parse(text: str) -> str:
    t = (text or "").strip()
    for rx in _RX:
        m = rx.match(t)
        if m:
            x = m.group("x").strip(" .,?!\"'“”")
            x = re.sub(r"^(?:the\s+)?(?:words?|phrase)\s+", "", x, flags=re.I).strip(" \"'“”")
            if x and not _NOT.match(x):
                return x
    return ""


def describe(x: str, pipe: Callable[[str], Optional[dict]], stage: Callable[[str], Any], route: Callable[[str], Any], closest: Callable[[str], Any]) -> str:
    p = pipe(x)
    if p:
        steps = "; ".join(" → ".join(s.say for s in g) for g in p["parallel"])
        changes = any(getattr(s, "effect", False) for g in p["parallel"] for s in g)
        return f"I'd do it in steps: {steps}." + (" One of them changes something, so I'd read the plan back and wait for your yes first." if changes else " Nothing in it changes anything, so I'd just run it.")
    st = stage(x)
    if st is not None:
        if getattr(st, "name", "") == "act":
            return f"I'd do that directly, as a command for the computer: “{st.arg}” -- the same way as when you say it, asking first if it can't be undone."
        if getattr(st, "name", "") == "search_web":
            return f"I'd open a Google search for “{st.arg}” in your browser -- and if you add “then read the first result”, I'd read that too."
        return f"I'd {st.say}."
    r = route(x)
    if r is not None and getattr(r, "phrase", ""):
        return f"That's one of the things I do by rule, no language model: I'd treat it as “{r.phrase}”."
    cap = closest(x)
    if cap is not None:
        first = re.split(r"(?<=[.!?])\s+", re.sub(r"^Yes[.,]?\s*(?:--\s*)?", "", cap.says.strip()))[0][:200]
        return f"The nearest thing I do is my {cap.name}: {first}"
    return "I don't have a rule or a tool for that, so I'd have to ask the language model -- and it only guesses at what I can do. Tell me the steps and I'll learn them: “to <do it> means: ...”."
