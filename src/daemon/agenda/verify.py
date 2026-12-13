"""
src/daemon/agenda/verify.py

JARVIS item 13 (documentation/ideas-2026-12-01c.md): ASH checks its own steps. After a control action it reads back what the screen (the front window's title or process) says; if the step did not
take, the second method is tried; the answer says what happened -- "done", "done, it needed a second try", or "I tried twice and it is still not there" -- instead of a bare "Nevermind". Every
failure is kept in a small log, which the weekly report of ASH's own weak spots (weakspots.py) reads.

    Verifier.run(what, methods, check)   -> Outcome(state, tried, what)   state: done | second | failed | unknown
    outcome.say(done_text)               the sentence that says what happened
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence


@dataclass
class Outcome:
    state: str                       # done | second | failed | unknown
    tried: int
    what: str

    @property
    def ok(self) -> bool:
        return self.state in ("done", "second", "unknown")

    def say(self, done_text: str, failed_text: str = "") -> str:
        if self.state == "second":
            return done_text.rstrip(".") + " -- it needed a second try."
        if self.state == "failed":
            return failed_text or f"I tried {self.tried} way{'s' if self.tried != 1 else ''} to {self.what} and it still isn't there."
        return done_text


class Verifier:
    def __init__(self, clock: Callable[[], float] = time.time, keep: int = 200):
        self.clock = clock
        self.keep = keep
        self.log: List[Dict[str, Any]] = []

    def run(self, what: str, methods: Sequence[Callable[[], Any]], check: Optional[Callable[[], Optional[bool]]] = None) -> Outcome:
        """Try each method in turn until check() says it worked. check() returns True/False, or None when it cannot tell (then a method that reported success is believed)."""
        tried = 0
        for m in methods:
            tried += 1
            try:
                ok = bool(m())
            except Exception:
                ok = False
            if not ok:
                continue
            try:
                seen = check() if check is not None else None
            except Exception:
                seen = None
            if seen is False:
                continue
            return Outcome("unknown" if seen is None else ("done" if tried == 1 else "second"), tried, what)
        self.log.append({"at": self.clock(), "what": what, "tried": tried})
        del self.log[:-self.keep]
        return Outcome("failed", tried, what)

    def failures(self, since: float = 0.0) -> List[Dict[str, Any]]:
        return [e for e in self.log if e["at"] >= since]
