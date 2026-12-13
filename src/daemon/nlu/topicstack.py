"""
src/daemon/nlu/topicstack.py

M2 of documentation/design-2026-12-01-mind-as-the-driver.md: the conversation's working memory made visible. A short stack of the subjects being talked about, most recent first. Every addressed line pushes the subject it is about
(comprehend.py's focus); a subject the line points back to is promoted rather than duplicated; entries fade after ten minutes without being mentioned and the stack holds five. "It", "that", "what do you think?", "my conspiracy
theory", "give me an example" are read against it, so they mean what the last minutes were about, not whatever a word overlap finds.

    Stack(clock).push(topic, act="", claim="") / .topics() / .top() / .claim() / .clear()
"""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional

FADE_S = 600.0
SIZE = 5


class Stack:
    def __init__(self, clock: Callable[[], float] = time.time):
        self.clock = clock
        self.items: List[Dict[str, object]] = []          # most recent first: {"topic", "at", "n", "act", "claim"}

    def _fade(self) -> None:
        now = self.clock()
        self.items = [i for i in self.items if now - float(i["at"]) <= FADE_S]

    def push(self, topic: str, act: str = "", claim: str = "") -> None:
        t = (topic or "").strip().lower()
        if not t:
            return
        self._fade()
        for i, it in enumerate(self.items):
            if it["topic"] == t or t in str(it["topic"]).split() or str(it["topic"]) in t.split():
                it["at"], it["n"] = self.clock(), int(it["n"]) + 1
                if act and (act == "hypothesis" or it.get("act") != "hypothesis"):
                    it["act"] = act                       # a later question about the belief does not turn it into a question
                if claim:
                    it["claim"] = claim
                self.items.insert(0, self.items.pop(i))
                return
        self.items.insert(0, {"topic": t, "at": self.clock(), "n": 1, "act": act, "claim": claim})
        del self.items[SIZE:]

    def topics(self) -> List[str]:
        self._fade()
        return [str(i["topic"]) for i in self.items]

    def top(self) -> str:
        t = self.topics()
        return t[0] if t else ""

    def claim(self) -> Optional[Dict[str, object]]:
        """The most recent belief put forward in this conversation, if it is still on the stack: {"topic", "claim"}."""
        self._fade()
        for it in self.items:
            if it.get("claim"):
                return {"topic": it["topic"], "claim": it["claim"]}
        return None

    def clear(self) -> None:
        self.items = []
