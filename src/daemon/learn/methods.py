"""
src/daemon/learn/methods.py

"Learn how to learn from YouTube": a METHOD -- how to learn something -- learned from advice and turned into a sequence of ASH's own tools, then used every time
ASH is asked to learn something that way ("learn how to tie a tie from YouTube").

    learning a method   the advice found for "how to learn from youtube" is read sentence by sentence; each sentence that names something ASH has a tool for
                        ("find a good tutorial", "read the transcript", "write down the key points", "follow along", "test yourself later") becomes that tool,
                        in the order given. Advice ASH has no tool for ("watch at 1.5x speed") is kept and said, never faked. Without a source to get the
                        material from and to read it, a method is not usable, so those two are put first when the advice left them out.
    using it            run(topic, tools) calls each tool in turn; each says what it did. The tools are injected (the runtime passes the real ones), so the
                        tests touch no network and no screen.

The tools (TOOLS below) are the only things a method can do. Nothing here sends, buys, deletes or installs, and no language model decides any step.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Callable, Dict, List, Optional

SOURCES = {"youtube": "YouTube", "you tube": "YouTube", "videos": "YouTube", "video": "YouTube", "wikipedia": "Wikipedia", "the web": "the web", "google": "the web"}

# tool -> (what it is, in words; the advice that names it)
TOOLS: Dict[str, tuple] = {
    "find":      ("find the best-matching {source} material for it", r"\b(?:search|find|look\s+for|choose|pick|select)\b.{0,40}\b(?:videos?|tutorials?|channels?|articles?|pages?|sources?|lessons?)\b"),
    "read":      ("read its transcript", r"\b(?:transcripts?|captions?|subtitles?|watch(?:ing)?\s+(?:it|the\s+video|actively|carefully)|listen|read\s+(?:it|the\s+article|carefully))\b"),
    "notes":     ("keep the key points as a note", r"\b(?:(?:take|write|make|jot)\s+(?:down\s+)?notes?|note\s+down|write\s+(?:down|out)\s+the|key\s+(?:points|ideas|takeaways))\b"),
    "summary":   ("sum it up in a few sentences and keep that as what I learned", r"\b(?:summar\w*|in\s+your\s+own\s+words|explain\s+it\s+(?:back|to\s+(?:yourself|someone)))\b"),
    "practice":  ("turn any steps in it into something I can do for you", r"\b(?:follow\s+along|practi[cs]e|apply\s+(?:it|what)|try\s+it\s+(?:out|yourself)|hands[-\s]on|do\s+it\s+yourself)\b"),
    "quiz":      ("quiz you on it later", r"\b(?:quiz|test)\s+(?:yourself|your\s+(?:understanding|knowledge|memory))|\brecall\b|\bflash\s*cards?\b"),
    "review":    ("remind you to review it in a few days", r"\b(?:review|revisit|go\s+back\s+over|spaced\s+repetition|rewatch)\b"),
}
ORDER = ["find", "read", "summary", "notes", "practice", "quiz", "review"]
DEFAULT_ADVICE = ("Search for a well-rated tutorial on the topic. Watch it actively and read the transcript. Write down the key points in your own words. "
                  "Follow along and practice the steps yourself. Test yourself afterwards, and review it again a few days later.")

_A = r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:please|ok(?:ay)?|so|and)[,\s]+)*(?:(?:can|could|will)\s+you\s+)?(?:please\s+)?"
_SRC = r"(?P<src>youtube|you\s+tube|videos?|wikipedia|the\s+web|google)"
LEARN_METHOD = re.compile(_A + r"(?:learn|figure\s+out|find\s+out|teach\s+yourself)\s+how\s+to\s+(?:learn|study)\s+(?:things\s+|stuff\s+|anything\s+)?(?:from|on|with|using)\s+" + _SRC + r"\W*$", re.I)
USE = re.compile(_A + r"(?:learn|study|teach\s+yourself)\s+(?:about\s+|how\s+to\s+)?(?P<topic>.{2,80}?)\s+(?:from|on|with|using)\s+" + _SRC + r"\W*$", re.I)
ASK = re.compile(_A + r"(?:how\s+do\s+you\s+learn\s+from\s+" + _SRC + r"|what(?:'s|\s+is)\s+your\s+(?:method|way)\s+(?:for|of)\s+learning\s+from\s+" + r"(?P<src2>youtube|you\s+tube|videos?|wikipedia|the\s+web|google)" + r"|what\s+methods\s+(?:do\s+you\s+know|have\s+you\s+learn(?:ed|t)))\W*$", re.I)


def source_of(s: str) -> str:
    return SOURCES.get(re.sub(r"\s+", " ", (s or "").strip().lower()), (s or "").strip())


def from_advice(text: str) -> Dict[str, Any]:
    """The advice, sentence by sentence, mapped to ASH's tools in the order given. {"tools": [...], "skipped": [advice with no tool]}."""
    tools: List[str] = []
    skipped: List[str] = []
    for sent in [x.strip(" .") for x in re.split(r"(?<=[.!?;])\s+|\s*\n+\s*", text or "") if x.strip(" .")]:
        hit = False
        for part in re.split(r",\s*(?:and\s+)?|\s+and\s+(?=[a-z]+\s)", sent):
            for name in ORDER:
                if re.search(TOOLS[name][1], part, re.I):
                    hit = True
                    if name not in tools:
                        tools.append(name)
        if not hit and re.match(r"^(?:\w+\s+){0,3}?(?:watch|use|set|pause|speed|turn|subscribe|join|avoid|focus|keep|make|try|take|stay)\b", sent, re.I) and len(skipped) < 4:
            skipped.append(sent)
    for need in ("read", "find"):
        if need not in tools:
            tools.insert(0, need)
    tools.sort(key=lambda t: (0 if t == "find" else 1 if t == "read" else 2))
    return {"tools": tools, "skipped": skipped}


def describe(method: Dict[str, Any]) -> str:
    src = method["source"]
    steps = [TOOLS[t][0].format(source=src) for t in method["tools"]]
    s = f"To learn something from {src}, I " + ", then ".join(steps) + "."
    if method.get("skipped"):
        s += " Advice I can't follow myself: " + "; ".join(x[:80] for x in method["skipped"][:3]) + "."
    return s


class Methods:
    def __init__(self, path: Optional[str] = None, clock: Callable[[], float] = time.time):
        self.path, self.clock = path, clock
        self.methods: Dict[str, Dict[str, Any]] = {}
        if path and os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as fh:
                    self.methods = json.load(fh)
            except Exception:
                self.methods = {}

    def save(self) -> None:
        if self.path:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            with open(self.path, "w", encoding="utf-8") as fh:
                json.dump(self.methods, fh, indent=1)

    def learn(self, source: str, advice: str, where: str) -> str:
        src = source_of(source)
        got = from_advice(advice or DEFAULT_ADVICE)
        m = {"source": src, "tools": got["tools"], "skipped": got["skipped"], "from": where if advice else "my own default", "at": self.clock(), "runs": 0}
        self.methods[src.lower()] = m
        self.save()
        return (f"Learned, from {m['from']}. " + describe(m) + f" Say “learn <something> from {src}” and I'll do exactly that.")

    def get(self, source: str) -> Optional[Dict[str, Any]]:
        return self.methods.get(source_of(source).lower())

    def known(self) -> str:
        if not self.methods:
            return "I haven't learned any methods yet. Say “learn how to learn from YouTube” and I will."
        return " ".join(describe(m) for m in self.methods.values())

    def run(self, source: str, topic: str, tools: Dict[str, Callable[[Dict[str, Any]], Optional[str]]]) -> str:
        """Each tool in the method, in order, with a shared state ({"topic", "source", "url", "title", "text", ...}). A tool returns what it did (said), or
        None when it could not -- the run stops there and says why, never pretending the rest was done."""
        m = self.get(source)
        if m is None:
            return f"I don't know how to learn from {source_of(source)} yet. Say “learn how to learn from {source_of(source)}” first."
        state: Dict[str, Any] = {"topic": topic, "source": m["source"]}
        done: List[str] = []
        for t in m["tools"]:
            fn = tools.get(t)
            if fn is None:
                continue
            try:
                r = fn(state)
            except Exception as e:                      # noqa: BLE001 -- a tool failing is said, not raised
                r = None
                state["why"] = state.get("why") or str(e)[:80]
            if r is None:
                why = state.get("why") or "it didn't work"
                head = (" ".join(done) + " ") if done else ""
                return (head + f"I stopped at “{TOOLS[t][0].format(source=m['source'])}”: {why}.").strip()
            if r:
                done.append(r)
        m["runs"] = m.get("runs", 0) + 1
        self.save()
        return " ".join(done)
