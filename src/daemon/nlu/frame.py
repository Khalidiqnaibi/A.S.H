"""
src/daemon/nlu/frame.py

The frame of a line: not its words but what it asks ASH to DO and what that needs. From a ClassifiedInput and a comprehension Reading it names the capabilities the request depends on (the screen, the web, the
microphone, the camera, the keyboard and mouse, memory, files, the speaker), checks them against what is actually available right now, and says what is missing, so ASH can answer "I can't see
your screen while privacy is paused" before guessing, instead of after a wrong answer. Pure and deterministic; the runtime supplies `have` (a set of capability names it currently has).

    frame = frame.build(percept, reading_act, text, have)      frame.needs, frame.missing, frame.risky, frame.line()
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, List, Set

_NEEDS = (
    ("screen", re.compile(r"\b(?:screen|window|tab|what(?:'s| is) (?:on|open)|look at (?:this|my|the)|read (?:this|my screen)|screenshot|see (?:this|my screen))\b", re.I)),
    ("web", re.compile(r"\b(?:google|search the web|look (?:it )?up|latest|news|weather|online|from the internet|youtube|video)\b", re.I)),
    ("camera", re.compile(r"\b(?:camera|webcam|my face|do you see me|look at me|how do i look)\b", re.I)),
    ("keyboard", re.compile(r"\b(?:press|click|type (?:in|out)|scroll|switch to|alt.?tab|enter key|up arrow|double.?click)\b", re.I)),
    ("files", re.compile(r"\b(?:file|folder|directory|document|\.py|\.txt|desktop|downloads)\b", re.I)),
    ("memory", re.compile(r"\b(?:remember|remind|note|what did i (?:say|tell)|do you know|did i)\b", re.I)),
    ("speaker", re.compile(r"\b(?:say it|read (?:it )?(?:out|aloud)|speak|out loud)\b", re.I)),
)
_RISKY = re.compile(r"\b(?:delete|remove|format|shut ?down|restart|kill|uninstall|send|post|buy|pay|transfer|overwrite)\b", re.I)


@dataclass
class Frame:
    act: str = "statement"
    needs: List[str] = field(default_factory=list)
    missing: List[str] = field(default_factory=list)
    risky: bool = False

    def line(self) -> str:
        """One honest line when something the request depends on is not available, else ''."""
        if not self.missing:
            return ""
        what = {"screen": "see your screen", "web": "reach the web", "camera": "use the camera", "keyboard": "press keys or click",
                "files": "read your files", "memory": "reach my memory", "speaker": "speak out loud"}
        return "I can't " + " or ".join(what.get(m, m) for m in self.missing[:2]) + " right now."

    def trace(self) -> str:
        return f"{self.act}; needs {', '.join(self.needs) or 'nothing'}" + (f"; missing {', '.join(self.missing)}" if self.missing else "") + ("; risky" if self.risky else "")


def build(percept, act: str, text: str, have: Iterable[str] = ()) -> Frame:
    t = text or ""
    need = [n for n, rx in _NEEDS if rx.search(t)] if getattr(percept, "kind", "") == "said_to_ash" else []
    h: Set[str] = set(have)
    return Frame(act=act or "statement", needs=need, missing=[n for n in need if n not in h], risky=bool(_RISKY.search(t)) and getattr(percept, "kind", "") == "said_to_ash")
