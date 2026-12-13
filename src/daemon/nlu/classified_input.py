"""
src/daemon/nlu/classified_input.py

Every input is typed before anything else happens to it. A sensor event, a typed line, a tab change, a face, a battery threshold and two people talking to each other are different things and ASH
used to meet them all as "an event with text". A ClassifiedInput says what KIND of thing arrived, whether it is meant for ASH, what it expects back (an answer, an act, just to be noticed, nothing) and what
it brought to mind (concepts, via concepts/hubs.py). It is the first step of the pipeline: percept -> frame -> context -> deliberation -> reply. Pure and deterministic; no model.

kinds:  said_to_ash   typed, or spoken to ASH            side_talk   speech nobody addressed to ASH (two people talking, a video)
        screen        window, tab, page or screen text   presence    camera, face, motion, someone arrived or left
        threshold     battery, memory, temperature, a failing job (urgent telemetry)         quiet   idle or the clock
        other         anything not recognised (kept, never dropped)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, List, Optional

_SCREEN = re.compile(r"(?:window|tab|browser|screen|page|focus|app)", re.I)
_PRESENCE = re.compile(r"(?:face|cam|camera|motion|presence|person|vision|gesture|posture)", re.I)
_THRESHOLD = re.compile(r"(?:battery|memory|ram|cpu|disk|temp|thermal|power|network|build|job|system)", re.I)
_QUIET = re.compile(r"(?:idle|clock|timer|tick|schedule)", re.I)


@dataclass
class ClassifiedInput:
    kind: str
    source: str
    text: str = ""
    meant: bool = False                    # meant for ASH
    expects: str = "nothing"               # answer | act | notice | nothing
    urgency: float = 0.0
    evoked: List[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def brief(self) -> str:
        return f"{self.kind} via {self.source} (expects {self.expects})" + (f", evokes {', '.join(self.evoked[:3])}" if self.evoked else "")


def classify_input(ev: Any, meant: Optional[bool] = None) -> ClassifiedInput:
    """Type one event. `meant` overrides the event's own addressed flag when the runtime has decided better (a name said, a conversation open)."""
    src = str(getattr(ev, "source", "") or "").lower().removeprefix("sim:")
    text = str(getattr(ev, "text", "") or "").strip()
    urgency = float(getattr(ev, "urgency", 0.0) or 0.0)
    addressed = bool(getattr(ev, "addressed", False)) if meant is None else bool(meant)
    modality = str(getattr(getattr(ev, "modality", ""), "value", getattr(ev, "modality", "")) or "")
    meta = dict(getattr(ev, "meta", None) or {})
    if src == "console":
        return ClassifiedInput("said_to_ash", src, text, True, "answer" if text else "nothing", urgency, meta=meta)
    if src in ("microphone", "mic", "voice", "livevoice"):
        if addressed:
            return ClassifiedInput("said_to_ash", src, text, True, "answer", urgency, meta=meta)
        return ClassifiedInput("side_talk", src, text, False, "notice", urgency, meta=meta)
    if modality == "vision" or _PRESENCE.search(src):
        return ClassifiedInput("presence", src, text, False, "notice", urgency, meta=meta)
    if _SCREEN.search(src) or modality == "text" and _SCREEN.search(text[:40]):
        return ClassifiedInput("screen", src, text, False, "notice", urgency, meta=meta)
    if urgency >= 0.5 or _THRESHOLD.search(src):
        return ClassifiedInput("threshold", src, text, False, "act" if urgency >= 0.5 else "notice", urgency, meta=meta)
    if _QUIET.search(src):
        return ClassifiedInput("quiet", src, text, False, "nothing", urgency, meta=meta)
    return ClassifiedInput("other", src, text, addressed, "answer" if addressed else "notice", urgency, meta=meta)


def attach_evoked_concepts(p: ClassifiedInput, brain: Any) -> ClassifiedInput:
    """Fill in what the percept brought to mind from the brain's last concept activation (empty when there is no graph)."""
    try:
        p.evoked = [e[1] for e in (getattr(brain, "last_evoked", None) or [])][:3]
    except Exception:
        p.evoked = []
    return p
