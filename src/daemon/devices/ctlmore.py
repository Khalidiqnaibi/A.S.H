"""
src/daemon/devices/ctlmore.py

What the control layer owes the person after it acts (ideas 2026-12-01b items 26, 27, 29, 30, 31, 35; ideas 2026-12-01 items 14, 15):

  * `describe(last)`            "I pressed Back at 15:33." -- said for a why ("Why do you do it in the window?") or a correction ("you just didn't go back")
  * `kind(text)`                a why / a correction about the last control action / a "that was wrong" remark, as its own thing (never the model)
  * `undo_for(last)`            the line that undoes it ("go forward", "scroll up", "close this tab")
  * `Nevermind`                 the third "never mind" in a row becomes one question ("I keep missing -- what are you trying to do?"), and the answer is kept
  * `frustration(text)`         "You're so smart yet so fucking dumb", "shut the fuck up": repair mode answers, short, no joke, no excuse
  * `bare_number(text)`         "25." after a volume command is the volume
  * `repeat_parse(text)`        "keep pressing up until you see X"
  * `mood_face(text)`           "make a hubby face" is a happy face, by sound
  * `read_lines(items)`         "read me that list / what's on the screen"
No machine is touched here; ambient.py and control.py call these.
"""
from __future__ import annotations

import re
import time
from collections import deque
from datetime import datetime
from typing import Any, Deque, Dict, List, Optional, Tuple

from ..nlu import phonetic

_KEYS_SAY = {("alt", "left"): "Back", ("alt", "right"): "Forward", ("f5",): "Refresh", ("ctrl", "t"): "New tab", ("ctrl", "w"): "Close tab", ("ctrl", "shift", "t"): "Reopen tab",
             ("f", ): "the full screen key (f)", ("f11",): "Full screen (F11)", ("esc",): "Escape", ("space",): "Space", ("ctrl", "tab"): "Next tab", ("ctrl", "shift", "tab"): "Previous tab",
             ("ctrl", "="): "Zoom in", ("ctrl", "-"): "Zoom out", ("ctrl", "c"): "Copy", ("ctrl", "v"): "Paste", ("ctrl", "z"): "Undo", ("win", "d"): "Show desktop"}
_UNDO = {("alt", "left"): "go forward", ("alt", "right"): "go back", ("ctrl", "t"): "close this tab", ("ctrl", "w"): "reopen the tab", ("ctrl", "="): "zoom out", ("ctrl", "-"): "zoom in",
         ("ctrl", "tab"): "previous tab", ("ctrl", "shift", "tab"): "next tab", ("ctrl", "z"): "redo", ("ctrl", "y"): "undo", ("f11",): "exit full screen", ("win", "down"): "maximize", ("win", "up"): "minimize"}


def _app_of(title: str) -> str:
    t = (title or "").strip()
    return t.rsplit(" - ", 1)[-1].strip() if " - " in t else ""


def describe(last: Dict[str, Any]) -> str:
    """'I pressed Back in Opera at 15:33.' from the record Control keeps of its last action."""
    kind, keys = last.get("kind"), tuple(last.get("keys") or ())
    when = datetime.fromtimestamp(float(last.get("at") or time.time())).strftime("%H:%M")
    app = _app_of(str(last.get("title") or ""))
    where = f" in {app}" if app else ""
    if kind == "keys":
        name = _KEYS_SAY.get(keys) or "+".join(keys)
        what = f"pressed {name}"
    elif kind == "scroll":
        what = "scrolled " + ("up" if int(last.get("arg") or 0) > 0 else "down")
    elif kind in ("find_click", "click_n", "click_ord", "mouse"):
        what = "clicked " + (f"“{last['arg']}”" if isinstance(last.get("arg"), str) and kind == "find_click" else "with the mouse")
    elif kind == "type":
        what = "typed it"
    else:
        what = "did " + str(kind or "something")
    return f"I {what}{where} at {when}."


def undo_for(last: Dict[str, Any]) -> Optional[str]:
    keys = tuple(last.get("keys") or ())
    if last.get("kind") == "keys" and keys in _UNDO:
        return _UNDO[keys]
    if last.get("kind") == "scroll":
        return "scroll up" if int(last.get("arg") or 0) < 0 else "scroll down"
    return None


_WHY = re.compile(r"\bwhy\s+(?:did|do|are|would)\s+you\s+(?:do|press|click|use|go|open|close|type|scroll|pick|choose)\b|\bwhy\s+(?:in|on|with)\s+the\s+(?:window|tab|page)\b", re.I)
_CORRECT = re.compile(r"\byou\s+(?:just\s+)?(?:didn'?t|did\s+not|never|haven'?t|failed\s+to)\s+(?:go|click|type|press|scroll|open|close|refresh|reload|do|use|search|find)\b"
                      r"|\byou\s+(?:just\s+)?(?:typed|pressed|clicked|opened|closed)\s+(?:it\s+)?(?:without|in\s+the\s+wrong|the\s+wrong)\b|\bnot\s+(?:in|on)\s+the\s+(?:window|tab)\b|\bthat(?:'?s\s+not|\s+(?:isn'?t|is\s+not|wasn'?t|was\s+not))\s+what\s+i\s+(?:meant|said|asked)\b", re.I)
_WRONG = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:bruh+|that(?:'s|\s+is|\s+was)\s+(?:wrong|not\s+right|not\s+it)|no+[,\s]+not\s+that|undo\s+that|that\s+was\s+wrong|wrong\s+(?:one|thing|tab|window))\W*$", re.I)


def kind(text: str) -> Optional[str]:
    """'why' | 'correction' | 'wrong' for a line about the last control action; None otherwise."""
    t = (text or "").strip()
    if not t or len(t) > 160:
        return None
    if _WRONG.match(t):
        return "wrong"
    if _CORRECT.search(t):
        return "correction"
    if _WHY.search(t):
        return "why"
    return None


class Nevermind:
    """Three 'never mind' lines inside two minutes: stop trying and ask once what the person is after (the answer is kept, so it can become a seed)."""
    _RX = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:never\s*mind|nevermind|forget\s+it|drop\s+it|cancel\s+that)\W*$", re.I)
    ASK = "I keep missing -- what are you trying to do?"

    def __init__(self, window_s: float = 120.0, need: int = 3):
        self.window, self.need = window_s, need
        self.hits: Deque[float] = deque(maxlen=6)
        self.waiting_at = 0.0
        self.answers: List[str] = []

    def hear(self, text: str, now: float) -> Optional[str]:
        t = (text or "").strip()
        if self.waiting_at and now - self.waiting_at <= 90.0 and t and not self._RX.match(t):
            self.waiting_at = 0.0
            self.answers.append(t)            # not consumed: the line goes on and is done, and is also kept as the seed
            return None
        if not self._RX.match(t):
            return None
        self.hits.append(now)
        recent = [x for x in self.hits if now - x <= self.window]
        if len(recent) >= self.need:
            self.hits.clear()
            self.waiting_at = now
            return self.ASK
        return None


_FRUSTRATED = re.compile(r"\b(?:fuck\w*|shut\s+(?:the\s+\w+\s+)?up)\b", re.I)
_AT_ASH = re.compile(r"\b(?:you(?:'re|\s+are)?|your|ash)\b|^\W*shut\b", re.I)


def frustration(text: str) -> bool:
    t = (text or "").strip()
    return bool(t) and len(t) <= 120 and bool(_FRUSTRATED.search(t)) and bool(_AT_ASH.search(t))


def frustration_reply(last_said: str, last_act: str = "") -> str:    # last_act is a sentence ("I pressed Back in Opera at 15:33.")
    """Short, no joke, no excuse: what went wrong last, then quiet."""
    went = f" {last_act}" if last_act else (f" The last thing I said was “{last_said[:60]}”." if last_said else "")
    return f"Sorry.{went} I'll stay quiet for two minutes."


_BARE = re.compile(r"^\W*(?:(?:set\s+it\s+to|to|make\s+it|volume)\s+)?(\d{1,3})(?:\s*(?:percent|%))?\W*$", re.I)


def bare_number(text: str) -> Optional[int]:
    m = _BARE.match(text or "")
    if not m:
        return None
    n = int(m.group(1))
    return n if 0 <= n <= 100 else None


_REPEAT = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:please\s+)?keep\s+(?:on\s+)?(?:pressing|hitting|tapping|clicking)\s+(?:the\s+)?(?P<k>up|down|left|right|tab|page\s+down|page\s+up|space|enter|next|arrow\s+(?:up|down|left|right))(?:\s+(?:arrow|key|button))?\s+(?:until|till|till\s+you|until\s+you)\s+(?:you\s+)?(?:see|find|get\s+to|reach|hit)\s+(?:the\s+)?(?P<x>.+?)\s*(?:\s+(?:in|on|at)\s+(?:the\s+)?(?:first|top|command|screen|page|window|list)\b.*)?\W*$", re.I)


def repeat_parse(text: str) -> Optional[Tuple[str, str]]:
    """('up', 'IWR') for "Keep pressing up until you see IWR in the first of the command"; None for anything else."""
    m = _REPEAT.match(text or "")
    if not m:
        return None
    k = re.sub(r"^arrow\s+", "", m.group("k").lower()).replace(" ", "")
    k = {"pageup": "pageup", "pagedown": "pagedown", "next": "tab"}.get(k, k)
    x = m.group("x").strip(" .,'\"")
    return (k, x) if x and len(x.split()) <= 5 else None


_KEYS = r"(?P<k>up|down|left|right|tab|page\s+down|page\s+up|space|enter|return|escape|esc|arrow\s+(?:up|down|left|right))"
_SEQ_SPLIT = re.compile(r"\s*(?:,|;|\.\s|\bthen\b|\band\s+then\b|\bafter\s+that\b)\s*(?:and\s+|then\s+)?", re.I)
_SEQ_FOCUS = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:please\s+)?(?:switch|go|jump|alt[\s-]?tab)\s+(?:over\s+)?to\s+(?:the\s+)?(?P<app>[\w .+#-]{2,30}?)\W*$", re.I)
_SEQ_REPEAT = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:please\s+)?(?:keep\s+(?:on\s+)?)?(?:pressing|hitting|tapping|clicking|press|hit|tap|click)\s+(?:the\s+)?" + _KEYS + r"(?:\s+(?:arrow|key|button))?\s+(?:until+|till+)\s+(?:you\s+(?:see|find|get\s+to|reach)\s+|"
                         r"(?:the\s+)?(?:start|beginning|first\s+word)\s+of\s+(?:the\s+)?(?:command|line|text)\s+(?:is|says|reads|starts\s+with)\s+|(?:it|the\s+(?:command|line|text))\s+(?:says|shows|reads|is|starts\s+with)\s+)?(?:the\s+)?(?P<x>[^\s,;][^,;]*?)\W*$", re.I)
_SEQ_PRESS = re.compile(r"^\W*(?:(?:and|then)\s+)*(?:please\s+)?(?:press|hit|tap|click)\s+(?:the\s+)?" + _KEYS + r"(?:\s+(?:arrow|key|button))?\W*$", re.I)


def _key(k: str) -> str:
    k = re.sub(r"^arrow\s+", "", k.lower().strip()).replace(" ", "")
    return {"return": "enter", "esc": "escape"}.get(k, k)


def sequence_parse(text: str) -> Optional[list]:
    """A request with a condition, as steps: "switch to terminal, click up arrow until the start of the command is iwr, click enter" ->
    [("focus", "terminal"), ("until", "up", "iwr"), ("press", "enter")]. None unless one step presses a key UNTIL something is seen (a plain "press enter" is the control layer's)."""
    parts = [x.strip() for x in _SEQ_SPLIT.split(text or "") if x and x.strip()]
    steps: list = []
    for part in parts:
        m = _SEQ_REPEAT.match(part)
        if m:
            x = m.group("x").strip(" .,'\"")
            if not x or len(x.split()) > 5:
                return None
            steps.append(("until", _key(m.group("k")), x))
            continue
        m = _SEQ_PRESS.match(part)
        if m:
            steps.append(("press", _key(m.group("k"))))
            continue
        m = _SEQ_FOCUS.match(part)
        if m:
            steps.append(("focus", m.group("app").strip()))
            continue
        return None
    return steps if any(st[0] == "until" for st in steps) else None


FACE_WORDS = ["happy", "sad", "angry", "surprised", "sleepy", "confused", "curious", "excited", "annoyed", "smile", "wink", "thinking", "love"]
_FACE = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:please\s+)?(?:(?:can|could)\s+you\s+)?(?:make|do|pull|give\s+me|show\s+me|put\s+on|show)\s+(?:me\s+)?(?:an?\s+|your\s+)?(?P<w>[a-z]+)\s+(?:face|look|expression)\W*$", re.I)


def mood_face(text: str) -> Optional[List[str]]:
    """Mood words a face line could mean: ['happy'] for 'make a hubby face'; two for a tie; [] / None when it is not a face line or the word is no mood. A word that is already a mood is its own answer."""
    m = _FACE.match(text or "")
    if not m:
        return None
    w = m.group("w").lower()
    if w in FACE_WORDS:
        return [w]
    c = [f for f in FACE_WORDS if len(w) >= 4 and w[0] == f[0] and abs(len(w) - len(f)) <= 2 and phonetic.skeleton(w) == phonetic.skeleton(f)]    # hubby~happy: the same first letter, the same skeleton
    return c or None


def read_lines(items: List[str], limit: int = 8) -> str:
    items = [re.sub(r"\s+", " ", i).strip() for i in items if i and len(i.strip()) >= 2]
    if not items:
        return ""
    items = items[:limit]
    return " ".join(f"{n}, {t}." for n, t in enumerate(items, 1))
