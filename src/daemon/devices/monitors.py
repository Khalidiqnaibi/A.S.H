"""
src/daemon/devices/monitors.py

Which screen, by voice (ideas 2026-12-01b items 36, 37, 43, 44).

14:48 1 Dec: "full screen on screen 2" failed -- control.py's "devices" lists monitors but nothing targets one. Here the machine's monitor list is learned (position and size of each), a window is
found by its rectangle, and the line says which monitor it means: "screen 2", "my other screen", "the left display", "the main one".

    "full screen on screen 2" / "full screen my other display"   the window in front goes to that monitor, then full screen (maximise: no key sent, no guessing what a player does with F11)
    "move this to my other screen" / "put Spotify on the left display"
    "which screen is this on"
    "what's on my other screen"                                  the window titles there (and their text only when the screen is not excluded)
    "don't look at screen 2" / "look at screen 2 again"          that monitor is excluded from the screen reader, the activity record and learn-from-the-screen

The machine is reached through `Machine` (list, windows, move, front), so tests hand in a fake one and NO real window is ever moved by a test.
"""
from __future__ import annotations

import logging
import re
import sys
from dataclasses import dataclass
from typing import Callable, List, Optional, Set, Tuple

logger = logging.getLogger("ash.daemon.devices.monitors")


@dataclass
class Monitor:
    idx: int                 # 1-based, left to right
    x: int
    y: int
    w: int
    h: int
    primary: bool = False

    def has(self, rect: Tuple[int, int, int, int]) -> bool:
        cx, cy = (rect[0] + rect[2]) // 2, (rect[1] + rect[3]) // 2
        return self.x <= cx < self.x + self.w and self.y <= cy < self.y + self.h


@dataclass
class Win:
    title: str
    rect: Tuple[int, int, int, int]
    front: bool = False


class Machine:
    """The real thing (Windows); every method fails soft. Tests replace it."""

    def monitors(self) -> List[Monitor]:
        if not sys.platform.startswith("win"):
            return []
        try:
            import ctypes
            from ctypes import wintypes
            out: List[Monitor] = []
            rect_t = wintypes.RECT

            class MI(ctypes.Structure):
                _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", rect_t), ("rcWork", rect_t), ("dwFlags", wintypes.DWORD)]
            proc_t = ctypes.WINFUNCTYPE(ctypes.c_int, wintypes.HANDLE, wintypes.HDC, ctypes.POINTER(rect_t), wintypes.LPARAM)

            def cb(h, _dc, _r, _l):
                mi = MI()
                mi.cbSize = ctypes.sizeof(MI)
                ctypes.windll.user32.GetMonitorInfoW(h, ctypes.byref(mi))
                r = mi.rcMonitor
                out.append(Monitor(0, r.left, r.top, r.right - r.left, r.bottom - r.top, bool(mi.dwFlags & 1)))
                return 1
            ctypes.windll.user32.EnumDisplayMonitors(None, None, proc_t(cb), 0)
            out.sort(key=lambda m: (m.x, m.y))
            for i, m in enumerate(out, 1):
                m.idx = i
            return out
        except Exception:
            logger.debug("monitor list failed", exc_info=True)
            return []

    def windows(self) -> List[Win]:
        if not sys.platform.startswith("win"):
            return []
        try:
            import ctypes
            from ctypes import wintypes
            u = ctypes.windll.user32
            fg = u.GetForegroundWindow()
            res: List[Win] = []
            proc_t = ctypes.WINFUNCTYPE(ctypes.c_int, wintypes.HWND, wintypes.LPARAM)

            def cb(h, _l):
                if u.IsWindowVisible(h):
                    n = u.GetWindowTextLengthW(h)
                    if n:
                        buf = ctypes.create_unicode_buffer(n + 1)
                        u.GetWindowTextW(h, buf, n + 1)
                        r = wintypes.RECT()
                        u.GetWindowRect(h, ctypes.byref(r))
                        res.append(Win(buf.value, (r.left, r.top, r.right, r.bottom), h == fg))
                return 1
            u.EnumWindows(proc_t(cb), 0)
            return res
        except Exception:
            logger.debug("window list failed", exc_info=True)
            return []

    def move(self, title: str, mon: Monitor, maximise: bool) -> bool:
        if not sys.platform.startswith("win"):
            return False
        try:
            import ctypes
            u = ctypes.windll.user32
            h = u.FindWindowW(None, title)
            if not h:
                return False
            u.ShowWindow(h, 9)                                  # restore, then place inside the monitor
            u.MoveWindow(h, mon.x + 40, mon.y + 40, max(400, mon.w - 80), max(300, mon.h - 80), True)
            if maximise:
                u.ShowWindow(h, 3)
            return True
        except Exception:
            logger.debug("move failed", exc_info=True)
            return False


_A = r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:ok(?:ay)?|so|now)[,\s]+)*(?:please\s+)?(?:(?:can|could|would)\s+you\s+)?(?:please\s+)?"
_Z = r"(?:\s+please)?\W*$"
_WHERE = (r"(?:(?:on|onto|to|in|into)\s+)?(?:(?:the|my)\s+)?(?:(?P<other>other|second|another|external|secondary)\s+(?:screen|display|monitor)|"
          r"(?P<side>left|right|main|primary|first)(?:[-\s]?hand)?\s+(?:screen|display|monitor|one)|(?:screen|display|monitor)\s+(?P<n>\d|one|two|three)|(?P<this>this\s+(?:screen|display|monitor)))")
_NUM = {"one": 1, "two": 2, "three": 3}
_FULL = re.compile(_A + r"(?:(?:make|put|go|set)\s+(?:this\s+|it\s+|the\s+(?:video|window|player)\s+)?)?(?:to\s+)?full\s*[-\s]?screen\s+(?:the\s+\w+\s+)?" + _WHERE + _Z, re.I)
_FULL2 = re.compile(_A + r"full\s*[-\s]?screen\s+(?:my\s+|the\s+)?(?P<other>other|second|another|external|secondary)\s+(?:screen|display|monitor)" + _Z, re.I)
_MOVE = re.compile(_A + r"(?:move|put|send|drag|throw|bring)\s+(?P<what>this|it|that|the\s+window|[\w .'&+-]{2,30}?)\s+" + _WHERE + _Z, re.I)
_WHICH = re.compile(_A + r"(?:which|what)\s+(?:screen|display|monitor)\s+(?:is\s+(?:this|it|that)|am\s+i)\s+(?:on|using)" + _Z, re.I)
_LOOK = re.compile(_A + r"(?:what(?:'s|\s+is)\s+(?:on|showing\s+on)|tell\s+me\s+what(?:'s|\s+is)\s+on|describe|read)\s+" + _WHERE + _Z, re.I)
_PRIV = re.compile(_A + r"(?:don'?t|do\s+not|stop|never)\s+(?:look(?:ing)?\s+at|watch(?:ing)?|read(?:ing)?|record(?:ing)?)\s+" + _WHERE + _Z, re.I)
_UNPRIV = re.compile(_A + r"(?:you\s+can\s+)?(?:look|watch|read)\s+(?:at\s+)?" + _WHERE + r"\s+again" + _Z, re.I)


def parse(text: str) -> Optional[Tuple[str, dict]]:
    """('full'|'move'|'which'|'look'|'private'|'unprivate', {where..., what}) or None."""
    t = re.sub(r"\s*,\s*", " ", (text or "").strip())          # the recogniser's commas: "Move, Stremio to the other screen." matched nothing (29 Dec)
    if not t or len(t) > 140:
        return None
    for kind, rx in (("which", _WHICH), ("private", _PRIV), ("unprivate", _UNPRIV), ("look", _LOOK), ("full", _FULL2), ("full", _FULL), ("move", _MOVE)):
        m = rx.match(t)
        if not m:
            continue
        g = m.groupdict()
        if kind == "move" and not (g.get("other") or g.get("side") or g.get("n") or g.get("this")):
            continue
        n = g.get("n")
        where = {"other": bool(g.get("other")), "side": (g.get("side") or "").lower(), "n": (int(n) if n and n.isdigit() else _NUM.get((n or "").lower())),
                 "this": bool(g.get("this")), "what": re.sub(r"^the\s+", "", (g.get("what") or "this").lower())}
        return kind, where
    return None


class Monitors:
    def __init__(self, machine: Optional[Machine] = None):
        self.m = machine or Machine()
        self.excluded: Set[int] = set()                         # monitors the screen reader, the activity record and learn-from-screen must not look at

    def mons(self) -> List[Monitor]:
        return self.m.monitors()

    def front(self) -> Optional[Win]:
        for w in self.m.windows():
            if w.front:
                return w
        return None

    def of(self, w: Win, mons: List[Monitor]) -> Optional[Monitor]:
        for mo in mons:
            if mo.has(w.rect):
                return mo
        return None

    def pick(self, where: dict, mons: List[Monitor], cur: Optional[Monitor]) -> Tuple[Optional[Monitor], str]:
        """(the monitor meant, or None and the reason)."""
        if len(mons) < 2 and not where.get("this"):
            return None, "I only see one screen."
        if where.get("n"):
            n = where["n"]
            return (mons[n - 1], "") if 1 <= n <= len(mons) else (None, f"I only see {len(mons)} screens.")
        if where.get("other"):
            if cur is None:
                return None, "I can't tell which screen this is on, so I can't tell which is the other one."
            rest = [m for m in mons if m.idx != cur.idx]
            return (rest[0], "") if len(rest) == 1 else (None, f"There are {len(rest)} other screens -- say which, like “screen 2”.")
        s = where.get("side")
        if s in ("left", "right"):
            return (mons[0] if s == "left" else mons[-1]), ""
        if s in ("main", "primary", "first"):
            return next((m for m in mons if m.primary), mons[0]), ""
        if where.get("this") and cur is not None:
            return cur, ""
        return None, "I can't tell which screen you mean."

    def hear(self, text: str, privacy_blocked: bool = False) -> Optional[str]:
        p = parse(text)
        if p is None:
            return None
        kind, where = p
        mons = self.mons()
        if not mons:
            return "I can't read the screen layout from here."
        fw = self.front()
        cur = self.of(fw, mons) if fw else None
        if kind == "which":
            return f"This is on screen {cur.idx} of {len(mons)}." if cur else "I can't tell which screen this is on."
        what, win = where.get("what") or "this", fw
        if kind in ("move", "full") and what not in ("this", "it", "that", "window"):
            win = next((w for w in self.m.windows() if what in w.title.lower()), None)
            if win is not None:
                cur = self.of(win, mons)                # "the other screen" is the one the NAMED window is not on, whatever is in front
        target, why = self.pick(where, mons, cur)
        if kind in ("private", "unprivate"):
            if target is None:
                return why
            (self.excluded.add if kind == "private" else self.excluded.discard)(target.idx)
            return (f"I won't look at screen {target.idx}: not the screen reader, not the activity record, not learning from it." if kind == "private"
                    else f"I can look at screen {target.idx} again.")
        if kind == "look":
            if target is None:
                return why
            if target.idx in self.excluded:
                return f"You asked me not to look at screen {target.idx}."
            titles = [w.title for w in self.m.windows() if target.has(w.rect) and w.title][:5]
            return f"On screen {target.idx}: " + "; ".join(titles) + "." if titles else f"I don't see any windows on screen {target.idx}."
        if privacy_blocked:
            return "That window is on the privacy blocklist, so I won't move it."
        if target is None:
            return why
        if win is None and what not in ("this", "it", "that", "window"):
            return f"I can't find a {what} window to move."
        if win is None:
            return "I can't find the window in front."
        if not self.m.move(win.title, target, maximise=(kind == "full")):
            return "I couldn't move it from here."
        return f"Moved it to screen {target.idx}" + (" and made it full screen." if kind == "full" else ".")
