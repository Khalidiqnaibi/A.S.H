"""
src/daemon/devices/actlook.py

Act, then look. A key press or a click that "went through" only means Windows accepted it; it does not mean the thing happened (a Back with no history, a typed word in a window that was not taking input, a click on
a label that does nothing). After an action the Looker takes a second look -- the title of the window in front and the lines of text on the screen (the screen reader's OCR) -- and compares it with the look taken
before. What it returns is one short honest clause to add to the reply: what it can see changed, or that it cannot tell it worked. Never a claim of success it did not see.

Rules it keeps: privacy paused -> it does not look at all; the window in front (after the action too) on the privacy blocklist -> it does not read the screen and says so; nothing readable -> it says it could not
check, only for the actions whose effect lives on the screen (typing, clicking). Pure except for the providers it is given (title, lines, blocked, sleep), so tests inject fakes and nothing real is touched.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

# key combos whose effect is a different window title (a new tab, a closed tab, another tab, another window, a page back)
_TITLE_KEYS = {
    ("ctrl", "t"), ("ctrl", "w"), ("ctrl", "tab"), ("ctrl", "shift", "tab"), ("ctrl", "shift", "t"), ("ctrl", "n"),
    ("alt", "left"), ("alt", "right"), ("alt", "tab"),
} | {("ctrl", str(n)) for n in range(1, 9)}
# key combos whose effect is something moving on the screen
_SCREEN_KEYS = {("ctrl", "home"), ("ctrl", "end"), ("pagedown",), ("pageup",), ("win", "d"), ("win", "down"), ("win", "up")}
# key combos whose effect is the window in front changing size (checked from its rectangle: no screen reading needed)
_WINDOW_KEYS = {("f11",), ("win", "up")}
# keys that mean that only when ASH pressed them for it: "press f" and "press escape" may be for anything
_WINDOW_SAYS = {("f",): "Full screen.", ("esc",): "Out of full screen."}


_TERMINAL = re.compile(r"\b(?:terminal|powershell|cmd\.exe|command prompt|bash|wsl|ubuntu|git bash|windows terminal|claude)\b", re.I)


@dataclass
class Look:
    title: str = ""
    lines: List[str] = field(default_factory=list)
    readable: bool = False             # the screen reader gave lines
    blocked: bool = False              # the window in front is on the privacy blocklist: not read
    shape: Optional[tuple] = None      # (window, left, top, right, bottom) of the window in front


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", (s or "").lower())


def _changed(a: Sequence[str], b: Sequence[str]) -> bool:
    """The two readings of the screen are not the same page (a few jittering lines -- a clock, a cursor -- do not count)."""
    sa, sb = {_norm(x) for x in a if _norm(x)}, {_norm(x) for x in b if _norm(x)}
    if not sa and not sb:
        return False
    diff = len(sa ^ sb)
    return diff >= max(3, int(0.15 * max(len(sa), len(sb))))


def kind_of(action) -> str:
    """What effect to look for: 'window' (its size), 'title', 'screen', 'text' (typed text on the screen) or '' (nothing to check)."""
    k = getattr(action, "kind", "")
    keys = tuple(getattr(action, "keys", ()) or ())
    if k == "type":
        return "text"
    if k in ("find_click", "click_n", "click_ord"):                 # a scroll or a refresh is answered at once: 7 Dec they waited 12-25 s on two OCR passes for "the screen looks the same"
        return "screen"
    if k == "mouse":
        return "screen"
    if k == "keys":
        if keys in _WINDOW_KEYS or (keys in _WINDOW_SAYS and getattr(action, "say", "") == _WINDOW_SAYS[keys]):
            return "window"
        if keys in _TITLE_KEYS:
            return "title"
        if keys in _SCREEN_KEYS:
            return "screen"
    return ""


class Looker:
    def __init__(self, title: Callable[[], str], lines: Callable[[], List[str]], blocked: Callable[[str], bool] = lambda t: False,
                 paused: Callable[[], bool] = lambda: False, sleep: Callable[[float], None] = lambda s: None, settle: float = 0.5,
                 shape: Callable[[], Optional[tuple]] = lambda: None):
        self._shape = shape
        self._title, self._lines, self._blocked, self._paused, self._sleep, self.settle = title, lines, blocked, paused, sleep, settle
        self.stats = {"looked": 0, "confirmed": 0, "doubted": 0, "skipped": 0}

    def look(self, want_lines: bool) -> Optional[Look]:
        if self._paused():
            self.stats["skipped"] += 1
            return None
        try:
            t = str(self._title() or "")
        except Exception:
            t = ""
        try:
            blocked = bool(t and self._blocked(t))
        except Exception:
            blocked = False
        lines: List[str] = []
        if want_lines and not blocked:
            try:
                lines = [str(x) for x in (self._lines() or [])]
            except Exception:
                lines = []
        try:
            shape = self._shape()
        except Exception:
            shape = None
        return Look(t, lines, bool(lines), blocked, shape)

    def before(self, action) -> Optional[Look]:
        k = kind_of(action)
        if not k:
            return None
        seen = self.look(want_lines=k in ("screen",))
        if k == "window" and seen is not None and seen.shape is None and tuple(action.keys) in _SCREEN_KEYS:
            seen = self.look(want_lines=True)          # no window rectangle here: fall back to reading the screen
        return seen

    def after(self, action, before: Optional[Look]) -> Tuple[str, Optional[bool]]:
        """(clause to add to the reply, verdict). Verdict True = seen, False = looked and it did not happen, None = could not tell. Clause is '' when there is nothing honest to add."""
        k = kind_of(action)
        if not k or before is None:
            return "", None
        self._sleep(self.settle)
        if k == "window" and before.shape is None:
            if tuple(action.keys) not in _SCREEN_KEYS:
                return "", None
            k = "screen"
        now = self.look(want_lines=k in ("screen", "text"))
        if now is None:
            return "", None
        self.stats["looked"] += 1
        if now.blocked:
            return "That window is on the privacy blocklist, so I'm not looking at it to check.", None
        if k == "window":
            if now.shape is None:
                return "", None
            if now.shape != before.shape:
                self.stats["confirmed"] += 1
                return "", True                        # seen to happen: the reply already says what was done
            self.stats["doubted"] += 1
            return "But the window is the same size, so it didn't take.", False
        if k == "title":
            if not (before.title or now.title):
                return "", None
            if _TERMINAL.search(before.title or "") or _TERMINAL.search(now.title or ""):
                return "", None                                            # a terminal's title does not follow its tabs (8 Dec 14:37: "Tab closed, but the window title did not change")
            if _norm(before.title) != _norm(now.title):
                self.stats["confirmed"] += 1
                return f"The window now says “{now.title[:60]}”.", True
            self.stats["doubted"] += 1
            return "But the window title did not change, so I can't tell it worked.", False
        if k == "text":
            want = _norm(str(getattr(action, "arg", "") or ""))[:60].split()
            if not now.readable:
                return "I can't read the screen to check it landed.", None
            have = " ".join(_norm(x) for x in now.lines)
            if want and all(w in have.split() for w in want):
                self.stats["confirmed"] += 1
                return "I can see it on the screen.", True
            self.stats["doubted"] += 1
            return "But I can't see it on the screen, so I can't confirm it landed.", False
        # screen
        if not (before.readable and now.readable):
            if getattr(action, "kind", "") in ("find_click", "click_n", "click_ord"):
                return "I can't read the screen to check it did anything.", None
            return "", None
        if before.title != now.title or _changed(before.lines, now.lines):
            self.stats["confirmed"] += 1
            return "The screen changed after it.", True
        self.stats["doubted"] += 1
        return "But the screen looks the same, so I can't tell it did anything.", False
