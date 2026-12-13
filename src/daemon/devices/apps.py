"""
src/daemon/devices/apps.py

One answer to "which app did you mean?" for open, switch to, close and minimise.

There were four lists of what apps exist -- the desktop rules' built-in names, the installed-apps inventory (Start menu, Microsoft Store, Steam, Epic), the windows that are open right
now, and what the person has taught ("when I say Claude desktop I mean Claude"). "Switch to claude" needed the third and fourth and had only the first. This looks a name up in all
of them: a taught or built-in alias first, then the installed apps (by spelling and by how it sounds), and for the process the open window it belongs to.

The process comes back as 'win:<program>' for an app found by its window: closing it then closes THAT window (a polite WM_CLOSE, so it can still ask to save) and never
every process of that name -- "close Claude" must not reach Claude Code's own claude.exe. The desktop rules ask before closing, as for any app.
"""

from __future__ import annotations

import re
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from ..nlu.phonetic import sounds_like

ALIASES: Dict[str, str] = {
    "claude desktop": "claude", "the claude app": "claude", "claude app": "claude", "claude ai": "claude",
    "vs code": "visual studio code", "vscode": "visual studio code", "code": "visual studio code",
    "the browser": "", "word": "microsoft word",
}


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", (s or "").lower())).strip()


class Registry:
    def __init__(self, inventory=None, windows: Callable[[], List[Tuple[str, str]]] = lambda: [],
                 habits: Callable[[], Iterable[Tuple[str, str]]] = lambda: (), aliases: Optional[Dict[str, str]] = None):
        self.inventory = inventory
        self.windows = windows
        self.habits = habits
        self.aliases = {k: v for k, v in (ALIASES if aliases is None else aliases).items() if v}

    def alias(self, name: str) -> str:
        n = _norm(name)
        for trig, meant in self.habits():                        # what the person taught wins over the built-ins
            if _norm(trig) == n and _norm(meant):
                return _norm(meant)
        return self.aliases.get(n, n)

    def process_of(self, display: str) -> str:
        """'win:claude.exe' for the open window that belongs to this app (by its title or program name), else ''."""
        want = [w for w in _norm(display).split() if len(w) >= 4] or _norm(display).split()
        for title, proc in self.windows():
            stem = proc.rsplit(".", 1)[0]
            words = _norm(title).split()
            if any(w in words or w == stem or sounds_like(w, stem) for w in want):
                return "win:" + proc
        return ""

    def lookup(self, name: str) -> Optional[Tuple[str, str, str]]:
        """(display name, what to open, process) for an installed or open app, or None."""
        inv = self.inventory
        if inv is None:
            return None
        n = self.alias(name)
        if not n or len(n) < 3:
            return None
        try:
            inv.refresh()
        except Exception:
            pass
        hit = inv.find(n, cutoff=0.86)
        if hit is None or hit.get("kind") == "game" and False:
            return None
        return hit["name"], hit["open"], self.process_of(hit["name"])
