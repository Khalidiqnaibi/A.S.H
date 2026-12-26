"""
src/senses/screenmodel.py

One picture of what is on the screen, from the best source there is: the browser page (the extension), a desktop app (uia.py), else nothing and the
caller reads the screen with OCR as before. Kept in memory only.

The words in it were written by whoever made the page or the app. They are things to read and to click, never instructions to ASH.
"""

from __future__ import annotations

import html
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger("ash.senses.screenmodel")

BROWSERS = ("chrome.exe", "msedge.exe", "brave.exe", "firefox.exe", "opera.exe", "vivaldi.exe")
ENOUGH = 5                  # fewer nodes than this is a game, a video or a canvas: OCR says more
FRESH_S = 2.0               # a pushed page snapshot older than this is asked for again

_TAGS = {"link": "a", "button": "button", "field": "input", "heading": "h1", "text": "p"}


@dataclass
class Node:
    role: str                                            # link, button, field, heading, text
    text: str
    box: Optional[Tuple[int, int, int, int]] = None      # x, y, width, height in SCREEN pixels
    id: str = ""                                         # the extension's id, for click and type ("" elsewhere)
    source: str = ""                                     # "browser" or "uia"
    region: str = "main"
    states: Tuple[str, ...] = ()

    @property
    def center(self) -> Optional[Tuple[int, int]]:
        if not self.box:
            return None
        x, y, w, h = self.box
        return x + w // 2, y + h // 2


@dataclass
class Screen:
    app: str = ""
    title: str = ""
    nodes: List[Node] = field(default_factory=list)

    def lines(self) -> List[Tuple[str, int, int]]:
        """[(text, x, y)] in reading order: the shape the OCR reader gives."""
        out = [(n.text, n.center[0], n.center[1]) for n in self.nodes if n.text and n.center]
        return sorted(out, key=lambda r: (round(r[2] / 20), r[1]))

    def to_text(self) -> str:
        return " ".join(n.text for n in self.nodes if n.text)

    def to_html(self) -> str:
        q = lambda s: html.escape(str(s), quote=True)
        out = [f'<screen app="{q(self.app)}" title="{q(self.title)}">']
        region = None
        for n in self.nodes:
            if n.region != region:
                if region is not None:
                    out.append(" </region>")
                region = n.region
                out.append(f' <region name="{q(region)}">')
            tag = _TAGS.get(n.role, "p")
            attrs = (f' id="{q(n.id)}"' if n.id else "") + (f' box="{",".join(map(str, n.box))}"' if n.box else "") + "".join(f" {q(s)}" for s in n.states)
            out.append(f'  <input label="{q(n.text)}"{attrs}/>' if tag == "input" else f"  <{tag}{attrs}>{q(n.text)}</{tag}>")
        if region is not None:
            out.append(" </region>")
        return "\n".join(out + ["</screen>"])

    def find(self, name: str) -> List[Node]:
        """Nodes holding all the words of `name`, the closest first."""
        want = _words(name)
        hits = [(len(_words(n.text)) - len(want), i, n) for i, n in enumerate(self.nodes) if want and all(w in _words(n.text) for w in want)]
        return [n for _, _, n in sorted(hits, key=lambda h: h[:2])]

    def below(self, name: str) -> Optional[Node]:
        return self._beside(name, down=True)

    def right_of(self, name: str) -> Optional[Node]:
        return self._beside(name, down=False)

    def _beside(self, name: str, down: bool) -> Optional[Node]:
        for a in self.find(name)[:1]:
            if not a.box:
                return None
            ax, ay, aw, ah = a.box
            best = []
            for n in self.nodes:
                if n is a or not n.box:
                    continue
                x, y, w, h = n.box
                if down and y >= ay + ah // 2 and x < ax + aw and x + w > ax:
                    best.append((y - ay, abs(x - ax), n))
                elif not down and x >= ax + aw // 2 and y < ay + ah and y + h > ay:
                    best.append((x - ax, abs(y - ay), n))
            if best:
                return min(best, key=lambda b: b[:2])[2]
        return None


def _words(s: str) -> List[str]:
    return re.sub(r"[^a-z0-9 ]", "", (s or "").lower()).split()


def _screen_box(box: Any, view: Dict[str, Any]) -> Optional[Tuple[int, int, int, int]]:
    """Page (CSS) pixels to screen pixels. Right for one monitor scale and no docked developer tools."""
    try:
        x, y, w, h = (float(v) for v in box)
        dpr, zoom = float(view["dpr"]), float(view.get("zoom") or 1.0)
        scale = dpr / zoom                                                   # the display's own scaling
        side = max(0.0, (float(view["ow"]) - float(view["iw"]) * zoom) / 2)  # window border
        top = max(0.0, float(view["oh"]) - float(view["ih"]) * zoom - side)  # tabs and address bar
        return (int((float(view["sx"]) + side + x * zoom) * scale), int((float(view["sy"]) + top + y * zoom) * scale),
                int(w * dpr), int(h * dpr))
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None


def from_browser(rep: Dict[str, Any]) -> Screen:
    view = rep.get("view") or {}
    nodes = [Node(str(n.get("role", "text")), str(n.get("text", "")), _screen_box(n.get("box"), view), str(n.get("id") or ""), "browser",
                  str(n.get("region") or "main"), tuple(n.get("states") or ())) for n in rep.get("nodes") or []]
    return Screen("browser", str(rep.get("title", "")), nodes)


class ScreenSource:
    """Call it for the structured screen in front, or None (not opted in, private, blocked, nothing useful)."""

    def __init__(self, window_sensor: Any = None, tabs: Any = None, desktop: bool = False):
        self.window_sensor, self.tabs, self.desktop = window_sensor, tabs, desktop

    def __call__(self) -> Optional[Screen]:
        try:
            screen = self._read()
        except Exception:
            logger.exception("Could not build the screen model")
            return None
        return screen if screen is not None and len(screen.nodes) >= ENOUGH else None

    def _read(self) -> Optional[Screen]:
        from .screen import is_private_content
        if self.window_sensor is None:
            return None                                      # without the window there is no blocklist to apply
        title, proc = self.window_sensor.current()
        if not title or self.window_sensor.is_blocked(title) or is_private_content(title, proc):
            return None
        if (proc or "").lower() in BROWSERS:
            tabs = self.tabs
            if tabs is None or not getattr(tabs, "page_text", False) or tabs.paused:
                return None
            rep = tabs.page_snapshot(FRESH_S)
            screen = from_browser(rep) if rep else None
            # the page must be the one in the window in front, not another browser's
            return screen if screen and screen.title and screen.title[:30] in title else None
        if not self.desktop:
            return None
        from . import uia
        return uia.snapshot(title, proc)
