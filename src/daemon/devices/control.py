"""
src/daemon/devices/control.py

The keyboard, the mouse and the screen, by voice -- for whatever is in front of the person.

25 Nov, 14:xx: "play the video and stream", "just click space", "go full screen", "click the channel" -- ASH answered with talk. It controlled
the music keys and apps, but not the computer itself. This is the rest of it:

    keys        "press space / enter / escape / tab / delete", "hit control S", "click space"
    shortcuts   "copy", "paste", "undo", "select all", "save", "find", "refresh", "new tab", "close tab", "reopen the tab", "next tab",
                "switch to tab 3", "go back a page", "zoom in", "minimize", "maximize", "show the desktop", "switch window", "take a screenshot"
    full screen "full screen" (F for a video page, F11 elsewhere), "exit full screen"
    scrolling   "scroll down", "scroll up a lot", "page down", "go to the top / bottom"
    mouse       "click", "double click", "right click", "move the mouse left (a lot)", "click on <what is written on the screen>"
    typing      "type hello there"
    devices     "what's connected" (monitors, audio, Bluetooth, printers, cameras, drives, as the computer lists them)

Safe by construction, not by hope:
  * only a line meant for ASH, never a guest's voice, never while privacy is paused, never into a window on the privacy blocklist
  * a rate limit (a mis-heard loop must not type forty times)
  * the sharp ones ASK first and only a "yes" within a minute does them: Delete, Alt+F4 (close the window), typing more than a line
  * never: lock the computer, Run (Win+R), Ctrl+Alt+Delete, Task Manager, power -- those are not for a speech recogniser that can mishear
The machine is reached through a `ControlExecutor`, so tests hand in their own.
"""

from __future__ import annotations

import logging
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger("ash.daemon.devices.control")

_LEAD = r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:ok(?:ay)?|so|and|now|just|then)[,\s]+)*(?:(?:can|could|would)\s+you\s+)?(?:please\s+)?(?:go\s+ahead\s+and\s+)?"
_END = r"(?:[,\s]+(?:please|ash|now|for\s+me|there|here))*\s*[.!?]*\s*$"

# named keys -> the names the executor knows
KEYNAMES = {
    "space": "space", "space bar": "space", "spacebar": "space", "enter": "enter", "return": "enter", "escape": "esc", "esc": "esc", "tab": "tab",
    "backspace": "backspace", "delete": "delete", "up": "up", "down": "down", "left": "left", "right": "right", "up arrow": "up", "down arrow": "down",
    "left arrow": "left", "right arrow": "right", "page up": "pageup", "page down": "pagedown", "home": "home", "end": "end",
    **{f"f{i}": f"f{i}" for i in range(1, 13)}, "windows": "win", "windows key": "win",
}
_MODS = {"control": "ctrl", "ctrl": "ctrl", "shift": "shift", "alt": "alt", "windows": "win", "win": "win", "wind": "win"}
_KEYRX = "|".join(sorted((re.escape(k) for k in KEYNAMES), key=len, reverse=True))
_MODRX = "|".join(sorted(_MODS, key=len, reverse=True))

# never, whatever is asked
_NEVER = {("ctrl", "alt", "delete"), ("win", "l"), ("win", "r"), ("ctrl", "shift", "esc"), ("ctrl", "esc"), ("win", "x"), ("alt", "ctrl", "delete")}
_ASK_FIRST = {("delete",), ("alt", "f4"), ("shift", "delete")}

# phrase -> (key combo, what is said). Order matters: the more specific first.
_SHORTCUTS: List[Tuple[str, Tuple[str, ...], str]] = [
    (r"(?:exit|leave|get\s+out\s+of|close)\s+full\s*screen", ("esc",), "Out of full screen."),
    (r"(?:copy|copy\s+(?:that|it|this|the\s+(?:text|selection)))", ("ctrl", "c"), "Copied."),
    (r"(?:paste|paste\s+(?:that|it|this|here))", ("ctrl", "v"), "Pasted."),
    (r"(?:cut|cut\s+(?:that|it|this))", ("ctrl", "x"), "Cut."),
    (r"(?:move|send|put|throw)\s+(?:it|this|that|the\s+window)\s+(?:to|onto|on)\s+(?:the\s+)?(?:other|next)\s+(?:screen|monitor|display)", ("win", "shift", "right"), "Moved it to the other screen."),
    (r"undo(?:\s+(?:that|it|this))?", ("ctrl", "z"), "Undone."),
    (r"redo(?:\s+(?:that|it|this))?", ("ctrl", "y"), "Redone."),
    (r"select\s+all", ("ctrl", "a"), "Selected everything."),
    (r"save(?:\s+(?:it|this|that|the\s+(?:file|document)))?", ("ctrl", "s"), "Saved."),
    (r"(?:find|search)\s+(?:on|in)\s+(?:this\s+|the\s+)?(?:page|document|file|window)", ("ctrl", "f"), "Find is open."),
    (r"(?:refresh|reload)(?:\s+(?:the\s+)?(?:page|tab|window))?", ("f5",), "Refreshing."),
    (r"(?:open\s+)?(?:a\s+)?new\s+tab", ("ctrl", "t"), "New tab."),
    (r"close\s+(?:this\s+|the\s+|that\s+)?tab", ("ctrl", "w"), "Tab closed."),
    (r"(?:re-?open|bring\s+back)\s+(?:the\s+|that\s+|my\s+)?(?:last\s+|closed\s+)?(?:closed\s+)?tab", ("ctrl", "shift", "t"), "Reopened it."),
    (r"(?:next|right)\s+tab|go\s+to\s+the\s+next\s+tab", ("ctrl", "tab"), "Next tab."),
    (r"(?:previous|last|left)\s+tab|go\s+to\s+the\s+previous\s+tab", ("ctrl", "shift", "tab"), "Previous tab."),
    (r"(?:open\s+)?(?:a\s+)?new\s+window", ("ctrl", "n"), "New window."),
    (r"(?:go|navigate)\s+back(?:\s+a\s+page|\s+in\s+the\s+browser|\s+one\s+page)?|back\s+a\s+page|browser\s+back", ("alt", "left"), "Back."),
    (r"(?:go|navigate)\s+forward(?:\s+a\s+page|\s+in\s+the\s+browser|\s+one\s+page)?|forward\s+a\s+page|browser\s+forward", ("alt", "right"), "Forward."),
    (r"zoom\s+in", ("ctrl", "="), "Zooming in."),
    (r"zoom\s+out", ("ctrl", "-"), "Zooming out."),
    (r"(?:reset\s+(?:the\s+)?zoom|zoom\s+(?:back\s+)?to\s+(?:normal|100))", ("ctrl", "0"), "Zoom reset."),
    (r"minimi[sz]e(?:\s+(?:this|the|that)(?:\s+window)?)?", ("win", "down"), "Minimised."),
    (r"maximi[sz]e(?:\s+(?:this|the|that)(?:\s+window)?)?", ("win", "up"), "Maximised."),
    (r"(?:show|go\s+to)\s+(?:the\s+)?desktop", ("win", "d"), "Desktop."),
    (r"(?:switch|change)\s+(?:the\s+)?window|alt\s*tab|next\s+window", ("alt", "tab"), "Switching window."),
    (r"(?:take\s+a\s+)?screenshot(?:\s+of\s+(?:this|the\s+screen))?|snip\s+(?:the\s+)?screen", ("win", "shift", "s"), "Pick the area to capture."),
    (r"(?:show\s+)?task\s+view|show\s+all\s+(?:my\s+)?windows", ("win", "tab"), "All windows."),
    (r"close\s+(?:this|the|that)\s+window", ("alt", "f4"), "Closed the window."),
]
_SHORTCUT_RX = [(re.compile(_LEAD + r"(?:" + p + r")" + _END, re.I), k, s) for p, k, s in _SHORTCUTS]

_FULLSCREEN = re.compile(_LEAD + r"(?:(?:go|make\s+(?:it|this|that|the\s+(?:video|page|screen)))\s+)?(?:to\s+|in\s+|into\s+)?full\s*[-\s]?screen(?:\s+(?:mode|please))?" + _END, re.I)
_VIDEO_TITLE = re.compile(r"youtube|netflix|stremio|twitch|vimeo|prime\s+video|disney|vlc|media\s+player|mpv|plex|crunchyroll|hulu|kick", re.I)

_PRESS = re.compile(_LEAD + r"(?:press|hit|tap|push|click|type)\s+(?:the\s+)?(?:(?P<mods>(?:(?:" + _MODRX + r")(?:\s*\+\s*|\s+(?:(?:and|plus|then|them)\s+)?))+))?(?P<key>" + _KEYRX + r"|[a-z0-9])(?:\s+key)?(?:\s+(?P<n>\d{1,2}|twice|two\s+times|three\s+times|once))?" + _END, re.I)
_TABN = re.compile(_LEAD + r"(?:switch|go|jump)\s+to\s+tab\s+(?P<n>[1-8]|one|two|three|four|five|six|seven|eight)" + _END, re.I)
_SCROLL = re.compile(_LEAD + r"scroll\s+(?P<d>up|down)(?:\s+(?P<amt>a\s+(?:bit|little|lot)|(?:a\s+)?(?:little|bit)|(?:a\s+)?lot|\d{1,2}(?:\s+times)?|(?:two|three|four|five)\s+times|all\s+the\s+way))?" + _END, re.I)
_SCROLL_AT = re.compile(_LEAD + r"scroll\s+(?P<d>up|down)\s+(?:in|on|over|inside)\s+(?:the\s+)?(?P<f>[\w][\w ]{1,30}?)(?:\s+(?:panel|pane|list|area|section|window|part))?" + _END, re.I)
_SCROLL_AT2 = re.compile(_LEAD + r"scroll\s+(?:the\s+)?(?P<f>[\w][\w ]{1,30}?)(?:\s+(?:panel|pane|list|area|section|part))?\s+(?P<d>up|down)" + _END, re.I)
_TOPBOTTOM = re.compile(_LEAD + r"(?:go\s+to|jump\s+to|scroll\s+to|take\s+me\s+to)\s+the\s+(?P<w>top|bottom)(?:\s+of\s+(?:the\s+)?(?:page|document|file|list))?" + _END, re.I)
_CLICK = re.compile(_LEAD + r"(?P<k>double[-\s]?click|right[-\s]?click|left[-\s]?click|middle[-\s]?click|click)(?:\s+(?:here|there|it|that|this|again|once|twice))?" + _END, re.I)
_CLICK_ON = re.compile(_LEAD + r"(?:click|press|tap|select|choose|open)\s+(?:on\s+)?(?:the\s+)?(?P<t>[\w][\w '\-./:&]{1,50}?)(?:\s+(?:button|link|tab|icon|option|menu|text))?" + _END, re.I)
_MOVE = re.compile(_LEAD + r"move\s+(?:the\s+)?(?:mouse|cursor|pointer)\s+(?P<d>up|down|left|right)(?:\s+(?P<amt>a\s+(?:bit|little|lot)|(?:a\s+)?(?:little|bit)|(?:a\s+)?lot|\d{1,4}(?:\s+pixels)?))?" + _END, re.I)
_CENTER = re.compile(_LEAD + r"(?:move\s+(?:the\s+)?(?:mouse|cursor|pointer)\s+to\s+(?:the\s+)?(?:centre|center|middle)|(?:centre|center)\s+(?:the\s+)?(?:mouse|cursor|pointer))" + _END, re.I)
_TYPE = re.compile(_LEAD + r"type(?:\s+out)?\s+(?P<t>.{1,200}?)\s*$", re.I)
_TYPE_INTO = re.compile(_LEAD + r"(?:type|write)\s+(?P<t>.{1,120}?)\s+(?:in|into|in\s+to|on)\s+(?:the\s+)?(?P<f>[\w][\w ]{1,30}?)(?:\s+(?:box|bar|field|input|area))?" + _END, re.I)
_DEVICES = re.compile(_LEAD + r"(?:what(?:'s|\s+is|\s+are)\s+(?:devices\s+)?(?:connected|plugged\s+in|attached|hooked\s+up)(?:\s+to\s+(?:this|the|my)\s+(?:computer|pc|laptop|machine))?|"
                      r"(?:what|which)\s+devices\s+(?:are\s+)?(?:connected|plugged\s+in|attached)(?:\s+to\s+(?:this|the|my)\s+(?:computer|pc|laptop|machine))?|"
                      r"list\s+(?:the\s+|my\s+)?(?:connected\s+)?devices|(?:show|tell)\s+me\s+(?:what(?:'s|\s+is)\s+)?(?:the\s+)?(?:connected\s+)?devices(?:\s+connected)?)" + _END, re.I)
_YES = re.compile(r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:yes|yeah|yep|yup|sure|ok(?:ay)?|do\s+it|go\s+ahead|confirm(?:ed)?|please\s+do|affirmative)\b", re.I)
_NO = re.compile(r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:no|nope|nah|don'?t|cancel|stop|leave\s+it|never\s*mind)\b", re.I)

_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "once": 1, "twice": 2}
# "Number the screen" / "what can I click": the short lines of text on the screen, numbered and read out; then "click 3". Also used when a name matches two places.
_NUMBER = re.compile(_LEAD + r"(?:(?:number|label|list)\s+(?:the\s+)?(?:screen|buttons|links|things\s+(?:i\s+can\s+)?click)|show\s+(?:me\s+)?(?:the\s+)?numbers|"
                     r"what\s+can\s+i\s+click(?:\s+on)?(?:\s+(?:here|now))?|what(?:'s|\s+is)\s+clickable)" + _END, re.I)
_CLICKN = re.compile(_LEAD + r"(?:click|press|tap|select|choose)\s+(?:on\s+)?(?:number\s+|item\s+)?(?P<n>\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)" + _END, re.I)
_ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10, "last": -1}
# V4, click by place: "open the second video", "play the third result" -- the page's own titles (the long lines of text on the screen), counted from the top; the title is read back as it is clicked.
_CLICKORD = re.compile(_LEAD + r"(?:click|open|play|press|choose|select|go\s+to|watch|pick|tap)\s+(?:on\s+)?(?:the\s+)?(?P<o>first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|last|\d{1,2}(?:st|nd|rd|th))\s+(?:one|video|result|link|item|thumbnail|suggestion|recommendation|title)(?:\s+(?:on|in)\s+(?:the\s+)?(?:page|screen|list))?" + _END, re.I)
_NOT_A_CLICK_TARGET = re.compile(r"^(?:it|that|this|here|there|space|enter|escape|esc|tab|delete|backspace|the\s+screen|my\s+(?:files?|notes?|memory)|everything|something|anything|"
                                 r"me|you|ash|yes|no|ok|okay|up|down|left|right|home|end|[a-z]|f\d{1,2}|play|pause|stop|next|previous|mute|settings?|memory)$", re.I)


@dataclass
class Action:
    kind: str                           # keys | mouse | scroll | move | type | devices | find_click
    keys: Tuple[str, ...] = ()
    repeat: int = 1
    arg: Any = None
    say: str = ""
    ask: str = ""                       # set: the line to ask first


def _count(s: Optional[str]) -> int:
    if not s:
        return 1
    s = s.strip().lower()
    if s.isdigit():
        return max(1, min(int(s), 20))
    if s.endswith("times"):
        w = s.split()[0]
        return _NUM.get(w, int(w) if w.isdigit() else 1)
    return _NUM.get(s, 1)


_BARE_KEY = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?P<k>(?:up|down|left|right)\s*arrow|page\s*(?:up|down)|backspace)(?:\s+(?:key|please|again))?(?:\s+(?P<n>\d{1,2}|(?:once|twice|two|three|four|five|six|seven|eight|nine|ten)(?:\s+times)?))?\W*$", re.I)


NUM_TTL = 60.0          # how long a numbered list stays pickable (8 Dec 15:10: a list three minutes old, about another page, was picked from)


# After "number the screen": a bare number ("one", "to", "too", "click 2") is the pick. 7 Dec: a bare "one" after the numbered list was not taken, and "click to" clicked a label called "to".
_PICK = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:click|press|tap|select|choose|number|item)\s+)*(?P<n>\d{1,2}|one|two|to|too|tu|tool|three|free|four|for|fore|five|six|seven|eight|ate|nine|ten|eleven|twelve)\W*$", re.I)
_HOMO = {"to": 2, "too": 2, "tu": 2, "tool": 2, "free": 3, "for": 4, "fore": 4, "ate": 8}


def pick_number(text: str):
    m = _PICK.match(text or "")
    if not m:
        return None
    n = m.group("n").lower()
    return int(n) if n.isdigit() else _HOMO.get(n) or _NUM.get(n)


_WIN_MISHEARD = re.compile(r"(\b(?:click|press|hit|tap)\s+(?:the\s+)?win(?:dows?|d)?(?:\s+(?:and|plus|then|them))?\s+)(?:hub|hop|op|app)\b", re.I)
# 29 Dec: "Click Windows End up." is "and" heard as "end" (the End key is not what was asked), and "Windows and up." / "Windows up." is the same shortcut with no "press" in front.
_WIN_END = re.compile(r"(\b(?:click|press|hit|tap)\s+(?:the\s+)?win(?:dows?|d)?)\s+end\s+(?=(?:up|down|left|right|hub|hop|op|app)\b)", re.I)
_WIN_BARE = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?win(?:dows?)?[,\s]+(?:(?:and|end|plus|then|them)\s+)?(?P<k>up|down|left|right|hub|hop)\W*$", re.I)


def parse(text: str, title: str = "") -> Optional[Action]:
    """What a spoken line asks the computer to do, or None. `title` is the window in front (a video page takes 'f' for full screen)."""
    t = (text or "").strip()
    if not t or len(t) > 220:
        return None
    if "," in t and re.match(r"^\W*(?:hey\s+)?ash\W+(?:click|press)\b", t, re.I) and not re.search(r"\b(?:then|and|after)\b", t, re.I):
        t = re.sub(r"\s*,\s*", " ", t)                       # the recogniser puts commas between spoken words: "Ash, click, youtube." (8 Dec 14:55: "I don't know.")
    wb = _WIN_BARE.match(t)
    if wb:
        k = wb.group("k").lower()
        t = "press windows and " + ("up" if k in ("hub", "hop") else k)
    t = _WIN_END.sub(r"\1 and ", t)
    t = _WIN_MISHEARD.sub(r"\1up", t)                       # "click Windows and Hub" is Windows+Up, said to a recogniser that heard "up" as "hub"
    bare = _BARE_KEY.match(t)
    if bare:
        # 3 Dec 11:25: "uparrow" and "up arrow" said alone went to the model ("That arrow just points nowhere..."); "click up arrow" a minute later worked.
        # A key name that is nothing but a key is a press.
        t = "press " + re.sub(r"(up|down|left|right)\s*arrow", r"\1 arrow", bare.group("k").lower())
        if bare.group("n"):
            t += " " + bare.group("n").lower()
    if _DEVICES.match(t):
        return Action("devices")
    from . import player
    pa = player.action(t, title)
    if pa is not None:
        return pa                                   # the video in front as a remote: like, subscribe, speed, captions, seek (player.py)
    if _NUMBER.match(t):
        return Action("number")
    m = _CLICKORD.match(t)
    if m:
        o = m.group("o").lower()
        return Action("click_ord", arg=_ORD.get(o) or int(re.sub(r"\D", "", o)), say="Clicked it.")
    m = _CLICKN.match(t)
    if m:
        n = m.group("n").lower()
        return Action("click_n", arg=int(n) if n.isdigit() else _NUM[n], say="Clicked it.")
    m = _FULLSCREEN.match(t)
    if m:
        return Action("keys", ("f",) if _VIDEO_TITLE.search(title or "") else ("f11",), say="Full screen.")
    m = _TABN.match(t)
    if m:
        n = m.group("n").lower()
        return Action("keys", ("ctrl", str(_NUM.get(n, n))), say=f"Tab {_NUM.get(n, n)}.")
    m = _PRESS.match(t)
    if m and len(m.group("key")) == 1 and not (m.group("mods") or "").strip() and re.match(_LEAD + r"type\s", t, re.I):
        m = None                                            # "type a" is typing a letter, not pressing a key (below)
    if m:
        key = KEYNAMES.get(m.group("key").lower(), m.group("key").lower())
        mods = tuple(_MODS[x.lower()] for x in re.findall(_MODRX, m.group("mods") or "", re.I))
        combo = mods + (key,)
        if tuple(sorted(combo)) in {tuple(sorted(x)) for x in _NEVER} or tuple(combo) in _NEVER:
            return Action("refuse", combo, say="I don't press that one by voice -- it's too easy to mishear. Do it yourself.")
        nice = " ".join(combo)
        a = Action("keys", combo, repeat=_count(m.group("n")), say=f"Pressed {nice}.")
        if tuple(combo) in _ASK_FIRST:
            a.ask = f"Press {nice}? That can delete things. Say yes."
        return a
    for rx, keys, say in _SHORTCUT_RX:
        if rx.match(t):
            a = Action("keys", keys, say=say)
            if keys in _ASK_FIRST:
                a.ask = "Close this window? Anything unsaved may be lost. Say yes."
            return a
    m = _TOPBOTTOM.match(t)
    if m:
        return Action("keys", ("ctrl", "home" if m.group("w").lower() == "top" else "end"), say="Top." if m.group("w").lower() == "top" else "Bottom.")
    m = _SCROLL_AT.match(t) or _SCROLL_AT2.match(t)
    if m and m.group("f").strip().lower() not in ("page", "screen", "window", "document", "it", "this", "that", "tab", "site", "website", "file", "browser", "video"):
        d = m.group("d").lower()
        return Action("scroll_at", arg=(m.group("f").strip(), 4 if d == "up" else -4), say=f"Scrolling {d}.")
    m = _SCROLL.match(t)
    if m:
        amt = (m.group("amt") or "").lower()
        n = 10 if "all the way" in amt else 8 if "lot" in amt else 2 if ("bit" in amt or "little" in amt) else _count(amt) * 3 if amt else 4
        return Action("scroll", repeat=n if m.group("d").lower() == "up" else -n, say=f"Scrolling {m.group('d').lower()}.")
    m = _CENTER.match(t)
    if m:
        return Action("move", arg="center", say="Mouse in the middle.")
    m = _MOVE.match(t)
    if m:
        amt = (m.group("amt") or "").lower()
        px = 400 if "lot" in amt else 40 if ("bit" in amt or "little" in amt) else int(re.sub(r"\D", "", amt)) if re.search(r"\d", amt) else 150
        dx, dy = {"up": (0, -px), "down": (0, px), "left": (-px, 0), "right": (px, 0)}[m.group("d").lower()]
        return Action("move", arg=(dx, dy), say=f"Mouse {m.group('d').lower()}.")
    m = _CLICK.match(t)
    if m:
        k = re.sub(r"[-\s]", "", m.group("k").lower())
        return Action("mouse", arg=k, say={"doubleclick": "Double click.", "rightclick": "Right click.", "middleclick": "Middle click."}.get(k, "Click."))
    m = _TYPE_INTO.match(t)
    if m and m.group("f").strip().lower() not in ("it", "there", "here", "this", "that"):
        return Action("type_into", arg=(m.group("t").strip(" \"'"), m.group("f").strip()), say="Typed it.")
    m = _TYPE.match(t)
    if m:
        what = re.sub(r"^(?:the\s+)?(?:words?|text|letters?|phrase|following)\s+", "", m.group("t").strip(), flags=re.I)
        a = Action("type", arg=what, say="Typed it.")
        if len(what) > 60:
            a.ask = f"Type {len(what)} characters into the window in front? Say yes."
        return a
    m = _CLICK_ON.match(t)
    if m:
        target = m.group("t").strip(" .,'\"")
        if not _NOT_A_CLICK_TARGET.match(target) and len(target.split()) <= 5 and re.match(r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:can|could|would)\s+you\s+)?(?:please\s+)?(?:click|press|tap|select|choose)\b", t, re.I):
            return Action("find_click", arg=target)
    return None


def _squash(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s or "").lower())


_ECHO_LEAD = re.compile(r"^[\s$>#%*\u2022-]*(?:(?:hey\s+)?ash\b[\s,?:.!-]*)?(?:click\b[\s,?:.!-]*)?", re.I)


class EchoGuard:
    """What ASH itself printed on the screen is not a target. Its console shows what it heard ("$ click youtube") and what it said, and the screen reader reads that like any other text
    (8 Dec 14:56-15:29: nearly every 'N times' question was ASH's own echo, and it clicked "Click keyboard shortcuts." once).
    A label is an echo when it is marked as a command (a "$", an ">", a leading "Click" or "Ash") and what follows is a line that was just heard, or when it holds a long line ASH just said."""

    def __init__(self, keep: int = 24):
        self._heard: List[str] = []
        self._said: List[str] = []
        self.keep = keep

    def heard(self, text: str) -> None:
        s = _squash(_ECHO_LEAD.sub("", str(text or "")))
        if len(s) >= 3:
            self._heard = (self._heard + [s])[-self.keep:]

    def said(self, text: str) -> None:
        s = _squash(text)
        if len(s) >= 12:
            self._said = (self._said + [s])[-self.keep:]

    def is_echo(self, label: str) -> bool:
        lab = str(label or "")
        n = _squash(lab)
        if len(n) < 3:
            return False
        if len(n) >= 12 and any(n in s or (len(s) >= 12 and s in n) for s in self._said):
            return True
        marked = bool(re.match(r"^\s*(?:[$>#]|ash\b|click\b)", lab, re.I)) or bool(re.match(r"^\W*\d+\W*(?:[$>#]|click\b)", lab, re.I))
        if not marked:
            return False
        core = _squash(_ECHO_LEAD.sub("", re.sub(r"^\W*\d+\W+(?=[$>#]|click)", "", lab, flags=re.I)))
        return bool(core) and any(core == h or (len(h) >= 4 and (core in h or h in core)) for h in self._heard)


class ControlExecutor:
    """Does it on Windows (ctypes, no extra package). Every method returns True if it worked."""

    _VK = {"space": 0x20, "enter": 0x0D, "esc": 0x1B, "tab": 0x09, "backspace": 0x08, "delete": 0x2E, "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27,
           "pageup": 0x21, "pagedown": 0x22, "home": 0x24, "end": 0x23, "ctrl": 0x11, "shift": 0x10, "alt": 0x12, "win": 0x5B, "=": 0xBB, "-": 0xBD,
           **{f"f{i}": 0x6F + i for i in range(1, 13)}}
    _EXT = {"up", "down", "left", "right", "pageup", "pagedown", "home", "end", "delete", "win"}

    def __init__(self):
        self._ok = sys.platform.startswith("win")
        self.echo: Optional[EchoGuard] = None                 # set by Control: ASH's own text on the screen is dropped from what is read
        self._ocr_cache: Tuple[float, List[Tuple[str, int, int]]] = (0.0, [])
        if self._ok:
            try:
                import ctypes
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass

    def _vk(self, k: str) -> int:
        if k in self._VK:
            return self._VK[k]
        if len(k) == 1:
            import ctypes
            return ctypes.windll.user32.VkKeyScanW(ord(k)) & 0xFF
        return 0

    def keys(self, combo: Tuple[str, ...]) -> bool:
        self._ocr_cache = (0.0, [])                          # the screen is about to change: what was read is stale
        if not self._ok:
            return False
        try:
            import ctypes
            u = ctypes.windll.user32
            codes = [(self._vk(k), k in self._EXT) for k in combo]
            if not all(c for c, _ in codes):
                return False
            for c, ext in codes:
                u.keybd_event(c, 0, 1 if ext else 0, 0)
            for c, ext in reversed(codes):
                u.keybd_event(c, 0, (1 if ext else 0) | 2, 0)
            return True
        except Exception:
            logger.exception("Key press failed")
            return False

    def type_text(self, text: str) -> bool:
        self._ocr_cache = (0.0, [])                          # the screen is about to change: what was read is stale
        if not self._ok:
            return False
        try:
            import ctypes
            from ctypes import wintypes

            class KI(ctypes.Structure):
                _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD),
                            ("dwExtraInfo", ctypes.c_size_t)]

            class MI(ctypes.Structure):
                _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
                            ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]

            class U(ctypes.Union):
                _fields_ = [("ki", KI), ("mi", MI)]

            class IN(ctypes.Structure):
                _fields_ = [("type", wintypes.DWORD), ("u", U)]

            for ch in text[:300]:
                for up in (0, 2):
                    i = IN(1, U(ki=KI(0, ord(ch), 4 | up, 0, 0)))          # KEYEVENTF_UNICODE
                    ctypes.windll.user32.SendInput(1, ctypes.byref(i), ctypes.sizeof(IN))
                time.sleep(0.004)
            return True
        except Exception:
            logger.exception("Typing failed")
            return False

    def click(self, kind: str = "click", at: Optional[Tuple[int, int]] = None) -> bool:
        self._ocr_cache = (0.0, [])                          # the screen is about to change: what was read is stale
        if not self._ok:
            return False
        try:
            import ctypes
            u = ctypes.windll.user32
            if at is not None:
                u.SetCursorPos(int(at[0]), int(at[1]))
            down, up = {"rightclick": (0x08, 0x10), "middleclick": (0x20, 0x40)}.get(kind, (0x02, 0x04))
            for _ in range(2 if kind == "doubleclick" else 1):
                u.mouse_event(down, 0, 0, 0, 0)
                u.mouse_event(up, 0, 0, 0, 0)
                time.sleep(0.05)
            return True
        except Exception:
            logger.exception("Click failed")
            return False

    def move(self, arg: Any) -> bool:
        if not self._ok:
            return False
        try:
            import ctypes
            from ctypes import wintypes
            u = ctypes.windll.user32
            if isinstance(arg, tuple) and len(arg) == 3 and arg[0] == "to":
                u.SetCursorPos(int(arg[1]), int(arg[2]))
                return True
            if arg == "center":
                u.SetCursorPos(int(u.GetSystemMetrics(0) // 2), int(u.GetSystemMetrics(1) // 2))
                return True
            p = wintypes.POINT()
            u.GetCursorPos(ctypes.byref(p))
            w, h = u.GetSystemMetrics(0), u.GetSystemMetrics(1)
            u.SetCursorPos(max(0, min(w - 1, p.x + int(arg[0]))), max(0, min(h - 1, p.y + int(arg[1]))))
            return True
        except Exception:
            logger.exception("Mouse move failed")
            return False

    def scroll(self, clicks: int) -> bool:
        self._ocr_cache = (0.0, [])                          # the screen is about to change: what was read is stale
        if not self._ok:
            return False
        try:
            import ctypes
            ctypes.windll.user32.mouse_event(0x0800, 0, 0, int(clicks) * 120, 0)
            return True
        except Exception:
            logger.exception("Scroll failed")
            return False

    def reader_installed(self) -> bool:
        """False only when the screen reader package is really absent (tests with a fake reader set `_reader`)."""
        if getattr(self, "_reader", None) is not None:
            return True
        try:
            import importlib.util
            return importlib.util.find_spec("rapidocr_onnxruntime") is not None
        except Exception:
            return True

    def lines(self) -> List[Tuple[str, Tuple[int, int], int]]:
        """(text, centre, height in pixels) of each line of text on the screen, by the screen reader's OCR; [] when it can't be read."""
        try:
            import numpy as np
            from PIL import ImageGrab
            from src.senses.screenread import ScreenReader
            rd = getattr(self, "_reader", None)
            if rd is None:
                rd = self._reader = ScreenReader()
            if rd.backend != "rapidocr":
                return []
            if rd._engine is None:
                rd._engine = rd._build_rapidocr()
            result, _ = rd._engine(np.asarray(ImageGrab.grab()))
        except Exception:
            logger.exception("Reading the screen failed")
            return []
        out = []
        for r in (result or []):
            try:
                box, text = r[0], str(r[1]).strip()
                xs, ys = [p[0] for p in box], [p[1] for p in box]
                if text:
                    out.append((text, (int(sum(xs) / len(xs)), int(sum(ys) / len(ys))), int(max(ys) - min(ys))))
            except Exception:
                continue
        return out

    def find_text(self, phrase: str) -> Optional[Tuple[int, int]]:
        """Where `phrase` is written on the screen (the centre of the best matching line), by the screen reader's OCR; None if it can't be found."""
        try:
            import numpy as np
            from PIL import ImageGrab
            from src.senses.screenread import ScreenReader
            rd = getattr(self, "_reader", None)
            if rd is None:
                rd = self._reader = ScreenReader()
            if rd.backend != "rapidocr":
                return None
            if rd._engine is None:
                rd._engine = rd._build_rapidocr()
            img = ImageGrab.grab()
            result, _ = rd._engine(np.asarray(img))
        except Exception:
            logger.exception("Looking for text on the screen failed")
            return None
        want = re.sub(r"[^a-z0-9 ]", "", phrase.lower()).split()
        best, where = 0.0, None
        for r in (result or []):
            try:
                box, text = r[0], str(r[1])
                words = re.sub(r"[^a-z0-9 ]", "", text.lower()).split()
                if not want or not words:
                    continue
                hit = sum(1 for w in want if w in words) / len(want)
                exact = 1.0 if " ".join(want) in " ".join(words) else 0.0
                score = max(hit, exact) - 0.01 * max(0, len(words) - len(want))
                if score > best and (hit >= 1.0 or exact):
                    xs, ys = [p[0] for p in box], [p[1] for p in box]
                    best, where = score, (int(sum(xs) / len(xs)), int(sum(ys) / len(ys)))
            except Exception:
                continue
        return where

    OCR_TTL = 2.0           # one read of the screen serves every look inside this many seconds (8 Dec: three passes per click, 20-26 s)

    model = None                        # screenmodel.ScreenSource, set by the runtime when it may be used

    def _ocr_lines(self) -> List[Tuple[str, int, int]]:
        """[(text, x, y)] for what is on the screen: from the page's or app's own structure when there is one, else read off the picture."""
        screen = self.model() if self.model is not None else None
        rows = screen.lines() if screen is not None else []
        if self.echo is not None:
            rows = [r for r in rows if not self.echo.is_echo(r[0])]
        return rows or self._seen_lines()

    def _seen_lines(self) -> List[Tuple[str, int, int]]:
        """[(text, x, y)] for every line of text on the screen (the centre of its box), in reading order, without ASH's own echo."""
        at, rows = self._ocr_cache
        if rows and time.time() - at < self.OCR_TTL:
            return list(rows)
        rows = self._read_lines()
        if self.echo is not None:
            rows = [r for r in rows if not self.echo.is_echo(r[0])]
        self._ocr_cache = (time.time(), rows)
        return list(rows)

    def _read_lines(self) -> List[Tuple[str, int, int]]:
        try:
            import numpy as np
            from PIL import ImageGrab
            from src.senses.screenread import ScreenReader
            rd = getattr(self, "_reader", None)
            if rd is None:
                rd = self._reader = ScreenReader()
            if rd.backend != "rapidocr":
                return []
            if rd._engine is None:
                rd._engine = rd._build_rapidocr()
            result, _ = rd._engine(np.asarray(ImageGrab.grab()))
        except Exception:
            logger.exception("Reading the screen failed")
            return []
        out = []
        for r in (result or []):
            try:
                box, text = r[0], str(r[1]).strip()
                if text and (len(r) < 3 or float(r[2]) >= 0.6):
                    xs, ys = [p[0] for p in box], [p[1] for p in box]
                    out.append((text, int(sum(xs) / len(xs)), int(sum(ys) / len(ys))))
            except Exception:
                continue
        return out

    def find_all(self, phrase: str) -> List[Tuple[str, int, int]]:
        """Every line on the screen that has all the words of `phrase`, best first: [(text, x, y)]."""
        want = re.sub(r"[^a-z0-9 ]", "", phrase.lower()).split()
        def match(rows):
            out = []
            for text, x, y in rows:
                words = re.sub(r"[^a-z0-9 ]", "", text.lower()).split()
                if want and words and all(w in words for w in want):
                    out.append((len(words) - len(want), text, x, y))
            return out
        hits = match(self._ocr_lines())
        if not hits and self.model is not None:
            hits = match(self._seen_lines())          # the browser's own bars and pictures are not in the model
        return [(t, x, y) for _, t, x, y in sorted(hits)]

    def screen_items(self, limit: int = 12) -> List[Tuple[str, int, int]]:
        """Short lines of text (a word to four -- what a button, link or tab says) from the top of the screen down: [(text, x, y)]."""
        items = [(t, x, y) for t, x, y in self._ocr_lines() if 1 <= len(t.split()) <= 4 and len(t) <= 30 and re.search(r"[A-Za-z]{2}", t)]
        return sorted(items, key=lambda i: (round(i[2] / 40), i[1]))[:limit]

    def address_bar(self, read_clip, write_clip, settle: float = 0.25) -> str:
        """The address of the page in front of any browser: focus the address bar (Ctrl+L), copy it (Ctrl+C), Escape, read the clipboard, and put back what was there. For when the browser-tabs
        extension is not feeding the address (30 Nov: 'Learn from this video' -- 'is a video in front, and am I online?' -- the title was known, the address was not)."""
        before = read_clip() or ""
        try:
            write_clip("")
            self.keys(("ctrl", "l"))
            time.sleep(settle)
            self.keys(("ctrl", "c"))
            time.sleep(settle)
            self.keys(("esc",))
            got = (read_clip() or "").strip()
        finally:
            try:
                write_clip(before)
            except Exception:
                pass
        return got if re.match(r"^https?://", got, re.I) else ""

    def devices(self) -> List[Tuple[str, str]]:
        """(kind, name) for what the computer lists as present: monitors, audio, Bluetooth, printers, cameras, drives."""
        if not self._ok:
            return []
        ps = ("Get-PnpDevice -PresentOnly -ErrorAction SilentlyContinue | Where-Object { $_.Class -in "
              "'Monitor','AudioEndpoint','Bluetooth','Camera','Image','Printer','DiskDrive','HIDClass','Mouse','Keyboard','USB' -and $_.Status -eq 'OK' } | "
              "ForEach-Object { $_.Class + '|' + $_.FriendlyName }")
        try:
            out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=20).stdout
        except Exception:
            logger.exception("Listing devices failed")
            return []
        seen, rows = set(), []
        for ln in out.splitlines():
            if "|" not in ln:
                continue
            c, n = ln.split("|", 1)
            n = n.strip()
            if n and (c, n) not in seen and not re.search(r"root hub|composite|generic usb hub|host controller|usb input device|hid-compliant", n, re.I):
                seen.add((c, n))
                rows.append((c, n))
        return rows


_KIND_WORDS = {"Monitor": "screens", "AudioEndpoint": "audio", "Bluetooth": "Bluetooth", "Camera": "cameras", "Image": "cameras", "Printer": "printers",
               "DiskDrive": "drives", "Mouse": "mice", "Keyboard": "keyboards", "HIDClass": "other input", "USB": "USB"}


def devices_say(rows: List[Tuple[str, str]]) -> str:
    if not rows:
        return "I can't see a list of connected devices from here."
    groups: Dict[str, List[str]] = {}
    for c, n in rows:
        groups.setdefault(_KIND_WORDS.get(c, c.lower()), []).append(n)
    parts = []
    for k in ("screens", "audio", "Bluetooth", "cameras", "printers", "drives", "mice", "keyboards", "other input", "USB"):
        if k in groups:
            names = groups[k][:4]
            parts.append(f"{k}: " + ", ".join(names) + (f" and {len(groups[k]) - 4} more" if len(groups[k]) > 4 else ""))
    return "Connected: " + "; ".join(parts) + "."


@dataclass
class ControlConfig:
    enabled: bool = True
    max_per_minute: int = 40
    confirm_window_s: float = 60.0

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "ControlConfig":
        c = cls()
        for k, v in (d or {}).items():
            if k == "enabled":
                c.enabled = bool(v)
            elif k in ("max_per_minute", "confirm_window_s"):
                try:
                    setattr(c, k, type(getattr(c, k))(v))
                except (TypeError, ValueError):
                    pass
        return c


class Control:
    def __init__(self, cfg: Optional[ControlConfig] = None, executor: Optional[ControlExecutor] = None, clock: Callable[[], float] = time.time):
        self.cfg = cfg or ControlConfig()
        self.ex = executor or ControlExecutor()
        self.clock = clock
        from .dictation import Dictation
        self.dictation = Dictation(lambda t: self.ex.type_text(t), lambda n: all(self.ex.keys(("backspace",)) for _ in range(max(0, n))), lambda: self.clock())
        self._pending: Optional[Tuple[Action, float]] = None
        self._numbered: List[Tuple[str, int, int]] = []         # what was last read off the screen, numbered
        self._numbered_at = 0.0
        self._num_proc = ""
        self.echo = EchoGuard()
        try:
            self.ex.echo = self.echo
        except Exception:
            pass
        self.web = None                                         # the browser extension (browsertabs): click and type by the page's own names when the screen has no text for it
        self._type_after = None                                 # text waiting for a numbered field to be picked
        self._recent: List[float] = []
        self.recorder = None                                    # macros.Macros.note while the person has a macro recording: told of every key press and typed text, before it is done
        self.looker = None                                      # actlook.Looker: look at the screen after an action and say what was seen (None: no look)
        self.last: Optional[Dict[str, Any]] = None              # the last thing done, for "why did you do that" / "that was wrong" (ctlmore.py)
        self._unchanged: Tuple[Any, float, int] = ((), 0.0, 0)  # (keys, when, how many times running they were seen to do nothing)
        self._cur_text = ""
        self.stats = {"done": 0, "refused": 0, "asked": 0, "failed": 0}

    @property
    def waiting(self) -> bool:
        return self._pending is not None

    gate = None                         # label -> why it must not be clicked, or "" (set by the runtime: reasoner.py)

    def _refusal(self, label: str) -> str:
        why = self.gate(label) if self.gate is not None else ""
        if why:
            self.stats["refused"] += 1
        return why

    def _on_page(self) -> bool:
        """Is the window in front a browser page ASH may read? Only then does the page go before the screen."""
        source = getattr(self.ex, "model", None)
        screen = source() if source is not None else None
        return screen is not None and screen.app == "browser"

    def _rate_ok(self, now: float) -> bool:
        self._recent = [t for t in self._recent if now - t < 60.0]
        if len(self._recent) >= self.cfg.max_per_minute:
            return False
        self._recent.append(now)
        return True

    def hear(self, text: str, now: Optional[float] = None, title: str = "", blocked: bool = False, privacy_paused: bool = False) -> Optional[str]:
        """What to say back for a computer-control line, or None if it is not one."""
        if not self.cfg.enabled:
            # Off: a line that IS a control command ("close chrome", "press enter") is said to be off. It used to go on to the language model, which answered
            # "Close Chrome for you, User." / "Press enter to continue." -- sounding as if it had acted (live test, real model).
            try:
                act = parse((text or "").strip(), title)
            except Exception:
                act = None
            if act is not None and act.kind != "devices":
                return "Computer control is switched off, so I have not done that -- turn it on in the settings and say it again."
            return None
        now = self.clock() if now is None else now
        t = (text or "").strip()
        self.echo.heard(t)
        from . import dictation as dic
        dn = self.dictation
        if dn.on:
            if blocked or privacy_paused or dn.expired(now) or dic.asks_stop(t):
                return dn.stop("That window is on the privacy blocklist, so I stopped dictating." if blocked else
                               "I'm paused for privacy, so I stopped dictating." if privacy_paused else
                               "Stopped dictating -- it's been quiet for a while." if dn.expired(now) else "")
            if not self._rate_ok(now):
                return "That's a lot of typing in a minute -- I've paused for a moment."
            say = dn.hear(t, now)
            self.stats["done"] += 1
            return say
        if dic.asks_start(t):
            if blocked:
                return "That window is on the privacy blocklist, so I won't type in it."
            if privacy_paused:
                return "I'm paused for privacy, so I'm not typing."
            return dn.start()
        if self._numbered and now - self._numbered_at <= NUM_TTL and not self._pending:
            pn = pick_number(t)
            if pn is not None:
                return self._do(Action("click_n", arg=pn, say="Clicked it."), now, title, blocked, privacy_paused)
        p = self._pending
        if p is not None:
            self._pending = None
            if now - p[1] <= self.cfg.confirm_window_s:
                if _YES.match(t):
                    return self._do(p[0], now, title, blocked, privacy_paused, confirmed=True)
                if _NO.match(t):
                    return "Okay, not doing it."
        a = parse(t, title)
        if a is None:
            return None
        self._cur_text = t
        if a.kind == "devices":
            return devices_say(self.ex.devices())
        if a.kind == "refuse":
            self.stats["refused"] += 1
            return a.say
        if privacy_paused:
            return "I'm paused for privacy, so I'm not touching the keyboard or mouse."
        if a.ask:
            if blocked:
                return "That window is on the privacy blocklist, so I won't type or click in it."
            self._pending = (a, now)
            self.stats["asked"] += 1
            return a.ask
        return self._do(a, now, title, blocked, privacy_paused)

    def note_said(self, line: str) -> None:
        self.echo.said(line)

    def window_changed(self, process: str) -> None:
        """A different window in front: the numbered list was about the last one."""
        process = str(process or "").lower()
        if process and process != self._num_proc:
            if self._num_proc:
                self._numbered = []
            self._num_proc = process

    def nearest_labels(self, target: str, k: int = 3):
        """The k on-screen labels spelled closest to `target`: [(text, x, y)]."""
        import difflib
        try:
            items = self.ex.screen_items(40) if hasattr(self.ex, "screen_items") else []
        except Exception:
            items = []
        want = re.sub(r"[^a-z0-9 ]", "", target.lower())
        scored = []
        for t, x, y in items:
            lab = re.sub(r"[^a-z0-9 ]", "", t.lower())
            r = max(difflib.SequenceMatcher(None, want, lab).ratio(), max((difflib.SequenceMatcher(None, want, w).ratio() for w in lab.split()), default=0))
            if r >= 0.5:
                scored.append((r, t, x, y))
        scored.sort(key=lambda z: -z[0])
        return [(t, x, y) for _r, t, x, y in scored[:k]]

    def _do(self, a: Action, now: float, title: str, blocked: bool, privacy_paused: bool, confirmed: bool = False) -> str:
        if blocked:
            self.stats["refused"] += 1
            return "That window is on the privacy blocklist, so I won't type or click in it."
        if not self._rate_ok(now):
            self.stats["refused"] += 1
            return "That's a lot of key presses in a minute -- I've stopped for a moment in case I misheard something."
        if self.recorder is not None and a.kind in ("keys", "type"):
            try:
                self.recorder(a, title)
            except Exception:
                logger.debug("macro recorder failed", exc_info=True)
        ok = False
        _before = self.looker.before(a) if self.looker is not None else None          # act, then look (actlook.py)
        if a.kind == "keys":
            ok = all(self.ex.keys(a.keys) for _ in range(max(1, a.repeat)))
        elif a.kind == "type":
            ok = self.ex.type_text(str(a.arg))
        elif a.kind == "type_into":
            what, field = a.arg
            hits = self.ex.find_all(field) if hasattr(self.ex, "find_all") else []
            if self.web is not None and (not hits or self._on_page()):
                try:
                    r = self.web.page_type(field, what)
                except Exception:
                    r = None
                if r:
                    self.stats["done"] += 1
                    return f"Typed it in {field} on the page."
            if not hits:
                self.stats["failed"] += 1
                return f"I can't see a “{field}” field. Click where it should go and say “type {what[:40]}”."
            if len(hits) >= 2:                         # more than one place: ask, never guess where text goes
                self._numbered, self._numbered_at = list(hits[:6]), now
                self._type_after = what
                return f"“{field}” is on the screen {len(hits[:6])} times: " + ", ".join(f"{i} {t}" for i, (t, _x, _y) in enumerate(hits[:6], 1)) + ". Say a number and I will type there."
            ok = self.ex.click("click", (hits[0][1], hits[0][2])) and self.ex.type_text(what)
            a.say = f"Typed it in {field}."
        elif a.kind == "mouse":
            ok = self.ex.click(str(a.arg))
        elif a.kind == "move":
            ok = self.ex.move(a.arg)
        elif a.kind == "scroll":
            ok = self.ex.scroll(a.repeat)
        elif a.kind == "scroll_at":
            field, amt = a.arg
            hits = self.ex.find_all(field) if hasattr(self.ex, "find_all") else []
            if not hits:
                self.stats["failed"] += 1
                return f"I can't see “{field}” on the screen, so I don't know where to scroll. Say “number the screen”, or move the mouse there and say “scroll down”."
            if len(hits) >= 2:
                self._numbered, self._numbered_at = list(hits[:6]), now
                return f"“{field}” is on the screen {len(hits[:6])} times: " + ", ".join(f"{i} {t}" for i, (t, _x, _y) in enumerate(hits[:6], 1)) + ". Say a number and I will scroll there."
            ok = self.ex.move(("to", hits[0][1], hits[0][2])) and self.ex.scroll(amt)
        elif a.kind == "number":
            items = self.ex.screen_items() if hasattr(self.ex, "screen_items") else []
            if not items:
                self.stats["failed"] += 1
                return "I can't read any buttons or links on the screen right now."
            self._numbered, self._numbered_at = list(items), now
            return "I see: " + ", ".join(f"{i} {t}" for i, (t, _x, _y) in enumerate(items, 1)) + ". Say “click” and a number."
        elif a.kind == "click_n":
            if not self._numbered or now - self._numbered_at > NUM_TTL:
                return "Say “number the screen” first, then pick one."
            n = int(a.arg)
            if not 1 <= n <= len(self._numbered):
                return f"There are only {len(self._numbered)} numbered."
            t, x, y = self._numbered[n - 1]
            why = self._refusal(t)
            if why:
                return why
            ok = self.ex.click("click", (x, y))
            self._numbered = []                       # the screen has changed: a list is for one pick (8 Dec: "Clicked number 1" from a list minutes old)
            a.say = f"Clicked {t}."
            if getattr(self, "_type_after", None):
                ok = ok and self.ex.type_text(self._type_after)
                a.say = f"Typed it in {t}."
                self._type_after = None
        elif a.kind == "click_ord":
            items = self.ex.screen_items(40) if hasattr(self.ex, "screen_items") else []
            titles = [(t, x, y) for (t, x, y) in items if len(t) >= 14 and len(t.split()) >= 3]
            if not titles:
                self.stats["failed"] += 1
                return "I can't find any titles on the screen to count from."
            n = int(a.arg)
            if n == -1:
                n = len(titles)
            if not 1 <= n <= len(titles):
                return f"I only see {len(titles)} titles on the screen."
            t, x, y = titles[n - 1]
            why = self._refusal(t)
            if why:
                return why
            ok = self.ex.click("click", (x, y))
            a.say = f"Clicked number {n}: {t[:70]}."
        elif a.kind == "find_click":
            why = self._refusal(str(a.arg))
            if why:
                return why
            many = self.ex.find_all(str(a.arg)) if hasattr(self.ex, "find_all") else None
            if many and len(many) >= 2:
                # two places say it: never guess -- number them and ask which (voice-access style)
                self._numbered, self._numbered_at = list(many[:6]), now
                return f"“{a.arg}” is on the screen {len(many[:6])} times: " + ", ".join(f"{i} {t}" for i, (t, _x, _y) in enumerate(many[:6], 1)) + ". Say “click” and a number."
            by_id = self.web is not None and self._on_page()     # the page's own element is surer than converted coordinates
            where = None if by_id else (many[0][1], many[0][2]) if many else self.ex.find_text(str(a.arg))
            if where is None and self.web is not None:
                try:                                       # not on the screen as text: ask the page itself (its links and buttons, by name)
                    r = self.web.page_click(str(a.arg))
                except Exception:
                    r = None
                if r:
                    self.stats["done"] += 1
                    return f"Clicked {a.arg} on the page."
            if where is None and by_id:
                where = (many[0][1], many[0][2]) if many else self.ex.find_text(str(a.arg))
            if where is None:
                self.stats["failed"] += 1
                if not getattr(self.ex, "reader_installed", lambda: True)():
                    return f"I can't read the screen at all -- the screen reader (rapidocr-onnxruntime) isn't installed, so I can't find “{a.arg}”. Ask me what I'm missing and I'll offer to download it."
                near = self.nearest_labels(str(a.arg))
                if near:                                      # a misheard target: the closest things really on the screen, numbered so one word picks it
                    self._numbered, self._numbered_at = list(near), now
                    return f"I can't see “{a.arg}”. Closest: " + ", ".join(f"{i} {t}" for i, (t, _x, _y) in enumerate(near, 1)) + ". Say a number, or “number the screen”."
                return f"I can't see “{a.arg}” on the screen. Say “number the screen” to pick from what I can read."
            ok = self.ex.click("click", where)
            a.say = f"Clicked {a.arg}."
        self.stats["done" if ok else "failed"] += 1
        if ok and a.kind in ("keys", "scroll", "find_click", "click_n", "click_ord", "mouse", "type", "type_into", "scroll_at", "move"):
            self.last = {"kind": a.kind, "keys": tuple(a.keys), "arg": a.arg if a.kind != "scroll" else a.repeat, "at": now, "title": title, "text": self._cur_text}
            if self.looker is not None:
                try:
                    clause, verdict = self.looker.after(a, _before)
                except Exception:
                    clause, verdict = "", None
                self.last["verified"] = verdict
                said = a.say
                if clause:
                    said = (a.say.rstrip(".") + ", but " + clause[4:]) if verdict is False and clause.startswith("But ") else a.say + " " + clause
                if a.kind == "keys":
                    keys, when, n = self._unchanged
                    n = (n + 1 if keys == tuple(a.keys) and now - when <= 60.0 else 1) if verdict is False else 0
                    self._unchanged = (tuple(a.keys), now, n)
                    if n >= 2:
                        said += f" That's {n} tries with no change, so these keys aren't doing it here. Tell me another way."
                return said
        return a.say if ok else "I couldn't do that -- I couldn't reach the keyboard or mouse."

    def status(self) -> Dict[str, Any]:
        return {"enabled": self.cfg.enabled, "waiting": self.waiting, **self.stats}
