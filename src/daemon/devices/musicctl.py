"""
src/daemon/devices/musicctl.py

Music by position and by what is playing (ideas 2026-12-01b items 33, 34).

"Play the first song in Spotify" had nowhere to go: media.py only presses media keys. Here:

    "play the first song" / "play the second one" / "play the last one"   the Nth title on the screen (Spotify's list, a playlist page), double-clicked -- the same number-the-screen reading control.py uses
    "play liked songs"                                                     the 'Liked Songs' row, found by its text
    "like this song" / "I like this song"                                  the player's own shortcut: Alt+Shift+B in Spotify
    "what's playing" / "who sings this" / "what song is this"              read from the player's window title (Spotify "Song - Artist", YouTube Music "Song - Artist - YouTube Music"), a rule, not the model

The screen and the keys are reached through the control executor (`keys`, `click`, `screen_items`, `find_text`) and the window list through `windows()` -> [(title, process)], so tests hand in fakes.
"""
from __future__ import annotations

import re
from typing import Callable, List, Optional, Tuple

_A = r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:ok(?:ay)?|so|now)[,\s]+)*(?:please\s+)?(?:(?:can|could|would)\s+you\s+)?(?:please\s+)?"
_Z = r"(?:\s+(?:in|on)\s+(?:the\s+)?(?:spotify|youtube\s+music|music(?:\s+app)?))?(?:\s+please)?\W*$"
_ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10, "last": -1}
_NTH = re.compile(_A + r"(?:play|start|put\s+on)\s+(?:the\s+)?(?P<o>first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|last)\s+(?:song|one|track|tune)(?:\s+(?:on\s+the\s+list|in\s+the\s+list|there|here))?" + _Z, re.I)
_LIKED = re.compile(_A + r"(?:play|start|put\s+on)\s+(?:my\s+)?(?:liked\s+songs|liked\s+tracks|favou?rites|favou?rite\s+songs)" + _Z, re.I)
_LIKE = re.compile(_A + r"(?:(?:i\s+)?like\s+this\s+(?:song|track|one)|(?:add|save)\s+(?:this|it)\s+to\s+(?:my\s+)?(?:liked\s+songs|favou?rites|library)|like\s+(?:this|it)|heart\s+this\s+(?:song|track)|favou?rite\s+this\s+(?:song|track))" + _Z, re.I)
_NOW = re.compile(_A + r"(?:what(?:'s|\s+is)\s+(?:this\s+(?:song|track)|playing(?:\s+right\s+now)?|(?:the\s+)?(?:song|track)\s+(?:that(?:'s|\s+is)\s+)?playing)|what\s+song\s+is\s+(?:this|that|playing)|who\s+(?:sings|is\s+singing|plays|is\s+this\s+by|made\s+this\s+song)(?:\s+this(?:\s+song)?)?|what\s+am\s+i\s+listening\s+to)" + _Z, re.I)
_TITLE = re.compile(_A + r"play\s+(?P<t>[\w][\w '&,.-]{1,50}?)\s+(?:in|on)\s+(?:the\s+)?(?:spotify|youtube\s+music)" + r"(?:\s+please)?\W*$", re.I)


def parse(text: str) -> Optional[Tuple[str, object]]:
    t = (text or "").strip()
    if not t or len(t) > 120:
        return None
    m = _NTH.match(t)
    if m:
        return "nth", _ORD[m.group("o").lower()]
    if _LIKED.match(t):
        return "liked", None
    if _LIKE.match(t):
        return "like", None
    if _NOW.match(t):
        return "now", None
    m = _TITLE.match(t)
    if m:
        return "title", m.group("t").strip()
    return None


def now_playing(windows: List[Tuple[str, str]]) -> Optional[Tuple[str, str, str]]:
    """(song, artist, player) from the player's window title, or None when nothing is playing (a paused Spotify says just 'Spotify')."""
    for title, proc in windows:
        p = (proc or "").lower()
        if "spotify" in p and " - " in title and not re.fullmatch(r"spotify(?:\s+(?:free|premium))?", title.strip(), re.I):
            song, artist = title.split(" - ", 1)
            return song.strip(), artist.strip(), "Spotify"
        if title.endswith("YouTube Music") and " - " in title:
            parts = [x.strip() for x in title.rsplit(" - ", 1)[0].split(" - ")]
            if len(parts) >= 2:
                return parts[0], parts[1], "YouTube Music"
    return None


class Music:
    def __init__(self, ex, windows: Callable[[], List[Tuple[str, str]]]):
        self.ex, self.windows = ex, windows

    def _player(self, front_title: str) -> str:
        w = self.windows()
        if re.search(r"spotify", front_title or "", re.I) or any("spotify" in (p or "").lower() for _t, p in w):
            return "Spotify"
        if re.search(r"youtube\s+music", front_title or "", re.I):
            return "YouTube Music"
        return ""

    def hear(self, text: str, front_title: str = "") -> Optional[str]:
        p = parse(text)
        if p is None:
            return None
        kind, arg = p
        player = self._player(front_title)
        if kind == "now":
            np = now_playing(self.windows())
            return f"{np[0]}, by {np[1]}, on {np[2]}." if np else None      # no music app window: the media handler reads whatever is in front
        if not player:
            return None                                          # not a music app on this machine: the line is somebody else's (media keys, the model)
        if kind == "like":
            if player != "Spotify":
                return "I only know the like shortcut for Spotify."
            return "Liked it." if self.ex.keys(("alt", "shift", "b")) else "I couldn't press the like shortcut."
        if kind == "liked":
            where = self.ex.find_text("liked songs")
            if where is None:
                return "I can't see “Liked Songs” on the screen -- open the library first."
            return "Playing your liked songs." if self.ex.click("doubleclick", where) else "I couldn't click it."
        if kind == "nth":
            items = self.ex.screen_items(40) if hasattr(self.ex, "screen_items") else []
            rows = [(t, x, y) for (t, x, y) in items if len(t) >= 3 and len(t.split()) <= 8]
            if not rows:
                return "I can't read any songs on the screen."
            n = len(rows) if arg == -1 else int(arg)
            if not 1 <= n <= len(rows):
                return f"I only see {len(rows)} songs on the screen."
            t, x, y = rows[n - 1]
            return f"Playing {t}." if self.ex.click("doubleclick", (x, y)) else "I couldn't click it."
        if kind == "title":
            if self.ex.keys(("ctrl", "k")) and self.ex.type_text(str(arg)) and self.ex.keys(("enter",)):
                return f"Searching {player} for {arg}."
            return "I couldn't reach the keyboard."
        return None
