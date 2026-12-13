"""
src/daemon/learn/youtube.py

The words of the video in front of you, so "learn from this video" has something to learn from.

A YouTube watch page lists its caption tracks inside the page itself ("captionTracks": [{"baseUrl": ...}]); each baseUrl is a small XML file of timed text. Nothing is installed and no key is
used: ASH asks for the page the person is already watching, then for that one caption file, and keeps neither. Only when online, only when asked ("learn from this video", a pipe that reads
the page in front); a video with no captions says so. Requests go through net.py, so they are on the record ("what did you send out today").
"""

from __future__ import annotations

import html
import re
import urllib.parse
from typing import Callable, Optional

_ID = re.compile(r"(?:youtube\.com/(?:watch\?(?:.*&)?v=|shorts/|embed/|live/)|youtu\.be/)([A-Za-z0-9_-]{11})")


def video_id(url: str) -> Optional[str]:
    m = _ID.search(url or "")
    return m.group(1) if m else None


def is_video(url: str) -> bool:
    return video_id(url) is not None


def _track_url(page: str) -> Optional[str]:
    """The best caption track's URL in a watch page: English first, a person's captions before an automatic ones."""
    m = re.search(r'"captionTracks":\s*(\[.*?\])\s*,\s*"', page or "", re.S)
    if not m:
        return None
    tracks = re.findall(r'\{[^{}]*?"baseUrl":"(.*?)"[^{}]*?\}', m.group(1), re.S)
    chosen = None
    best = -1
    for blob in re.findall(r"\{.*?\}(?=,\{|\]$)", m.group(1), re.S) or [m.group(1)]:
        u = re.search(r'"baseUrl":"(.*?)"', blob)
        if not u:
            continue
        score = (2 if re.search(r'"languageCode":"en', blob) else 0) + (1 if '"kind":"asr"' not in blob else 0)
        if score > best:
            best, chosen = score, u.group(1)
    chosen = chosen or (tracks[0] if tracks else None)
    if not chosen:
        return None
    return chosen.replace("\\u0026", "&").replace("\\/", "/")


def parse_captions(xml: str) -> str:
    """The plain text of a timed-text file (<text start=.. dur=..>words</text> ...), in order."""
    parts = re.findall(r"<text[^>]*>(.*?)</text>", xml or "", re.S)
    words = [re.sub(r"\s+", " ", html.unescape(html.unescape(re.sub(r"<[^>]+>", "", p)))).strip() for p in parts]
    return " ".join(w for w in words if w)


def parse_timed(xml: str) -> list:
    """[(start_seconds, text)] from a timed-text file, in order."""
    out = []
    for m in re.finditer(r"<text\s+([^>]*)>(.*?)</text>", xml or "", re.S):
        sm = re.search(r'start="([\d.]+)"', m.group(1))
        if not sm:
            continue
        txt = re.sub(r"\s+", " ", html.unescape(html.unescape(re.sub(r"<[^>]+>", "", m.group(2))))).strip()
        if txt:
            out.append((float(sm.group(1)), txt))
    return out


def timed(url: str, fetch: Callable[[str, str], str]) -> list:
    """The timed captions of the video at `url` ([] when it has none); the same two requests as captions()."""
    if not is_video(url):
        return []
    page = fetch("https://www.youtube.com/watch?v=" + video_id(url), "the video's page, to read its captions")
    track = _track_url(page)
    if not track:
        return []
    if not track.startswith("http"):
        track = urllib.parse.urljoin("https://www.youtube.com", track)
    return parse_timed(fetch(track, "the video's caption file"))


_CLOCK = re.compile(r"(?<![\d:])(?:(\d{1,2}):)?(\d{1,2}):(\d{2})(?![\d:])")


def to_seconds(h, m, s) -> int:
    return int(h or 0) * 3600 + int(m) * 60 + int(s)


def position_from(items) -> Optional[int]:
    """Where the player is, in seconds, from the text of its time display ('12:34 / 45:10'); None when no such display is on screen."""
    for t in items:
        m = re.search(r"((?:\d{1,2}:)?\d{1,2}:\d{2})\s*/\s*((?:\d{1,2}:)?\d{1,2}:\d{2})", str(t))
        if m:
            c = _CLOCK.search(m.group(1))
            if c:
                return to_seconds(*c.groups())
    return None


def position_said(text: str) -> Optional[int]:
    """'what did he say at 12:30' / 'around 1:05:10' -> seconds."""
    m = re.search(r"\b(?:at|around|near|about)\s+(?:the\s+)?(?:(\d{1,2}):)?(\d{1,2}):(\d{2})\b", str(text or ""), re.I)
    return to_seconds(*m.groups()) if m else None


def said_between(cues: list, position: int, window: int = 30) -> str:
    """What was said in the `window` seconds before `position`."""
    lo = max(0, position - window)
    return " ".join(t for s, t in cues if lo <= s <= position)


def clock(seconds: int) -> str:
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def title_of(page: str) -> str:
    m = re.search(r"<title>(.*?)</title>", page or "", re.S | re.I)
    return re.sub(r"\s*-\s*YouTube\s*$", "", html.unescape(m.group(1)).strip()) if m else ""


def captions(url: str, fetch: Callable[[str, str], str]) -> str:
    """The caption text of the video at `url`, or "" when it has none. `fetch(url, why)` returns a body or raises (net.fetch in the runtime)."""
    if not is_video(url):
        return ""
    page = fetch("https://www.youtube.com/watch?v=" + video_id(url), "the video's page, to read its captions")
    track = _track_url(page)
    if not track:
        return ""
    if not track.startswith("http"):
        track = urllib.parse.urljoin("https://www.youtube.com", track)
    return parse_captions(fetch(track, "the video's caption file"))


def _jstr(page: str, key: str) -> str:
    """A string field of the page's embedded player data ("key":"...") with its escapes undone."""
    import json
    m = re.search(r'"' + key + r'":"((?:[^"\\]|\\.)*)"', page or "")
    if not m:
        return ""
    try:
        return json.loads('"' + m.group(1) + '"')
    except ValueError:
        return m.group(1)


def details(page: str) -> dict:
    """{"title", "author", "description", "keywords"} from the watch page's own player data -- present on every video, captions or not."""
    kw = re.search(r'"keywords":\[(.*?)\]', page or "", re.S)
    return {"title": _jstr(page, "title") or title_of(page), "author": _jstr(page, "author"), "description": _jstr(page, "shortDescription"),
            "keywords": re.findall(r'"((?:[^"\\]|\\.)*)"', kw.group(1))[:12] if kw else []}


def learnable(url: str, fetch: Callable[[str, str], str]) -> dict:
    """What there is to learn from a video: {"title", "text", "source": "captions" | "description" | ""}. The captions when they can be had (YouTube now often
    withholds the caption file from a plain request), else the title, description and tags -- said honestly as such by whoever uses it."""
    if not is_video(url):
        return {"title": "", "text": "", "source": ""}
    page = fetch("https://www.youtube.com/watch?v=" + video_id(url), "the video's page")
    d = details(page)
    text = ""
    track = _track_url(page)
    if track:
        if not track.startswith("http"):
            track = urllib.parse.urljoin("https://www.youtube.com", track)
        try:
            text = parse_captions(fetch(track, "the video's caption file"))
        except Exception:
            text = ""
    if text:
        return {"title": d["title"], "text": text, "source": "captions"}
    body = " ".join(x for x in (d["title"] + ".", d["description"], ("Tags: " + ", ".join(d["keywords"])) if d["keywords"] else "") if x).strip()
    return {"title": d["title"], "text": body, "source": "description" if d["description"] or d["keywords"] else ""}
