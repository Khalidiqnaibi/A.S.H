"""
src/daemon/vision/watching.py

"What am I watching?", "who made this?", "save this video", "summarize this video" -- the pronouns for the page in front.

The window title and the browser-tabs sensor already say which page is in front; the media keys already pause "this". This answers the rest:

    what     "what am I watching", "what is this video", "what's playing"       the title, from the window in front (a video or streaming page)
    who      "who made this", "who is this channel", "what channel is this"      the channel, from YouTube's own oEmbed (title + author), online only
    save     "save this video", "bookmark this", "remember this video"           a note with the title and the address
    gist     "summarize this video", "what's this video about"                   the pipe "read the video | summarize | tell me"

Nothing is read unless asked; the channel lookup sends only the video's address, through net.py (on the record).
"""

from __future__ import annotations

import re
from typing import Optional

_LEAD = r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:ok(?:ay)?|so|and|please|wait)[,\s]+)*"
_WHAT = re.compile(_LEAD + r"(?:what(?:'s|\s+is)\s+(?:playing|on)(?:\s+(?:right\s+)?now)?|what(?:'s|\s+is)\s+(?:this|that)\s+(?:video|movie|show|episode|clip|stream)|"
                   r"what\s+(?:video|movie|show|episode)\s+is\s+(?:this|that)|what\s+(?:am\s+i|are\s+we)\s+(?:watching|looking\s+at)(?:\s+(?:right\s+)?now)?)\W*$", re.I)
_WHO = re.compile(_LEAD + r"(?:who\s+(?:made|posted|uploaded|wrote|is\s+(?:the\s+)?(?:creator|author))\s+(?:this|that|it)(?:\s+(?:video|clip|channel))?|who(?:'s|\s+is)\s+(?:this|that|the)\s+(?:channel|creator|youtuber|uploader)|"
                  r"what\s+(?:channel|creator)\s+(?:is\s+(?:this|that)|made\s+(?:this|that))|whose\s+(?:video|channel)\s+is\s+(?:this|that))\W*$", re.I)
_SAVE = re.compile(_LEAD + r"(?:(?:save|bookmark)\s+(?:this|that)(?:\s+(?:video|page|link|tab|one|site))?|(?:keep|remember|note(?:\s+down)?)\s+(?:this|that)\s+(?:video|page|link|tab|site|clip))\W*$", re.I)
_GIST = re.compile(_LEAD + r"(?:summari[sz]e|sum\s+up|give\s+me\s+the\s+gist\s+of)\s+(?:this|that)\s+(?:video|clip|tutorial|lecture)\W*$|"
                   + _LEAD + r"what(?:'s|\s+is)\s+(?:this|that)\s+(?:video|clip|tutorial|lecture)\s+about\W*$", re.I)

_SITES = re.compile(r"youtube|netflix|stremio|twitch|vimeo|prime\s+video|disney|crunchyroll|hulu|plex|vlc|media\s+player|mpv|kick", re.I)


def parse(text: str) -> Optional[str]:
    t = (text or "").strip()
    if not t or len(t) > 90:
        return None
    for kind, rx in (("who", _WHO), ("save", _SAVE), ("gist", _GIST), ("what", _WHAT)):
        if rx.match(t):
            return kind
    return None


def clean_title(window_title: str) -> str:
    """'Lecture 5 - NoSQL - YouTube - Opera' -> 'Lecture 5 - NoSQL'; '(2) Lecture' -> 'Lecture'."""
    t = re.sub(r"^\(\d+\)\s*", "", (window_title or "").strip())
    t = re.sub(r"\s*[-|]\s*(?:Opera|Google Chrome|Chrome|Microsoft Edge|Edge|Mozilla Firefox|Firefox|Brave|Vivaldi)\s*$", "", t)
    t = re.sub(r"\s*[-|]\s*(?:YouTube|Netflix|Twitch|Vimeo|Prime Video|Disney\+?|Crunchyroll|Hulu|Plex|Stremio)\s*$", "", t)
    return t.strip(" -|")


def is_watchable(window_title: str, url: str = "") -> bool:
    return bool(_SITES.search(window_title or "") or _SITES.search(url or ""))


def what_say(window_title: str, url: str = "") -> str:
    if not window_title or not is_watchable(window_title, url):
        return "I can't tell -- there's no video or show in front of me right now."
    title = clean_title(window_title)
    return f"You're watching \u201c{title}\u201d." if title else "There's a video page in front, but its title is empty."


def who_say(oembed: Optional[dict], window_title: str) -> str:
    if not oembed or not oembed.get("author_name"):
        return "I couldn't find out who made it (it needs to be a YouTube video, and I need to be online)."
    return f"\u201c{oembed.get('title') or clean_title(window_title)}\u201d is by {oembed['author_name']}."
