"""
src/daemon/learnlink.py

"Learn from this https://youtu.be/..." -- a link the user hands over is READ (its title and its description), not googled as a phrase and not dropped: 29 Nov, the answer to a YouTube link
was "I couldn't find a thing to learn in that."

    url_in(text)                 the first link in a line, or ""
    read(html)                   (title, description) of a page: its own title and description tags, and a video page's full description when it carries one
    learn(url, store, get)       fetch once, keep one lesson named by the title, with the description as what it says; -> {"learned": [name], "title", "host"} or {"error": why}
    say(out)                     the sentence
Nothing is fetched but the link the person gave. The lesson says which page it came from.
"""

from __future__ import annotations

import html as _html
import json
import re
from typing import Any, Callable, Dict, Tuple
from urllib.parse import urlparse

_URL = re.compile(r"https?://[^\s\"'<>)\]]+", re.I)
_META = re.compile(r"<meta\b[^>]*>", re.I)
_ATTR = re.compile(r"(\w[\w:-]*)\s*=\s*(\"[^\"]*\"|'[^']*')", re.S)


def url_in(text: str) -> str:
    m = _URL.search(text or "")
    return m.group(0).rstrip(".,;") if m else ""


def _meta(page: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for tag in _META.findall(page or ""):
        attrs = {k.lower(): v[1:-1] for k, v in _ATTR.findall(tag)}
        key = (attrs.get("property") or attrs.get("name") or "").lower()
        if key and attrs.get("content") and key not in out:
            out[key] = _html.unescape(attrs["content"]).strip()
    return out


def read(page: str) -> Tuple[str, str]:
    """(title, description) from a page's HTML; '' for what it does not have."""
    page = page or ""
    meta = _meta(page)
    title = meta.get("og:title") or meta.get("twitter:title") or ""
    if not title:
        m = re.search(r"<title[^>]*>(.*?)</title>", page, re.I | re.S)
        title = _html.unescape(re.sub(r"\s+", " ", m.group(1))).strip() if m else ""
    desc = ""
    m = re.search(r'"shortDescription"\s*:\s*("(?:[^"\\]|\\.)*")', page)          # a video page's whole description
    if m:
        try:
            desc = json.loads(m.group(1))
        except Exception:
            desc = ""
    desc = desc or meta.get("og:description") or meta.get("description") or meta.get("twitter:description") or ""
    title = re.sub(r"\s*[-|–—]\s*(?:YouTube|Wikipedia|Medium|GitHub|Reddit)\s*$", "", title).strip()
    return title, " ".join(desc.split())


def learn(url: str, store, get: Callable[[str, float], Tuple[int, str]], timeout: float = 8.0) -> Dict[str, Any]:
    from . import learnweb
    host = (urlparse(url).netloc or "").lower().removeprefix("www.")
    try:
        status, page = get(url, timeout)
    except learnweb.NoConnection:
        return {"error": "offline", "host": host}
    except Exception:
        return {"error": "unreachable", "host": host}
    if status != 200 or not page:
        return {"error": "unreachable", "host": host}
    title, desc = read(page)
    if not title and not desc:
        return {"error": "empty", "host": host}
    name = re.sub(r"\s+", " ", (title or host))[:60].strip()
    gist = (desc or title)[:300]
    learnweb._save(store, name, gist, "the page " + host, None)
    store.save()
    return {"learned": [name], "title": title, "host": host, "gist": gist}


def say(out: Dict[str, Any]) -> str:
    if out.get("error") == "offline":
        return f"I can't reach {out.get('host') or 'that page'} right now (no connection) -- say it again when I'm online."
    if out.get("error") in ("unreachable", "empty"):
        return f"I couldn't read anything from {out.get('host') or 'that page'} -- it may need a login, or it didn't load."
    n = out["learned"][0]
    return f"I read the page on {out['host']} and kept “{n}”: {out['gist'][:160].rstrip('. ')}. Is that right?"
