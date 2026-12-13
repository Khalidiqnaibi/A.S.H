"""
src/daemon/learn/learnlink.py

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
from typing import Any, Callable, Dict, List, Tuple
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


def body_text(page: str, limit: int = 600) -> str:
    """The page's opening paragraphs as plain text (citation marks like [1] dropped), up to `limit` characters; '' when it has none worth keeping."""
    page = re.sub(r"<(script|style|nav|header|footer|aside|table)\b.*?</\1>", " ", page or "", flags=re.I | re.S)
    out: List[str] = []
    for p in re.findall(r"<p\b[^>]*>(.*?)</p>", page, re.I | re.S):
        t = _html.unescape(re.sub(r"<[^>]+>", "", p))
        t = re.sub(r"\[\s*(?:\d+|[a-z]|citation needed|note \d+)\s*\]", "", t, flags=re.I)
        t = " ".join(t.split())
        if len(t) >= 80 and not _boilerplate(t) and not re.search(r"\bcookies?\b|javascript|subscribe", t, re.I):
            out.append(t)
        if sum(len(x) for x in out) >= limit:
            break
    t = " ".join(out)
    return (t if len(t) <= limit else t[:limit].rsplit(" ", 1)[0]) if out else ""


def transcript_pieces(cues: List[Tuple[float, str]], window: float = 60.0) -> List[Tuple[int, str]]:
    """[(minute, text)]: the cues of a video in order, grouped by the minute they were said in."""
    out: Dict[int, List[str]] = {}
    for t, s in cues:
        s = " ".join(str(s or "").split())
        if s:
            out.setdefault(int(float(t) // window) + 1, []).append(s)
    return [(m, " ".join(v)) for m, v in sorted(out.items())]


def learn(url: str, store, get: Callable[[str, float], Tuple[int, str]], timeout: float = 8.0, ocr: Callable[[Any], str] = None, resource_ok: Callable[[], bool] = None, say_now: Callable[[str], None] = None,
          sequence: Callable[[str, str, List[str]], Any] = None, document: Callable[[str, str, List[Tuple[int, str]]], Any] = None) -> Dict[str, Any]:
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
    from . import youtube
    if youtube.is_video(url):
        # a video: what it SAYS (the captions), else its own description and tags, said as such; never the site's standard text (3 Dec: "Enjoy the videos and music you love..." kept as a lesson)
        def _fetch(u: str, why: str = "") -> str:
            st, body = get(u, timeout)
            if st != 200:
                raise OSError("status %s" % st)
            return body
        try:                                                                  # the captions with their times: the whole video, section by section (videojob.py)
            cues = youtube.timed(url, _fetch)
        except Exception:
            cues = []
        from . import videofetch, videojob
        have = videofetch.available()
        deep = ocr is not None and (have["download"] and (have["frames"] or have["transcribe"]))
        if len(cues) >= 5 or deep:
            tt = learnweb.clean_title(title, host)[:50].strip()
            try:
                if deep:                                                       # the video itself: frames read, a transcript made when there are no captions (videofetch.py)
                    job = videofetch.read_video(url, cues, ocr, resource_ok, title=tt, have=have, say=say_now)
                else:
                    job = videojob.run(cues, max(t for t, _ in cues) + 5, title=tt)
                    job["missing"] = videofetch.missing_line(have)
            except Exception:
                job = videojob.run(cues, max([t for t, _ in cues] + [0]) + 5, title=tt) if cues else {"sections": []}
                job.setdefault("missing", "")
            names: List[str] = []
            if document is not None:                                        # the whole transcript, minute by minute, so it can be searched and answered from (8 Dec: only ~300 characters were kept)
                try:
                    document(tt, url, transcript_pieces(job.get("cues") or cues))
                except Exception:
                    pass
            if sequence is not None:                                        # the lines in order, for "what did he say right after X" (temlink.py)
                try:
                    sequence("video", tt, [s for _t, s in (job.get("cues") or cues)])
                except Exception:
                    pass

            def _keep(name, body, src):
                learnweb._save(store, name, body, src, None)
                names.append(name)
            if job.get("sections"):
                videojob.keep(job, _keep)
            if names:
                store.save()
                return {"learned": names, "title": tt, "host": host, "gist": job["sections"][0]["points"][0] if job["sections"][0]["points"] else "", "source": job.get("source", "captions"),
                        "video": videojob.coverage(job), "sections": len(names), "missing": job.get("missing", "")}
        try:
            v = youtube.learnable(url, _fetch)
        except Exception:
            v = {"title": "", "text": "", "source": ""}
        text = "" if (_boilerplate(v.get("text", "")) or not v.get("source")) else v.get("text", "")                  # a title alone says nothing about what the video says
        _sq = lambda s: re.sub(r"[^a-z0-9]", "", str(s or "").lower())
        if text and _sq(text) in (_sq(v.get("title")), _sq(title)):
            text = ""                                                      # the description was the title said again (8 Dec: "I kept 'X': X")
        if not text:
            return {"error": "boilerplate", "host": host, "title": v.get("title") or title}
        name = learnweb.clean_title(v.get("title") or title, host)[:60].strip()
        gist = text[:300]
        learnweb._save(store, name, gist, "the video's " + v["source"], None)
        store.save()
        return {"learned": [name], "title": name, "host": host, "gist": gist, "source": v["source"]}
    if _boilerplate(desc):
        desc = ""
    if len(desc) < 80:
        # 8 Dec: a Wikipedia article has no description tag, and "learn from <its link>" kept the one word "Entropy". Its opening paragraphs say what it is.
        desc = body_text(page) or desc
    if not title and not desc:
        return {"error": "empty", "host": host}
    name = learnweb.clean_title(title, host)[:60].strip()
    gist = (desc or title)[:300]
    learnweb._save(store, name, gist, "the page " + host, None)
    store.save()
    return {"learned": [name], "title": title, "host": host, "gist": gist}


_BOILER = re.compile(r"enjoy the videos and music you love|upload original content|share it all with friends, family|sign in to confirm|before you continue to youtube|please enable javascript", re.I)


def _boilerplate(text: str) -> bool:
    """The standard text a site puts on every page (YouTube's "Enjoy the videos and music you love...") says nothing about this page."""
    return bool(_BOILER.search(text or ""))


def _missing() -> str:
    from . import videofetch
    return videofetch.missing_line()


def say(out: Dict[str, Any]) -> str:
    if out.get("error") == "offline":
        return f"I can't reach {out.get('host') or 'that page'} right now (no connection) -- say it again when I'm online."
    if out.get("error") == "boilerplate":
        return f"I opened that video but only got {out.get('host') or 'the site'}'s standard text, not what it says (no captions I could reach), so I kept nothing. Play it and say “learn from this video” to read what's on the screen, or paste the captions. " + _missing()
    if out.get("error") in ("unreachable", "empty"):
        return f"I couldn't read anything from {out.get('host') or 'that page'} -- it may need a login, or it didn't load."
    n = out["learned"][0]
    if out.get("video"):
        return f"{out['video']} I kept it as {out['sections']} lessons, one per section (“{n}” ...). " + (out.get("missing", "") + " " if out.get("missing") else "") + "Is that right? Say no and I'll drop them all."
    if out.get("source"):
        return f"From the video's {out['source']} I kept “{n}”: {out['gist'][:160].rstrip('. ')}. Is that right?"
    return f"I read the page on {out['host']} and kept “{n}”: {out['gist'][:160].rstrip('. ')}. Is that right?"
