"""
src/senses/browsertabs.py

What is open in the user's browser, from a small extension -- no model, no screen.

A window title only says which tab is in front. A browser extension (see
extension/ash-tabs) reports, on every change and every 30 seconds, the list of
tabs and which one is active. It posts to 127.0.0.1 only, with a token that ASH
wrote into the extension's own config, so nothing else on the machine can feed
it and nothing leaves the machine.

What is kept of a tab is deliberately little:

    * the host, never the path, query or fragment
    * a category (pagekind.py: table, keywords, what the user taught it)
    * how long it was in front of a focused browser window
    * that tabs were opened and dropped within seconds (churn), not which

What is never kept: incognito/private windows; banks, health, mail, chat, adult,
password managers, private-network pages and pages whose title says
"symptoms" or "password" (pagekind.is_sensitive) -- those are dropped on arrival
and only counted; the page text; the form fields. Titles are used in memory to
classify and are stored only if ledger keep_titles is on.

An episode is the time one site was the active tab of a focused browser window.
A switch, the browser losing focus for `grace_s`, or the extension going quiet
for `stale_s` ends it. Under `min_s` it is churn, not a visit.
"""

from __future__ import annotations

import hmac
import json
import logging
import os
import re
import secrets
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional

from .base import Capability, Modality, Sensor, SensorEvent

logger = logging.getLogger("ash.senses.browsertabs")

_EXT_ORIGINS = ("chrome-extension://", "moz-extension://", "edge-extension://", "safari-web-extension://")
MAX_BODY = 262144
_EMAIL = re.compile(r"[\w.+\-]+@[\w\-]+(?:\.[\w\-]+)+")
_LONGNUM = re.compile(r"\d{5,}")


def load_or_create_token(path: str) -> str:
    """The shared secret between ASH and its extension, created once."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            tok = fh.read().strip()
        if len(tok) >= 16:
            return tok
    except OSError:
        pass
    tok = secrets.token_urlsafe(24)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(tok)
    return tok


def write_extension_config(ext_dir: str, port: int, token: str, page_text: bool = False) -> bool:
    """Tell the extension where ASH listens and the token to send. False if there is no extension folder."""
    if not os.path.isdir(ext_dir):
        return False
    try:
        with open(os.path.join(ext_dir, "config.json"), "w", encoding="utf-8") as fh:
            json.dump({"port": int(port), "token": token, "page_text": bool(page_text)}, fh)
        return True
    except OSError:
        return False


def tidy_title(title: str, limit: int = 100) -> str:
    t = _EMAIL.sub("", str(title or ""))
    t = _LONGNUM.sub("", t)
    return re.sub(r"\s+", " ", t).strip()[:limit]


class BrowserTabSensor(Sensor):
    capability = Capability(
        name="browser_tabs",
        description="Which sites are open and in front in the browser, from a local extension. Hosts only.",
        privacy_sensitive=True,
    )
    default_interval = 2.0
    modality = Modality.TEXT

    def __init__(self, interval: Optional[float] = None, enabled: bool = True, classifier=None, ledger=None,
                 clock: Callable[[], float] = time.time, port: int = 0, token: str = "",
                 min_s: float = 3.0, grace_s: float = 15.0, stale_s: float = 90.0, churn_s: float = 10.0,
                 idle_s: Optional[Callable[[], float]] = None, idle_after_s: float = 180.0,
                 idle_audible_max_s: float = 4 * 3600.0, idle_tab_s: float = 6 * 3600.0, bg_min_s: float = 10.0,
                 scrub: Optional[Callable[[str], str]] = None, listen: bool = False):
        from src.daemon.devices.pagekind import Classifier   # lazy: senses must not import the daemon at load time
        self.cls = classifier if classifier is not None else Classifier()
        self.ledger = ledger
        self.clock = clock
        self.port = int(port)
        self.token = token
        self.min_s, self.grace_s, self.stale_s, self.churn_s = float(min_s), float(grace_s), float(stale_s), float(churn_s)
        self.idle_s, self.idle_after_s = idle_s, float(idle_after_s)
        # A video or a lecture with sound is not "away": the cutoff for idle input is lifted while the tab in
        # front is audible, up to this long (a film left playing overnight is still not an evening of watching).
        self.idle_audible_max_s = float(idle_audible_max_s)
        self.bg_min_s = float(bg_min_s)                  # sound from a background tab shorter than this is not a listen
        self.idle_tab_s = float(idle_tab_s)              # a tab nobody has had in front for this long is "left alone"
        self.scrub = scrub
        self.listen = bool(listen)
        self.paused = False
        self.resume_at: Optional[float] = None           # a timed pause ("don't record for an hour") ends here
        self.dropped: Dict[str, int] = {"private": 0, "sensitive": 0, "scheme": 0, "ignored": 0}
        self.tabs_n = 0
        self.stats = {"reports": 0, "episodes": 0, "churn": 0, "rejected": 0, "background": 0}
        self._bg: Dict[str, Dict[str, Any]] = {}         # sites making sound in a tab that is not in front
        self._lock = threading.RLock()
        self._pending: deque = deque(maxlen=64)
        self._cur: Optional[Dict[str, Any]] = None       # the open episode
        self._lost: Optional[float] = None               # when the active tab was lost, if it was
        self._last_report = 0.0
        self._born: Dict[Any, float] = {}                # tab id -> first seen (ids only, no pages)
        self._last_active: Dict[Any, float] = {}         # tab id -> when it was last in front (ids and times only)
        self._since = 0.0                                # when the first report arrived: "left alone" is measured from here
        self._first = True
        self._server: Optional[ThreadingHTTPServer] = None
        self._last_rollup = 0.0
        super().__init__(interval=interval, enabled=enabled)

    # -- what it is looking at ---------------------------------------------------
    front_url = ""
    page_text = False                    # opt-in: the visible text of the page in front (the "page_text" setting)
    _snap = None                         # (when, snapshot), in memory only

    @property
    def now_site(self) -> str:
        c = self._cur
        return c["site"] if c else ""

    def current(self) -> Optional[Dict[str, Any]]:
        c = self._cur
        return dict(c) if c else None

    def teach_current(self, category: str) -> Optional[str]:
        """"That's work": the site in front is `category`, from now on and for pages like it."""
        c = self._cur
        if not c or not self.cls.teach(c["host"], category, c.get("title", "")):
            return None
        c["category"], c["source"] = category, "user"
        return c["site"]

    # -- receiving ----------------------------------------------------------------
    def submit(self, report: Dict[str, Any]) -> bool:
        """A report from the extension: {"focused": bool, "tabs": [{id, url, title, active, audible, incognito}]}."""
        if self.paused or not isinstance(report, dict) or not isinstance(report.get("tabs"), list):
            self.stats["rejected"] += 1
            return False
        with self._lock:
            self._pending.append((self.clock(), report))
        return True

    # -- cleaning -------------------------------------------------------------------
    # -- the page in front, by its structure (HTML), on request only ------------------------
    # The extension reads nothing until ASH asks: then only the NAMES of the links, buttons and fields on the tab in front (never text, values, passwords or cookies), so
    # "click Sign in" or "type cats in the search box" can use the page itself instead of OCR. Sensitive hosts are dropped here, whatever the extension sent.
    def _page_init(self):
        if not hasattr(self, "_page_cv"):
            self._page_cv = threading.Condition()
            self._page_cmd: Optional[Dict[str, Any]] = None
            self._page_res: Optional[Dict[str, Any]] = None
            self._page_seen = 0.0

    def page_connected(self) -> bool:
        self._page_init()
        return self.clock() - self._page_seen <= 40.0

    def wait_page_command(self, timeout: float) -> Optional[Dict[str, Any]]:
        self._page_init()
        with self._page_cv:
            self._page_seen = self.clock()
            if self._page_cmd is None:
                self._page_cv.wait(timeout)
            c, self._page_cmd = self._page_cmd, None
            self._page_seen = self.clock()
            return c

    def _clean_snapshot(self, rep: Any) -> Optional[Dict[str, Any]]:
        from src.daemon.devices.pagekind import host_of, is_sensitive
        if not self.page_text or self.paused or not isinstance(rep, dict) or not isinstance(rep.get("nodes"), list):
            return None
        host = host_of(str(rep.get("url", "")))
        title = str(rep.get("title", ""))[:200]
        if not host or self.cls.is_ignored(host) or is_sensitive(host, title):
            return None
        nodes = []
        for n in rep["nodes"][:400]:
            if not isinstance(n, dict) or not n.get("text"):
                continue
            text = " ".join(str(n["text"]).split())[:160]
            if self.scrub is not None:
                try:
                    text = self.scrub(text)
                except Exception:
                    continue
            box = n.get("box")
            nodes.append({"role": str(n.get("role", "text"))[:12], "text": text, "region": str(n.get("region", "main"))[:20],
                          "id": str(n.get("id") or "")[:12], "box": box[:4] if isinstance(box, list) else None,
                          "states": [s for s in (n.get("states") or []) if s in ("disabled", "checked", "focused")]})
        view = rep.get("view") if isinstance(rep.get("view"), dict) else {}
        return {"title": title, "nodes": nodes, "view": view}

    def submit_snapshot(self, rep: Any) -> None:
        clean = self._clean_snapshot(rep)
        self._snap = (self.clock(), clean) if clean else None      # a page that may not be read drops the last one too

    def page_snapshot(self, max_age: float = 2.0) -> Optional[Dict[str, Any]]:
        if not self.page_text or self.paused:
            return None
        if self._snap and self.clock() - self._snap[0] <= max_age:
            return self._snap[1]
        r = self.ask_page({"snapshot": True}, timeout=3.0)
        return r if r and r.get("nodes") else None

    def submit_page(self, rep: Dict[str, Any]) -> None:
        from src.daemon.devices.pagekind import host_of, is_sensitive
        self._page_init()
        if self.paused or not isinstance(rep, dict):
            raise ValueError("paused")
        url = str(rep.get("url", ""))
        if "url" in rep and is_sensitive(host_of(url), str(rep.get("title", ""))):
            rep = {"blocked": True}
        elif "nodes" in rep:
            rep = self._clean_snapshot(rep) or {"blocked": True}
        else:
            items = []
            for it in (rep.get("items") or [])[:80]:
                if isinstance(it, dict) and it.get("label"):
                    items.append({"n": int(it.get("n", len(items))), "id": str(it.get("id") or "")[:12], "kind": str(it.get("kind", ""))[:12], "label": re.sub(r"\s+", " ", str(it["label"]))[:60]})
            icons = [{"n": int(i.get("n", 0)), "hint": re.sub(r"\s+", " ", str(i.get("hint", "")))[:40], "w": int(i.get("w", 0)), "h": int(i.get("h", 0))}
                     for i in (rep.get("icons") or [])[:40] if isinstance(i, dict)]
            scrolls = [{"n": int(s.get("n", 0)), "name": re.sub(r"\s+", " ", str(s.get("name", "")))[:40], "below": int(s.get("below", 0))}
                       for s in (rep.get("scrolls") or [])[:12] if isinstance(s, dict)]
            rep = {"items": items, "ok": bool(rep.get("ok", True)), "note": str(rep.get("note", ""))[:80], "icons": icons, "scrolls": scrolls, "host": str(rep.get("host", ""))[:80]}
        with self._page_cv:
            self._page_res = rep
            self._page_cv.notify_all()

    def ask_page(self, cmd: Dict[str, Any], timeout: float = 6.0) -> Optional[Dict[str, Any]]:
        """Send `cmd` ({"outline": true} or {"act": {...}}) to the extension and wait for its answer; None when it is not connected or too slow."""
        self._page_init()
        if not self.page_connected():
            return None
        with self._page_cv:
            self._page_res = None
            self._page_cmd = cmd
            self._page_cv.notify_all()
            t0 = time.time()
            while self._page_res is None and time.time() - t0 < timeout:
                self._page_cv.wait(0.2)
            return self._page_res

    def page_click(self, label: str) -> Optional[bool]:
        """Click the link or button called `label` on the page in front by its structure. True: done. False: not on the page. None: no page access (use the screen)."""
        r = self.ask_page({"outline": True})
        if r is None or r.get("blocked"):
            return None
        want = re.sub(r"[^a-z0-9 ]", "", label.lower()).split()
        for it in r.get("items", []):
            if it["kind"] in ("link", "button") and want and all(w in re.sub(r"[^a-z0-9 ]", "", it["label"].lower()).split() for w in want):
                a = self.ask_page({"act": {"n": it["n"], "id": it.get("id", ""), "do": "click"}})
                return bool(a and a.get("ok"))
        return False

    def page_areas(self) -> Optional[Dict[str, Any]]:
        """The icons with no label of their own and the parts of the page in front that scroll on their own (names, sizes and hints: never page text). None: no page access."""
        r = self.ask_page({"areas": True})
        if r is None or r.get("blocked") or not r.get("ok", True):
            return r
        return r

    def page_scroll(self, n: int, dy: int) -> bool:
        """Scroll area number `n` (from page_areas) by `dy` pixels. Nothing is clicked."""
        r = self.ask_page({"scroll": {"n": int(n), "dy": int(dy)}})
        return bool(r and r.get("ok"))

    def page_type(self, field: str, text: str) -> Optional[bool]:
        """Type `text` into the field called `field` (a label, placeholder or name; never a password field)."""
        r = self.ask_page({"outline": True})
        if r is None or r.get("blocked"):
            return None
        want = re.sub(r"[^a-z0-9 ]", "", field.lower()).split()
        for it in r.get("items", []):
            if it["kind"] == "field" and want and all(w in re.sub(r"[^a-z0-9 ]", "", it["label"].lower()).split() for w in want):
                a = self.ask_page({"act": {"n": it["n"], "id": it.get("id", ""), "do": "type", "text": str(text)[:300]}})
                return bool(a and a.get("ok"))
        return False

    # -- "switch to the Gemini tab" ----------------------------------------------------
    def find_tab(self, words: str) -> Optional[Dict[str, Any]]:
        """The open tab whose title or site holds all of `words` (private and sensitive tabs were never kept, so they are never found)."""
        want = [w for w in re.findall(r"[a-z0-9]+", (words or "").lower()) if w not in ("the", "my", "a", "tab", "page", "s")]
        if not want:
            return None
        for t in list(getattr(self, "open_tabs", []) or []):
            hay = (str(t.get("title", "")) + " " + str(t.get("site", ""))).lower()
            if all(w in hay for w in want):
                return t
        return None

    def request_activate(self, tab_id: Any) -> None:
        """Asked to bring a tab to the front: handed to the extension in the reply to its next report (it reports when the browser gets focus)."""
        self._command = {"activate": tab_id, "at": self.clock()}

    def take_command(self) -> Optional[Dict[str, Any]]:
        c = getattr(self, "_command", None)
        self._command = None
        if c and self.clock() - c["at"] <= 30.0:
            return {"activate": c["activate"]}
        return None

    def sanitize(self, tab: Any) -> Optional[Dict[str, Any]]:
        from src.daemon.devices.pagekind import host_of, is_sensitive, site_of
        if not isinstance(tab, dict):
            return None
        if tab.get("incognito"):
            self.dropped["private"] += 1
            return None
        url = str(tab.get("url") or "")
        if not re.match(r"^https?://", url, re.I):
            self.dropped["scheme"] += 1
            return None
        host = host_of(url)
        if self.cls.is_ignored(host):                    # "never track youtube": not even counted by site
            self.dropped["ignored"] += 1
            return None
        raw_title = str(tab.get("title") or "")
        if is_sensitive(host, raw_title):
            self.dropped["sensitive"] += 1
            return None
        title = tidy_title(raw_title)
        if self.scrub is not None:
            try:
                title = self.scrub(title)
            except Exception:
                title = ""
        cat, src = self.cls.classify(host, title)
        return {"id": tab.get("id"), "host": host, "site": site_of(host), "title": title, "category": cat,
                "source": src, "active": bool(tab.get("active")), "audible": bool(tab.get("audible"))}

    # -- the loop ------------------------------------------------------------------------
    def read(self) -> List[SensorEvent]:
        if self.listen and self._server is None:
            self.start_listener()
        now = self.clock()
        with self._lock:
            pending = list(self._pending)
            self._pending.clear()
        events: List[SensorEvent] = []
        for ts, rep in pending:
            try:
                events += self._ingest(ts, rep)
            except Exception:
                logger.exception("Could not read a tab report")
        events += self._tick(now)
        return events

    def _ingest(self, now: float, rep: Dict[str, Any]) -> List[SensorEvent]:
        self.stats["reports"] += 1
        self._last_report = now
        if not self._since:
            self._since = now
        raw = [t for t in rep["tabs"][:300] if isinstance(t, dict)]
        self.tabs_n = len(raw)
        self._count_churn(now, raw)
        clean = [c for c in (self.sanitize(t) for t in raw) if c]
        self.open_tabs = [{"id": c["id"], "title": c["title"], "site": c["site"]} for c in clean if c.get("id") is not None]   # for "switch to the X tab"
        active_raw = next((t for t in raw if t.get("active")), None)
        audible_front = bool(active_raw and active_raw.get("audible"))
        focused = bool(rep.get("focused", True)) and not self._idle(audible_front)
        cand = None
        if focused and active_raw is not None:
            cand = next((c for c in clean if c["active"]), None)     # None if the active tab was dropped
            if active_raw.get("id") is not None:
                self._last_active[active_raw["id"]] = now            # which tabs get used: ids and times, never pages
        self._last_active = {i: t for i, t in self._last_active.items() if i in self._born}
        self.front_url = str(active_raw.get("url") or "")[:400] if (cand is not None and active_raw is not None) else ""   # in memory only, never stored: for "read the page"
        self._background(now, [] if self._idle_over() else clean, cand)
        out: List[SensorEvent] = []
        if cand is None:
            if self._cur is not None and self._lost is None:
                self._lost = now
                if active_raw is not None and focused:               # a page we must not record: end at once
                    out += self._finish(now, "stopped")
            return out
        self._lost = None
        cur = self._cur
        if cur is not None and cur["site"] == cand["site"]:
            cur["last"] = now
            cur["audible"] = cur["audible"] or cand["audible"]
            cur["title"] = cand["title"]
            if cand["source"] == "user" or cur["category"] == "unknown":
                cur["category"], cur["source"] = cand["category"], cand["source"]
            return out
        out += self._finish(now, "changed" if cur is not None else "started")
        self._cur = {"site": cand["site"], "host": cand["host"], "title": cand["title"], "category": cand["category"],
                     "source": cand["source"], "start": now, "last": now, "audible": cand["audible"]}
        out.append(self._event("changed" if cur is not None else "started", now, None))
        return out

    def _background(self, now: float, clean: List[Dict[str, Any]], front: Optional[Dict[str, Any]]):
        """Sound from a tab that is not in front -- music or a lecture on while working. Kept as its own stretches
        (source "background") so listening time is not lost, and never counted twice with the tab in front."""
        here = {c["site"]: c for c in clean if c["audible"] and not (front is not None and c["site"] == front["site"])}
        for site, c in here.items():
            b = self._bg.get(site)
            if b is None:
                self._bg[site] = {"start": now, "last": now, "category": c["category"]}
            else:
                b["last"], b["category"] = now, c["category"]
        for site in [s for s in self._bg if s not in here]:
            self._close_bg(site, now)

    def drop(self, site: str = "", category: str = "", everything: bool = False):
        """Forget what is in flight. "Never track youtube" and "forget my browsing" deleted the ledger's rows, but the visit
        being timed at that moment (and a tab playing in the background) was written a moment later by the next close."""
        c = self._cur
        if c is not None and (everything or (site and c.get("site") == site) or (category and c.get("category") == category)):
            self._cur = None
        for name in list(self._bg):
            if everything or (site and name == site) or (category and self._bg[name].get("category") == category):
                self._bg.pop(name, None)

    def _close_bg(self, site: str, end: float):
        b = self._bg.pop(site, None)
        if b is None or end - b["start"] < self.bg_min_s or self.ledger is None:
            return
        self.stats["background"] += 1
        self.ledger.record(b["start"], end, site, b["category"], "background", "", True, self.tabs_n)

    def _idle_over(self) -> bool:
        """Idle for longer than a film could plausibly be watched: sound that is still going is left running, not heard."""
        if self.idle_s is None:
            return False
        try:
            return float(self.idle_s()) >= self.idle_audible_max_s
        except Exception:
            return False

    def _idle(self, audible: bool = False) -> bool:
        """No keyboard or mouse for a while. Not while the tab in front is playing sound (a film, a lecture), until
        it has been that long that it is plainly left running."""
        if self.idle_s is None:
            return False
        try:
            idle = float(self.idle_s())
        except Exception:
            return False
        if idle < self.idle_after_s:
            return False
        return not (audible and idle < self.idle_audible_max_s)

    def _count_churn(self, now: float, raw: List[Dict[str, Any]]):
        ids = {t.get("id") for t in raw if t.get("id") is not None}
        if self._first:
            self._born = {i: now - 1e6 for i in ids}                  # what was already open is not new
            self._first = False
            return
        short = 0
        for i in list(self._born):
            if i not in ids:
                if now - self._born.pop(i) < self.churn_s:
                    short += 1
        for i in ids:
            self._born.setdefault(i, now)
        if short:
            self.stats["churn"] += short
            if self.ledger is not None:
                self.ledger.churn(short, now)

    def _tick(self, now: float) -> List[SensorEvent]:
        out: List[SensorEvent] = []
        if self.paused and self.resume_at is not None and now >= self.resume_at:
            self.resume()                                # a timed pause has run out
        if self._bg and now - self._last_report >= self.stale_s:
            for site in list(self._bg):                  # the extension went quiet: the sound stopped when it last spoke
                self._close_bg(site, self._last_report)
        c = self._cur
        if c is not None:
            if self._lost is not None and now - self._lost >= self.grace_s:
                out += self._finish(self._lost, "stopped")
            elif now - self._last_report >= self.stale_s:
                out += self._finish(self._last_report, "stopped")
        if self.ledger is not None and now - self._last_rollup >= 6 * 3600:
            self._last_rollup = now
            try:
                self.ledger.rollup(now)
            except Exception:
                logger.exception("Ledger rollup failed")
        return out

    def _finish(self, end: float, how: str) -> List[SensorEvent]:
        c, self._cur = self._cur, None
        if c is None:
            return []
        secs = max(0.0, end - c["start"])
        done = {"site": c["site"], "category": c["category"], "secs": secs, "how": how}
        # A glance shorter than min_s is simply not a visit. (It used to also be counted as churn, which counted a
        # tab opened, glanced at and closed twice, and counted quick switches between tabs that were never closed.
        # Churn is only a tab that came and went: _count_churn.)
        if secs >= self.min_s:
            self.stats["episodes"] += 1
            if self.ledger is not None:
                self.ledger.record(c["start"], end, c["site"], c["category"], c["source"], c.get("title", ""),
                                   c.get("audible", False), self.tabs_n)
        if how == "stopped":
            return [self._event("stopped", end, done)]
        self._finished = done                            # picked up by the event that follows
        return []

    def _event(self, what: str, now: float, done: Optional[Dict[str, Any]]) -> SensorEvent:
        done = done or getattr(self, "_finished", None)
        self._finished = None
        meta: Dict[str, Any] = {"event": what, "tabs": self.tabs_n}
        c = self._cur
        if c is not None:
            meta.update(site=c["site"], category=c["category"], how=c["source"], audible=bool(c["audible"]))
        if done is not None:
            meta.update(finished_site=done["site"], finished_category=done["category"], finished_s=int(done["secs"]))
        text = (f"browsing {c['site']} ({c['category']})" if c is not None else "left the browser")
        return SensorEvent(source=self.name, modality=Modality.TEXT, text=text, salience=0.05, ts=now,
                           persistable=False, meta=meta)

    # -- control ---------------------------------------------------------------------
    def pause(self, seconds: Optional[float] = None):
        """Stop watching. Anything in progress is closed; nothing more is read until resume(), or until `seconds`
        have passed ("don't record the next hour")."""
        now = self.clock()
        with self._lock:
            self.paused = True
            self.resume_at = (now + float(seconds)) if seconds else None
            self._pending.clear()
        self._finish(now, "stopped")
        for site in list(self._bg):
            self._close_bg(site, now)
        self._lost = None

    def resume(self):
        self.paused = False
        self.resume_at = None

    def tab_report(self, now: Optional[float] = None) -> Dict[str, Any]:
        """How many tabs are open and how many nobody has touched. Counts only. A tab that was already open when ASH
        started counts as left alone only once ASH has watched for that long."""
        now = self.clock() if now is None else now
        watched = (now - self._since) if self._since else 0.0
        untouched = 0
        if watched >= self.idle_tab_s:
            for i, born in self._born.items():
                last = max(self._last_active.get(i, 0.0), born if born > self._since else 0.0, self._since)
                if now - last >= self.idle_tab_s:
                    untouched += 1
        return {"open": self.tabs_n, "untouched": untouched, "watched_s": watched, "threshold_s": self.idle_tab_s}

    def status(self) -> Dict[str, Any]:
        return {"paused": self.paused, "resume_at": self.resume_at, "listening": self._server is not None, "port": self.port,
                "site": self.now_site, "tabs": self.tabs_n, "dropped": dict(self.dropped), **self.stats}

    # -- the loopback listener ----------------------------------------------------------
    def start_listener(self) -> bool:
        if self._server is not None or not self.token:
            return self._server is not None
        sensor = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):          # silence
                pass

            def _origin_ok(self) -> bool:
                o = self.headers.get("Origin", "")
                return (not o) or o.startswith(_EXT_ORIGINS)

            def _cors(self):
                o = self.headers.get("Origin", "")
                if o.startswith(_EXT_ORIGINS):
                    self.send_header("Access-Control-Allow-Origin", o)
                    self.send_header("Vary", "Origin")

            def do_OPTIONS(self):
                if not self._origin_ok():
                    self.send_response(403)
                    self.end_headers()
                    return
                self.send_response(204)
                self._cors()
                self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "content-type, x-ash-token")
                self.end_headers()

            def do_POST(self):
                try:
                    n = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    n = -1
                body = b""
                if 0 < n <= MAX_BODY:
                    body = self.rfile.read(n)             # read what was sent before answering, or the client sees a reset
                ok = (self.path in ("/tabs", "/cmd", "/page", "/snapshot") and self._origin_ok()
                      and hmac.compare_digest(self.headers.get("X-ASH-Token", "").encode("utf-8", "replace"),
                                              str(sensor.token).encode("utf-8", "replace")))
                if not ok:
                    sensor.stats["rejected"] += 1
                    self.send_response(403)
                    self.send_header("Connection", "close")
                    self.end_headers()
                    return
                if self.path == "/cmd":                   # the extension waits here (long poll) for something ASH wants done on the page in front
                    cmd = sensor.wait_page_command(20.0)
                    if cmd is None:
                        self.send_response(204)
                    else:
                        out = json.dumps(cmd).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(out)))
                    self._cors()
                    self.end_headers()
                    if cmd is not None:
                        self.wfile.write(out)
                    return
                if self.path in ("/page", "/snapshot"):
                    try:
                        take = sensor.submit_page if self.path == "/page" else sensor.submit_snapshot
                        take(json.loads(body.decode("utf-8")))
                        self.send_response(204)
                    except Exception:
                        self.send_response(400)
                    self._cors()
                    self.end_headers()
                    return
                try:
                    if not body:
                        raise ValueError("size")
                    sensor.submit(json.loads(body.decode("utf-8")))
                    cmd = sensor.take_command()
                    if cmd:                               # the one thing the extension may be asked: bring a tab ASH was asked for to the front
                        out = json.dumps(cmd).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(out)))
                        self._cors()
                        self.end_headers()
                        self.wfile.write(out)
                        return
                    self.send_response(204)
                except Exception:
                    sensor.stats["rejected"] += 1
                    self.send_response(400)
                self._cors()
                self.end_headers()

        try:
            self._server = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        except OSError as e:
            logger.warning("Browser tab listener could not start on port %s: %s", self.port, e)
            self._server = None
            return False
        self.port = self._server.server_address[1]
        threading.Thread(target=self._server.serve_forever, name="ash-tabs", daemon=True).start()
        return True

    def stop_listener(self):
        srv, self._server = self._server, None
        if srv is not None:
            try:
                srv.shutdown()
                srv.server_close()
            except Exception:
                pass
