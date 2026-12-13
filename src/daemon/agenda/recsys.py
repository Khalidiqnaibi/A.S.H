"""
src/daemon/agenda/recsys.py

JARVIS items 1-5 (documentation/ideas-2026-12-01c.md): ONE recommender, many kinds. Every candidate comes from a source (music, videos, learning, a break, files, builds), carries its reason, and is scored the
same way:

    score = taste fit + context (hour, activity, how long you have sat) + novelty - recently offered - "less like this"

Two are offered, never ten. Each can be asked "why" ("because you liked X, and it is 11 pm", honest about how little it has seen), and "less like this" lowers its kind and its key and writes the dislike
into taste.py (so it shows in the Learned pane and can be forgotten there). Nothing is fetched: candidates come from what ASH already holds -- taste.py, the learned lessons and the quiz, maker.py's
profile, the minutes you have sat. Taking one is done by the caller (a yes), through the same executors as any request.

    Ctx(hour, activity, sitting_min, recent_files)
    Recommender(clock, path).pick(sources_output, ctx, n=2, kinds=None)  -> [Candidate]
    music_source(taste, ctx) / learning_source(store) / video_source(store) / break_source(ctx) / files_source(ctx) / builds_source(maker)
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional

RECENT_S = 6 * 3600.0          # an item offered within this long is not offered again (a "no" lasts a day)
NO_S = 24 * 3600.0
CALM = re.compile(r"instrumental|lofi|lo-fi|ambient|piano|classical|acoustic|jazz|chill|focus|study|sleep|calm", re.I)
LIVELY = re.compile(r"rock|metal|dance|party|workout|rap|hip.?hop|edm|pop|punk", re.I)


@dataclass
class Ctx:
    hour: int = 12
    activity: str = ""            # coding / studying / gaming / leisure / ""
    sitting_min: float = 0.0
    recent_files: List[str] = field(default_factory=list)

    @property
    def night(self) -> bool:
        return self.hour >= 22 or self.hour < 5

    @property
    def working(self) -> bool:
        return self.activity in ("coding", "working", "studying", "writing", "reading")


@dataclass
class Candidate:
    kind: str                     # music | video | learn | break | file | build
    title: str
    reason: str
    key: str = ""
    fit: float = 0.5              # how well it matches what the person likes, 0..1
    do: str = ""                  # the thing a yes does: "play:<q>" | "search:<q>" | "open:<path>" | "" (nothing to do, only said)
    score: float = 0.0
    seen: int = 0                 # how many things the taste behind it rests on (for the honest "I have only seen N")

    def line(self) -> str:
        return f"{self.title}, because {self.reason}"


class Recommender:
    def __init__(self, clock: Callable[[], float] = time.time, path: Optional[str] = None):
        self.clock = clock
        self.path = path
        self.offered: Dict[str, float] = {}       # key -> when last offered
        self.no: Dict[str, float] = {}            # key -> when turned down
        self.less_kind: Dict[str, float] = {}     # kind -> penalty built up by "less like this"
        self.last: List[Candidate] = []
        self.stats = {"offered": 0, "taken": 0, "less": 0}
        if path and os.path.exists(path):
            try:
                d = json.load(open(path, encoding="utf-8"))
                self.offered, self.no, self.less_kind = d.get("offered", {}), d.get("no", {}), d.get("less_kind", {})
            except (OSError, ValueError):
                pass

    def save(self) -> None:
        if not self.path:
            return
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            json.dump({"offered": self.offered, "no": self.no, "less_kind": self.less_kind}, open(self.path + ".tmp", "w", encoding="utf-8"))
            os.replace(self.path + ".tmp", self.path)
        except OSError:
            pass

    def score(self, c: Candidate, ctx: Ctx) -> float:
        now = self.clock()
        s = c.fit
        if c.kind == "music":
            blob = c.title + " " + c.reason
            if ctx.working and CALM.search(blob):
                s += 0.25
            if ctx.working and LIVELY.search(blob) and not CALM.search(blob):
                s -= 0.15
            if ctx.night and CALM.search(blob):
                s += 0.15
        if c.kind == "break" and ctx.sitting_min >= 90:
            s += 0.4
        if c.kind == "learn" and ctx.working:
            s += 0.1
        if c.key not in self.offered:
            s += 0.15                                            # novelty
        elif now - self.offered[c.key] < RECENT_S:
            s -= 1.2                                             # recently offered
        if c.key in self.no and now - self.no[c.key] < NO_S:
            s -= 1.0
        s -= min(0.6, self.less_kind.get(c.kind, 0.0))
        return round(s, 3)

    def pick(self, candidates: Iterable[Candidate], ctx: Ctx, n: int = 2, kinds: Optional[Iterable[str]] = None, mark: bool = True) -> List[Candidate]:
        ks = set(kinds) if kinds else None
        pool = [c for c in candidates if (ks is None or c.kind in ks) and c.title]
        for c in pool:
            c.key = c.key or f"{c.kind}:{c.title.lower()}"
            c.score = self.score(c, ctx)
        pool = sorted((c for c in pool if c.score > 0), key=lambda c: -c.score)
        out: List[Candidate] = []
        for c in pool:
            if len(out) >= max(1, min(n, 2)):                    # two offers, never ten
                break
            if any(o.key == c.key for o in out):
                continue
            out.append(c)
        if mark and out:
            now = self.clock()
            for c in out:
                self.offered[c.key] = now
            self.last = list(out)
            self.stats["offered"] += len(out)
            self.save()
        return out

    def less(self, key: str = "", kind: str = "") -> Optional[Candidate]:
        """"Less like this": the last offered (or the one named) is turned down and its kind lowered. Returns the candidate."""
        c = next((x for x in self.last if x.key == key), None) if key else (self.last[0] if self.last else None)
        if c is None:
            return None
        self.no[c.key] = self.clock()
        self.less_kind[c.kind] = self.less_kind.get(c.kind, 0.0) + 0.15
        self.stats["less"] += 1
        self.save()
        return c

    def taken(self, c: Candidate) -> None:
        self.stats["taken"] += 1
        self.less_kind[c.kind] = max(0.0, self.less_kind.get(c.kind, 0.0) - 0.1)
        self.save()

    def why(self) -> str:
        if not self.last:
            return "I haven't suggested anything lately."
        out = []
        for c in self.last:
            honest = f" (I have only seen {c.seen} thing{'s' if c.seen != 1 else ''} you like, so take it lightly)" if 0 < c.seen < 8 else ""
            out.append(f"{c.title}: because {c.reason}{honest}")
        return "; ".join(out) + ". Say “less like this” and I'll stop suggesting that kind."


# ---- sources: each returns candidates from what ASH already holds -------------------------------------------------------------------------------
def music_source(taste, ctx: Ctx, user_key: str = "") -> List[Candidate]:
    if taste is None:
        return []
    try:
        key = user_key or taste.user_key
        rows = taste.items(key, polarity=1, kind="music", limit=12) + taste.items(key, polarity=1, kind="song", limit=6) + taste.items(key, polarity=1, kind="artist", limit=6)
        dislikes = {r["item"].lower() for r in taste.items(key, polarity=-1, limit=30)}
    except Exception:
        return []
    out = []
    for r in rows:
        name = str(r.get("item", ""))
        if not name or name.lower() in dislikes:
            continue
        fit = min(1.0, abs(float(r.get("score", 0.5))))
        why = f"you liked {name}"
        if ctx.working and CALM.search(name):
            why += f", and it suits {ctx.activity or 'working'}"
        elif ctx.night:
            why += ", and it is late"
        out.append(Candidate("music", name, why, f"music:{name.lower()}", fit, f"play:{name}", seen=len(rows)))
    return out


def learning_source(store, limit: int = 2) -> List[Candidate]:
    """What to learn next: the lessons missed in the quiz (most missed first), else the newest lesson with no quiz yet."""
    out = []
    items = getattr(store, "items", {}) or {}
    missed = sorted(((int((v.get("quiz") or {}).get("wrong", 0)) - int((v.get("quiz") or {}).get("right", 0)), n) for n, v in items.items()), reverse=True)
    for miss, name in missed[:limit]:
        if miss > 0:
            out.append(Candidate("learn", f"{name}: read it again, quiz yourself, then a video on it", f"you have missed it in the quiz {int(items[name]['quiz']['wrong'])} time(s)", f"learn:{name}", 0.9, f"learn:{name}", seen=len(items)))
    if not out and items:
        name = max(items, key=lambda n: float(items[n].get("at", 0) or 0))
        if not items[name].get("quiz"):
            out.append(Candidate("learn", f"quiz yourself on {name}", "it is the last thing you learned and you have not been quizzed on it", f"learn:{name}", 0.6, f"learn:{name}", seen=len(items)))
    return out


def video_source(store) -> List[Candidate]:
    from . import recommend
    got = recommend.topic(store, 0.0) if getattr(store, "items", None) else None
    if not got:
        return []
    return [Candidate("video", f"“{recommend.query(got[0])}” on YouTube", got[1], f"video:{got[0].lower()}", 0.7, f"search:{recommend.query(got[0])}", seen=len(store.items))]


def break_source(ctx: Ctx) -> List[Candidate]:
    if ctx.sitting_min < 60:
        return []
    return [Candidate("break", "a five-minute break: stand up, water, look out of the window", f"you have been sitting for {int(ctx.sitting_min)} minutes", "break:now", 0.3)]


def files_source(ctx: Ctx) -> List[Candidate]:
    return [Candidate("file", os.path.basename(p) or p, "you were working in it last", f"file:{p.lower()}", 0.5, f"open:{p}") for p in ctx.recent_files[:3]]


def builds_source(maker) -> List[Candidate]:
    """Builds that fit the parts on hand and the constraints profile (what cannot be bought where you live, the budget): a build that needs a missing part is not offered."""
    if maker is None or not maker.d.get("have"):
        return []
    out = []
    cant = " ".join(maker.d.get("cant", [])).lower()
    for name, needs, missing in maker.builds():
        if missing:
            continue
        out.append(Candidate("build", name, "you have every part for it" + (f", and it needs nothing from the things that don't reach you" if cant else ""), f"build:{name.lower()}", 0.7, "", seen=len(maker.d["have"])))
    return out[:3]


def gather(rt, ctx: Ctx) -> List[Candidate]:
    out: List[Candidate] = []
    try:
        out += music_source(getattr(rt, "taste", None), ctx)
        st = rt._learn_store()
        out += learning_source(st) + video_source(st)
    except Exception:
        pass
    out += break_source(ctx) + files_source(ctx) + builds_source(getattr(rt, "maker", None))
    return out
