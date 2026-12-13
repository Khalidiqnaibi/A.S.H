"""
src/daemon/memory/forgetspan.py

"Forget the last 10 minutes" / "forget the past hour": everything ASH kept from that span, removed from every store that keeps times -- the journal of what it
sensed and heard, the log of what it said, notes, claims, lessons, memory episodes, projects' notes, triggers -- and the conversation it holds in memory. It was
read as "forget a subject called 'last 10 minutes'" and found nothing (6 Dec). The person is told what will go and asked first; this cannot be undone.

    parse(text) -> seconds | None
    count(rt, since) -> {store: n}           what would go
    wipe(rt, since) -> {store: n}            what went
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime
from typing import Any, Dict

logger = logging.getLogger(__name__)

_SPAN = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:please\s+)?(?:forget|delete|erase|wipe|remove)\s+(?:everything\s+(?:from|in)\s+|what\s+(?:happened|i\s+said)\s+in\s+)?"
                   r"(?:the\s+)?(?:last|past|previous)\s+(?:(?P<n>\d{1,3}|a|an|one|two|three|five|ten|fifteen|twenty|thirty)\s+)?(?P<u>minutes?|mins?|hours?|hrs?)\W*$", re.I)
_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "five": 5, "ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30}


def parse(text: str) -> float | None:
    m = _SPAN.match((text or "").strip())
    if not m:
        return None
    n = m.group("n")
    n = 1 if n is None else (_WORDS.get(n.lower()) or int(n))
    return float(n) * (3600.0 if m.group("u").lower().startswith("h") else 60.0)


def _jsonl_since(path: str, key: str, since: float, write: bool) -> int:
    if not path or not os.path.exists(path):
        return 0
    keep, gone = [], 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except ValueError:
                keep.append(line)
                continue
            if float(rec.get(key, 0) or 0) >= since:
                gone += 1
            else:
                keep.append(line)
    if write and gone:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.writelines(keep)
        os.replace(tmp, path)
    return gone


def _run(rt: Any, since: float, write: bool) -> Dict[str, int]:
    out: Dict[str, int] = {}
    day = datetime.fromtimestamp(since).strftime("%Y-%m-%d")
    j = getattr(rt, "journal", None)
    try:
        if j is not None:
            if write:
                j.flush()
            out["things heard and seen"] = _jsonl_since(os.path.join(j.dir, f"{day}.jsonl"), "ts", since, write)
    except Exception:
        logger.exception("forgetting the journal span failed")
    rm = getattr(rt, "remarks", None)
    try:
        if rm is not None and getattr(rm, "dir", None):
            out["things I said"] = _jsonl_since(os.path.join(rm.dir, f"{day}.jsonl"), "t", since, write)
    except Exception:
        logger.exception("forgetting the remarks span failed")
    nt = getattr(rt, "notes", None)
    if nt is not None:
        gone = [n for n in nt.items if float(n.at or 0) >= since]
        out["notes"] = len(gone)
        if write and gone:
            nt.items = [n for n in nt.items if n not in gone]
            nt.save()
    for label, getter in (("claims", "_claims"), ("lessons", "_learn_store")):
        try:
            st = getattr(rt, getter)()
            ks = [k for k, v in list(st.items.items()) if float((v or {}).get("at", 0) or 0) >= since]
            out[label] = len(ks)
            if write and ks:
                for k in ks:
                    del st.items[k]
                st.save()
        except Exception:
            pass
    try:
        store = rt.ash.episodic_memory.store
        ids = [k for k, ep in list(store.episodes.items()) if float(getattr(ep, "timestamp", 0) or 0) >= since]
        out["memories"] = len(ids)
        if write and ids:
            with store.lock:
                for k in ids:
                    store.episodes.pop(k, None)
                store._save_all()
    except Exception:
        pass
    pj = getattr(rt, "projects", None)
    if pj is not None:
        n = 0
        for p in pj.items.values():
            for kind in ("todo", "note", "video"):
                keep = [x for x in p.get(kind, []) if float(x.get("at", 0) or 0) < since]
                n += len(p.get(kind, [])) - len(keep)
                if write:
                    p[kind] = keep
        out["project notes"] = n
        if write and n:
            pj.save()
    tg = getattr(rt, "_trig", None)
    if tg is not None:
        gone = [t for t in tg.items if float(t.get("at", 0) or 0) >= since]
        out["things to watch for"] = len(gone)
        if write and gone:
            tg.items = [t for t in tg.items if t not in gone]
            tg.save()
    if write:
        for attr in ("_recent_user", "_said_log"):
            try:
                getattr(rt, attr).clear()
            except Exception:
                pass
        ts = getattr(rt, "_tstack", None)
        if ts is not None:
            ts.items = [i for i in ts.items if float(i.get("at", 0)) < since]
        rt._corrections = [c for c in (getattr(rt, "_corrections", None) or []) if float(c.get("t", 0)) < since]
        for attr in ("_last_out", "_last_correction", "_project_said", "_last_cmd"):
            if hasattr(rt, attr):
                setattr(rt, attr, None if attr != "_last_out" else "")
    return {k: v for k, v in out.items() if v}


def count(rt: Any, since: float) -> Dict[str, int]:
    return _run(rt, since, write=False)


def wipe(rt: Any, since: float) -> Dict[str, int]:
    return _run(rt, since, write=True)


_ONE = {"things heard and seen": "thing heard or seen", "things I said": "thing I said", "notes": "note", "claims": "claim", "lessons": "lesson", "memories": "memory",
        "project notes": "project note", "things to watch for": "thing to watch for"}


def say_counts(c: Dict[str, int]) -> str:
    return ", ".join(f"{n} {_ONE.get(k, k) if n == 1 else k}" for k, n in c.items()) if c else "nothing"
