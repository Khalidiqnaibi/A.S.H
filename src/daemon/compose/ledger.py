"""
src/daemon/compose/ledger.py

What ASH observed, and for how long it was looking.

An observation is a row: when, which sensor, what kind (stranger, motion, sound), what to say about it. Beside the rows the ledger keeps WHEN each sensor was on
(coverage), because "nothing happened" is only an answer if something was watching: with no coverage the honest answer is "I wasn't watching".

    record(src, kind, what)       one observation (state/ledger/observations.jsonl, one line each; the last few thousand are kept in memory)
    mark_on(src) / mark_off(src)  the sensor started / stopped being used for a watch
    since(t0) / coverage(src, t0, t1) / watched(t0, t1)
    say(t0, t1, srcs)             the report, from the rows and the coverage and nothing else

No picture and no sound is kept: only the words and the time.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

logger = logging.getLogger("ash.daemon.compose.ledger")

KEEP = 4000
LABELS = {"camera": "the camera", "microphone": "the microphone"}


def _hm(t: float) -> str:
    return time.strftime("%H:%M", time.localtime(t))


def _span(seconds: float) -> str:
    m = max(1, int(round(seconds / 60.0)))
    h, m = divmod(m, 60)
    if h and m:
        return f"{h} hour{'s' if h != 1 else ''} {m} minute{'s' if m != 1 else ''}"
    return f"{h} hour{'s' if h != 1 else ''}" if h else f"{m} minute{'s' if m != 1 else ''}"


class Ledger:
    def __init__(self, path: Optional[str] = None, clock: Callable[[], float] = time.time):
        self.path, self.clock = path, clock
        self._lock = threading.RLock()
        self.rows: List[Dict[str, Any]] = []
        self._cov: Dict[str, List[List[float]]] = {}          # sensor -> [[on, off or 0.0 while still on]]
        self._load()

    # -- disk ---------------------------------------------------------------------------------------------------------------------------------------------------
    def _load(self) -> None:
        if not self.path or not os.path.exists(self.path):
            return
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                lines = fh.readlines()[-20000:]
            for ln in lines:
                try:
                    r = json.loads(ln)
                except ValueError:
                    continue
                k = r.get("k")
                if k == "obs":
                    self.rows.append(r)
                elif k == "on":
                    iv = self._cov.setdefault(str(r.get("src")), [])
                    if not (iv and iv[-1][1] == 0.0):
                        iv.append([float(r["t"]), 0.0])
                elif k == "off":
                    iv = self._cov.get(str(r.get("src")))
                    if iv and iv[-1][1] == 0.0:
                        iv[-1][1] = float(r["t"])
            del self.rows[:-KEEP]
            ended = os.path.getmtime(self.path)
            for iv in self._cov.values():                      # a watch that was on when ASH stopped is not still on
                if iv and iv[-1][1] == 0.0:
                    iv[-1][1] = max(iv[-1][0], ended)
        except OSError:
            logger.debug("could not read the observation ledger", exc_info=True)

    def _write(self, row: Dict[str, Any]) -> None:
        if not self.path:
            return
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)) or ".", exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError:
            logger.debug("could not write the observation ledger", exc_info=True)

    # -- writing --------------------------------------------------------------------------------------------------------------------------------------------------
    def record(self, src: str, kind: str, what: str, conf: float = 1.0, t: Optional[float] = None, **meta: Any) -> Dict[str, Any]:
        t = self.clock() if t is None else float(t)
        row: Dict[str, Any] = {"k": "obs", "t": round(t, 1), "src": src, "kind": kind, "what": what, "conf": conf}
        if meta:
            row["meta"] = meta
        with self._lock:
            self.rows.append(row)
            del self.rows[:-KEEP]
            self._write(row)
        return row

    def mark_on(self, src: str, t: Optional[float] = None) -> None:
        t = self.clock() if t is None else float(t)
        with self._lock:
            iv = self._cov.setdefault(src, [])
            if iv and iv[-1][1] == 0.0:
                return
            iv.append([t, 0.0])
            self._write({"k": "on", "src": src, "t": round(t, 1)})

    def mark_off(self, src: str, t: Optional[float] = None) -> None:
        t = self.clock() if t is None else float(t)
        with self._lock:
            iv = self._cov.get(src)
            if not iv or iv[-1][1] != 0.0:
                return
            iv[-1][1] = t
            self._write({"k": "off", "src": src, "t": round(t, 1)})

    # -- reading --------------------------------------------------------------------------------------------------------------------------------------------------
    def since(self, t0: float, src: Optional[str] = None, kinds: Optional[Sequence[str]] = None, t1: Optional[float] = None) -> List[Dict[str, Any]]:
        with self._lock:
            return [r for r in self.rows if r["t"] >= t0 and (t1 is None or r["t"] <= t1) and (src is None or r["src"] == src) and (kinds is None or r["kind"] in kinds)]

    def coverage(self, src: str, t0: float, t1: float) -> float:
        """The part of [t0, t1] during which `src` was being used for a watch (0..1)."""
        now = self.clock()
        tot = 0.0
        with self._lock:
            for a, b in self._cov.get(src, []):
                lo, hi = max(a, t0), min(b or now, t1)
                if hi > lo:
                    tot += hi - lo
        return min(1.0, tot / max(1e-9, t1 - t0))

    def sources(self) -> List[str]:
        with self._lock:
            return sorted(set(self._cov) | {r["src"] for r in self.rows if r.get("kind") != "action"})

    def watched(self, t0: float, t1: float, src: Optional[str] = None) -> bool:
        return any(self.coverage(s, t0, t1) > 0.0 for s in ([src] if src else list(self._cov)))

    def say(self, t0: float, t1: float, srcs: Sequence[str] = ("camera", "microphone")) -> str:
        """What was observed between t0 and t1, and how much of that time each sensor was on -- so "I recorded nothing" says how hard it was looking."""
        parts: List[str] = []
        for src in srcs:
            label = LABELS.get(src, src)
            cov = self.coverage(src, t0, t1)
            if cov <= 0.0:
                parts.append(f"{label} wasn't on, so I can't tell you anything from it")
                continue
            ev = self.since(t0, src, t1=t1)
            if not ev:
                parts.append(f"{label} was on {int(round(cov * 100))}% of the time and I recorded nothing")
            else:
                items = "; ".join(f"{e['what'].rstrip('.')} at {_hm(e['t'])}" for e in ev[:6])
                parts.append(f"{label}: {items}" + (f" and {len(ev) - 6} more" if len(ev) > 6 else ""))
        if not parts:
            return "I wasn't watching anything in that time."
        body = ". ".join(p[0].upper() + p[1:] for p in parts)
        return f"Between {_hm(t0)} and {_hm(t1)} ({_span(t1 - t0)}): {body}."