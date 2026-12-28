"""
src/daemon/compose/store.py

What the composer learns from. Every request it turned into a plan is kept with what became of it -- accepted, declined, stopped early -- and the plans that were accepted are shown to the planner
next time a similar request comes (by meaning), so what worked once is what it tries first. Requests that needed a capability that does not exist are counted: that is the list of blocks worth writing.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("ash.daemon.compose.store")


def _tokens(s: str) -> set:
    return set(re.findall(r"[a-z0-9']{3,}", (s or "").lower()))


class PlanStore:
    def __init__(self, path: Optional[str] = None, missing_path: Optional[str] = None, clock: Callable[[], float] = time.time):
        self.path, self.missing_path, self.clock = path, missing_path, clock
        self._emb: Dict[str, np.ndarray] = {}

    def _append(self, path: Optional[str], row: Dict[str, Any]) -> None:
        if not path:
            return
        try:
            os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError:
            logger.debug("could not write the plan store", exc_info=True)

    def _read(self, path: Optional[str], last: int = 300) -> List[Dict[str, Any]]:
        if not path or not os.path.exists(path):
            return []
        out: List[Dict[str, Any]] = []
        try:
            with open(path, "r", encoding="utf-8") as fh:
                for ln in fh.readlines()[-last:]:
                    try:
                        out.append(json.loads(ln))
                    except ValueError:
                        continue
        except OSError:
            pass
        return out

    def record(self, request: str, raw: Dict[str, Any], status: str) -> None:
        self._append(self.path, {"t": round(self.clock(), 1), "request": request, "plan": raw, "status": status})

    def mark_last(self, status: str) -> None:
        """The newest accepted plan turned out to be wrong (stopped early, corrected): written as a later row, which wins when the log is read."""
        rows = self._read(self.path, 50)
        for r in reversed(rows):
            if r.get("status") == "accepted":
                self._append(self.path, {"t": round(self.clock(), 1), "request": r["request"], "plan": r["plan"], "status": status})
                return

    def _good(self) -> List[Dict[str, Any]]:
        final: Dict[str, Dict[str, Any]] = {}
        for r in self._read(self.path):
            final[r["request"]] = r                          # a later row for the same request overrides an earlier one
        return [r for r in final.values() if r.get("status") == "accepted" and isinstance(r.get("plan"), dict)]

    def exact(self, request: str) -> Optional[Dict[str, Any]]:
        """The plan that last worked for these very words, or None."""
        want = " ".join((request or "").lower().split()).strip(" .?!")
        return next((r["plan"] for r in reversed(self._good()) if " ".join(r["request"].lower().split()).strip(" .?!") == want), None)

    def similar(self, request: str, embed: Optional[Callable] = None, k: int = 2) -> List[Dict[str, Any]]:
        good = self._good()
        if not good:
            return []
        scored: List[Tuple[float, Dict[str, Any]]] = []
        if embed is not None:
            try:
                need = [r["request"] for r in good if r["request"] not in self._emb] + [request]
                v = np.asarray(embed(need), dtype=np.float32)
                v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
                for t, x in zip(need, v):
                    self._emb[t] = x
                q = self._emb[request]
                scored = [(float(self._emb[r["request"]] @ q), r) for r in good]
                floor = 0.6
            except Exception:
                logger.debug("plan similarity failed", exc_info=True)
                scored = []
        if not scored:
            tq = _tokens(request)
            scored = [(len(tq & _tokens(r["request"])) / max(1, len(tq | _tokens(r["request"]))), r) for r in good]
            floor = 0.4
        scored = [x for x in scored if x[0] >= floor and x[1]["request"] != request]
        scored.sort(key=lambda x: -x[0])
        return [r for _s, r in scored[:k]]

    def note_missing(self, request: str, missing: List[str]) -> None:
        for m in missing[:4]:
            self._append(self.missing_path, {"t": round(self.clock(), 1), "request": request, "missing": str(m)[:120]})

    def missing_line(self, n: int = 3) -> str:
        """What tasks most often needed and I did not have; "" when nothing was noted."""
        top = self.top_missing(n)
        if not top:
            return ""
        return "Things tasks needed that I can't do yet: " + "; ".join(f"{what} ({count} time{'s' if count != 1 else ''})" for what, count in top) + "."

    def top_missing(self, n: int = 5) -> List[Tuple[str, int]]:
        counts: Dict[str, int] = {}
        for r in self._read(self.missing_path, 500):
            k = str(r.get("missing", "")).strip().lower()
            if k:
                counts[k] = counts.get(k, 0) + 1
        return sorted(counts.items(), key=lambda kv: -kv[1])[:n]
