"""
src/daemon/recommender/store.py

What was kept, what was turned down. One JSON line per answer, in the state folder. A title turned down is not offered again for that kind; one kept is what the plan store's "accepted" is for plans.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger("ash.daemon.recommender.store")


class FeedbackStore:
    def __init__(self, path: Optional[str] = None, clock: Callable[[], float] = time.time):
        self.path, self.clock = path, clock
        self.rows: List[Dict[str, Any]] = []
        if path and os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as fh:
                    for ln in fh:
                        try:
                            self.rows.append(json.loads(ln))
                        except ValueError:
                            continue
            except OSError:
                logger.debug("recommender feedback not read", exc_info=True)

    def record(self, kind: str, title: str, verdict: str) -> None:
        row = {"t": round(self.clock(), 1), "kind": kind, "title": title, "verdict": verdict}      # verdict: kept | turned_down
        self.rows.append(row)
        if not self.path:
            return
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)) or ".", exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError:
            logger.debug("could not write recommender feedback", exc_info=True)

    def turned_down(self, kind: str) -> List[str]:
        gone = {r["title"] for r in self.rows if r.get("kind") == kind and r.get("verdict") == "turned_down"}
        back = {r["title"] for r in self.rows if r.get("kind") == kind and r.get("verdict") == "kept"}
        return sorted(gone - back)

    def kept(self, kind: str) -> List[str]:
        return [r["title"] for r in self.rows if r.get("kind") == kind and r.get("verdict") == "kept"]
