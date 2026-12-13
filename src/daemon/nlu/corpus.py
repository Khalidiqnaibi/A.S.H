"""
src/daemon/nlu/corpus.py

The sentences really said to ASH, kept (scrubbed, never a guest's) with how each was answered -- by a rule or by the language model -- so a real instance can replay them later and say what a change
broke. 29 Nov: the toy tests passed and "check my memory" still answered with the CPU numbers; the real lines found it. This keeps the real lines.

    Corpus.add(text, via)            "rule" | "model"; one row per distinct line (the latest way it was answered)
    Corpus.expect(text, label)       "that should have been <feature>": the row now says which feature it must reach
    Corpus.rows()                    [{"text", "via", "n", "expect"}]

State: state/corpus.jsonl, rewritten atomically, capped. `python tests/replay_corpus.py` replays it on a real isolated ASH.
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional

MAX_ROWS = 2000


class Corpus:
    def __init__(self, path: Optional[str] = None, clock: Callable[[], float] = time.time, scrub: Optional[Callable[[str], str]] = None, max_rows: int = MAX_ROWS):
        self.path, self.clock, self.max_rows = path, clock, max_rows
        self.scrub = scrub or (lambda s: s)
        self._lock = threading.Lock()
        self._rows: Dict[str, Dict[str, Any]] = {}
        self._dirty = 0
        if path and os.path.exists(path):
            try:
                for line in open(path, encoding="utf-8"):
                    try:
                        r = json.loads(line)
                        self._rows[str(r["text"]).lower()] = r
                    except (ValueError, KeyError):
                        continue
            except OSError:
                pass

    def add(self, text: str, via: str, act: str = "") -> None:
        t = " ".join(str(self.scrub(text or "")).split())
        if not t or len(t) > 200 or via not in ("rule", "model"):
            return
        with self._lock:
            r = self._rows.get(t.lower())
            if r is None:
                self._rows[t.lower()] = {"text": t, "via": via, "n": 1, "at": round(self.clock(), 1), **({"act": act} if act else {})}
                if len(self._rows) > self.max_rows:
                    oldest = min(self._rows.values(), key=lambda x: x.get("at", 0))
                    self._rows.pop(oldest["text"].lower(), None)
            else:
                r["via"], r["n"], r["at"] = via, int(r.get("n", 1)) + 1, round(self.clock(), 1)
                if act:
                    r["act"] = act                      # what the Reading made of the line (comprehend.py): the evidence for routing by concept
            self._dirty += 1
            if self._dirty >= 5:
                self._save()

    def expect(self, text: str, label: str) -> None:
        t = " ".join(str(text or "").split())
        with self._lock:
            r = self._rows.get(t.lower())
            if r is None:
                r = self._rows[t.lower()] = {"text": t, "via": "model", "n": 1, "at": round(self.clock(), 1)}
            r["expect"] = str(label)[:40]
            self._save()

    def rows(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self._rows.values()]

    def flush(self) -> None:
        with self._lock:
            self._save()

    def _save(self) -> None:
        self._dirty = 0
        if not self.path:
            return
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                for r in self._rows.values():
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            os.replace(tmp, self.path)
        except OSError:
            pass
