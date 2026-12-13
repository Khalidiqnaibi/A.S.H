"""
src/daemon/devices/actledger.py

JARVIS item 14: one action ledger. Everything ASH does that can be reversed is pushed here with what it was, when, and how to take it back; "undo that" pops the newest, and "what did you just do"
reads the same list. It IS the UndoStack the rest of the runtime already pushes to (apps opened, files moved, lessons, notes, a calendar event...), widened with a kind per entry, the entries that
have been undone, and the acts the old call sites did not push (volume keys, switching windows) through `record`.

    ledger.push(label, fn)                    (as UndoStack: the old call sites keep working)
    ledger.record(kind, label, fn)            the same, with the kind (window | volume | file | note | lesson | app | other)
    ledger.recent(n, now)                     [(label, kind, age_s, undone)] newest first
    ledger.describe(n, now)                   one sentence for "what did you just do"
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from ..memory.forget import UndoStack


def _kind_of(label: str) -> str:
    l = (label or "").lower()
    for k, words in (("window", ("switch", "window", "front")), ("volume", ("volume", "louder", "quieter", "mute")),
                     ("file", ("tidy", "moving", "moved", "duplicate", "file", "folder")), ("note", ("note", "event", "reminder", "target")),
                     ("lesson", ("learning", "learned", "how to", "forgetting", "skill")), ("app", ("opening", "closing", "open "))):
        if any(w in l for w in words):
            return k
    return "other"


class ActionLedger(UndoStack):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.entries: List[Dict[str, Any]] = []          # every act, undone or not (the last 100)
        self.on_push: Optional[Callable[[str], None]] = None   # told the kind of every act (what ASH does is an event too: coactivate.py)

    def push(self, label: str, fn: Callable[[], None], now: Optional[float] = None, kind: str = "") -> int:
        now = self.clock() if now is None else now
        uid = super().push(label, fn, now)
        self.entries.append({"uid": uid, "at": now, "label": label, "kind": kind or _kind_of(label), "undone": False})
        del self.entries[:-100]
        if self.on_push is not None:
            try:
                self.on_push(self.entries[-1]["kind"])
            except Exception:
                pass
        return uid

    def record(self, kind: str, label: str, fn: Callable[[], None], now: Optional[float] = None) -> int:
        return self.push(label, fn, now, kind=kind)

    def _mark(self, before: set) -> None:
        live = {s[3] for s in self._steps}
        for e in self.entries:
            if e["uid"] in before and e["uid"] not in live:
                e["undone"] = True

    def undo(self, now: Optional[float] = None) -> str:
        before = {s[3] for s in self._steps}
        out = super().undo(now)
        self._mark(before)
        return out

    def undo_id(self, uid: int, now: Optional[float] = None) -> Optional[str]:
        before = {s[3] for s in self._steps}
        out = super().undo_id(uid, now)
        self._mark(before)
        return out

    def undo_since(self, t: float) -> int:
        before = {s[3] for s in self._steps}
        n = super().undo_since(t)
        self._mark(before)
        return n

    def recent(self, n: int = 5, now: Optional[float] = None) -> List[tuple]:
        now = self.clock() if now is None else now
        return [(e["label"], e["kind"], max(0.0, now - e["at"]), e["undone"]) for e in reversed(self.entries[-n:])]

    def describe(self, n: int = 3, now: Optional[float] = None) -> str:
        rows = self.recent(n, now)
        if not rows:
            return "I haven't done anything I could take back."
        parts = []
        for label, _k, age, undone in rows:
            mins = int(age // 60)
            when = "just now" if mins < 1 else f"{mins} min ago"
            parts.append(f"{label.rstrip('.')} ({when}{', undone' if undone else ''})")
        left = sum(1 for r in rows if not r[3])
        return "Lately I did: " + "; ".join(parts) + (". Say “undo that” to take back the last one." if left else ".")
