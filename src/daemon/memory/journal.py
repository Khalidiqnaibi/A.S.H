"""
src/daemon/memory/journal.py

The raw ambient stream, and how it becomes memory.

An always-on ASH observes something like 5,000-20,000 events a day. Writing
each one into episodic memory would destroy that store's usefulness inside a
week -- retrieval would return "switched to Chrome" forty times for every
query. So ambient perception uses a two-stage memory path that mirrors how
biological consolidation actually works:

    STAGE 1 (continuous)  Every event appends one line to a daily JSONL
                          journal. Cheap, append-only, TTL-bounded, never
                          searched during a live turn.

    STAGE 2 (sleep)       During the maintenance phase, the journal is rolled
                          up: events are bucketed into activity blocks,
                          summarized, and only the summaries are written to
                          episodic memory as durable episodes.

So the day is remembered as "worked in VS Code on the brain package for two
hours, three short breaks, one call at 14:00" rather than as 6,000 window
switches. The raw journal remains available for a week if something needs to
be reconstructed precisely, then it expires.

Rollup is deliberately deterministic -- bucketing and counting, no LLM. It
runs while idle on a machine that may be doing something else, and a
summarizer that costs nothing and never hallucinates is worth more here than
a prettier sentence.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from typing import Any, Dict, Iterable, List, Optional, Tuple

from src.memory.atomic import log_io_failure

logger = logging.getLogger("ash.daemon.memory.journal")

JOURNAL_DIR = os.environ.get("ASH_JOURNAL_DIR", os.path.join(os.getcwd(), "state", "journal"))

# Events closer together than this belong to the same activity block.
BLOCK_GAP_SECONDS = 12 * 60


# Sensor readings that say nothing to a person: the camera's motion score, the screenshot sensor's "screen changed", the machine's
# own numbers. With the camera on they arrived every few seconds (519 in one 55-minute session), so the newest lines of the activity
# block were all "motion in camera view (delta 0.031)" -- and the model talked about "the camera twitching in tiny deltas" in answer
# to questions about code, a 3D printer and the time.
_NOISE = re.compile(r"^\s*(?:motion in camera view\b|screen changed\b|(?:memory|cpu|ram|disk|gpu)\b[^.]{0,24}?\d+(?:\.\d+)?\s*%|"
                    r"power (?:connected|disconnected)\b|battery\b[^.]{0,24}?\d+\s*%)", re.I)
_QUICK_SWITCH = re.compile(r"\(was on [^)]{1,80}? for (\d+)s\)")


class Journal:
    """Append-only daily event log with deterministic rollup."""

    def __init__(self, directory: str = JOURNAL_DIR, flush_every: int = 20):
        self.dir = directory
        os.makedirs(self.dir, exist_ok=True)
        self._lock = threading.Lock()
        self._buffer: List[Dict[str, Any]] = []
        self.flush_every = flush_every
        self.written = 0
        self._last_rollup: Optional[str] = None

    # ------------------------------------------------------------------
    def _path(self, ts: Optional[float] = None) -> str:
        day = datetime.fromtimestamp(ts or time.time()).strftime("%Y-%m-%d")
        return os.path.join(self.dir, f"{day}.jsonl")

    def append(self, event) -> None:
        if not getattr(event, "persistable", True):
            return
        rec = event.as_record()
        with self._lock:
            self._buffer.append(rec)
            self.written += 1
            if len(self._buffer) >= self.flush_every:
                self._flush_locked()

    def flush(self):
        with self._lock:
            self._flush_locked()

    def _flush_locked(self):
        if not self._buffer:
            return
        # Group by day so a buffer spanning midnight lands in both files.
        by_day: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in self._buffer:
            by_day[self._path(r["ts"])].append(r)
        failed: List[Dict[str, Any]] = []
        for path, rows in by_day.items():
            try:
                with open(path, "a", encoding="utf-8") as fh:
                    for r in rows:
                        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            except Exception as e:
                log_io_failure(logger, "the journal", e)
                failed.extend(rows)
        # What could not be written (a full disk) is kept, a little, for the next flush -- not dropped, and not allowed
        # to grow without end.
        self._buffer[:] = failed[-500:]

    # ------------------------------------------------------------------
    def read_day(self, day: Optional[str] = None) -> List[Dict[str, Any]]:
        day = day or datetime.now().strftime("%Y-%m-%d")
        path = os.path.join(self.dir, f"{day}.jsonl")
        if not os.path.exists(path):
            return []
        rows = []
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    continue
        return rows

    def days(self) -> List[str]:
        return sorted(f[:-6] for f in os.listdir(self.dir) if f.endswith(".jsonl"))

    # ------------------------------------------------------------------
    # Rollup
    # ------------------------------------------------------------------
    @staticmethod
    def _blocks(rows: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
        """Split a day into activity blocks separated by quiet gaps."""
        rows = sorted(rows, key=lambda r: r["ts"])
        blocks: List[List[Dict[str, Any]]] = []
        current: List[Dict[str, Any]] = []
        last_ts = None
        for r in rows:
            if last_ts is not None and r["ts"] - last_ts > BLOCK_GAP_SECONDS:
                if current:
                    blocks.append(current)
                current = []
            current.append(r)
            last_ts = r["ts"]
        if current:
            blocks.append(current)
        return blocks

    @staticmethod
    def summarize_block(block: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Deterministic summary of one activity block."""
        start, end = block[0]["ts"], block[-1]["ts"]
        by_source = Counter(r["source"] for r in block)

        # What the user was actually in, and what they had open in it. This
        # comment used to say window titles were the most informative field
        # by a wide margin, directly above code that counted the process name
        # and only looked at the title when the process was missing -- which
        # on Windows it never is. So every rolled-up episode said "mostly in
        # Code.exe" and the file being edited was dropped at exactly the
        # point where ASH forms its memory of the day.
        #
        # Both are kept now: the process, because "mostly in VS Code" is the
        # honest summary of four hours, and the subject, because "on brain.py
        # and system2.py" is the part worth remembering.
        apps = Counter()
        subjects = Counter()
        for r in block:
            meta = r.get("meta") or {}
            proc = meta.get("process")
            if proc:
                apps[proc] += 1
            elif r["source"] == "active_window":
                apps[r["text"][:40]] += 1
            subject = meta.get("subject")
            if subject:
                subjects[subject] += 1

        spoken = [r["text"] for r in block if r["source"] == "microphone"][:12]
        alerts = [r["text"] for r in block if r.get("urgency", 0) >= 0.5][:8]
        peak = max((r.get("salience", 0) for r in block), default=0.0)

        duration = end - start
        parts = [
            f"{datetime.fromtimestamp(start).strftime('%H:%M')}-"
            f"{datetime.fromtimestamp(end).strftime('%H:%M')} "
            f"({duration / 60:.0f} min)"
        ]
        if apps:
            top = ", ".join(f"{a}" for a, _ in apps.most_common(4))
            parts.append(f"mostly in {top}")
        if subjects:
            on = ", ".join(s for s, _ in subjects.most_common(4))
            parts.append(f"on {on}")
        if spoken:
            parts.append(f"heard: {' / '.join(s[:70] for s in spoken[:3])}")
        if alerts:
            parts.append(f"alerts: {'; '.join(alerts[:2])}")

        return {
            "start": start,
            "end": end,
            "duration_min": round(duration / 60, 1),
            "events": len(block),
            "sources": dict(by_source),
            "apps": [a for a, _ in apps.most_common(6)],
            "subjects": [s for s, _ in subjects.most_common(6)],
            "summary": " | ".join(parts),
            # Importance drives whether the episode survives pruning. A block
            # with speech or alerts in it mattered; forty window switches did
            # not.
            "importance": min(0.95, 0.25 + 0.25 * bool(spoken) + 0.3 * bool(alerts)
                              + 0.2 * peak),
        }

    def rollup(self, day: Optional[str] = None, episodic=None,
               min_events: int = 3) -> Dict[str, Any]:
        """Consolidate one day of raw events into episodic memory.

        Idempotent per day: a marker file records that a day has been rolled
        up, so a scheduler that fires twice doesn't duplicate every episode.
        """
        day = day or datetime.now().strftime("%Y-%m-%d")
        marker = os.path.join(self.dir, f".{day}.rolled")
        if os.path.exists(marker):
            return {"day": day, "skipped": "already rolled up"}

        self.flush()
        rows = self.read_day(day)
        if len(rows) < min_events:
            return {"day": day, "skipped": f"only {len(rows)} events"}

        blocks = self._blocks(rows)
        summaries = [self.summarize_block(b) for b in blocks if len(b) >= min_events]

        written = 0
        if episodic is not None:
            for s in summaries:
                try:
                    episodic.add_episode(
                        summary=s["summary"],
                        event_type="ambient_block",
                        related_entities=s["apps"][:4],
                        importance=s["importance"],
                    )
                    written += 1
                except Exception:
                    logger.exception("Failed to write rollup episode")

        if summaries and written == 0:
            # Nothing reached episodic memory (no store, or every write failed): the day is NOT done. The marker said it was, so the
            # day was skipped for good and its raw file swept a week later with nothing kept.
            logger.warning("Journal rollup %s: %d block(s) but none written to episodic memory; will try again", day, len(summaries))
            return {"day": day, "events": len(rows), "blocks": len(summaries), "episodes_written": 0,
                    "skipped": "nothing could be written", "summaries": [s["summary"] for s in summaries]}
        try:
            with open(marker, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"rolled_at": time.time(), "blocks": len(summaries)}))
        except Exception:
            logger.exception("Failed to write rollup marker")

        logger.info("Journal rollup %s: %d events -> %d block(s) -> %d episode(s)",
                    day, len(rows), len(summaries), written)
        return {
            "day": day, "events": len(rows), "blocks": len(summaries),
            "episodes_written": written,
            "summaries": [s["summary"] for s in summaries],
        }

    def rollup_pending(self, episodic=None) -> List[Dict[str, Any]]:
        """Roll up every complete day that hasn't been done yet. Today is
        skipped -- it isn't over."""
        today = datetime.now().strftime("%Y-%m-%d")
        out = []
        for day in self.days():
            if day >= today:
                continue
            r = self.rollup(day, episodic=episodic)
            if not r.get("skipped"):
                out.append(r)
        return out

    # ------------------------------------------------------------------
    def recent(self, seconds: float = 3600, limit: int = 50) -> List[Dict[str, Any]]:
        """Raw events from the last N seconds. Used to give a response
        conversational context about what just happened."""
        self.flush()
        now = time.time()
        cutoff = now - seconds
        # The window can reach back past midnight: at 00:10 the last half hour
        # is mostly yesterday's file, and reading only today's left ASH with
        # no idea what had just been going on.
        today_d = datetime.fromtimestamp(now).date()
        back = min((today_d - datetime.fromtimestamp(cutoff).date()).days, 3)
        days = [(today_d - timedelta(days=i)).strftime("%Y-%m-%d") for i in range(back, -1, -1)]
        rows = [r for d in sorted(days) for r in self.read_day(d) if r["ts"] >= cutoff]
        return rows[-limit:]

    def context_block(self, seconds: float = 1800, limit: int = 12, skip_sources=()) -> str:
        """Compact text of what has been going on, for the LLM prompt."""
        rows = self.recent(seconds, limit * 40)          # wide enough that the noise below cannot crowd out what happened
        lines = []
        for r in rows:
            if r["source"] in skip_sources:
                continue          # (the prompt skips what the user said: it is already in "Recent conversation")
            text = str(r["text"])
            if _NOISE.search(text):
                continue          # a sensor reading, not something that happened
            m = _QUICK_SWITCH.search(text)
            if m and int(m.group(1)) < 20:
                continue          # "switched to Claude (was on Stremio for 3s)": flicking between windows says nothing, and filled the prompt
            when = datetime.fromtimestamp(r["ts"]).strftime("%H:%M")
            lines.append(f"{when} [{r['source']}] {text[:120]}")
        return "\n".join(lines[-limit:])

    def status(self) -> Dict[str, Any]:
        return {
            "dir": self.dir,
            "written": self.written,
            "buffered": len(self._buffer),
            "days": self.days()[-7:],
        }
