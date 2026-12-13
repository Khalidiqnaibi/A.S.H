"""
src/daemon/agenda/jobs.py

Work that waits on the network runs beside ASH, not inside it.

28 Nov: "Can this PC run GTA 6?" and "from Google, learn how to ..." did their lookups on the thread that listens: up to three requests for a game, up to five concepts x three providers x
6 s for a lesson -- ASH heard nothing while they ran, and the person said "Nevermind" to a machine that was simply busy. A job is started, acknowledged at once in a few words
("Checking Steam..."), runs on its own thread, and is spoken when it finishes. "What are you doing?" lists the jobs, "stop that" drops one (its result is then not said).
A job that raises says so in one line; one that takes longer than its limit says it is still working, once.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger("ash.daemon.agenda.jobs")

_STATUS = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:what\s+are\s+you\s+(?:doing|working\s+on|looking\s+up|checking)(?:\s+right\s+now)?|are\s+you\s+(?:still\s+)?(?:working|looking|checking|busy)(?:\s+on\s+(?:it|that))?|"
                     r"how'?s\s+(?:that|it)\s+(?:going|coming)|any\s+(?:luck|news)(?:\s+on\s+(?:that|it))?)\W*$", re.I)
_STOP = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:stop|cancel|drop|forget)\s+(?:that|it|the\s+(?:lookup|search|check|job))(?:\s+one)?\W*$", re.I)


def asks_status(text: str) -> bool:
    return bool(_STATUS.match((text or "").strip()))


def asks_stop(text: str) -> bool:
    return bool(_STOP.match((text or "").strip()))


@dataclass
class Job:
    id: int
    label: str
    started: float
    state: str = "running"            # running | done | failed | cancelled
    result: Any = None
    cancel: threading.Event = field(default_factory=threading.Event)


class Jobs:
    def __init__(self, say: Callable[[str], None], clock: Callable[[], float] = time.time, sync: bool = False, slow_s: float = 20.0):
        self.say = say
        self.clock = clock
        self.sync = sync                   # tests: run in the caller's thread
        self.slow_s = slow_s
        self.items: List[Job] = []
        self._n = 0
        self._lock = threading.Lock()

    def start(self, label: str, work: Callable[[], Any], done: Callable[[Any], str], ack: str = "", after: Optional[Callable[[Any], None]] = None) -> str:
        """Runs `work()` beside the caller; `done(result)` is said when it ends. Returns the line to say now (the acknowledgement)."""
        with self._lock:
            self._n += 1
            job = Job(self._n, label, self.clock())
            self.items.append(job)
            self.items = self.items[-20:]

        started_wall = time.time()
        slow_timer = None

        def still():
            # The limit (slow_s) was kept and never used: a lookup that took a minute was silent the whole time after its acknowledgement.
            if job.state == "running" and not job.cancel.is_set():
                try:
                    self.say(f"Still working on {label} -- I'll tell you when I have it. Say \u201cstop that\u201d to drop it.")
                except Exception:
                    logger.exception("Could not say a job is still running")

        def run():
            try:
                job.result = work()
                job.state = "done" if not job.cancel.is_set() else "cancelled"
                text = done(job.result) if job.state == "done" else ""
            except Exception as e:                                       # a job that raises ends with one honest line
                logger.exception("Job %r failed", label)
                job.state = "failed"
                text = f"I couldn't finish {label}: {type(e).__name__}."
            if slow_timer is not None:
                slow_timer.cancel()
            if text and not job.cancel.is_set():
                if not self.sync and job.state == "done":
                    # 29 Nov: a quick job (reading a folder: 10 ms) said its result BEFORE "Reading it -- I'll tell you what I kept." was spoken. The acknowledgement comes first.
                    rest = 0.4 - (time.time() - started_wall)
                    if rest > 0:
                        time.sleep(rest)
                try:
                    self.say(text)
                except Exception:
                    logger.exception("Could not say a job's result")
            if after is not None and job.state == "done" and not job.cancel.is_set():
                try:
                    after(job.result)                       # what comes next once the result is said (the knowing gate re-asks the question)
                except Exception:
                    logger.exception("A job's follow-up failed")

        if self.sync:
            run()
            return ""
        if self.slow_s and self.slow_s > 0:
            slow_timer = threading.Timer(self.slow_s, still)
            slow_timer.daemon = True
            slow_timer.start()
        threading.Thread(target=run, daemon=True, name=f"ash-job-{job.id}").start()
        return ack or f"Working on {label} -- I'll tell you when I have it."

    def active(self) -> List[Job]:
        return [j for j in self.items if j.state == "running"]

    def status(self) -> str:
        a = self.active()
        if not a:
            return "Nothing running right now."
        now = self.clock()
        return "; ".join(f"{j.label} ({int(now - j.started)} s)" for j in a) + "."

    def stop(self) -> str:
        a = self.active()
        if not a:
            return ""
        a[-1].cancel.set()
        a[-1].state = "cancelled"
        return f"Okay, dropped {a[-1].label}."
