"""
src/daemon/learn/study_scheduler.py

One scheduler for learning while the person is away. It decides WHEN (idle, plugged in, machine quiet, nothing playing),
checks PERMISSION (local files and online are two separate switches, both off until turned on), and takes ONE small
chunk at a time in this order: unanswered questions and missing blocks, misunderstood commands, new or changed files,
topics asked for, tidying. It stops as soon as the computer is touched.

Nothing learned here is trusted: every item is "unconfirmed", with its source and date. Text from the web or a file is
only ever stored as text -- never a command, a skill, a rule or a permission. Rule changes wait for a yes.

What this adds is knowledge and examples. It does not retrain the language model.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from src.memory import atomic

from ..agenda import net
from . import learnfolder, learnweb, missdrive

logger = logging.getLogger("ash.study")

IDLE_S = 180.0              # away this long before anything starts
BACK_S = 30.0               # touched within this: the person is back
EVERY_S = 30.0              # at most one chunk this often
TIDY_EVERY_S = 6 * 3600.0
TUNE_EVERY_S = 6 * 3600.0
RETRY_S = 24 * 3600.0       # a topic that gave nothing is left alone this long
CPU_MAX, MEMORY_MAX, GPU_MAX = 30.0, 75.0, 30.0
MAX_FILE_BYTES = 2_000_000
MAX_ITEMS = 500
_SECRET = re.compile(r"(?:passw|secret|token|credential|api[_-]?key|id_rsa|\.env|recovery)", re.I)

_REPORT = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:so\s+)?what\s+(?:did|have)\s+you\s+(?:learn(?:ed|t)?|read|studied|study)"
                     r"(?:\s+(?:today|while\s+i\s+was\s+(?:away|gone)))?\W*$", re.I)
_FORGET = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:please\s+)?forget\s+(?:that|those|it|them)\W*$", re.I)
_KEEP = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:please\s+)?keep\s+(?:that|those|it|them)\W*$", re.I)
_APPLY = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:yes[,\s]+)?(?:apply|approve)\s+(?:those|the)\s+(?:rule\s+)?changes\W*$", re.I)


def parse(text: str) -> Optional[str]:
    t = (text or "").strip()
    for kind, rx in (("report", _REPORT), ("forget", _FORGET), ("keep", _KEEP), ("apply", _APPLY)):
        if rx.match(t):
            return kind
    return None


def plugged_in() -> bool:
    try:
        import psutil
        b = psutil.sensors_battery()
    except Exception:
        return False
    return b is None or bool(b.power_plugged)          # no battery: a desktop


def gpu_percent() -> Optional[float]:
    """The busiest NVIDIA GPU; None when it cannot be read (no nvidia-smi: another make, or none)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=3,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        vals = [float(x) for x in out.stdout.split() if x.strip().isdigit()]
        return max(vals) if vals else None
    except Exception:
        return None


def machine_quiet() -> bool:
    """CPU, memory and GPU are low. An unreadable GPU does not block; unreadable CPU or memory does."""
    try:
        import psutil
        if psutil.virtual_memory().percent > MEMORY_MAX or psutil.cpu_percent(interval=0.5) > CPU_MAX:
            return False
    except Exception:
        return False
    gpu = gpu_percent()
    return gpu is None or gpu <= GPU_MAX


def inside(path: str, root: str) -> bool:
    """`path` really is under `root` (a link that leads out of an allowed folder is not)."""
    try:
        p, r = (os.path.normcase(os.path.realpath(x)) for x in (path, root))
        return os.path.commonpath([p, r]) == r
    except (ValueError, OSError):
        return False


class StudyScheduler:
    def __init__(self, rt, path: Optional[str] = None):
        self.rt = rt
        self.path = path
        self.stop = threading.Event()
        self.busy = False
        self._at = 0.0
        self._lock = threading.RLock()
        self.data: Dict[str, Any] = {"items": [], "files": {}, "tried": {}, "dropped": [], "tidy_at": 0.0, "tune_at": 0.0}
        if path and os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as fh:
                    self.data.update(json.load(fh))
            except (OSError, ValueError):
                logger.warning("could not read the study log", exc_info=True)
        self.shown: List[Dict[str, Any]] = []
        self.shown_at = 0.0

    def save(self) -> None:
        if not self.path:
            return
        with self._lock:
            self.data["items"] = self.data["items"][-MAX_ITEMS:]
            try:
                atomic.write_json(self.path, self.data, indent=1, ensure_ascii=False)
            except Exception:
                logger.warning("could not save the study log", exc_info=True)

    # -- when ------------------------------------------------------------------------------------
    def _media_or_game(self) -> bool:
        rt = self.rt
        g = getattr(rt, "game", None)
        if g is not None and (g.active or g.squeezed):
            return True
        if getattr(rt, "_playing", None):
            return True
        aw = getattr(rt.periphery, "sensors", {}).get("active_window")
        return bool(getattr(aw, "last_fullscreen", False))

    def _present(self) -> bool:
        idle = self.rt._idle_seconds()
        return idle is None or idle < BACK_S           # unknown counts as present

    def _go_on(self) -> bool:
        return not (self.stop.is_set() or self._present() or self.rt.privacy.paused or self._media_or_game())

    def tick(self, now: float, idle_s) -> None:
        if idle_s is None or idle_s < BACK_S:
            self.stop.set()
            if idle_s is not None:
                self._report_back(now)
            return
        if (idle_s < IDLE_S or self.busy or now - self._at < EVERY_S or self.rt.privacy.paused
                or self._media_or_game() or not plugged_in()):
            return
        self._at, self.busy = now, True
        self.stop.clear()
        threading.Thread(target=self._work, name="study", daemon=True).start()

    def _work(self) -> None:
        try:
            if not machine_quiet() or not self._go_on():
                return
            for step in (self._questions, self._commands, self._files, self._topics, self._tidy):
                if not self._go_on() or step():
                    return                              # one chunk, then the machine is looked at again
        except Exception:
            logger.exception("Background study failed")
        finally:
            self.busy = False

    # -- the queue -------------------------------------------------------------------------------
    def _questions(self) -> bool:
        """1. What it could not answer, and the blocks it lacked. Only short topics, never a whole line said to ASH."""
        topics: List[str] = []
        log = getattr(self.rt, "misslog", None)
        if log is not None:
            topics += [n["topic"] for n in missdrive.needs(log) if missdrive.safe_topic(n.get("topic", ""))]
        try:
            top = self.rt._compose_store().top_missing(5)
            for row in top:
                word = str(row[0] if isinstance(row, (tuple, list)) else row).strip()
                if 2 <= len(word) <= 60 and not missdrive._PRIVATE.search(word):
                    topics.append(word)
        except Exception:
            logger.debug("no missing blocks to read", exc_info=True)
        return self._look_up(topics, "question")

    def _commands(self) -> bool:
        """2. Commands it misunderstood: a tuner round. Every change it finds waits for a yes."""
        now = time.time()
        if now - self.data["tune_at"] < TUNE_EVERY_S or self.rt.__dict__.get("_tuning"):
            return False
        from ..runtime import route_tuner
        route_tuner.run(self.rt)
        self.data["tune_at"] = now
        have = {i.get("change") for i in self.data["items"]}
        for c in route_tuner.overlay(self.rt).data["changes"]:
            if c.get("status") == "needs_ok" and c["id"] not in have:
                self._note("rule", f"{c['kind']} {c['route']}: {c.get('why', '')}", "your command log", check=True, change=c["id"])
        self.save()
        return True

    def _files(self) -> bool:
        """3. One new or changed file from an allowed folder. Needs the local-files permission."""
        cfg = self.rt.cfg
        if not cfg.study_local_files:
            return False
        from .learnweb import CODE_FILES
        for folder in list(cfg.study_folders or []):
            root = os.path.realpath(os.path.expanduser(str(folder)))
            if not os.path.isdir(root):
                continue
            for dp, dn, fn in os.walk(root):
                if not self._go_on():
                    return True
                dn[:] = [d for d in dn if not d.startswith((".", "_", "node_modules"))]
                for name in sorted(fn):
                    f = os.path.join(dp, name)
                    if (name.startswith(".") or os.path.splitext(name)[1].lower() not in learnfolder.READABLE or name.lower().endswith(CODE_FILES)
                            or _SECRET.search(os.path.relpath(f, root)) or not inside(f, root)):
                        continue
                    try:
                        st = os.stat(f)
                    except OSError:
                        continue
                    sig = f"{st.st_mtime_ns}:{st.st_size}"
                    if self.data["files"].get(f) == sig:
                        continue
                    if st.st_size <= MAX_FILE_BYTES:
                        self._read_file(f, name)
                    if not self.stop.is_set():
                        self.data["files"][f] = sig
                        self.save()
                    return True
        return False

    def _read_file(self, f: str, name: str) -> None:
        from ..devices.filesearch import _read_text
        from ..nlu import pipeline
        reader = getattr(self.rt, "_folder_reader", _read_text)
        try:
            title, text = learnfolder.readable(reader(f, 20000))
        except Exception:
            logger.debug("could not read %s", f, exc_info=True)
            return
        if len(text) < 40 or not self._go_on() or not self.rt.cfg.study_local_files:
            return
        gist = self.rt.privacy.scrub(" ".join(pipeline.summarize(text).split())[:300] or text[:300])
        self._learn(title or os.path.splitext(name)[0], gist, f, "file")

    def _topics(self) -> bool:
        """4. Topics asked for (learnweb's offline queue)."""
        return self._look_up(list(self.rt._learn_store().queue), "topic")

    def _look_up(self, topics: List[str], kind: str) -> bool:
        rt, st = self.rt, self.rt._learn_store()
        now = time.time()
        for t in dict.fromkeys(topics):
            if (t in self.data["dropped"] or now - self.data["tried"].get(t, 0.0) < RETRY_S
                    or (t in st.items and t not in st.queue)):
                continue
            got, source = learnweb.pack_lookup(t), "my offline knowledge pack"
            if not got:
                if not rt.cfg.study_online:
                    continue                            # no permission: it stays queued
                fetch = rt._learn_fetch()
                if fetch is None or not self._go_on():
                    return False
                try:
                    with net.tagged("background study"):
                        got, source = (fetch(t) or "").strip(), "web search"
                except learnweb.NoConnection:
                    return False
            if not self._go_on() or (source == "web search" and not rt.cfg.study_online):
                return True                             # touched or switched off meanwhile: keep nothing
            self.data["tried"][t] = now
            if got and not learnweb.is_junk(got) and learnweb.relevant(t, got, getattr(rt.cfg, "chooser_embed", None)):
                self._learn(t, got[:300], source, kind)
            self.save()
            return True
        return False

    def _tidy(self) -> bool:
        """5. Merge duplicates and derive links. Merges are only proposed; derived links are marked unconfirmed."""
        now = time.time()
        if now - self.data["tidy_at"] < TIDY_EVERY_S:
            return False
        d = self.rt._discovery()

        def rows(sql: str) -> set:
            with d.g._lock:
                return {tuple(r) for r in d.g.db.execute(sql).fetchall()}

        hyp_sql = "SELECT src, dst, type FROM hyps WHERE status='pending'"
        edge_sql = "SELECT src, dst, type FROM edges WHERE source='derived'"
        hyps, edges = rows(hyp_sql), rows(edge_sql)
        keep, d.auto_conf = d.auto_conf, 2.0            # nothing merges by itself
        try:
            d.merge_candidates()
            if not self._go_on():
                return True
            d.derive(cap=20)
        finally:
            d.auto_conf = keep
        for kind, new in (("merge", rows(hyp_sql) - hyps), ("link", rows(edge_sql) - edges)):
            for a, b, rel in sorted(new)[:20]:
                self._note(kind, f"{d.g.label(a)} {rel.replace('_', ' ')} {d.g.label(b)}", "worked out from what I know",
                           check=(kind == "merge"), edge=[a, b, rel])
        self.data["tidy_at"] = now
        self.save()
        return True

    # -- keeping ---------------------------------------------------------------------------------
    def _note(self, kind: str, name: str, source: str, check: bool = False, **extra) -> None:
        with self._lock:
            self.data["items"].append({"kind": kind, "name": name, "source": source, "date": time.strftime("%Y-%m-%d"),
                                       "status": "unconfirmed", "check": check, "told": False, **extra})

    def _learn(self, concept: str, summary: str, source: str, kind: str) -> None:
        """Stored as text only: no skill is taught from it, and nothing already confirmed is written over."""
        st = self.rt._learn_store()
        concept = concept.strip()[:60]
        old = st.items.get(concept)
        if old is not None and old.get("status") != "unconfirmed":
            concept = f"{concept[:48]} (new)"
        st.items[concept] = {"summary": summary, "source": source, "at": st.clock(), "status": "unconfirmed"}
        if concept in st.queue:
            st.queue.remove(concept)
        st.save()
        self._note(kind, concept, source)

    # -- telling ---------------------------------------------------------------------------------
    def summary(self, items: List[Dict[str, Any]]) -> str:
        notes = sum(1 for i in items if i["kind"] in ("question", "topic", "file"))
        checks = sum(1 for i in items if i["check"])
        links = sum(1 for i in items if i["kind"] == "link")
        parts = []
        if notes:
            parts.append(f"read {notes} note{'s' if notes != 1 else ''}")
        if links:
            parts.append(f"worked out {links} link{'s' if links != 1 else ''}")
        if checks:
            parts.append(f"have {checks} thing{'s' if checks != 1 else ''} to check with you")
        return "I " + " and ".join(parts) + "." if parts else ""

    def _report_back(self, now: float) -> None:
        with self._lock:
            fresh = [i for i in self.data["items"] if not i["told"]]
        rt = self.rt
        if not fresh or self.busy or rt.gate.muted or rt.privacy.paused or self._media_or_game():
            return
        say = self.summary(fresh)
        for i in fresh:
            i["told"] = True
        self.save()
        if not say:
            return
        self.shown, self.shown_at = fresh, now
        from src.senses.base import Modality, SensorEvent
        rt.submit(SensorEvent(source="flow", modality=Modality.TEXT, text=say, salience=0.6, ts=now, persistable=False,
                              meta={"offer": "moment", "offer_strength": 0.9, "say": say, "moment": "study_report"}))

    def answer(self, kind: str, now: float) -> str:
        """The reply to "what did you learn" / "forget that" / "keep that"; '' when it is not about this."""
        if kind == "report":
            recent = [i for i in self.data["items"] if i["status"] == "unconfirmed"][-8:]
            if not recent:
                return ""                               # the older lesson list answers
            for i in recent:
                i["told"] = True
            self.shown, self.shown_at = recent, now
            self.save()
            lines = [f"{i['name'][:80]} ({i['source'][-60:]}, {i['date']})" for i in recent]
            tail = " Say “forget that” or “keep that”."
            if any(i["kind"] == "rule" for i in recent):
                tail += " Rule changes wait until you say “apply those changes”."
            return "Unconfirmed so far: " + "; ".join(lines) + "." + tail
        if not self.shown or now - self.shown_at > 180.0:
            return ""
        items, self.shown = self.shown, []
        if kind == "forget":
            return self._forget(items)
        if kind == "keep":
            return self._keep(items)
        return self._apply(items)

    def _forget(self, items: List[Dict[str, Any]]) -> str:
        st, d = self.rt._learn_store(), self.rt._discovery()
        for i in items:
            if i["kind"] in ("question", "topic", "file"):
                learnweb.forget(st, [i["name"]])
                self.data["dropped"].append(i["name"])
            elif "edge" in i:
                a, b, rel = i["edge"]
                if i["kind"] == "link":
                    d.g.remove_edge(a, b, rel)
                x, y = d._order(a, b, rel)
                with d.g._lock:
                    d.g.db.execute("INSERT OR REPLACE INTO hyps(src,dst,type,status,at) VALUES(?,?,?,'rejected',?)", (x, y, rel, time.time()))
                    d.g.db.commit()
            elif i["kind"] == "rule":
                self._decide_rule(i["change"], False)
            i["status"] = "forgotten"
        self.data["items"] = [i for i in self.data["items"] if i["status"] != "forgotten"]
        self.save()
        return f"Forgotten: {len(items)}."

    def _keep(self, items: List[Dict[str, Any]]) -> str:
        st, d = self.rt._learn_store(), self.rt._discovery()
        n = 0
        for i in items:
            if i["kind"] == "rule":
                continue                                # a rule needs its own yes
            if i["name"] in st.items:
                st.items[i["name"]]["status"] = "confirmed"
            elif i["kind"] == "merge":
                a, b, rel = i["edge"]
                d.confirm(d.g.label(a), d.g.label(b), rel)
            i["status"], n = "confirmed", n + 1
        st.save()
        self.save()
        return f"Kept: {n}."

    def _apply(self, items: List[Dict[str, Any]]) -> str:
        n = 0
        for i in items:
            if i["kind"] == "rule" and self._decide_rule(i["change"], True):
                i["status"], n = "confirmed", n + 1
        self.save()
        return f"Applied {n} rule change{'s' if n != 1 else ''}." if n else "There was no rule change waiting."

    def _decide_rule(self, change_id: str, yes: bool) -> bool:
        from ..runtime import route_tuner
        ov = route_tuner.overlay(self.rt)
        ch = next((c for c in ov.data["changes"] if c["id"] == change_id and c.get("status") == "needs_ok"), None)
        if ch is None:
            return False
        if yes:
            ov.data = route_tuner._mutate(ov.data, ch)
            ch["status"], ch["at"] = "canary", time.time()
        else:
            ch["status"] = "declined"
        ov.save()
        route_tuner._sync(self.rt, ov)
        return True
