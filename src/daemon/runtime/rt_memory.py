"""AmbientRuntime: memory (moved from ambient.py)."""

from __future__ import annotations

import logging
from typing import Any
from typing import Dict
from ..memory.wondering import Environment
from typing import List
from src.senses.base import Modality
from typing import Optional
from src.senses.base import SensorEvent
from ..memory import knowledge_base as _wm
from src.senses import address
from ..memory.forget import entity_ids
from ..memory.forget import forget_subject
import json
import os
import re
from ..memory import remember as remembering
from ..memory.forget import restorer
from ..memory.forget import snapshot
import sys
import time
import types
from ..memory.forget import wants_forget
from ..memory.forget import wants_undo
from .rt_common import _as_you

logger = logging.getLogger("ash.daemon.ambient")


class MemoryMixin:
    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    _NOT_WORDS = frozenset("the this that there then they them their and but for with from what when where who why how i i'm it its my your our ash "
                           "remember note notes today tomorrow yesterday monday tuesday wednesday thursday friday saturday sunday".split())

    def vocab_hint(self) -> List[str]:
        """Words the recogniser should lean towards, most useful first, each group capped (the recogniser reads about 25): the user's name, the
        people ASH was told about, the terms it learned, the names in the notes the person asked it to keep, the things and places that keep
        coming up, the apps it can open, the classes, and the words that were misheard. "Lieth" was heard as "Lai" and "life" and then looked
        up on Wikipedia -- he was in the notes, but nothing told the recogniser."""
        groups: List[List[str]] = []
        user = str(getattr(self.brain, "user", "") or "").strip()
        groups.append([user] if user and user.lower() not in ("user", "the user") else [])
        # What the conversation is about right now, then the person's projects: 5 Dec "ARM CPUs" was heard as "ARM CBUs" two lines after the CPUs came up,
        # and "NoSQL" / "Claude" are said again and again. The topic stack fades after ten minutes, so this follows the conversation.
        now_words: List[str] = []
        try:
            ts = getattr(self, "_tstack", None)
            # only a topic that came up at least twice: a word heard once may be the mishearing itself ("Lai" for Lieth), and listening for it would confirm the mistake
            for t in [str(i["topic"]) for i in (ts.items if ts is not None else []) if int(i.get("n", 1)) >= 2][:4]:
                now_words += [w for w in re.findall(r"[A-Za-z][A-Za-z0-9+#.-]{2,}", t) if w.lower() not in self._NOT_WORDS][:2]
            pj = getattr(self, "projects", None)
            now_words += [str(n)[:24] for n in list(getattr(pj, "items", {}) or {})[:3]]
        except Exception:
            logger.debug("vocabulary from the conversation failed", exc_info=True)
        groups.append(now_words[:6])
        people: List[str] = []
        terms: List[str] = []
        try:
            w = self.wonder
            if w is not None:
                with w.kb._lock:
                    people = [str(p.get("name") or "") for p in list(w.kb.people.values())[:8]]
                    terms = [str(t.get("term") or "") for t in list(w.kb.terms.values())[:4]]
        except Exception:
            logger.debug("vocabulary from people failed", exc_info=True)
        groups += [people, terms]
        names: List[str] = []
        try:
            for n in list(getattr(getattr(self, "notes", None), "items", None) or [])[-30:]:
                for m in re.findall(r"\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})?\b", str(getattr(n, "said", "") or "")):
                    if m.lower() not in self._NOT_WORDS and m not in names:
                        names.append(m)
        except Exception:
            logger.debug("vocabulary from notes failed", exc_info=True)
        groups.append(names[:5])
        ents: List[str] = []
        try:
            store = getattr(getattr(self.ash, "entity_memory", None), "store", None)
            rows = sorted((e for e in (getattr(store, "entities", None) or {}).values() if int(e.attributes.get("mentions", 0) or 0) >= 2),
                          key=lambda e: -int(e.attributes.get("mentions", 0) or 0))
            ents = [str(e.attributes.get("canonical_name") or "") for e in rows[:5]]
        except Exception:
            logger.debug("vocabulary from entities failed", exc_info=True)
        groups.append(ents)
        try:
            # the apps you actually ask for come first ("Discord" was heard as "Indiscone", "Opera" as "Obra"); then the first of the list
            top = [n.title() for n in self.desktop.top_apps(4)] if self.desktop is not None else []
            rest = [n.title() for n in list(self.desktop.apps)[:60] if len(n) > 3 and n.title() not in top] if self.desktop is not None else []
            groups.append((top + rest)[:5])
        except Exception:
            logger.debug("vocabulary from apps failed", exc_info=True)
        groups.append([c["name"] for c in self.timetable.classes[:4]] if self.timetable is not None else [])
        try:
            bt = getattr(self, "_bt", None)
            groups.append([re.sub(r"\s*\([0-9A-F]{4}\)$", "", n) for n in bt.names()][:3] if bt is not None else [])   # "K-Live" was the Galaxy Buds Live
        except Exception:
            logger.debug("vocabulary from Bluetooth failed", exc_info=True)
        try:
            # what it was taught from the web ("Linux pipes" was heard as something else) and the program in front now (said next: "close it", "switch back")
            learned = [re.sub(r"[^A-Za-z0-9 +#.-]", "", k)[:24] for k in list(getattr(self._learn_store(), "items", {}) or {})[-3:]]
            aw = self.periphery.sensors.get("active_window") if getattr(self, "periphery", None) is not None else None
            front = re.sub(r"\.exe$", "", str(getattr(aw, "last_process", "") or ""), flags=re.I)
            groups.append([w for w in learned + ([front.title()] if front and front.lower() not in ("python", "pythonw") else []) if w.strip()])
        except Exception:
            logger.debug("vocabulary from learning failed", exc_info=True)
        try:
            groups.append(list(self.misheard.words()))        # what they said they meant, when it was misheard
        except Exception:
            logger.debug("vocabulary from corrections failed", exc_info=True)
        if getattr(self.cfg, "arabic_hints", False):
            from ..devices import arabic
            groups.append(arabic.hints(6))                    # C2b: the Arabic and Latin spellings of what is said mid-sentence (opt-in)
        groups.append(["ASH", "port", "console"])
        out: List[str] = []
        seen: Dict[str, int] = {}
        for g in groups:
            for w in g:
                w = str(w).strip()
                k = w.lower()
                if not k:
                    continue
                if k not in seen:
                    seen[k] = len(out)
                    out.append(w)
                elif w != w.lower() and out[seen[k]] == out[seen[k]].lower():
                    out[seen[k]] = w                    # keep the spelling with capitals ("NoSQL", not the topic stack's "nosql") where the word was first listed
        return out

    def _user_sentences(self) -> List[str]:
        """What the user has said that ASH still holds: their lines in episodic memory, and core memory. For the question
        "is the answer already in memory?" asked before a question is put to them."""
        out: List[str] = list(getattr(self, "_said_log", ()))
        user = str(getattr(self.brain, "user", "") or "").strip().lower()
        names = {user} | {str(a).strip().lower() for a in (getattr(self.ash, "user_aliases", None) or ())}
        epi = getattr(getattr(self.ash, "episodic_memory", None), "store", None)
        eps = getattr(epi, "episodes", None) or {}
        for ep in list(eps.values())[-3000:]:
            s = str(getattr(ep, "summary", "") or "")
            head, _, rest = s.partition(":")
            if rest and (head.strip().lower() in names or head.strip().lower() in ("user", "you")):
                out.append(rest.strip())
        core = getattr(self.ash, "core_memory", None)
        try:
            dump = core.dump_all() if hasattr(core, "dump_all") else {}
            for it in (dump.values() if isinstance(dump, dict) else (dump or [])):
                d = it if isinstance(it, dict) else getattr(it, "__dict__", {})
                # Never ASH's own manual: its examples ("remember my brother is Omar") were read as things the user said -- one was stored
                # as a fact (brother = Omar) and another quoted back as "what you've said before".
                if str(d.get("rule_id", "")).startswith("manual_") or str(d.get("category", "")) == "capability":
                    continue
                if d.get("text"):
                    out.append(str(d["text"]))
        except Exception:
            logger.debug("core memory not readable for the scan", exc_info=True)
        return out

    # ------------------------------------------------------------------
    # Free moments
    # ------------------------------------------------------------------
    def _system_note(self, env, now):
        """ASH's own state, as a thing to say in a free moment: only when
        something went wrong since it was last mentioned."""
        n = int(self.stats.get("errors", 0))
        if n <= self._errors_told:
            return None
        self._errors_told = n
        return ("I ran into some internal errors recently. Nothing you need to do, "
                "but the logs have the details.", 0.5)

    def _not_who_came_up(self, name: str) -> bool:
        """A name the weekly review should not list as someone who came up: the user's own, an app, a file or project they work on, or
        anything entity memory knows is not a person."""
        n = re.sub(r"[^a-z0-9]+", " ", (name or "").lower()).strip()
        if not n:
            return True
        norm_ = lambda s: re.sub(r"[^a-z0-9]+", " ", str(s or "").lower()).strip()  # noqa: E731
        mine = {norm_(getattr(self.brain, "user", ""))} | {norm_(a) for a in (getattr(self.ash, "user_aliases", None) or ())}
        mine.discard("")
        if n in mine:
            return True
        try:
            from ..memory.identity import sounds_like
            if any(sounds_like(n, m) for m in mine):
                return True
        except Exception:
            pass
        try:
            a = self.activity
            if a is not None:
                with a._lock:
                    for t in a.topics.values():
                        names = [norm_(t.name)] + [norm_(x) for x in t.apps]
                        if n in names or n.rstrip("s") in [x.rstrip("s") for x in names]:
                            return True
        except Exception:
            logger.debug("activity topics not checked for names", exc_info=True)
        try:
            if self.taste is not None and self.taste._not_a_person(name):
                return True
        except Exception:
            pass
        return False

    def _life_presence_step(self, now: float) -> None:
        """Once, 90 s after a start: what was open before a shutdown that wasn't clean, and what changed in ASH itself since it last ran."""
        P = self._presence()
        P.apps.save(now)
        if P.started or not self.started_at or time.time() - self.started_at < 90.0 or self.gate.muted or self.privacy.paused:
            return
        P.started = True
        from ..companion import presence as pr
        try:
            cw = getattr(self, "crashwatch", None)
            if cw is not None and getattr(cw, "unclean_before", False):
                apps = P.apps.before_crash(now=self.clock())
                from ..companion.social import friendly_app
                line = pr.recovery_line(apps, lambda a: friendly_app(a + ".exe"))
                if line:
                    P.pending = {"apps": apps, "at": now}
                    self.submit(SensorEvent(source="flow", modality=Modality.TEXT, text=line, salience=0.7, urgency=0.5, ts=now, persistable=False,
                                            meta={"offer": "situation", "offer_strength": 0.9, "say": line, "topic": "recovery", "situation": "recovery"}))
        except Exception:
            logger.debug("recovery offer failed", exc_info=True)
        try:
            from ..selfaware import selfknow
            cur = str(getattr(getattr(getattr(self, "ash", None), "llm", None), "_ollama_model", "") or "")
            old_m = str(self._notices().get("last_model") or "")
            if cur:
                self._notices(last_model=cur)
                line = selfknow.model_change(old_m, cur)
                if line:
                    self.submit(SensorEvent(source="flow", modality=Modality.TEXT, text=line, salience=0.5, urgency=0.2, ts=now, persistable=False,
                                            meta={"offer": "situation", "offer_strength": 0.6, "say": line, "topic": "model", "situation": "model"}))
        except Exception:
            logger.debug("model notice failed", exc_info=True)
        try:
            head = pr.git_head(os.getcwd())
            old = str(self._notices().get("last_head") or "")
            if head:
                self._notices(last_head=head)
                line = pr.updated_line(old, head, cwd=os.getcwd()) if old else ""
                if line:
                    self.submit(SensorEvent(source="flow", modality=Modality.TEXT, text=line, salience=0.5, urgency=0.2, ts=now, persistable=False,
                                            meta={"offer": "situation", "offer_strength": 0.6, "say": line, "topic": "updated", "situation": "updated"}))
        except Exception:
            logger.debug("update line failed", exc_info=True)

    # ---- selfcare.py: names, memory search, the plan, reflection, coaching -----------------------------------------------------------------------------
    def _journal_days(self, n: int):
        """[(day, rows)] for the last n days, newest first (the journal is flushed first)."""
        out = []
        try:
            self.journal.flush()
            for i in range(n):
                d = time.strftime("%Y-%m-%d", time.localtime(time.time() - i * 86400))
                out.append((d, self.journal.read_day(d)))
        except Exception:
            logger.debug("journal read failed", exc_info=True)
        return out

    def _old_name_request(self, ev, now: float) -> bool:
        """"Who is Immortal?" when Immortal is the old name on most of the memory: the merge is offered (selfcare.merge_offer), before the notes or a
        lookup answer it with whatever loosely matches."""
        if not self._user_source(ev) or self._is_guest(ev) or not self._meant_for_ash(ev):
            return False
        text = str(getattr(ev, "text", "") or "").strip()
        if not text or len(text) > 60:
            return False
        try:
            from ..selfaware import selfcare as sc
            eps = list(getattr(getattr(getattr(self.ash, "episodic_memory", None), "store", None), "episodes", {}).values())
            offer = sc.merge_offer(text, eps, str(getattr(self.ash, "user", "") or ""), getattr(self.ash, "user_aliases", None) or ())
        except Exception:
            return False
        if not offer:
            return False
        self._wonder_say(ev, type("R", (), {"say": offer, "outcome": "desktop"})())
        self._last_why = {"kind": "memory"}
        return True

    def _selfcare_request(self, ev, now: float) -> bool:
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        text = str(getattr(ev, "text", "") or "").strip()
        if not text or len(text) > 120 or not self._meant_for_ash(ev):
            return False
        from ..selfaware import selfcare as sc

        def say(line: str, outcome: str = "answer") -> bool:
            self._wonder_say(ev, type("R", (), {"say": line, "outcome": outcome})())
            return True
        try:
            eps = list(getattr(getattr(getattr(self.ash, "episodic_memory", None), "store", None), "episodes", {}).values())
            offer = sc.merge_offer(text, eps, str(getattr(self.ash, "user", "") or ""), getattr(self.ash, "user_aliases", None) or ())
        except Exception:
            offer = None
        if offer:
            return say(offer)
        mg = sc.parse_merge(text)
        if mg is not None:
            user = str(getattr(self.ash, "user", "") or "")
            known = {user.lower(), *[str(a).lower() for a in (getattr(self.ash, "user_aliases", None) or [])]}
            if mg[0].lower() in known or mg[1].lower() in known:
                old, new = mg[0], mg[1]
                n, backup = sc.merge_names(getattr(self.ash, "entity_memory", None), old, new,
                                           os.path.join(os.path.dirname(os.path.abspath(getattr(self.cfg, "life_dir", None) or ".")), "backups"), time.time())
                try:
                    if hasattr(self.ash, "user_aliases"):
                        self.ash.user_aliases.add(old)
                    from src.ui import settings as st
                    st.change(self, getattr(self, "config_path", None), "identity.user_name", new)
                except Exception:
                    logger.debug("name change failed", exc_info=True)
                return say(f"Done -- I call you {new} now, {old} is kept as an old name, and {n} entr{'y' if n == 1 else 'ies'} were renamed."
                           + (f" A backup of my entities is at {os.path.basename(backup)}." if backup else ""), "desktop")
        q = sc.parse_search(text)
        if q:
            return say(sc.memory_search(self, q))
        if sc.asks_plan(text):
            L = self._life()
            events, reminders = [], []
            try:
                from datetime import datetime as _dt
                if self.calendar is not None:
                    d = _dt.fromtimestamp(time.time()).date()
                    events = [(e.start.timestamp(), e.summary) for e in self.calendar.events_on(d) if not e.allday]
            except Exception:
                pass
            try:
                if self.reminders is not None:
                    with self.reminders._lock:
                        reminders = [x.text for x in self.reminders.items.values() if x.status == "set" and x.text and 0 <= x.due - time.time() <= 86400]
            except Exception:
                pass
            targets = [g["text"] for g in L.goals.items if not g.get("done")]
            y = None
            try:
                yd = time.strftime("%Y-%m-%d", time.localtime(time.time() - 86400))
                with self.activity._lock:
                    rows = sorted(((t.name, (t.by_day or {}).get(yd, 0.0)) for t in self.activity.topics.values() if t.kind == "project"), key=lambda r: -r[1])
                y = rows[0] if rows and rows[0][1] > 0 else None
            except Exception:
                pass
            return say(sc.plan(events, targets, reminders, y, time.time()))
        if sc.asks_reflect(text):
            from .. import working
            worked = working.top(self.activity, time.time(), 1, 2, min_s=600.0, kb=getattr(getattr(self, "wonder", None), "kb", None))
            good = []
            try:
                gm = self.cheer.good_moments(time.time(), 2) if self.cheer is not None else []
                good = [f"your {g['noun'] or g['what']} went well" for g in gm[:1]]
            except Exception:
                pass
            slow = failures = 0
            try:
                day0 = time.mktime(time.strptime(time.strftime("%Y-%m-%d"), "%Y-%m-%d"))
                slow = sum(1 for r in list(getattr(self.unrouted, "rows", []) or []) if float(r.get("took_s") or 0) >= 15 and float(r.get("t") or 0) >= day0)
                from ..companion import digest as dg
                failures = len(dg.summary(self.cfg.repair_path, self.cfg.unrouted_path, time.time(), 24.0)["failures"])
            except Exception:
                pass
            return say(sc.reflect(worked, good, None, slow, failures), "moment")
        if sc.asks_coach(text):
            from ..companion.social import friendly_app
            return say(sc.coach([rows for _d, rows in self._journal_days(7)], friendly_app))
        who = sc.parse_last(text)
        if who:
            return say(sc.last_mention(self._journal_days(7), who))
        return False

    # ---- lifelog.py: what you saw, copied, planned and did ----------------------------------------------------------------------------------------
    def _life(self):
        L = getattr(self, "_lifelog", None)
        if L is None:
            from ..memory import lifelog as ll
            base = getattr(self.cfg, "life_dir", None)
            j = (lambda n: os.path.join(base, n)) if base else (lambda n: None)
            from ..devices import clipboard as _cb
            L = self._lifelog = types.SimpleNamespace(
                screen=ll.ScreenMemory(j("screen.jsonl"), clock=lambda: self.clock()),
                clip=ll.ClipHistory(_cb.system_read, _cb.system_write, clock=lambda: self.clock()),
                goals=ll.Goals(j("goals.json"), clock=lambda: self.clock()),
                recurring=ll.Recurring(j("recurring.json"), clock=lambda: self.clock()),
                windows=ll.Windows(), shots=os.path.join(os.path.expanduser("~"), "Pictures", "ASH", "screens"), grab=None)
        return L

    def _time_on_text(self, text: str, since: float) -> float:
        """Seconds spent, since `since`, on anything named like the words of `text` (a target's own words)."""
        a = getattr(self, "activity", None)
        if a is None:
            return 0.0
        from ..activity import norm
        words = [w for w in norm(text).split() if len(w) >= 4]
        if not words:
            return 0.0
        day0 = time.strftime("%Y-%m-%d", time.localtime(since))
        tot = 0.0
        try:
            with a._lock:
                topics = list(a.topics.values())
        except Exception:
            return 0.0
        for t in topics:
            n = norm(t.name)
            if any(w in n for w in words):
                tot += sum(v for d, v in (t.by_day or {}).items() if d >= day0)
        return tot

    _SUMMARIZE = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:can|could)\s+you\s+)?(?:please\s+)?(?:summari[sz]e|sum\s+up|give\s+me\s+the\s+gist\s+of)\s+(?:this|the|that)\s+(?:page|screen|article|window|text)\W*$", re.I)

    def _life_request(self, ev, now: float) -> bool:
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        text = str(getattr(ev, "text", "") or "").strip()
        if not text or len(text) > 140 or not self._meant_for_ash(ev):
            return False
        from ..memory import lifelog as ll
        L = self._life()

        def say(line: str, outcome: str = "desktop") -> bool:
            self._wonder_say(ev, type("R", (), {"say": line, "outcome": outcome})())
            return True
        if self._SUMMARIZE.match(text):
            seen = L.screen.recent_text(240.0, now)
            if not seen:
                return say("I haven't read the screen in the last few minutes -- turn screen reading on and ask again.")
            ev.text = "Summarize this in three short sentences: " + seen[:2500]
            return False
        got = L.screen.ask(text, now)
        if got:
            return say(got, "answer")
        got = L.clip.hear(text)
        if got:
            return say(got)
        day = ll.timeline_day(text, time.time())
        if day:
            try:
                self.journal.flush()
                from ..companion.social import friendly_app
                rows_day = self.journal.read_day(day)
                if rows_day:                           # nothing journaled for that day: the per-day work record (working.py) answers instead
                    return say(ll.timeline(rows_day, day, friendly_app), "answer")
            except Exception:
                logger.exception("Timeline failed")
        g = L.goals.hear(text, self._time_on_text)
        if g is not None:
            if g[1] is not None:
                self.undo.push("a target", g[1], now)
            return say(g[0])
        r = L.recurring.hear(text)
        if r is not None:
            self.undo.push("a repeating reminder", r[1], now)
            return say(r[0])
        plan = ll.parse_layout(text)
        if plan:
            from ..companion.social import friendly_app
            aliases = {"chrome": "chrome", "word": "winword", "excel": "excel", "outlook": "outlook", "edge": "msedge", "vs code": "code", "code": "code",
                       "notepad": "notepad", "spotify": "spotify", "opera": "opera", "firefox": "firefox", "terminal": "windowsterminal", "explorer": "explorer"}
            if self.desktop is not None:
                try:
                    aliases.update({k: str(v).lower().replace(".exe", "") for k, v in getattr(self.desktop, "apps", {}).items() if isinstance(v, str)})
                except Exception:
                    pass
            return say(ll.do_layout(L.windows, plan, aliases))
        shot = ll.parse_shot(text)
        if shot is not None:
            msg, path = ll.take_shot(shot, L.shots, L.grab, time.time())
            if path and shot:
                try:
                    self.notes.keep_note(f"{shot} is the screenshot at {path}")
                except Exception:
                    pass
            return say(msg)
        return False

    def _life_steps(self, now: float) -> None:
        """Every few seconds: the clipboard (when asked to be kept) and the repeating reminders that are due."""
        L = self._life()
        if L.clip.on and now - getattr(self, "_clip_at", 0.0) >= 3.0:
            self._clip_at = now
            L.clip.poll()
        if now - getattr(self, "_rec_at", 0.0) >= 60.0:
            self._rec_at = now
            for line in L.recurring.due():
                self.submit(SensorEvent(source="flow", modality=Modality.TEXT, text=line, salience=0.7, urgency=0.5, ts=now, persistable=False,
                                        meta={"offer": "situation", "offer_strength": 0.9, "say": line, "topic": "recurring", "situation": "recurring"}))

    def _corpus_note(self, ev, via: str, text: str = "") -> None:
        """A line really said to ASH, and how it was answered, for the replay corpus (never a guest, never when privacy is on)."""
        try:
            if not self._user_source(ev) or self.privacy.paused or bool((getattr(ev, "meta", None) or {}).get("guest")) or not self._meant_for_ash(ev):
                return
            self._last_said_t = self.clock()
            t = text or str((getattr(ev, "meta", None) or {}).get("heard_as") or getattr(ev, "text", "") or "")
            if self._SHOULD.match(t):
                return                                  # a correction is not a line to replay
            rd = getattr(self, "_last_reading", None)
            self.corpus.add(t, via, act=str(getattr(rd, "act", "") or "") if rd is not None and str(getattr(rd, "text", "")).strip().lower() == str(getattr(ev, "text", "") or "").strip().lower() else "")
        except Exception:
            logger.debug("corpus note failed", exc_info=True)

    def _memdesk_request(self, ev, now: float) -> bool:
        """The memory front desk (memdesk.py): every 'what do you know / remember / hold / think about X' goes through knowabout.gather once, with where the answer came from; with no topic it asks which store
        (counts) and a number or a name answers; 'what do you think about X' hands the model what is held as a note and lets the line go on."""
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")) or not self._meant_for_ash(ev):
            return False
        from ..memory import memdesk
        from ..learn import learnweb
        text = str(getattr(ev, "text", "") or "").strip()
        from ..learn import docask
        if docask.is_doc_question(text) and self._passages().count():
            return False                                         # 'what does the book say about X' is the documents' question, answered with the page (jarvis doc_ask), not the memory desk's
        if not text:
            return False
        at = getattr(self, "_memdesk_note_at", None)
        if at is not None and now - at > 120.0:
            self._memdesk_note_at = None
            self.brain.learned_note = ""

        def say(line: str) -> bool:
            self._wonder_say(ev, type("R", (), {"say": line, "outcome": "desktop"})())
            self._last_why = {"kind": "memory"}
            return True
        from ..learn import lessons as _ls
        if _ls.asks_status(text):
            return say(_ls.status_line(self))
        pend = getattr(self, "_memdesk_pending", None)
        if pend is not None and now - pend[1] <= 120.0:
            s = memdesk.choose(text, pend[0])
            if s is not None:
                self._memdesk_pending = None
                return say(memdesk.listing(self, s, now))
        parsed = memdesk.parse(text)
        if parsed is None and len(text.split()) <= 16 and not learnweb.asks_status(text):
            from ..memory import mindread
            mr = mindread.parse(text)
            if mr is not None:
                mk, marg = mr
                if mk == "profile":
                    self._last_why = {"kind": "memory", "sources_struct": [{"source": "what you told me", "kind": "told", "text": ""}]}
                    return say(mindread.profile(self))
                if mk == "notes":
                    return say(mindread.notes_listing(self))
                if mk == "example" and not marg:
                    _rd0 = getattr(self, "_last_reading", None)
                    marg = ((_rd0.focus if _rd0 is not None else "") or "").strip()
                if marg:
                    ans, mparts = mindread.from_held(self, mk, marg)
                    if ans:
                        prov = mindread.provenance(mparts)
                        try:                                       # the lesson this answered stays the one 'forget that' and 'undo' mean
                            _lh = learnweb.find_learned(self._sound_lessons(), marg)
                            if _lh is not None:
                                self._last_lesson = (_lh[0], now)
                                self._learn_store().used(_lh[0])
                        except Exception:
                            pass
                        say(ans)
                        self._last_why = {"kind": "memory", "sources_struct": prov, "sources": mindread.sources_phrase(prov)}
                        return True
                    if mparts:
                        from ..memory import memdesk as _md
                        self.brain.learned_note = _md.note_for(marg, mparts)
                        self._memdesk_note_at = now
                return False
        if parsed is None and len(text.split()) <= 14:
            route = self._meaning_route(text)
            if route is not None and route.sure and route.label == "memory_ask" and not re.search(r"\b(?:lear\w*|lern\w*|taught)\b", text, re.I):
                parsed = memdesk.parse(route.phrase)
        if parsed is None or learnweb.asks_status(text):
            return False
        kind, topic = parsed
        if kind == "think":
            from ..memory import knowabout
            parts = knowabout.gather(self, topic)
            if parts:
                self.brain.learned_note = memdesk.note_for(topic, parts)
                self._memdesk_note_at = now
            return False
        if not topic:
            ss = memdesk.stores(self, now)
            mine = [x for x in ss if x["key"] != "manual"]    # "what do you remember" is about what the user gave me; my own manual is only there when asked for by name
            if not mine:
                return False                                  # nothing of the user's here: the older handlers (camera, notes, "nothing saved yet") answer as they did
            ss = mine
            if len(ss) == 1 and ss[0]["key"] == "notes":
                return False                                  # only notes are held: the notes handler lists them in full (the one answer every wording of it gets)
            self._memdesk_pending = (ss, now) if len(ss) > 1 else None
            return say(memdesk.listing(self, ss[0], now) if len(ss) == 1 else memdesk.ask_which(ss))
        from ..memory import knowabout
        parts = knowabout.gather(self, topic)
        if not parts or (len(parts) == 1 and parts[0][0].startswith("people")):
            return False
        return say(memdesk.answer(self, topic))

    def _know_about_request(self, ev, now: float) -> bool:
        """'What do you know about X?' -- one answer from everything kept about X, each part with its source (knowabout.py). Nothing known: the line goes on to the other rules."""
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")) or not self._meant_for_ash(ev):
            return False
        from ..memory import knowabout
        _rd = getattr(self, "_last_reading", None)
        if _rd is not None and _rd.act == "opinion":
            return False                     # "what do you think about my idea" asks for a view (the model, with what is held as a note), not for my memory of it read back (live run, 2 Dec)
        topic = knowabout.topic_of(str(getattr(ev, "text", "") or ""))
        if not topic:
            return False
        parts = knowabout.gather(self, topic)
        if len(parts) <= 1 and (not parts or parts[0][0].startswith("people")):
            return False                     # nothing, or only a person: the people rules answer that better (who is X, what they are to you)
        ans = knowabout.say(topic, parts)
        if not ans:
            return False
        self._wonder_say(ev, type("R", (), {"say": ans, "outcome": "desktop"})())
        self._last_why = {"kind": "memory"}
        return True

    def _told_terms(self, text: str):
        """The words in a line that the person defined for ASH (the question queue keeps them): [(term, definition)]."""
        try:
            kb = self.wonder.kb
            words = set(re.findall(r"[a-z0-9+#]+", str(text).lower()))
            out = []
            with kb._lock:
                for key, t in list(kb.terms.items()):
                    kw = re.findall(r"[a-z0-9+#]+", key.lower())
                    if kw and all(w in words for w in kw):
                        out.append((str(t.get("term", key)), str(t.get("definition", ""))))
            return out
        except Exception:
            return []

    def _videonotes_request(self, ev, now: float) -> bool:
        """'Take notes from this video' / 'save what he said about stacks as a note' (videonotes.py): the key sentences of the captions kept as one note under the video's title."""
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")) or not self._meant_for_ash(ev):
            return False
        text = str(getattr(ev, "text", "") or "").strip()
        if not text or len(text.split()) > 16:
            return False
        route = self._meaning_route(text)
        if route is None or not route.sure or route.label != "video_notes":
            return False
        if not re.search(r"\b(?:notes?|write|jot|save|keep|capture|record|down)\b", str((getattr(ev, "meta", None) or {}).get("heard_as") or text), re.I):
            return False                                       # "what's the point of this lecture" is the gist (the watching handler), not a note
        from ..learn import videonotes

        def say(line: str) -> bool:
            self._wonder_say(ev, type("R", (), {"say": line, "outcome": "desktop"})())
            return True
        if self.notes is None:
            return say("My notes are switched off, so I can't keep this.")
        title, words, source = self._read_video_words()
        if not words:
            return say("I can't read the video in front of me -- it isn't a video page I can read, or I'm offline. Open it on YouTube and say that again.")
        topic = videonotes.topic_of(text)
        note = videonotes.body(title, words, topic)
        if not note:
            return say(f"I couldn't find anything in it about {topic}." if topic else "There wasn't enough in it to take notes from.")
        self.notes.keep_note(note[:900])
        self._last_why = {"kind": "memory"}
        return say(f"Noted from {'the captions' if source == 'captions' else 'the title and description (no captions)'}: " + note[:240])

    def _recall_request(self, ev, now: float) -> bool:
        """Notifications asked about, "pull up everything on X", "find that page about X from yesterday", limits -- and the yes to a download
        offer or to bringing a page back (recall.py, toasts.py)."""
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        from ..memory import recall
        from ..nlu import yesno
        text = str(getattr(ev, "text", "") or "").strip()
        acts = self._meant_for_ash(ev)

        def say(line: str, outcome: str = "desktop") -> bool:
            self._wonder_say(ev, type("R", (), {"say": line, "outcome": outcome})())
            return True

        pend = getattr(self, "_dl_pending", None)
        if pend is not None and acts and now - pend <= 120.0 and (yesno.is_yes(text) or yesno.is_no(text)):
            self._dl_pending = None
            if yesno.is_no(text) or self.watcher is None:
                return say("Okay.", "moment")
            return say(self.watcher.add({"kind": "download", "what": "the download", "dir": self.watcher.cfg.downloads_dir}, now), "watch")
        page = getattr(self, "_page_pending", None)
        if page is not None and acts and now - page[2] <= 120.0 and (yesno.is_yes(text) or yesno.is_no(text)
                                                                   or re.match(r"^\W*(?:open|bring)\s+it(?:\s+(?:back|up|forward))?\W*$", text, re.I)):
            self._page_pending = None
            if yesno.is_no(text):
                return say("Okay.", "moment")
            kind, data = page[0], page[1]
            if kind == "tab":
                bt = self.periphery.sensors.get("browser_tabs")
                bt.request_activate(data["id"])
                d = self.desktop
                if d is not None:
                    for proc in ("opera.exe", "chrome.exe", "msedge.exe", "brave.exe", "vivaldi.exe", "firefox.exe"):
                        if d.ex.running(proc):
                            d.ex.focus(proc)
                            break
                return say("Bringing it forward.")
            from urllib.parse import quote_plus
            ok = self.desktop is not None and self.desktop.ex.open("https://www.google.com/search?q=" + quote_plus(data["title"]))
            return say(f"Searching for \u201c{data['title']}\u201d." if ok else "I couldn't open the search.")
        got = self.toasts.hear(text, time.time()) if self.toasts is not None else None
        if got:
            return say(got, "answer")
        subject = recall.dossier_subject(text)
        if subject:
            return say(recall.dossier(self, subject, time.time()), "answer")
        pq = recall.page_query(text)
        if pq is not None:
            try:
                self.journal.flush()
            except Exception:
                pass
            hit = recall.find_page(self.journal, pq[0], pq[1], time.time())
            if hit is None:
                return say(f"I don't see a page about {pq[0]} in what was open this week.", "answer")
            where = f" in {hit['site']}" if hit["site"] else ""
            line = f"\u201c{hit['title']}\u201d{where}, {recall._when(hit['t'], time.time())}."
            bt = self.periphery.sensors.get("browser_tabs") if getattr(self, "periphery", None) is not None else None
            tab = bt.find_tab(hit["title"]) if bt is not None and hasattr(bt, "find_tab") else None
            if tab is not None:
                self._page_pending = ("tab", tab, now)
                return say(line + " It's still open -- want me to bring it forward?", "answer")
            self._page_pending = ("search", hit, now)
            return say(line + " It isn't open now -- want me to search for it?", "answer")
        if acts:
            lim = recall.parse_limit(text)
            if lim is not None:
                return say(self.limits.add(self, lim[0], lim[1], time.time()), "watch")
            off = recall.parse_limit_off(text)
            if off is not None:
                return say(self.limits.clear(off), "watch")
        return False

    def _project_note(self, now: float) -> str:
        """For the model, for three hours after the person said what they are working on: '[The person is working on: the diagram, for non relational database class.]'."""
        last = getattr(self, "_project_said", None)
        pj = getattr(self, "projects", None)
        if last is None or pj is None or now - last[1] > 3 * 3600.0:
            return ""
        k = pj.find(last[0])
        if k is None:
            return ""
        p = pj.items[k]
        notes = [n["text"] for n in p.get("note", [])][-2:]
        what = "; ".join(n.removeprefix("working on ") for n in notes) if notes else ""
        return f"[The person is working on{(': ' + what + ',') if what else ''} for {p['name']}. Use it when the line is about their work.]"

    def _remember_request(self, ev, now: float) -> bool:
        """"Remember Lieth is my friend": written to what ASH knows, and said as
        written. A sentence it can't read goes on to the model as before."""
        w = self.wonder
        if w is None or not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest"))                 or not self._meant_for_ash(ev):
            return False
        text = str(getattr(ev, "text", "") or "")
        try:
            done = remembering.remember(w.kb, text, str(getattr(self.brain, "user", "") or ""))
        except Exception:
            logger.exception("Remembering failed")
            return False
        if done is None:
            return False
        say, undo = done
        if undo is not None:
            self.undo.push(say.replace("Got it -- ", "").rstrip("."), undo, now)
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        return True

    def _correct_request(self, ev, now: float) -> bool:
        """"My brother is not Omar" / "Omar isn't my brother" / "that's wrong, Linda is my cousin": the wrong relation comes out (or is replaced), what
        changed is said, and the line is kept in state/failures.jsonl (a fact it held that was wrong is a failure worth reading later)."""
        w = self.wonder
        if w is None or not self._user_source(ev) or self._is_guest(ev) or not self._meant_for_ash(ev):
            return False
        text = str(getattr(ev, "text", "") or "")
        try:
            done = remembering.correct(w.kb, text)
        except Exception:
            logger.exception("Correcting a fact failed")
            return False
        if done is None:
            return False
        say, undo = done
        if undo is not None:
            self.undo.push(say.rstrip("."), undo, now)
            self._log_failure("fact corrected", text, say)
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        self._last_why = {"kind": "correction"}
        return True

    def _provenance_request(self, ev, now: float) -> bool:
        """"Where did you get that?" / "how do you know Omar is my brother": from the record kept when the relation was learned (which sentence, when,
        or that it came from an answer to a question ASH asked) -- not from the model, which has nothing to go on and invents a source."""
        w = self.wonder
        if w is None or not self._user_source(ev) or self._is_guest(ev) or not self._meant_for_ash(ev):
            return False
        text = str(getattr(ev, "text", "") or "")
        c = self.context
        last = ""
        if c is not None:
            for when, name in reversed(c.people):
                if now - when <= 600.0:
                    last = name
                    break
        try:
            say = remembering.where_from(w.kb, text, last, now)
        except Exception:
            logger.exception("Provenance failed")
            return False
        if not say:
            return False
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        self._last_why = {"kind": "memory"}
        return True

    def _note_ask(self, text: str, offer: str, meta: Dict[str, Any], now: float):
        """ASH just said something that waits for an answer: write it down."""
        a = self.asks
        if a is None or not offer:
            return
        t = str(text or "").strip()
        q = "question for you" in t.lower() or "questions for you" in t.lower()
        if not (t.endswith("?") or q):
            return
        expects = "permission" if q else ("answer" if offer in ("wonder", "moment", "free_moment") else "yes_no")
        try:
            a.asked(offer, t, now, topic=str(meta.get("topic", "")), expects=expects, ctx=self._ask_ctx(now),
                    data={"wonder_id": meta.get("wonder_id", "")})
        except Exception:
            logger.exception("Writing down an ask failed")

    _I_TOLD_YOU_ABOUT = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:but|no|well)[,\s]+)?i\s+(?:did\s+|already\s+|have\s+)?(?:told|tell)\s+you\s+(?:something\s+|a\s+lot\s+|stuff\s+)?(?:about|of)\s+(?P<s>[\w .'+-]{2,40}?)\W*$", re.I)

    _TOLD_YOU = re.compile(
        r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:what\s+(?:do|can)\s+you\s+(?:remember|recall)\s+(?:about\s+)?(?:what|everything|anything|all|the\s+things?)\s+(?:that\s+)?i\s+(?:have\s+|just\s+)?(?:told|said|mentioned)"
        r"|what\s+(?:did|have)\s+i\s+(?:just\s+)?(?:told|tell|said|say|mentioned|mention))(?:\s+you)?(?:\s+(?:earlier|before|today|just\s+now|so\s+far|lately))?\s*[?.!]*\s*$", re.I)

    # A question about what was said is not something said: "what did I ask you before that" was read back as one of "the last things you told me".
    _ABOUT_SAID = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?what\s+(?:did|was|were|have|had)\s+(?:i|the\s+last\s+thing\s+i)\b.*\b(?:say|said|ask|asked|tell|told|mention|mentioned)\b", re.I)

    _LAST_ASKED = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?what\s+(?:was|is)\s+the\s+last\s+(?:thing|question)\s+i\s+(?:asked|said\s+to|told|asked\s+of)\s+you\W*$|"
                             r"^\W*(?:(?:hey\s+)?ash[,\s]+)?what\s+did\s+i\s+(?:just\s+)?ask\s+you\W*$", re.I)

    def _told_you_request(self, ev, now: float) -> bool:
        """"What do you remember about what I told you?" / "what did I tell you?": the last things the person said, read back from what ASH holds, by rule.
        5 Dec 23:00 it said "You haven't told me anything about what you told you" -- false (the phone motherboard project had been said) and scrambled."""
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        text = str(getattr(ev, "text", "") or "")
        m = self._I_TOLD_YOU_ABOUT.match(text)
        if m:
            # 5 Dec 23:00: "I told you something about ARM CBUs." answered ASH's "you haven't told me anything" and was ignored. Looked up in what was said,
            # by the words of the subject (the recogniser's 'CBUs' still shares 'ARM'), and said back -- or said plainly that nothing was found.
            subj = m.group("s").strip(" .")
            words = [w for w in re.findall(r"[a-z0-9]{3,}", subj.lower()) if w not in ("something", "about", "the", "some", "that")]
            norm = lambda x: re.sub(r"[^a-z0-9 ]", "", x.lower()).strip()                      # noqa: E731
            hits = []
            for s_ in self._user_sentences():
                s_ = re.sub(r"\s*\[mentions:[^\]]*\]", "", s_).strip()
                if norm(s_) != norm(text) and words and any(re.search(r"\b" + re.escape(w[:5]), s_.lower()) for w in words) and s_ not in hits:
                    hits.append(s_[:140])
            say = (f"Yes -- about {subj} you said: " + " / ".join(f"\u201c{h}\u201d" for h in hits[-2:]) + ".") if hits else \
                  f"I'm sorry, I can't find what you told me about {subj} -- tell me again and I'll keep it."
            self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
            return True
        if self._LAST_ASKED.match(text):
            # "What was the last thing I asked you?" (6 Dec probe: to the model): the last line said to ASH before this one that was not itself about what was said
            prev = [x for x in list(getattr(self, "_recent_user", []) or [])[:-1] if not self._ABOUT_SAID.match(x) and not self._TOLD_YOU.match(x)]
            say = f"The last thing you asked me was “{prev[-1][:160]}”." if prev else "You haven't asked me anything yet."
            self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
            self._last_why = {"kind": "asked", "query": text[:80]}
            return True
        if not self._TOLD_YOU.match(text):
            return False
        norm = lambda x: re.sub(r"[^a-z0-9 ]", "", x.lower()).strip()                      # noqa: E731
        try:
            seen, lines = set(), []
            for s in self._user_sentences():
                s = re.sub(r"\s*\[mentions:[^\]]*\]", "", s).strip()
                k = norm(s)
                if len(k.split()) >= 4 and k != norm(text) and not self._TOLD_YOU.match(s) and not self._ABOUT_SAID.match(s) and k not in seen:
                    seen.add(k)
                    lines.append(s[:140])
        except Exception:
            logger.exception("Reading back what was said failed")
            return False
        say = ("The last things you told me: " + " / ".join(f"“{x}”" for x in lines[-3:])) if lines else "You haven't told me anything yet that I still have."
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        self._last_why = {"kind": "asked", "query": text[:80]}
        return True

    def _notes_request(self, ev, now: float) -> bool:
        """"Remember that I parked on level 3" kept; "where did I park?" answered from it -- by rule, never the model.
        Only for a line meant for ASH, never for a guest; an answer waits while a stranger is in view."""
        nt = self.notes
        if nt is None or not self._user_source(ev) or not self._meant_for_ash(ev)                 or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        text = str(getattr(ev, "text", "") or "")
        if self._taste_asked(text) and not self.taste.wants(text).get("fav"):      # ("my favorite number is 4242, remember that" is a note: a favourite is looked for here first)
            return False                          # "what do you know about my tastes": the taste ledger's (_taste_request), not the notes'
        try:
            body = nt.wants_note(text)
            if body is not None:
                say, note = nt.keep_note(body, now)
                self.undo.push(f"noting that {note.back}", lambda nid=note.id: nt.drop(nid), now)
            else:
                say = nt.recall(text, now)
                if say is None:
                    return False
                say = self._maybe_hold(say, now)
        except Exception:
            logger.exception("Notes failed")
            return False
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        self._last_why = {"kind": "notes"}
        return True

    _KIN_Q = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:so|and|but|ok(?:ay)?)[,\s]+)?(?:do\s+you\s+know\s+)?(?:who(?:['\u2019]s|\s+is|\s+are|\s+was)|whos|what(?:['\u2019]s|\s+is)|tell\s+me\s+about)\s+(?:in\s+)?"
                        r"(?:(?:the\s+)?(?P<r>[a-z]{3,12})\s+of\s+(?P<x>[A-Za-z][\w -]{1,28}?)|(?P<x2>[A-Za-z][\w -]{1,28}?)['\u2019]s\s+(?P<r2>[a-z]{3,12}))(?:\s*,\s*ash)?\W*$", re.I)

    def _kin_asked(self, text: str):
        """(the person, the word) for "who is the brother of Linda" / "who's Linda's family" about somebody ASH was told about, else None. Those are never a public page: 22, 26 and
        28 Dec Wikipedia answered them."""
        m = self._KIN_Q.match(str(text or ""))
        kb = getattr(getattr(self, "wonder", None), "kb", None)
        if m is None or kb is None:
            return None
        who, word = (m.group("x") or m.group("x2")).strip(), (m.group("r") or m.group("r2")).lower()
        try:
            if (word in ("family", "relatives", "parents", "siblings", "children", "kids") or word in remembering.ROLE_CANON) and kb.person_known(who):
                return who, word
        except Exception:
            logger.debug("kin question check failed", exc_info=True)
        return None

    def _who_options(self, subject: str, text: str):
        """Every place "who is <subject>" could be answered from, each with how well it fits (cheap checks only; the one source that
        goes online, Wikipedia, is asked last and only if it is reached)."""
        from ..nlu.arbiter import Option
        low = subject.lower()
        user = str(getattr(self.brain, "user", "") or "")
        names = {n.strip().lower() for n in [user] + [str(a) for a in (getattr(self.ash, "user_aliases", None) or ())] if n}
        from ..memory.identity import sounds_like
        own = set(names)
        names |= {"me", "myself", "the user", "user"}
        if low not in names and any(sounds_like(low, n) for n in own):
            names.add(low)                    # "Khaled" is how whisper writes "Khalid": still the person ASH talks to
        kb = getattr(self.wonder, "kb", None)
        word = re.compile(r"\b" + re.escape(low) + r"\b")
        opts = []
        if low in names:
            def ask_me():
                return self._about_me(kb) if kb is not None else (self.notes.everything() if self.notes is not None and self.notes.items else None)
            opts.append(Option("me", 1.0, "that is you", ask_me))
        try:
            said = remembering.who_is(kb, f"who is {subject}", user) if kb is not None else None
        except Exception:
            said = None
        if said:
            opts.append(Option("people", 0.9, "somebody you told me about", lambda s=said: s))
        try:
            noted = self.notes.about_name(subject) if self.notes is not None else None
        except Exception:
            noted = None
        if noted:
            opts.append(Option("notes", 0.75, "it is in what you asked me to keep", lambda s=noted: s))
        try:
            _asked = re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()
            lines = [s for s in self._user_sentences() if word.search(s.lower()) and re.sub(r"[^a-z0-9 ]", "", s.lower()).strip() != _asked      # never the question itself as the evidence (5 Dec 23:02)
                     and not re.match(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:who|what|do\s+you|can\s+you|tell\s+me|learn)\b", s, re.I)
                     and not s.rstrip().endswith("?")]          # a question of theirs says nothing about who someone is
        except Exception:
            lines = []
        _once = {}                               # 6 Dec live run: one line kept twice (as said, and in an episode) was quoted twice -- "X” / “X"
        for ln in lines:
            _once.setdefault(re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s*\[mentions:[^\]]*\]", "", ln).lower()).strip(), ln)
        lines = list(_once.values())
        if lines:
            # The episode's own "[mentions: lieth, khalid]" tag is bookkeeping, not something that was said
            recent = [re.sub(r"\s*\[mentions:[^\]]*\]", "", ln).strip()[:140] for ln in lines[-2:]]
            _rel = any(re.search(r"\bmy\s+(?:\w+\s+)?(?:brother|sister|mother|mom|father|dad|wife|husband|partner|girlfriend|boyfriend|friend|colleague|boss|cousin|uncle|aunt|son|daughter|neighbou?r|roommate|teacher|manager|dog|cat)\s+" + re.escape(low) + r"\b", ln.lower()) for ln in lines)
            _score = 0.85 if _rel else min(0.6, 0.12 * len(lines))      # 'my brother omar has a dog' says who Omar is to you: that beats a public namesake (4 Dec, live: a caliph)
            opts.append(Option("memory", _score, f"you have mentioned it {len(lines)} time(s)",
                               lambda r=recent: "From what you've said before: " + " / ".join(f"\u201c{x}\u201d" for x in r)))
        try:
            net = self.brain.concepts.net
            hits = [c for c in net.concepts.values() if getattr(c, "exemplars", None)
                    and any(word.search(t.lower()) for _, t in c.exemplars)]
        except Exception:
            hits = []
        if hits:
            ex = next(t for _, t in hits[0].exemplars if word.search(t.lower()))
            opts.append(Option("concepts", 0.3, "an idea I formed has it in it",
                               lambda e=ex: f"I've come across \u201c{subject}\u201d in things like \u201c{e[:120]}\u201d, but nothing more."))
        f = self.facts
        if f is not None and f.enabled:
            from ..agenda.facts import topic_of
            if topic_of(text) is not None and not self._kin_asked(text):
                proper = any(w[:1].isupper() for w in subject.split()) or len(subject.split()) >= 2
                opts.append(Option("wikipedia", 0.6 if proper else 0.4, "a public name" if proper else "could be a public name",
                                   lambda t=text: f.hear(t)))
        return opts

    def _who_request(self, ev, now: float) -> bool:
        """"Who is X?" / "tell me about X" / "what do you know about X": decided among identity, people, notes, earlier conversations,
        concepts and Wikipedia by how well each fits (arbiter.py), not always the same one. "I mean from your memory" re-asks from there."""
        a = getattr(self, "arbiter", None)
        if a is None or not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        from ..nlu.arbiter import loose_subject, subject_of
        text = str(getattr(ev, "text", "") or "")
        if re.search(r"\blearn\b.{0,60}\bfrom\b", text, re.I):
            return False                                       # "learn from ..." is a thing to do, not a who-question
        forced = a.correction(text, now)
        was = None
        if forced is not None:
            subject, asked, was = a.last["subject"], a.last["text"], a.last.get("source")
        else:
            subject = subject_of(text)
            if subject is None and a.who is not None and len(text.split()) <= 12:
                # not asked in a listed way: is it a who-question anyway (by meaning)? then what is it about
                v = a.who.classify(text)
                if v.label == "who_question":
                    subject = loose_subject(text)
            elif subject is not None and a.who is not None:
                a.who.learn(text, "who_question")                    # what the rule caught teaches the chooser
            if subject is None:
                return False
            asked = text
        try:
            dec = a.decide(asked, subject, self._who_options(subject, asked), force=forced, now=now)
        except Exception:
            logger.exception("Arbiter failed")
            return False
        if forced is not None:
            a.learn(forced, was)
        if dec.answer is None:
            if forced is None:
                return False                                   # nothing fits: the old rules, and the model, go on
            label = {"memory": "what you've said to me", "notes": "your notes", "people": "the people I know",
                     "concepts": "my concepts", "wikipedia": "Wikipedia", "me": "what I know about you"}.get(forced, forced)
            say = f"I looked in {label} and there's nothing about \u201c{subject}\u201d."
        else:
            say = self._maybe_hold(dec.answer, now)
        logger.info("Arbiter: %r -> %s  %s", subject, dec.source, dec.ranking[:4])
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        self._last_why = {"kind": "arbiter", "source": dec.source, "why": a.why()}
        return True

    def _about_me_request(self, ev, now: float) -> bool:
        """"What do you know about me / the user / Khalid?" and "who is my friend?": what the person asked ASH to keep, answered
        exactly as "what do you remember?" is -- not "you haven't told me anything" while the notes are there."""
        nt = self.notes
        if nt is None or not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        user = str(getattr(self.brain, "user", "") or "")
        names = [user] + [str(a) for a in (getattr(self.ash, "user_aliases", None) or ())]
        kb = getattr(self.wonder, "kb", None)

        def known(role: str) -> bool:
            try:
                return bool(kb is not None and kb.role_name(role))
            except Exception:
                return False
        try:
            say = nt.about_user(str(getattr(ev, "text", "") or ""), names, known)
            if say is None:
                return False
            if remembering.wants_identity(str(getattr(ev, "text", "") or "")) and self.wonder is not None:
                say = self._about_me(self.wonder.kb)          # not the notes alone: who they are and who they know too
            say = self._maybe_hold(say, now)
        except Exception:
            logger.exception("Notes (about the user) failed")
            return False
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        self._last_why = {"kind": "notes"}
        return True

    def _identity_request(self, ev, now: float) -> bool:
        """"Who am I?": from the name and the people on record, not the model."""
        w = self.wonder
        if w is None or not self._user_source(ev) or not remembering.wants_identity(
                str(getattr(ev, "text", "") or "")):
            return False
        if bool((getattr(ev, "meta", None) or {}).get("guest")) or not self._meant_for_ash(ev):
            return False          # a guest's voice, or the room's, is not told who the user is and who they know
        say = self._maybe_hold(self._about_me(w.kb), now)
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        return True

    def _about_me(self, kb) -> str:
        """Who they are, the people on record, what they like -- and what they told ASH to keep. Before, "what do you know about me"
        was only the list of notes, with no name and no people."""
        say = remembering.who_am_i(kb, str(getattr(self.brain, "user", "") or ""))
        try:
            if self.notes is not None and self.notes.items:
                say = say.replace(" I don't know much else about you yet.", "") + " " + self.notes.everything()
        except Exception:
            logger.debug("notes not added to the answer", exc_info=True)
        return say

    def _relations_request(self, ev, now: float) -> bool:
        """"What about my relationships?": the people ASH was told about, by rule (the model timed out three times on it)."""
        w = self.wonder
        if w is None or not self._user_source(ev) or not self._meant_for_ash(ev)                 or bool((getattr(ev, "meta", None) or {}).get("guest")) \
                or not remembering.wants_relationships(str(getattr(ev, "text", "") or "")):
            return False
        self._wonder_say(ev, type("R", (), {"say": self._maybe_hold(remembering.relationships(w.kb), now), "outcome": "desktop"})())
        self._last_why = {"kind": "memory"}
        return True

    def _who_is_request(self, ev, now: float) -> bool:
        """"Who is Linda?" for a person ASH was told about: answered from what it holds, never looked up."""
        w = self.wonder
        if w is None or not self._user_source(ev) or not self._meant_for_ash(ev)                 or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        say = remembering.who_is(w.kb, str(getattr(ev, "text", "") or ""), str(getattr(self.brain, "user", "") or ""))
        if not say:
            return False
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        self._last_why = {"kind": "memory"}
        return True

    def _taste_asked(self, text: str) -> bool:
        """Is this a question about what someone likes, for the taste ledger (checked before the jarvis labels, which read 'what do you think I like' as a recommendation)?"""
        t = getattr(self, "taste", None)
        try:
            return bool(t is not None and t.cfg.enabled and t.wants(text) is not None)
        except Exception:
            return False

    def _taste_request(self, ev, now: float) -> bool:
        """"What do I like?", "what does Ali hate?", "do I like jazz?": from
        what was said, never from the model. Not for a guest's voice."""
        t = self.taste
        if t is None or not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        try:
            say = t.answer(str(getattr(ev, "text", "") or ""), self._recent_people(now), playing=self._playing)
        except Exception:
            logger.exception("Taste question failed")
            return False
        if not say:
            return False
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        return True

    def _wonder_env(self, now: float, idle_s: Optional[float]) -> Environment:
        mood = None
        try:
            mood = self.mood_fn() if self.mood_fn else None
        except Exception:
            logger.exception("mood_fn failed")
        if mood is None and self.moments is not None:
            mood = self.moments.mood(now)       # what a mood check last heard
        flow = self.flow
        return Environment(
            idle_s=idle_s, muted=bool(self.gate.muted),
            quiet_hours=bool(self.gate._in_quiet_hours(now)), paused=bool(self.privacy.paused),
            conversation_open=address.conversation.openness(now) > 0.02,
            plan_active=self._plan_active(),
            free_moment=self._is_free_moment(now), mood=mood,
            extra={"avail": self._avail},
            activity=(f"{getattr(flow, 'subject', '')} {getattr(flow, 'process', '')}".strip()
                      if flow is not None else ""))

    def _wonder_step(self, now: float, idle_s: Optional[float], invited: bool = False) -> bool:
        """Submit the next question as an offer, if the moment allows. True if
        one was submitted."""
        w = self.wonder
        if w is None or self._wonder_inflight is not None:
            return False
        try:
            q = w.next_question(self._wonder_env(now, idle_s), now, invited=invited)
            if q is None:
                return False
            text = w.render(q, now)
            self._wonder_inflight = q.id
            self.stats["wonders_asked"] += 1
            self.submit(SensorEvent(
                source="flow", modality=Modality.TEXT, text=text, salience=0.6, ts=now,
                persistable=False,
                meta={"offer": "wonder", "offer_strength": round(0.7 + 0.15 * q.urgency, 3), "invited": invited,
                      "say": text, "wonder_id": q.id, "topic": q.kind,
                      "accept_context": f"You had just asked the user: {text}"}))
            return True
        except Exception:
            self.stats["errors"] += 1
            logger.exception("Wonder step failed")
            return False

    def _wonder_hear(self, ev, now: float):
        """Read a user utterance. Returns the Reply if the event is spent."""
        w = self.wonder
        if w is None:
            return None
        meta = getattr(ev, "meta", None) or {}
        try:
            if meta.get("dismissed"):
                return w.hear("", now, dismissed=True)
            if getattr(ev, "source", "") == "flow" or not w.hears(getattr(ev, "source", "")):
                return None
            text = getattr(ev, "text", "") or ""
            if self._heard_unsure(ev):
                # 26 Nov: "Gemini tab ... NPU" came out as "It's just my gym and I tab to ask about the MBU on your work", was taken as the answer to
                # "what is Custom TPU Prototyping?" and said back as a fact. A line the recogniser was this unsure of teaches nothing: asked again.
                if w.awaiting(now) is not None:
                    from ..memory.wondering import Reply
                    return Reply(consumed=True, say="I'm not sure I heard that right -- could you say it again?", outcome="unclear")
                return None
            ents = getattr(self.ash, "entity_memory", None)
            snap, before = snapshot(w.kb), entity_ids(ents)
            conf = meta.get("asr_conf")
            try:
                sure = conf is not None and float(conf) >= -0.3
            except (TypeError, ValueError):
                sure = False
            # A long spoken answer is read back first unless the recogniser was sure of it (and a typed one never is).
            rep = w.hear(text, now, addressed=bool(getattr(ev, "addressed", False)),
                         spoken=(str(getattr(ev, "source", "") or "").lower().removeprefix("sim:") in ("microphone", "mic", "voice") and not sure))
            if not rep.consumed:
                # Not an answer: learn what it states, note what it leaves open.
                rep.learned = w.observe(text, ev.source, now).learned
                if self.taste is not None:
                    rep.learned = list(rep.learned) + self.taste.observe(
                        text, ev.source, now, people=self._recent_people(now), playing=self._playing)
            if rep.learned:
                self.undo.push(_as_you(rep.learned[0]), restorer(w.kb, snap, ents, before), now)
            self._wonder_learn(rep.learned)
            if rep.consumed:
                self._wonder_reaction(rep, now)
            return rep
        except Exception:
            logger.exception("Wondering failed on an utterance")
            return None

    def _wonder_reaction(self, rep, now: float):
        """The user's reply to a question is a reaction to it. An addressed
        reply was already read by the reaction tracker; one heard without
        the name was not, and would otherwise be counted as silence."""
        rt = self.reactions
        if rt is None or rep.outcome == "followup":
            return
        if rt.pending and rt.pending[-1].kind == "wonder":
            outcome = {"answered": "engaged", "unclear": "engaged", "deferred": "deferred",
                       }.get(rep.outcome, "rejected")
            rt._resolve(rt.pending.pop(), outcome, now)
        if rep.outcome in ("muted", "snoozed", "dismissed") and self.learner is not None:
            self.learner.snooze("wonder", now)

    # "Do that again", "one more time", "same again": the last thing a rule did for them, done once more.
    _REDO = re.compile(r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:ok(?:ay)?|so|and|please|now)[,\s]+)*(?:(?:do|try|run|say)\s+(?:that|it|the\s+same(?:\s+thing)?)\s+again|"
                       r"(?:one|once)\s+more(?:\s+time)?|same\s+(?:again|thing)|again(?:\s+please)?|do\s+it\s+once\s+more|(?:and\s+)?(?:another\s+)?one\s+more|try(?:\s+again)?|retry)(?:\s+please)?\s*[.!?]*\s*$", re.I)

    _TRIVIAL = re.compile(r"^\W*(?:yes|yeah|yep|no|nope|ok(?:ay)?|k+|thanks?(?:\s+you)?|thank\s+you|sure|cancel|stop|never\s*mind|go\s+ahead|do\s+it|please)\W*$", re.I)

    def _remember_handled(self, ev, rep) -> None:
        """A request a RULE answered still went through ASH's mind: the user's line is kept in the brain's memory (as a model-answered one always was) so that 'what did I ask you
        yesterday' and the concepts it touched are not missing the turns that never needed the model. Only the user's own line, only a real request (not 'yes' or 'ok'), once."""
        try:
            if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")) or self._capture is not None:
                return
            t = str(getattr(ev, "text", "") or "").strip()
            if len(t.split()) < 3 or len(t) > 400 or self._TRIVIAL.match(t) or str(getattr(rep, "outcome", "")) in ("followup", "play"):
                return
            if getattr(self, "_kept_turn", None) == t:
                return
            self._kept_turn = t
            from ..memory import hygiene
            if not hygiene.keep_episode(t):
                return
            mem = getattr(getattr(self, "brain", None), "memory", None)
            if mem is None:
                return
            mem.commit_turn(t, str(getattr(rep, "say", "") or ""), str(getattr(self.brain, "user", "") or "user"), str(getattr(self.brain, "name", "") or "ASH"), importance=0.35)
            self.stats["rule_turns_kept"] = self.stats.get("rule_turns_kept", 0) + 1
        except Exception:
            logger.debug("handled turn not kept", exc_info=True)

    def _wonder_say(self, ev, rep):
        try:                                     # the use record: which handler answered (for the once-a-day tip about a feature never used)
            _n = sys._getframe(1).f_code.co_name
            if _n == "say" or (_n.endswith("_say") and _n not in ("_say", "_wonder_say")):
                _n = sys._getframe(2).f_code.co_name
            if _n.endswith("_request"):
                _u = self.__dict__.setdefault("_used_features", {})
                _u[_n] = _u.get(_n, 0) + 1
            if self._user_source(ev):
                self.misslog.route(_n[:-8] if _n.endswith("_request") else ("front" if _n == "_say" else _n), self.clock())      # which handler took the line, for the score
                self._trace_turn(ev, _n[:-8] if _n.endswith("_request") else ("front" if _n == "_say" else _n), getattr(rep, "say", ""))
        except Exception:
            pass
        if self._capture is not None:            # a step of a task: said once, all together
            self._capture.append(str(getattr(rep, "say", "") or ""))
            return
        outcome = getattr(rep, "outcome", "")
        try:
            t = str(getattr(ev, "text", "") or "").strip()
            if (outcome == "desktop" and t and len(t) <= 80 and not self._REDO.match(t) and not self._TRIVIAL.match(t) and not self._GO_AHEAD.match(t)
                    and not self._BARE_STOP.match(t) and self._user_source(ev)):   # 'go ahead' / 'stop' are not what 'try again' means
                self._last_cmd = (t, self.clock())          # what 'do that again' means
                self._wmem().put("last_command", t)
        except Exception:
            pass
        if outcome in ("watch", "desktop", "research", "briefing", "batch"):
            self._last_why = {"kind": "asked", "query": str(getattr(ev, "text", "") or "")[:80]}
        elif outcome == "followup" and self._awaiting_meaning is not None:
            self._last_why = {"kind": "correction"}
        else:
            self._last_why = {"kind": "answered"}
        self._remember_handled(ev, rep)
        meta = {"addressed": True, "source": "wonder", "attention": None, "pathway": "wonder", "outcome": outcome}
        self.unrouted.answered_elsewhere()                 # a rule, a tool or memory answered: counts toward the share the model did not
        if outcome == "play" and self.cfg.game_voice:
            meta["voice"] = self.cfg.game_voice          # games in a character voice
        try:
            if isinstance(getattr(rep, "say", None), str):
                rep.say = self.phrasebook.apply(rep.say, self.clock(), self._last_tone)
            self.response_sink(rep.say, meta)
            try:
                _wm = self._wmem()
                _wm.put("last_answer", str(rep.say or ""))
                if str(rep.say or "").rstrip().endswith("?"):
                    _wm.put("open_question", str(rep.say or ""))
            except Exception:
                pass
            tail = str(rep.say or "").rstrip()[-160:]
            # A question put to the user -- "Want me to open it?", "Shut ASH down completely? Say yes" -- is answered by a bare
            # "yes", which would otherwise read as someone else's talk (0.0, "just acknowledging") and be dropped.
            address.conversation.note_ash_spoke(self.clock(), asked=rep.outcome == "followup" or "?" in tail
                                                or bool(re.search(r"say yes", tail, re.I)))
            self.gate.note_user_turn()
        except Exception:
            logger.exception("Response sink failed")

    def _forget_span_request(self, ev, now: float) -> bool:
        """"Forget the last 10 minutes": what would go is counted and said, and asked about; a yes removes it from every store (forgetspan.py). Not undoable, so asked."""
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        from ..memory import forgetspan
        from ..nlu import yesno
        text = str(getattr(ev, "text", "") or "")
        pend = getattr(self, "_span_pending", None)
        if pend is not None and now - pend[1] <= 60.0 and self._meant_for_ash(ev) and (yesno.is_yes(text) or yesno.is_no(text)):
            self._span_pending = None
            if yesno.is_no(text):
                say = "Okay, I've kept everything."
            else:
                gone = forgetspan.wipe(self, pend[0])
                say = ("Done. I've forgotten " + forgetspan.say_counts(gone) + ".") if gone else "There was nothing from then to forget."
            self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
            return True
        if not self._meant_for_ash(ev):
            return False
        secs = forgetspan.parse(text)
        if secs is None:
            return False
        since = self.clock() - secs
        c = forgetspan.count(self, since)
        if not c:
            say = "I have nothing from then to forget."
        else:
            self._span_pending = (since, now)
            say = f"From then I have {forgetspan.say_counts(c)}. Forget all of it? It can't be undone. Say yes or no."
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "followup"})())
        return True

    def _install_note_path(self) -> Optional[str]:
        mp = getattr(self.cfg, "moments_path", None)
        return os.path.join(os.path.dirname(os.path.abspath(mp)), "install_offer.json") if mp else None

    def _missing_tools_note(self, env, now: float):
        """A free moment: the optional tools missing on this PC, offered once -- not again for a week after a no, never while one is open (doctor.py)."""
        from ..devices import doctor
        path = self._install_note_path()
        seen = dict(getattr(self, "_install_mem", None) or {})
        try:
            if path and os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    seen.update(json.load(f) or {})
        except Exception:
            pass
        if now - float(seen.get("declined_at", 0) or 0) < 7 * 86400 or now - float(seen.get("offered_at", 0) or 0) < 86400:
            return None
        try:
            checks = getattr(self, "_doctor_checks", None) or doctor.run(probes={"ollama": lambda url: []})
            q = doctor.offer(checks)
        except Exception:
            logger.debug("missing tools check failed", exc_info=True)
            return None
        if not q:
            return None
        self._install_offer = {"names": [c.fix[len("pip install "):] for c in doctor.installable(checks)], "at": now}
        self._install_seen(offered_at=now)
        return q, 0.6

    def _episode_store(self):
        """Every exchange as an episode (recall.py): when, what was said, what ASH did, the subject, the window, how it went."""
        eps = getattr(self, "_episodes", None)
        if eps is None:
            from ..memory.memrecall import Episodes
            base = getattr(self.cfg, "life_dir", None)
            eps = self._episodes = Episodes(os.path.join(base, "episodes.jsonl") if base else None, clock=lambda: self.clock())
        return eps

    _RECALL = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:what\s+do\s+you\s+remember\s+about|do\s+you\s+remember|what\s+have\s+(?:we|i)\s+(?:said|talked)\s+about|"
                         r"remind\s+me\s+what\s+(?:we|i)\s+said\s+about)\s+(?P<x>.{2,60}?)\W*$", re.I)

    def _remember_about_request(self, ev, now: float) -> bool:
        """"What do you remember about the Pi?": one recall over every store (recall.py), each hit said with where it came from."""
        m = self._RECALL.match(str(getattr(ev, "text", "") or ""))
        if not m or not self._meant_for_ash(ev) or re.match(r"(?:my|our|your)\b", m.group("x"), re.I):
            return False                                           # "my idea" / "your name" belong to the claims and identity handlers
        from ..memory.memrecall import recall
        hits = [h for h in recall(self, m.group("x"), k=4, before=now - 1) if h.sure]
        if not hits:
            line = f"I don't remember anything about {m.group('x')} yet."
        else:
            import datetime as _dt
            parts = []
            for h in hits[:3]:
                when = (" (" + _dt.datetime.fromtimestamp(h.at).strftime("%d %b") + ")") if h.at > 1e9 else ""
                parts.append(h.text + when)
            line = "Here's what I have: " + "; ".join(parts) + "."
        self._wonder_say(ev, type("R", (), {"say": line, "outcome": "answered"})())
        self._last_why = {"kind": "memory"}
        return True

    def _mind_state_path(self) -> Optional[str]:
        base = getattr(self.cfg, "life_dir", None)
        return os.path.join(base, "mind_state.json") if base else None

    def _mind_state_load(self) -> None:
        """What was learned about the person and about ASH's own parts survives a restart (brain-50-changes.md #48): the dial, the kinds of tail taken up, held-back handlers."""
        if getattr(self, "_mind_loaded", False):
            return
        self._mind_loaded = True
        p = self._mind_state_path()
        if not p or not os.path.exists(p):
            return
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f) or {}
            us = getattr(self, "_userstate", None)
            if us is not None and "engagement" in d:
                us.engagement = float(d["engagement"])
                us.pinned_until = float(d.get("pinned_until", 0.0))
            tl = getattr(self, "_tails", None)
            if tl is not None:
                tl.offered.update(d.get("tails_offered") or {})
                tl.accepted.update(d.get("tails_accepted") or {})
            rec = self.__dict__.setdefault("_rewards", {})
            for k, n in (d.get("rewards") or {}).items():
                key, _, route = k.partition("|")
                rec[(key, route)] = int(n)
        except Exception:
            logger.debug("mind state load failed", exc_info=True)

    def _mind_state_save(self) -> None:
        p = self._mind_state_path()
        if not p:
            return
        try:
            us, tl = getattr(self, "_userstate", None), getattr(self, "_tails", None)
            d = {"engagement": getattr(us, "engagement", None), "pinned_until": getattr(us, "pinned_until", 0.0),
                 "tails_offered": getattr(tl, "offered", {}), "tails_accepted": getattr(tl, "accepted", {}),
                 "rewards": {f"{k}|{r}": n for (k, r), n in (getattr(self, "_rewards", None) or {}).items() if n}}
            if us is None:
                d.pop("engagement")
            os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
            with open(p + ".tmp", "w", encoding="utf-8") as f:
                json.dump(d, f)
            os.replace(p + ".tmp", p)
        except Exception:
            logger.debug("mind state save failed", exc_info=True)

    def _slow_note(self, cold: bool) -> str:
        """Why a model call may have been slow, in words, for the digest: the model had to be loaded, the machine was squeezed, memory or CPU were high."""
        bits = []
        if cold:
            bits.append("the model had to be loaded first")
        try:
            g = self.governor.status() if self.governor is not None else None
            if g and g.get("squeezed"):
                bits.append("the machine was squeezed" + (f" ({g['why']})" if g.get("why") else ""))
            elif g:
                if (g.get("memory") or 0) >= 85:
                    bits.append(f"memory was at {g['memory']:.0f}%")
                if (g.get("cpu") or 0) >= 90:
                    bits.append(f"CPU was at {g['cpu']:.0f}%")
        except Exception:
            pass
        return "; ".join(bits)

    UNDO_ALL_S = 300.0

    _UNDO_ALL = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:please\s+)?(?:undo|reverse|take\s+back|revert)\s+(?:all\s+(?:of\s+)?(?:that|those|it|this)|everything(?:\s+you\s+(?:just\s+)?did)?|all\s+(?:the\s+)?(?:steps|changes))\W*$", re.I)

    def _forget_request(self, ev, now: float) -> bool:
        """"Undo that" reverses what ASH last learned or set up; "forget what I
        said about Omar" removes a subject from what ASH believes."""
        if not self._user_source(ev) or not self._meant_for_ash(ev):
            return False                          # a "scratch that" / "forget about Omar" overheard from a TV undoes nothing
        text = str(getattr(ev, "text", "") or "")
        if self._UNDO_ALL.match(text):
            # "Undo all of that": every step of the last few minutes, newest first (176 in ideas-2026-12-06-more.md) -- it went to the model, which undid nothing.
            since = now - self.UNDO_ALL_S
            labels = [label for label, _k, age, undone in self.undo.recent(20, now) if not undone and age <= self.UNDO_ALL_S]
            n = self.undo.undo_since(since)
            say = (f"Undid {n} thing{'s' if n != 1 else ''}: " + "; ".join(l.rstrip(".") for l in labels[:n]) + ".") if n else "There's nothing from the last few minutes to undo."
        elif wants_undo(text):
            say = self.undo.undo(now)
        else:
            subject = wants_forget(text)
            if subject is None:
                return False
            tk = self.tasks
            if tk is not None:
                from ..agenda.tasks import _norm as _task_norm
                if _task_norm(subject) in tk.saved:
                    return False          # "forget start work" is a saved task: tasks.py forgets it, not the memory
            say = self._forget_memory(subject, now)
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        return True

    def _forget_memory(self, subject: str, now: float) -> str:
        """Forget what the memory holds about `subject` (people, facts, notes) and say what went."""
        w = self.wonder
        gone = forget_subject(subject, kb=(w.kb if w else None),
                              entities=getattr(self.ash, "entity_memory", None), wonderer=w, now=now,
                              episodic=getattr(self.ash, "episodic_memory", None), concepts=getattr(self.ash, "concepts", None))
        if self.notes is not None:
            gone = list(gone) + [f"the note that {n}" for n in self.notes.forget(subject)]
        return (f"Forgotten: {', '.join(gone)} -- for {subject}." if gone else f"I don't have anything about {subject} to forget.")

    def _note_reaction(self, offer, outcome: str, now: float):
        if self.remarks is not None:
            self.remarks.reacted(getattr(offer, "text", ""), outcome, getattr(offer, "kind", ""), now)
        # Learn per specific thing, not only per broad kind: a joke waved off
        # three times benches jokes, not every free-moment remark.
        kind, topic = str(getattr(offer, "kind", "") or ""), str(getattr(offer, "topic", "") or "")
        try:
            if kind == "wonder" and self.wonder is not None and topic:
                if self.wonder.backoff.note(topic, outcome, now) or outcome in ("accepted", "engaged"):
                    self.wonder._touch()
            elif kind == "moment" and self.moments is not None and topic:
                self.moments.backoff.note(topic, outcome, now)
        except Exception:
            logger.exception("Backoff failed")

    def _compile_entity_facets(self):
        """Entities get facets (how often, since when, the relationship, what they like, what was said around them) -- src/daemon/memory/facets.py."""
        try:
            from ..memory.facets import compile_facets
            store = getattr(getattr(self.ash, "entity_memory", None), "store", None)
            eps = getattr(getattr(getattr(self.ash, "episodic_memory", None), "store", None), "episodes", None) or {}
            if store is None:
                return
            n = compile_facets(store, list(eps.values())[-5000:], getattr(self.wonder, "kb", None), self.clock())
            if n:
                logger.info("Entity facets compiled for %d entities", n)
        except Exception:
            logger.exception("Compiling entity facets failed")

    _FREE_Q = re.compile(
        r"\b(?:free\s+(?:moment|time|minute)|spare\s+(?:moment|time|minute)|got\s+a\s+(?:minute|moment)|i'?m\s+free(?:\s+now)?|"
        r"i\s+am\s+free(?:\s+now)?|nothing\s+to\s+do)\b", re.I)

    # "This is a free moment." said on its own (26 Nov: matched neither pattern and waited 50 s for the model): the invitation itself.
    _FREE_BARE = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:ok(?:ay)?|so|well)[,\s]+)?(?:this\s+is|it'?s|it\s+is|i\s+have|i'?ve\s+got|i\s+got|we\s+have)?\s*"
                            r"(?:a\s+)?(?:free\s+moment|free\s+minute|spare\s+moment|bit\s+of\s+free\s+time)(?:\s+(?:now|here|ash))?\s*[.!]*\s*$|"
                            r"^\W*(?:(?:hey\s+)?ash[,\s]+)?i'?m\s+free(?:\s+(?:now|for\s+a\s+bit|for\s+a\s+while))?\s*[.!]*\s*$|"
                            r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:go\s+ahead\s+and|please|you\s+can|just|ok(?:ay)?)[,\s]+)*ask(?:\s+me)?(?:\s+(?:something|a\s+question|anything|then|now|a\s+few|your\s+questions?))?(?:[,\s]+ash)?\s*[.!?]*\s*$", re.I)

    _FREE_ASK = re.compile(
        r"\b(?:what|anything|something|any\s+questions?|got\s+any|do\s+you\s+have|have\s+you\s+got|in\s+store|for\s+me|ask\s+me|"
        r"tell\s+me|say)\b", re.I)

    # "What are you saving for me?" / "what's in your queue" / "clear your queue": the free-moment system made visible -- what is waiting (questions,
    # a briefing owed), and a way to drop it. By rule, from the wonder store and the briefings: no model.
    _SAVED_LIST = re.compile(
        r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:so[,\s]+|ok(?:ay)?[,\s]+)?(?:"
        r"what(?:'s|\s+is|\s+are)?\s+(?:you(?:'re|\s+are)?\s+)?(?:saving|holding|keeping|saved|queued)(?:\s+up)?(?:\s+(?:for\s+me|for\s+later|for\s+a\s+free\s+moment))?"
        r"|what\s+(?:questions|things)\s+(?:do\s+you\s+have\s+)?(?:saved|queued|waiting|lined\s+up)(?:\s+(?:for\s+me|up))?"
        r"|what(?:'s|\s+is)\s+in\s+(?:your|the)\s+(?:queue|store)|(?:list|show)\s+(?:me\s+)?(?:your\s+|the\s+)?(?:saved|queued)\s+(?:questions|things|stuff)"
        r"|(?:how\s+many|any)\s+questions\s+(?:do\s+you\s+have|are\s+(?:saved|waiting)|saved\s+up)(?:\s+for\s+me)?)\s*[?.!]*\s*$", re.I)

    _SAVED_CLEAR = re.compile(
        r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:please\s+)?(?:clear|empty|drop|forget|throw\s+away|delete)\s+(?:all\s+)?(?:(?:of\s+)?(?:your|the)\s+)?"
        r"(?:queue|saved\s+(?:questions|things)|questions\s+(?:you(?:'ve|\s+have)\s+)?saved|(?:those|the|your)\s+(?:saved\s+)?questions)(?:\s+(?:you\s+saved|you\s+have))?\s*[.!]*\s*$", re.I)

    def _saved_request(self, ev, now: float) -> bool:
        if (self.wonder is None or not self._user_source(ev) or not self._meant_for_ash(ev)
                or bool((getattr(ev, "meta", None) or {}).get("guest"))):
            return False
        from src.senses.mic import MicrophoneSensor
        text = str(getattr(ev, "text", "") or "")
        t = MicrophoneSensor.strip_address(text) or text
        if len(t) > 90:
            return False
        if self._SAVED_CLEAR.match(t):
            try:
                n = len(self.wonder.pending())
                self.wonder.clear()
            except Exception:
                return False
            say = (f"Dropped {n} saved question{'s' if n != 1 else ''}." if n else "There was nothing saved up.")
        elif self._SAVED_LIST.match(t):
            try:
                rows = self.wonder.pending()
            except Exception:
                return False
            owed = ""
            try:
                b = self.briefings
                due = b.due(now) if b is not None else ""
                owed = f" and the {due} briefing is waiting for a pause" if due else ""
            except Exception:
                owed = ""
            if not rows:
                say = f"No questions saved up{owed}." if owed else "Nothing saved up for a free moment."
            else:
                subs = [str(r.get("subject") or r.get("kind") or "something") for r in rows]
                shown = ", ".join(dict.fromkeys(subs[:5]))
                say = (f"{len(rows)} question{'s' if len(rows) != 1 else ''} saved up -- about {shown}"
                       + ("..." if len(rows) > 5 else "") + f"{owed}. Say “clear your queue” to drop them.")
        else:
            return False
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "moment"})())
        self._last_why = {"kind": "asked", "query": text[:80]}
        return True

    def _away_request(self, ev, now: float) -> bool:
        """"What's new?", "what did I miss?", "catch me up": from what really happened since they left -- the reminders that fired, the questions
        saved, a shutdown, the window left open -- never the model's guess (away.py)."""
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        from ..companion import away
        if not away.asks_digest(str(getattr(ev, "text", "") or "")):
            return False
        d = self.dwell
        back = getattr(d, "last_back", None) if d is not None else None
        since = back.since if back is not None else max(getattr(self, "started_at", 0.0) or 0.0, now - 3 * 3600.0)
        self._wonder_say(ev, type("R", (), {"say": away.digest(self, since, now), "outcome": "desktop"})())
        self._last_why = {"kind": "asked", "query": str(getattr(ev, "text", ""))[:80]}
        return True

    def _working_request(self, ev, now: float) -> bool:
        """"What am I working on?", "what have I been working on today / this week": from the stretches ASH keeps about the user's own windows
        (working.py) -- it went to the model, which answered "Khalid, who you mentioned is Immortal"."""
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        from .. import working
        text = str(getattr(ev, "text", "") or "")
        how = working.parse_time(text)
        if how is not None and getattr(self, "activity", None) is not None:
            say = working.answer_time(self, how[0], how[1], how[2], now)
            self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
            self._last_why = {"kind": "asked", "query": text[:80]}
            return True
        kind = working.parse(text)
        if kind is None:
            return False
        say = working.answer(self, kind, now, fallback=False)
        if not say:
            if self.dwell is not None and self.dwell.parse(text) is not None:
                return False                      # nothing in the activity record: the per-window answer is better than none
            say = working.answer(self, kind, now)
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        self._last_why = {"kind": "asked", "query": text[:80]}
        return True

    def _recent_people(self, now: float) -> List[str]:
        """Names that came up lately, newest last: who "he" and "she" are."""
        c = getattr(self, "context", None)
        try:
            return [n for t, n in c.people if now - t <= c.window_s] if c is not None else []
        except Exception:
            return []

    def _where_was_i_request(self, ev, now: float) -> bool:
        """"Where was I?": what you were doing before the last break of ten minutes or more, from the episodes (brain-50-changes.md #30)."""
        if not self._WHERE_WAS_I.match(str(getattr(ev, "text", "") or "")) or not self._meant_for_ash(ev):
            return False
        items = [e for e in self._episode_store().items if e["at"] < now - 1 and e.get("sure", True)]
        if not items:
            return False
        last = items[-1]
        for a, b in zip(items[-2::-1], items[::-1]):
            if b["at"] - a["at"] >= 600:
                last = a
                break
        when = __import__("datetime").datetime.fromtimestamp(last["at"]).strftime("%H:%M")
        bits = [f"at {when} you asked “{last['heard'][:80]}”"]
        if last.get("where"):
            bits.append(f"in {last['where'][:40]}")
        if last.get("topic"):
            bits.append(f"about {last['topic']}")
        self._wonder_say(ev, type("R", (), {"say": "Before the break, " + " ".join(bits) + ".", "outcome": "answered"})())
        return True

    def _wmem(self):
        """Working memory: a few fading slots (topic, last answer, last command, open question, screen target, task) -- situation.py."""
        wm = getattr(self, "_wm", None)
        if wm is None:
            from ..nlu.turnstate import WorkingMemory
            wm = self._wm = WorkingMemory(clock=lambda: self.clock())
        return wm

    def _ustate(self):
        """The one record of how the person is now (userstate.py): the engagement dial and the mood, read by whatever decides how much ASH says."""
        us = getattr(self, "_userstate", None)
        if us is None:
            from ..companion.userstate import UserState
            us = self._userstate = UserState(clock=lambda: self.clock())
            self._mind_state_load()
        return us

    def _discovery(self):
        """What ASH has worked out from its reading and from what it was told, apart from what it was told (discovery.py)."""
        d = self.__dict__.get("_discovery_obj")
        if d is None:
            from ..memory.discovery import Discovery
            d = self.__dict__["_discovery_obj"] = Discovery(self.graph, clock=lambda: self.clock())
        return d

    def _reexplain_reply_step(self, ev, now: float) -> bool:
        """The answer to "when should I use X?" -- only while that question is open (route_tuner.reexplain_reply)."""
        from . import route_tuner
        say = route_tuner.reexplain_reply(self, ev, now)
        if not say:
            return False
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        return True

    def _study(self):
        """The one scheduler for learning while the person is away (study_scheduler.py)."""
        s = self.__dict__.get("_study_obj")
        if s is None:
            from ..learn.study_scheduler import StudyScheduler
            base = getattr(self.cfg, "life_dir", None)
            s = self.__dict__["_study_obj"] = StudyScheduler(self, os.path.join(base, "study_log.json") if base else None)
        return s

    def _study_request(self, ev, now: float) -> bool:
        """"What did you learn?", "forget that", "keep that" about what was studied while away; anything else falls through."""
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        from ..learn import study_scheduler
        kind = study_scheduler.parse(str(getattr(ev, "text", "") or ""))
        if kind is None:
            return False
        say = self._study().answer(kind, now)
        if not say:
            return False
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "answered"})())
        return True

    def _growth_step(self, now: float, idle_s) -> None:
        """While the person is away: ask about a route that keeps being corrected. The learning itself is the study scheduler's."""
        if idle_s is None or idle_s < 120.0:
            return
        from . import route_tuner
        try:
            route_tuner.offer_ask(self, time.time(), idle_s)           # a route that keeps being corrected: ask the person to say when it should be used
        except Exception:
            logger.debug("misfire ask failed", exc_info=True)

