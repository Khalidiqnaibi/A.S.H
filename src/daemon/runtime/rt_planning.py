"""AmbientRuntime: planning (moved from ambient.py)."""

from __future__ import annotations

import logging
from typing import Any
from typing import Dict
from typing import List
from src.senses.base import Modality
from typing import Optional
from src.senses.base import SensorEvent
from ..agenda.briefing import asked_for_briefing
from ..companion import digest as digest_mod
from ..agenda import net as net_mod
import os
from ..voice import personas
import re
from ..voice import rituals
import tempfile
import time
from ..voice import voicectl
from .rt_common import _ADVICE, _STORAGE

logger = logging.getLogger("ash.daemon.ambient")


class PlanningMixin:
    CONVERSATION_HOLD_S = 90.0                   # no unprompted moment within this long of the person last speaking to ASH

    def _moment_step(self, now: float, idle_s: Optional[float], invited: bool = False) -> bool:
        """In a free moment, pick the best thing to do with it and offer it.
        True if something was submitted."""
        m = self.moments
        if m is None or self._moment_inflight is not None or self._wonder_inflight is not None:
            return False
        if not invited and now - float(getattr(self, "_last_said_t", 0.0) or 0.0) < self.CONVERSATION_HOLD_S:
            # 4 Dec 19:40: "You've been on the drawio 25 minutes..." came in the middle of a complaint about ASH's answers. A conversation still going is not a free moment.
            return False
        try:
            env = self._wonder_env(now, idle_s)
            c = m.pick(env, now, invited=invited)
            if c is None:
                return False
            q = c.data.get("wonder")
            if q is not None:
                self._wonder_inflight = q.id
                self.stats["wonders_asked"] += 1
                meta = {"offer": "wonder", "offer_strength": round(0.7 + 0.15 * q.urgency, 3), "invited": invited,
                        "say": c.text, "wonder_id": q.id, "topic": q.kind,
                        "accept_context": f"You had just asked the user: {c.text}"}
            else:
                self._moment_inflight = c.activity
                meta = {"offer": "moment", "offer_strength": round(0.5 + 0.2 * c.score, 3), "invited": invited,
                        "say": c.text, "moment": c.activity, "topic": c.activity,
                        "accept_context": f"You had just said: {c.text}"}
            self.submit(SensorEvent(source="flow", modality=Modality.TEXT, text=c.text,
                                    salience=0.5, ts=now, persistable=False, meta=meta))
            return True
        except Exception:
            self.stats["errors"] += 1
            logger.exception("Free-moment step failed")
            return False

    # ------------------------------------------------------------------
    # Wondering
    # ------------------------------------------------------------------
    def _briefing_step(self, now: float, idle_s: Optional[float]) -> bool:
        """Offer the briefing that is owed: the morning one as soon as the
        user is back at the computer and pauses, the evening one at a free
        moment. True if one was submitted."""
        b = self.briefings
        if (b is None or idle_s is None or self._briefing_inflight is not None
                or self._moment_inflight is not None or self._wonder_inflight is not None):
            return False
        try:
            kind = b.due(now)
            if not kind:
                return False
            env = self._wonder_env(now, idle_s)
            if env.muted or env.quiet_hours or env.paused or env.conversation_open or env.plan_active:
                return False
            if kind == "morning" and not (5.0 <= idle_s <= 120.0):
                return False                     # not typing, and not away
            if kind == "evening" and not env.free_moment:
                return False
            text = b.compose(kind, now)
            if not text:
                b.mark(kind, now, said=False)    # nothing to say today: not again
                return False
            self._briefing_inflight = kind
            self.submit(SensorEvent(source="flow", modality=Modality.TEXT, text=text, salience=0.6, ts=now,
                                    persistable=False,
                                    meta={"offer": "briefing", "offer_strength": 0.9, "say": text,
                                          "briefing": kind, "topic": "briefing",
                                          "accept_context": f"You had just said: {text}"}))
            return True
        except Exception:
            self.stats["errors"] += 1
            logger.exception("Briefing step failed")
            return False

    def _watch_step(self, now: float):
        """Say what a watch found. The user asked for it, so neither the
        hourly budget nor a pause is needed -- but muted, paused or quiet
        hours keep it until they are over, rather than losing it."""
        w = self.watcher
        if w is None:
            return
        try:
            self._watch_pending.extend(w.tick(now))
        except Exception:
            self.stats["errors"] += 1
            logger.exception("Watch tick failed")
        if not self._watch_pending:
            return
        if self.gate.muted or self.privacy.paused or self.gate._in_quiet_hours(now):
            return
        if self.media is not None:
            self.media.cue("alert")
        while self._watch_pending:
            text = self._watch_pending.pop(0)
            self._last_why = {"kind": "watch", "what": w.fired_what.get(text, "that happened")}
            if text.startswith("Your disk is filling up"):
                self._disk_warned_at = now
            try:
                self.response_sink(text, {"addressed": False, "source": "watch",
                                          "attention": None, "pathway": "watch"})
            except Exception:
                logger.exception("Response sink failed")

    def _storage_request(self, ev, now: float) -> bool:
        """Disk space advice, without the model: asked about outright ("how do
        I free up space?"), or "what do you recommend?" not long after ASH
        said the disk was filling up."""
        w = self.watcher
        if w is None or not self._user_source(ev):
            return False
        text = str(getattr(ev, "text", "") or "").strip()
        if not text or len(text) > 120:
            return False
        if re.match(r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:please\s+)?(?:remind|text|message|tell|send|note|remember|write|email)\b", text, re.I):
            return False          # a request for the reminder, the message, the note: not the disk's, whatever words are in it
        asked = bool(_STORAGE.search(text))
        follow = bool(_ADVICE.match(text)) and now - getattr(self, "_disk_warned_at", -1e18) <= 3 * 3600
        if not (asked or follow):
            return False
        try:
            say = w.disk_advice(now)
        except Exception:
            logger.exception("Disk advice failed")
            return False
        if not say:
            return False
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        return True

    def _watch_request(self, ev, now: float) -> bool:
        """"Tell me when the download finishes": set up, and acknowledged
        without the model."""
        w = self.watcher
        if w is None or not self._user_source(ev) or not self._meant_for_ash(ev) or self._is_guest(ev):
            return False
        try:
            before = set(w.watches)
            say = w.hear(str(getattr(ev, "text", "") or ""), now)
        except Exception:
            logger.exception("Reading a watch request failed")
            return False
        if not say:
            return False
        for wid in set(w.watches) - before:
            wt = w.watches[wid]
            self.undo.push(f"watching for {wt.what}",
                           lambda wt=wt: (setattr(wt, "status", "cancelled"), w.save()), now)
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "watch"})())
        return True

    def _toast_step(self, now: float) -> None:
        """New Windows notifications (only when switched on): offered as a remark, so focus, games, calls, quiet hours and a mute hold them."""
        t = self.toasts
        if t is None or not t.enabled or now - getattr(self, "_toasts_at", 0.0) < 30.0 or self.privacy.paused:
            return
        self._toasts_at = now
        new = t.poll()
        if not new:
            return
        say = t.line(new)
        self.submit(SensorEvent(source="flow", modality=Modality.TEXT, text=say, salience=0.6, urgency=0.4, ts=now, persistable=False,
                                meta={"offer": "situation", "offer_strength": 0.8, "say": say, "topic": "notification", "situation": "notification"}))

    def _limit_step(self, now: float) -> None:
        """A limit the person set ("tell me after 30 minutes of YouTube"), checked once a minute and said once -- they asked for it."""
        if not self.limits.items or now - getattr(self, "_limits_at", 0.0) < 60.0 or self.gate.muted or self.privacy.paused:
            return
        self._limits_at = now
        for line in self.limits.due(self, time.time()):
            try:
                self.response_sink(line, {"addressed": False, "source": "limit", "attention": None, "pathway": "wonder", "outcome": "limit"})
            except Exception:
                logger.exception("Limit line failed")

    def _download_offer_step(self, now: float) -> None:
        """A download that has been going two minutes, with no watch on it: offered once -- "want me to tell you when it's done?"."""
        w = self.watcher
        if w is None or now - getattr(self, "_dl_at", 0.0) < 60.0:
            return
        self._dl_at = now
        try:
            if any(x.kind == "download" for x in w.active()):
                return
            listing = w.probe.listdir(w.cfg.downloads_dir) or {}
        except Exception:
            return
        from ..agenda.watch import PARTIAL
        parts = sorted(n for n in listing if n.lower().endswith(PARTIAL))
        seen = getattr(self, "_dl_seen", {})
        self._dl_seen = {n: seen.get(n, now) for n in parts}
        offered = getattr(self, "_dl_offered", set())
        ripe = [n for n in parts if now - self._dl_seen[n] >= 120.0 and n not in offered]
        if not ripe:
            return
        self._dl_offered = offered | set(parts)
        self._dl_pending = now
        say = "That download's still going -- want me to tell you when it's done?"
        self.submit(SensorEvent(source="flow", modality=Modality.TEXT, text=say, salience=0.6, urgency=0.3, ts=now, persistable=False,
                                meta={"offer": "situation", "offer_strength": 0.8, "say": say, "topic": "download", "situation": "download"}))

    # ---- doing.py: a calendar to write to, tidy downloads, scripts, research write-ups ---------------------------------------------------------------
    def _doing_request(self, ev, now: float) -> bool:
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        text = str(getattr(ev, "text", "") or "").strip()
        if not text or len(text) > 160 or not self._meant_for_ash(ev):
            return False
        from .. import doing
        from ..nlu import yesno

        def say(line: str, outcome: str = "desktop") -> bool:
            self._wonder_say(ev, type("R", (), {"say": line, "outcome": outcome})())
            return True
        folder = getattr(self, "_downloads_dir", None) or os.path.join(os.path.expanduser("~"), "Downloads")
        pend = getattr(self, "_doing_pending", None)
        if pend is not None and now - pend["at"] > 120.0:
            pend = self._doing_pending = None
        if pend is not None and (yesno.is_yes(text) or yesno.is_no(text)):
            self._doing_pending = None
            if yesno.is_no(text):
                return say("Okay, I'll leave it.")
            k = pend["kind"]
            if k == "tidy":
                n, undo = doing.tidy_do(pend["plan"])
                self.undo.push("tidying downloads", undo, now)
                return say(f"Done -- moved {n} file{'s' if n != 1 else ''}. Say “undo that” to put them back.")
            if k == "dupes":
                n, undo = doing.move_dupes_aside(pend["groups"], folder)
                self.undo.push("moving duplicates aside", undo, now)
                return say(f"Moved {n} extra cop{'y' if n == 1 else 'ies'} into _duplicates.")
            if k == "cal":
                e = pend["event"]
                path = self._ics_path()
                undo = doing.append_event(path, e["title"], e["start"], e["end"])
                self.undo.push("a calendar event", undo, now)
                self._calendar_reload(path)
                return say(f"Added {e['title']} on {e['start'].strftime('%A at %H:%M')}.")
            if k == "script":
                return say(self._scripts().run(pend["name"]))
        e = doing.parse_event(text, time.time())
        if e is not None:
            clash = []
            try:
                clash = doing.conflicts(self.calendar.events_on(e["start"].date()) if self.calendar is not None else [], e["start"], e["end"])
            except Exception:
                pass
            self._doing_pending = {"kind": "cal", "event": e, "at": now}
            return say(f"{e['title']} on {e['start'].strftime('%A at %H:%M')}" + (f" -- but you have {clash[0].summary} at {clash[0].start.strftime('%H:%M')}" if clash else "")
                       + ". Add it?")
        if doing.asks_tidy(text):
            plan = doing.tidy_plan(folder, time.time())
            if plan:
                self._doing_pending = {"kind": "tidy", "plan": plan, "at": now}
            return say(doing.tidy_say(plan))
        if doing.asks_dupes(text):
            groups = doing.find_dupes(folder)
            if groups:
                self._doing_pending = {"kind": "dupes", "groups": groups, "at": now}
            return say(doing.dupes_say(groups))
        if re.match(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?move\s+the\s+duplicates\s+aside\W*$", text, re.I):
            groups = doing.find_dupes(folder)
            if not groups:
                return say("No duplicates in your Downloads.")
            self._doing_pending = {"kind": "dupes", "groups": groups, "at": now}
            return say(f"Move the extra copies from {len(groups)} set{'s' if len(groups) != 1 else ''} into a _duplicates folder?")
        S = self._scripts()
        reg = S.register(text)
        if reg is not None:
            self.undo.push("a script", reg[1], now)
            return say(reg[0])
        ls = S.last_say(text)
        if ls:
            return say(ls, "answer")
        name = S.which(text)
        if name:
            self._doing_pending = {"kind": "script", "name": name, "at": now}
            return say(f"Run {os.path.basename(S.items[name])}? Say yes and I'll start it.")
        q = doing.parse_writeup(text)
        if q:
            return say(self._write_research(q, now))
        return False

    def _scripts(self):
        S = getattr(self, "_script_book", None)
        if S is None:
            from ..doing import Scripts
            base = getattr(self.cfg, "life_dir", None)
            S = self._script_book = Scripts(os.path.join(base, "scripts.json") if base else None, clock=lambda: self.clock())
        return S

    def _ics_path(self) -> str:
        base = getattr(self.cfg, "life_dir", None) or tempfile.gettempdir()
        return os.path.join(base, "ash-calendar.ics")

    def _calendar_reload(self, path: str) -> None:
        cal = self.calendar
        if cal is None:
            return
        if path not in cal.cfg.files:
            cal.cfg.files = tuple(cal.cfg.files) + (path,)
        cal._mtimes.pop(os.path.expanduser(path), None)
        cal.refresh()

    def _write_research(self, topic: str, now: float) -> str:
        from .. import doing
        from ..activity import norm
        qn = norm(topic)
        secs: Dict[str, list] = {"What I have": [], "From your notes": [], "Seen on screen": [], "Your files": [], "Samsung Notes": [], "Wikipedia": []}
        kb = getattr(getattr(self, "wonder", None), "kb", None)
        try:
            for t in (kb.terms or {}).values():
                if qn in norm(str(t.get("term")) + " " + str(t.get("definition"))):
                    secs["What I have"].append(f"{t.get('term')}: {t.get('definition')}")
            for p in (kb.people or {}).values():
                if qn in norm(p.get("name")):
                    secs["What I have"].append(f"{p.get('name')} is your {p.get('relation')}")
        except Exception:
            pass
        try:
            secs["From your notes"] = [n.back for n in (getattr(self.notes, "items", None) or []) if qn in norm(n.said)]
        except Exception:
            pass
        try:
            for it in reversed(self._life().screen.items):
                if qn in norm(it["text"]):
                    i = norm(it["text"]).find(qn)
                    secs["Seen on screen"].append(f"{time.strftime('%d %b %H:%M', time.localtime(it['t']))} in {it.get('app') or 'the screen'}: …{it['text'][max(0, i - 40): i + 140]}…")
                if len(secs["Seen on screen"]) >= 5:
                    break
        except Exception:
            pass
        try:
            if self.filesearch is not None:
                secs["Your files"] = [h.entry.path for h in self.filesearch.search(topic, now, n=5)]
        except Exception:
            pass
        try:
            if self.samsung is not None and self.samsung.db.available:
                for n in self.samsung.db.search(topic, 4):
                    secs["Samsung Notes"].append(f"{n.get('title') or 'untitled'}: {self.samsung.db.text_of(n['uuid'])[:160]}")
        except Exception:
            pass
        try:
            if getattr(self, "facts", None) is not None and self.facts.enabled:
                w = self.facts.hear(f"what is {topic}")          # only when online; an offline machine just leaves this section out
                if w and "(Wikipedia)" in w:
                    secs["Wikipedia"] = [w]
        except Exception:
            pass
        body = doing.compile_research(topic, secs, time.time())
        path = doing.write_doc(os.path.join(os.path.expanduser("~"), "Documents", "ASH"), topic, body)
        found = sum(len(v) for v in secs.values())
        return f"Wrote {os.path.basename(path)} in Documents/ASH -- {found} item{'s' if found != 1 else ''} from {sum(1 for v in secs.values() if v)} place{'s' if sum(1 for v in secs.values() if v) != 1 else ''}."

    def _exam_briefing(self, kind: str, now: float) -> Optional[str]:
        """'Your NoSQL exam is in 3 days.' -- in the morning briefing, from the exams the person mentioned (follow-ups), the next seven days."""
        if kind != "morning" or self.followups is None:
            return None
        try:
            with self.followups._lock:
                rows = [f for f in self.followups.items.values() if f.status == "pending" and re.search(r"\b(?:exam|exams|final|finals|midterm|test|quiz)\b",
                                                                                                      f.noun + " " + f.what, re.I)
                        and 0 < f.start - now <= 7 * 86400]
        except Exception:
            return None
        if not rows:
            return None
        from datetime import date
        f = min(rows, key=lambda f: f.start)
        days = (date.fromtimestamp(f.start) - date.fromtimestamp(now)).days
        when = "today" if days <= 0 else "tomorrow" if days == 1 else f"in {days} days"
        what = f.what[0].upper() + f.what[1:]
        more = f" ({len(rows) - 1} more this week)" if len(rows) > 1 else ""
        return f"{what} is {when}{more}."

    def _planning_request(self, ev, now: float) -> bool:
        """Planning and separating tasks (planning.py): 'break this down' (3-7 ordered sub-tasks from a learned plan, else the model once; kept in a project only on a yes), 'what's next', 'what's blocking me',
        'I'm done with the first one', 'give each of those 25 minutes' (time boxes into the timetable), 'how long will this take'."""
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")) or not self._meant_for_ash(ev):
            return False
        from ..agenda import planning
        from ..memory import projects
        from ..nlu import yesno
        text = str(getattr(ev, "text", "") or "").strip()
        if not text or len(text) > 300:
            return False
        if getattr(self, "projects", None) is None:
            base = getattr(self.cfg, "corpus_path", None)
            self.projects = projects.Projects(os.path.join(os.path.dirname(base), "projects.json") if base else None, clock=lambda: self.clock())
        pj = self.projects

        def say(line: str) -> bool:
            self._wonder_say(ev, type("R", (), {"say": line, "outcome": "desktop"})())
            self._last_why = {"kind": "planning"}
            return True
        pend = getattr(self, "_plan_pending", None)
        if pend is not None and now - pend[2] <= 120.0 and (yesno.is_yes(text) or yesno.is_no(text)):
            self._plan_pending = None
            if yesno.is_no(text):
                return say("Okay, I won't keep it.")
            self._project_focus = planning.commit(pj, pend[0], pend[1])
            return say(f"Kept as the project {pend[0]}. Say “what's next” to start, or “give each of those 25 minutes”.")
        op = planning.parse(text)
        from ..agenda import reminders as _rem
        if op is None and len(text.split()) <= 14 and not (_rem._TIMER.match(text) or _rem._TIMER_N.match(text)):      # 'set a timer for 5 minutes' is a timer, not 'give each of those 5 minutes' (live test, 4 Dec)
            route = self._meaning_route(text)
            if route is not None and route.sure and route.label.startswith("plan_"):
                op = planning.parse(route.phrase)
        if op is None:
            return False
        kind, arg = op
        focus = getattr(self, "_project_focus", None)
        if focus not in pj.items:
            focus = max(pj.items, key=lambda k: pj.items[k].get("at", 0)) if pj.items else None
        logic = getattr(self, "logic", None)
        if kind == "breakdown":
            goal = arg or (pj.items[focus]["name"] if focus else "")
            if not goal:
                return say("Break what down? Say “break down building the robot arm into steps”.")
            src, steps = "from what I learned", planning.steps_from_learned(self._learn_store(), goal)
            if not steps:
                src, steps = "from the model, once", planning.parse_list(self._plan_model(planning.strict_prompt(goal)))
            if len(steps) < 3:
                return say(f"I don't have a plan for {goal} learned, and I couldn't get one worked out. Tell me the steps -- “add to the {goal} project: ...” -- or say “learn how to {goal}”.")
            self._plan_pending = (goal, steps, now)
            return say(planning.propose(goal, steps, src))
        if focus is None:
            return say("You have no project with steps yet. Say “break down <a goal> into steps”.")
        p = pj.items[focus]
        self._project_focus = focus
        if kind == "next":
            n = planning.next_up(p, logic)
            return say(f"Next in {p['name']}: {n}." if n else f"Nothing is open in {p['name']}." if not [t for t in p["todo"] if not t["done"]] else f"Everything left in {p['name']} waits on something else.")
        if kind == "blocking":
            b = planning.blocking(p, logic)
            return say(f"{b[0]} blocks the most in {p['name']}: {b[1]} other step{'s' if b[1] != 1 else ''} wait on it." if b else f"Nothing in {p['name']} is blocked.")
        if kind == "tick":
            got = planning.tick(pj, focus, arg)
            if got is None:
                return say(f"I don't have that step open in {p['name']}.")
            n = planning.next_up(p, logic)
            return say(f"Ticked off: {got}." + (f" Next: {n}." if n else " That was the last one."))
        boxes = planning.timebox(p, int(arg) if kind == "timebox" else 25)
        if not boxes:
            return say(f"Nothing open in {p['name']} to time.")
        if kind == "howlong":
            return say(f"About {planning.total_minutes(boxes)} minutes for {len(boxes)} steps in {p['name']} at 25 minutes each with short breaks.")
        tt = getattr(self, "timetable", None)
        added = 0
        if tt is not None:
            import datetime as _dt
            d = _dt.datetime.fromtimestamp(now)
            start = (d.hour * 60 + d.minute) // 5 * 5 + 10
            for off, mins, nm in boxes:
                if start + off + mins <= 24 * 60 and tt.add_once(f"{p['name']}: {nm}", d.strftime("%Y-%m-%d"), start + off, start + off + mins):
                    added += 1
        return say(f"{len(boxes)} boxes of {arg} minutes with a five minute break after every second one, {planning.total_minutes(boxes)} minutes in all"
                   + (f"; {added} are in your timetable from today." if added else "."))

    def _tip_step(self, now: float) -> None:
        """Once a day, at a free moment, one line about a feature never used (the use record is kept by _wonder_say); off with 'no tips'."""
        if not getattr(self, "_tips_on", True) or self.privacy.paused or now - getattr(self, "_tip_at", 0.0) < 86400.0 or not self._is_free_moment(now):
            return
        if not self.started_at or time.time() - self.started_at < 1200.0 or self.stats.get("responded", 0) < 5:
            return   # a tip is for a settled session (20 minutes up, a few exchanges), never the first free moment: that one belongs to whatever else is waiting
        pl = getattr(self, "_learn_pending", None)
        fp = getattr(self, "_forget_pending", None)
        if (pl and now - pl[1] <= 180.0) or (fp and now - fp[1] <= 60.0) or now - float(getattr(self, "_last_user_at", 0.0) or 0.0) < 90.0 or now - float(getattr(self, "_last_out_at", 0.0) or 0.0) < 60.0:
            return   # never while a question of ASH's is waiting for its answer or the person is in the middle of talking (2 Dec 13:33: a tip landed between 'is that right?' and 'keep them')
        from ..selfaware import manualpages as mp
        used = getattr(self, "_used_features", {})
        # 4 Dec 19:16: "Did you know? control: click, scroll..." while they were drawing a database diagram -- the first unused feature in page order, whatever they were doing.
        # Now the unused feature that fits what is in front of them (the window, the topics being talked about, the project); none fits, no tip.
        ctx = set(self._tip_context_words())
        best, best_score = None, 0
        for h, p in mp.pages().items():
            if not (p.synopsis and p.label) or h in used or h in ("_manualdesk_request", "_memdesk_request"):
                continue
            words = set(re.findall(r"[a-z]{4,}", (str(p.synopsis) + " " + str(p.label) + " " + str(getattr(p, "section", "") or "")).lower()))
            score = len({w[:5] for w in words} & {w[:5] for w in ctx})
            if score > best_score:
                best, best_score = (h, p), score
        if best is None:
            self._tip_at = now - 86400.0 + 3600.0                      # nothing fits now: look again in an hour, not tomorrow
            return
        h, p = best
        self._tip_at = now
        self._tip_shown = (now, h, str(getattr(p, "section", "") or h))      # what the person's next line may be a reaction to ("i know these and have used them often", 5 Dec 11:00)
        self.response_sink(f"Did you know? {mp.render(p, short=True)} (say “no tips” to stop these)", {"addressed": False, "source": "watch", "attention": None, "pathway": "watch"})

    _TIP_APP_WORDS = {"drawio": "diagram screen read look", "draw.io": "diagram screen read look", "code": "code file project screen", "pycharm": "code file project",
                      "chrome": "browser tabs page read", "msedge": "browser tabs page read", "opera": "browser tabs page read", "firefox": "browser tabs page read",
                      "spotify": "music play song", "stremio": "video watch notes", "vlc": "video watch notes", "word": "document read notes", "winword": "document read notes",
                      "acrobat": "document read pdf", "notepad": "notes file", "obsidian": "notes", "explorer": "files folder find"}

    def _tip_context_words(self) -> List[str]:
        """What a tip has to fit: the window in front and what that app is for, the topics of the last minutes, the projects said."""
        out: List[str] = []
        try:
            out += re.findall(r"[a-z]{4,}", self._front_title().lower())
            aw = self.periphery.sensors.get("active_window") if getattr(self, "periphery", None) is not None else None
            proc = re.sub(r"\.exe$", "", str(getattr(aw, "last_process", "") or "").lower())
            for k, v in self._TIP_APP_WORDS.items():
                if k in proc or k in self._front_title().lower():
                    out += v.split()
            ts = getattr(self, "_tstack", None)
            for t in (ts.topics() if ts is not None else []):
                out += re.findall(r"[a-z]{4,}", t.lower())
            pj = getattr(self, "projects", None)
            for k in list(getattr(pj, "items", {}) or {})[-3:]:
                out += re.findall(r"[a-z]{4,}", k)
        except Exception:
            logger.debug("tip context failed", exc_info=True)
        return out

    _LOGIC_RULE = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:please\s+)?(?:remember|note|assume|suppose|keep\s+in\s+mind|take)\b", re.I)

    _LOGIC_FACT = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:please\s+)?(?:assume|suppose)\s+(?:that\s+)?(?P<f>.{3,120})$", re.I)

    _LOGIC_TABLE = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:give|show|make|draw|build)\s+(?:me\s+)?)?(?:a\s+)?truth\s+table\s+(?:for|of)\s+(?P<e>.{3,120})$", re.I)

    _LOGIC_VALID = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?is\s+(?:this|it)\s+(?:argument\s+)?valid\s*[:,]?\s*(?P<p>.+?)\s*(?:;|,)?\s*(?:therefore|hence|so|thus)\s+(?P<c>.+)$", re.I)

    _LOGIC_WHY = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:so|and)\s+)?why\s+(?:does\s+that\s+follow|is\s+that|do\s+you\s+say\s+that|would\s+that\s+be)\W*$", re.I)

    _LOGIC_FORGET = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:forget|drop|delete|remove)\s+(?:logic\s+)?rule\s+(?:number\s+)?(?P<n>\d{1,3})\W*$", re.I)

    def _logic_request(self, ev, now: float) -> bool:
        """Facts, rules and what follows from them (logic.py, no model): 'remember if the camera is off then I can't see you', 'assume the camera is off', 'what follows' (by meaning),
        'why does that follow' (the proof), 'truth table for A and not B', 'is this valid: if A then B; A; so B', 'forget rule 2'. A contradiction is said as soon as it can be derived."""
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")) or not self._meant_for_ash(ev):
            return False
        from ..companion import logic as _lg
        text = str(getattr(ev, "text", "") or "").strip()
        if not text or len(text) > 400:
            return False

        def say(line: str) -> bool:
            self._wonder_say(ev, type("R", (), {"say": line, "outcome": "desktop"})())
            return True
        lg = self.logic
        m = self._LOGIC_TABLE.match(text)
        if m:
            try:
                rows, kind = _lg.table(m.group("e"))
            except ValueError as e:
                return say(f"I couldn't read that as a statement ({e}). Use names with and, or, not, if...then, implies, iff -- for example “truth table for A and not B”.")
            return say(rows + f"\nIt is a {kind}.")
        m = self._LOGIC_VALID.match(text)
        if m:
            try:
                prem = [x for x in re.split(r"\s*;\s*|\s+and\s+(?=if\b)", m.group("p")) if x.strip()]
                ok, bad = _lg.valid(prem, m.group("c"))
            except ValueError as e:
                return say(f"I couldn't read that as an argument ({e}). Name the statements with letters: “is this valid: if A then B; A; so B”.")
            return say("Valid: whenever all of that holds, the conclusion holds." if ok else "Not valid: with " + ", ".join(f"{k} {'true' if v else 'false'}" for k, v in bad.items()) + " the premises hold and the conclusion fails.")
        m = self._LOGIC_FORGET.match(text)
        if m and lg.rules:
            n = int(m.group("n"))
            r = lg.rules[n - 1] if 1 <= n <= len(lg.rules) else None
            if r is None or not lg.forget_rule(n):
                return say(f"I have {len(lg.rules)} rule{'s' if len(lg.rules) != 1 else ''}; there is no rule {n}.")
            self.undo.push(f"forgetting rule {n}", lambda r=r: (lg.rules.insert(min(n - 1, len(lg.rules)), r), lg.save()), now)
            return say(f"Forgot rule {n}: if {' and '.join(_lg.show(p) for p in r['if'])} then {_lg.show(r['then'])}. Say “undo” to bring it back.")
        if self._LOGIC_WHY.match(text) and self._logic_last is not None and now - self._logic_last[1] <= 300.0:
            known, _ = lg.derive()
            return say(" ".join(lg.why(x, known) for x in self._logic_last[0][:3]))
        if self._LOGIC_RULE.match(text):
            p = _lg.parse_rule(text)
            if p is not None and re.search(r"\b(?:i\s+(?:say|tell|ask|type|mean)|you\s+(?:should|must|reply|answer)|i'm\s+probably|i\s+am\s+probably)\b", text, re.I):
                p = None                                   # "when I say X I mean Y" teaches how to read the user (the rules of reading), not logic
            if p is not None:
                r = lg.add_rule(text)
                known, conflicts = lg.derive()
                msg = f"Rule {len(lg.rules)}: if {' and '.join(_lg.show(x) for x in r['if'])} then {_lg.show(r['then'])}."
                if conflicts:
                    msg += " " + lg.say_follows().split(". ", 1)[-1]
                return say(msg)
            m = self._LOGIC_FACT.match(text)
            if m:
                l0 = _lg.lit(re.sub(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:please\s+)?(?:assume|suppose)\s+(?:that\s+)?", "", text, flags=re.I))
                if not any(l0.lstrip("~") in {x.lstrip("~") for x in r['if'] + [r['then']]} for r in lg.rules):
                    return False                 # "suppose you're right", "assume he is late": ordinary talk; a fact is only kept when a rule is about it
                l = lg.add_fact(text)
                if l:
                    known, conflicts = lg.derive()
                    new = [x for x, pr in known.items() if pr["how"] == "rule"]
                    self._logic_last = (new, now) if new else self._logic_last
                    msg = f"Assuming {_lg.show(l)}."
                    if new:
                        msg += " So " + "; ".join(_lg.show(x) for x in new[:4]) + "."
                    if conflicts:
                        msg += " But " + lg.say_follows().split("But ", 1)[-1]
                    return say(msg)
        from ..nlu import yesno as _yn
        pend = getattr(self, "_logic_prop", None)
        if pend is not None and now - pend[2] <= 180.0 and (_yn.is_yes(text) or _yn.is_no(text)):
            self._logic_prop = None
            props, i, _ = pend
            cur = props[i]
            if _yn.is_yes(text):
                lg.add_rule(cur["rule"], source="proposed from " + cur["from"])
                msg = f"Kept as rule {len(lg.rules)}: {cur['rule']}."
            else:
                lg.declined.append(cur["rule"])
                lg.save()
                msg = "Okay, dropped."
            if i + 1 < len(props):
                self._logic_prop = (props, i + 1, now)
                return say(msg + f" Next: {props[i + 1]['rule']}? (from {props[i + 1]['why']}) Yes or no.")
            return say(msg)
        route0 = self._meaning_route(text) if len(text.split()) <= 12 else None
        if (route0 is not None and route0.sure and route0.label == "logic_suggest") or re.match(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:suggest|propose)\s+(?:me\s+)?(?:some\s+)?(?:logic\s+)?rules\W*$", text, re.I):
            props = _lg.propose(self._learn_store(), lg.rules, set(lg.declined))
            if not props:
                return say("I can't read any new rule off what I've learned. Teach me more, or say “remember if ... then ...”.")
            self._logic_prop = (props, 0, now)
            return say(f"From what I've learned: {props[0]['rule']}? (from {props[0]['why']}) Say yes to keep it as a rule, no to drop it." + (f" ({len(props) - 1} more after this.)" if len(props) > 1 else ""))
        route = self._meaning_route(text) if len(text.split()) <= 12 and (lg.rules or lg.facts) else None
        if (route is not None and route.sure and route.label == "logic_follows") or re.match(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?what\s+follows(?:\s+from\s+(?:what\s+i\s+(?:told|said\s+to)\s+you|that|those|my\s+(?:rules|facts)))?\W*$", text, re.I):
            known, _ = lg.derive()
            self._logic_last = ([x for x, pr in known.items() if pr["how"] == "rule"], now)
            return say(lg.say_follows())
        return False

    _CAN_SEE = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?can\s+you\s+(?:see|read)\s+(?:my|the)\s+screen(?:\s+(?:right\s+)?now)?\W*$", re.I)
    _WHY_NOT = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?why\s+(?:didn't|did\s+you\s+not|can't|couldn't|won't)\s+(?:you\s+)?(?:click|press|do)\b.{0,60}$", re.I)
    _CLAUSE = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:add\s+)?rule\s*:|remember\s*:?)\s*(?P<c>[\w~\s]+\(.*->.*\))\s*\.?$", re.I)

    def _reasoner(self):
        """The built-in rules and the person's own, with what the sensors say right now."""
        from ..companion import reasoner as rz
        from src.senses.screen import is_private_content
        e = rz.Reasoner(rz.BASE_RULES + [c for c in (rz.parse_clause(t) for t in self.logic.clauses) if c], clock=lambda: self.clock())
        sensors = getattr(getattr(self, "periphery", None), "sensors", {}) or {}
        shot, aw = sensors.get("screenshot"), sensors.get("active_window")
        installed = getattr(getattr(getattr(self, "control", None), "ex", None), "reader_installed", lambda: True)
        e.tell("reader", "screen", value=bool(shot is not None and hasattr(shot, "look_now") and installed()))
        e.tell("paused", "privacy", value=bool(self.privacy.paused))
        title, proc = aw.current() if aw is not None and hasattr(aw, "current") else ("", "")
        e.tell("blocked", "window", value=bool(aw.is_blocked(title)) if title else None)      # no title: unknown, not "fine"
        e.tell("private", "window", value=bool(is_private_content(title, proc)) if title else None)
        if proc:
            e.tell("front_app", proc.lower())
        e.tell("hour", time.strftime("%H", time.localtime(self.clock())))
        return e

    def _click_refusal(self, label: str) -> str:
        """Why `label` must not be clicked ('' when nothing says so: unknown never blocks). What the screen says can only forbid, never allow."""
        try:
            e = self._reasoner()
            name = " ".join(str(label).lower().split())
            shot = self.periphery.sensors.get("screenshot")
            source = getattr(shot, "structured", None)
            screen = source() if source is not None and not self.privacy.paused else None
            found = screen.find(name) if screen is not None else []
            if found and all("disabled" in n.states for n in found):       # one enabled match and it may be the one meant
                e.tell("disabled", name)
            value, facts = e.ask("may_click", name)
            if value not in (False, "conflict"):
                return ""
            from ..companion import reasoner as rz
            line = f"I haven't clicked “{label}”, because " + " and ".join(rz.say_fact(f) for f in facts) + "."
            self._last_refusal = (line, self.clock())
            return line
        except Exception:
            logger.exception("Could not check the click against the rules")
            return ""

    def _reason_request(self, ev, now: float) -> bool:
        """"Can you see my screen?", "why didn't you click that?" and typed predicate rules, answered from facts and rules (reasoner.py), no model."""
        text = str(getattr(ev, "text", "") or "").strip()
        if not text or len(text) > 300 or not self._meant_for_ash(ev):
            return False
        from ..companion import reasoner as rz

        def say(line: str) -> bool:
            self._wonder_say(ev, type("R", (), {"say": line, "outcome": "desktop"})())
            return True
        m = self._CLAUSE.match(text)
        if m:
            if rz.parse_clause(m.group("c")) is None:
                return say("I couldn't read that rule. Write it like: front_app(X) & is_private(X) -> may_not_read(X).")
            if m.group("c") not in self.logic.clauses:
                self.logic.clauses.append(m.group("c"))
                self.logic.save()
            return say(f"Kept the rule {m.group('c')}.")
        if self._CAN_SEE.match(text):
            e = self._reasoner()
            value, facts = e.ask("can", "see_screen")
            if value is True:
                return say("Yes: " + ", ".join(rz.say_fact(f) for f in facts) + ".")
            if value is None:
                return say("I don't know. I can't confirm that " + " or that ".join(rz.say_fact(a) for a in e.missing("can", "see_screen")) + ".")
            why = [rz.say_fact(f) for f in facts] or ["a rule says so"]
            return say("No, because " + " and ".join(why) + ".")
        last = getattr(self, "_last_refusal", None)
        if last is not None and now - last[1] <= 300.0 and self._WHY_NOT.match(text):
            return say(last[0])
        return False

    def _thinking_request(self, ev, now: float) -> bool:
        """Thinking out loud (thinking.py): 'let me think out loud' starts it; until it ends ASH keeps what is said and answers nothing; 'summarise that' gives three points and the open questions,
        'note that as an idea' keeps the last stretch, 'I'm done thinking' ends it. A line that starts with ASH's name is still a request to ASH."""
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")) or (getattr(ev, "meta", None) or {}).get("read_as"):
            return False                                      # (a line read loosely was already seen as said: "ash, what time is it" is not kept after its name was cleaned off)
        from ..companion import thinking
        text = str(getattr(ev, "text", "") or "").strip()
        if not text:
            return False
        if getattr(self, "_think", None) is None:
            self._think = thinking.Session()
            base = getattr(self.cfg, "corpus_path", None)
            self._ideas = thinking.Ideas(os.path.join(os.path.dirname(base), "ideas.json") if base else None)
        th = self._think
        if th.timed_out(now):
            th.stop()

        def say(line: str) -> bool:
            self._wonder_say(ev, type("R", (), {"say": line, "outcome": "desktop"})())
            return True
        named = bool(re.match(r"^\W*(?:hey\s+)?ash\b", text, re.I))
        route = self._meaning_route(text) if (len(text.split()) <= 12 and (th.active or self._meant_for_ash(ev))) else None
        lab = route.label if (route is not None and route.sure) else None
        if lab is None and th.active and len(text.split()) <= 10:
            nf = self._nearest_feature(text)                  # a way of ending nobody wrote down: near enough is enough, being stuck listening is worse than ending early
            if nf.get("near") == "think_end" and float(nf.get("near_score", 0)) >= 0.42:
                lab = "think_end"
        if lab == "think_start" and not re.search(r"\b(?:think\w*|thought|talk\w*|rambl\w*|reason\w*|aloud|out\s+loud|brainstorm\w*|work\w*\s+(?:this|it)|mull\w*)\b", str((getattr(ev, "meta", None) or {}).get("heard_as") or text), re.I):
            lab = None                                        # "I'd like to hear a bit more" is not "I'd like to think out loud": starting a mode that keeps quiet needs the words for it
        if lab == "think_start" and not th.active:
            th.start(now)
            return say("Okay, I'm listening and keeping quiet. Say “summarise that” when you want the points, “I'm done thinking” to stop.")
        if not th.active:
            return False
        if lab == "think_end":
            n = th.stop()
            return say(f"Okay. I kept {n} line{'s' if n != 1 else ''} while you thought, and I'll leave it there.")
        if lab == "think_summary":
            pts = thinking.points(th.lines, 3)
            if not pts:
                return say("You haven't said enough yet for me to pull points out.")
            qs = thinking.open_questions(th.lines)
            self._last_why = {"kind": "answered"}
            return say("The main points: " + " / ".join(pts) + (" Still open: " + " / ".join(qs) if qs else ""))
        if lab == "think_note":
            tail = " ".join(th.lines[-6:])
            k = self._ideas.add(tail, now)
            return say(f"Noted as idea {k}.")
        if named:
            return False                                      # "ash, open chrome" is a request even in the middle of a thought
        th.hear(text, now)
        self.stats["thinking_kept"] = self.stats.get("thinking_kept", 0) + 1
        if len(th.lines) % 12 == 0:
            return say("Still listening -- say “I'm done thinking” when you want me back.")
        return True                                           # kept, nothing said back

    def _projects_request(self, ev, now: float) -> bool:
        """A project space (projects.py): 'start a project called robot arm', 'add to the robot arm project: buy two servos', 'note for robot arm: ...', 'add this video to the robot arm project', 'what's in the
        robot arm project', 'mark buy two servos done in robot arm', 'show my projects' (by meaning). A name that is not a project is not claimed, so 'remember for tomorrow: ...' goes on to the notes."""
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")) or not self._meant_for_ash(ev):
            return False
        from ..memory import projects
        text = str(getattr(ev, "text", "") or "").strip()
        if not text or len(text) > 300:
            return False
        if getattr(self, "projects", None) is None:
            base = getattr(self.cfg, "corpus_path", None)
            self.projects = projects.Projects(os.path.join(os.path.dirname(base), "projects.json") if base else None, clock=lambda: self.clock())
        pj = self.projects

        def say(line: str) -> bool:
            self._wonder_say(ev, type("R", (), {"say": line, "outcome": "desktop"})())
            return True
        p = projects.parse(text)
        if p is None:
            route = self._meaning_route(text) if len(text.split()) <= 12 else None
            if route is not None and route.sure and route.label == "project_list":
                return say(pj.say_all())
            return False
        op = p["op"]
        if op == "list":
            return say(pj.say_all())
        if op == "create":
            if pj.create(p["name"]):
                return say(f"Started the project {p['name']}. Add to it with “add to the {p['name']} project: ...”.")
            return say(f"You already have a project called {p['name']}.")
        k = pj.find(p["name"])
        if k is None:
            return False                                      # not one of my projects: the other handlers go on
        if op == "show":
            return say(pj.say(k))
        if op == "done":
            got = pj.done(k, p["text"])
            return say(f"Ticked off: {got}." if got else f"I don't have a to-do like that in {pj.items[k]['name']}.")
        if p["kind"] == "video":
            title, url = self._front_title(), self._front_url()
            if not title:
                return say("I can't see a video or page in front of me to add.")
            pj.add(k, "video", re.sub(r"\s*[-|]\s*(?:YouTube|Opera|Chrome|Edge|Brave|Firefox).*$", "", title)[:80], url or "")
            return say(f"Added it to {pj.items[k]['name']}.")
        pj.add(k, p["kind"], p["text"])
        return say(f"Added to {pj.items[k]['name']}: {p['text']}.")

    def _jarvis_request(self, ev, now: float) -> bool:
        """The JARVIS-direction features (jarvis.py): a yes or no to what one offered, else a line whose MEANING is one of theirs (meaning_jarvis.py)."""
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")) or not self._meant_for_ash(ev):
            return False
        from .. import jarvis
        from ..nlu import meaning_jarvis
        text = str(getattr(ev, "text", "") or "").strip()
        if self._taste_asked(text):
            return False                                     # "what do you think I like": from the taste ledger (_taste_request), not a recommendation
        if not text:
            return False
        line = jarvis.reply(self, text, now)
        if line is None:
            if len(text.split()) > 24:
                return False
            from ..agenda import delegate
            route = self._meaning_route(text)
            label = "research_goal" if delegate.wants_goal(text) else (route.label if route is not None and route.sure else "")
            if label and label not in meaning_jarvis.LABELS:
                from ..selfaware import codegraph as _cg
                if _cg.is_code_question(text):
                    label = ""                                   # a sure label of some other feature does not hide a question about ASH's own workings (4 Dec 13:01)
            if not label:
                from ..selfaware import codegraph
                from ..selfaware import selfmodel as _sm
                if codegraph.is_code_question(text) and _sm.parse(text) is None:        # what the self-model already answers ("what architecture are you using") stays its own
                    label = "code_about"                         # 'what does youtube.py do' / 'what does your productive model do': a question about one of my own parts, by its frame (the encoder has not seen every module's name)
            if not label:
                from ..learn import docask
                if self._passages().count() and docask.is_doc_question(text):
                    label = "doc_ask"                            # 'what does the book say about <a subject the encoder has not seen>': by its frame, when there are documents to ask
            if label not in meaning_jarvis.LABELS:
                return False
            _GATE = {"birthdays_soon": r"birthday|born|anniversar|how\s+old|turns?\s+\d|upcoming|coming\s+up|party",
                     "miss_report": r"miss|wrong|worse|worst|mistake|improve|better\s+at|weak|bad|fail|struggl|trouble|error|get\s+right|botch|correct|how\s+often|accura|reliab|get\s+wrong",
                     "needs_report": r"improv|better\s+at|get\s+better|work\s+on|need\s+work|weak|learn\s+next|should\s+(?:you\s+)?learn",
                     "gift_idea": r"gift|present|buy|get\s+\w+\s+for|birthday|christmas|anniversar",
                     "habit_patterns": r"habit|routine|pattern|usually|always|often|every\s+day|typically|together|use\s+(?:most|a\s+lot)|apps?\s+i\s+use",
                     "week_report": r"week|lately|recent|so\s+far|days?|weak|report\s+card|how\s+(?:good|did)|improve"}
            if label in _GATE and not re.search(_GATE[label], text, re.I):
                return False        # the encoder alone put 'whats teh date' on birthdays and 'what do you know about me' on 'where do you miss' (live test, 4 Dec): the line must also carry a word of that topic
            _heard = str(((getattr(ev, "meta", None) or {}).get("heard_as")) or text)
            if label in ("rec_now", "rec_learn") and not re.search(r"\b(?:listen|watch|play|music|songs?|videos?|movies?|shows?|series|do|learn|study|read|next|recommend\w*|suggest\w*|break|rest|open|work|build|make)\b", _heard, re.I):
                return False   # "what should I cook tonight" is not a recommendation request for anything I can offer
            line = jarvis.answer(self, label, text, now)
            if line is None:
                return False
        self._wonder_say(ev, type("R", (), {"say": line, "outcome": "desktop"})())
        return True

    def _recommend_request(self, ev, now: float) -> bool:
        """'Recommend me a video' (recommend.py): offers a YouTube search for what you are studying (the lesson you keep missing, else the last one learned); a yes opens that search through the search handler."""
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")) or not self._meant_for_ash(ev):
            return False
        from ..agenda import recommend
        from ..nlu import yesno
        text = str(getattr(ev, "text", "") or "").strip()
        if not text:
            return False

        def say(line: str) -> bool:
            self._wonder_say(ev, type("R", (), {"say": line, "outcome": "desktop"})())
            return True
        pend = getattr(self, "_recommend_pending", None)
        if pend is not None and (yesno.is_yes(text) or yesno.is_no(text)):
            self._recommend_pending = None
            if now - pend[1] > 180.0:
                return False
            if yesno.is_no(text):
                return say("Okay, I won't search.")
            if self._search_request(self._as_said(ev, f"search youtube for {pend[0]}", "confirmed"), now):
                return True                                   # (the search handler itself: the rule chain skips it for a line read loosely)
            return say(f"I couldn't open the search; you can look for “{pend[0]}” yourself.")
        if len(text.split()) > 14:
            return False
        route = self._meaning_route(text)
        if route is None or not route.sure or route.label != "recommend_video":
            return False
        got = recommend.topic(self._learn_store(), now)
        if got is None:
            return say("I don't know what you're studying yet -- learn something first (“learn how a stack works”) and I'll find you a video on it.")
        q = recommend.query(got[0])
        self._recommend_pending = (q, now)
        return say(f"I'd search YouTube for “{q}”, because {got[1]}. Say yes and I'll open it.")

    def _maker_request(self, ev, now: float) -> bool:
        """For building things where some parts don't arrive (maker.py): 'I can't get imported electronics here' and 'my budget is 50' are kept as a profile, 'I have a servo, a battery and an old phone lying
        around' as the parts on hand, 'should I buy an ESP32 from Amazon' is checked against the profile, 'what can I build with what I have' (by meaning) matches builds to the parts."""
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")) or not self._meant_for_ash(ev):
            return False
        from ..learn import maker
        text = str(getattr(ev, "text", "") or "").strip()
        if not text or len(text) > 200:
            return False
        if getattr(self, "maker", None) is None:
            base = getattr(self.cfg, "corpus_path", None)
            self.maker = maker.Maker(os.path.join(os.path.dirname(base), "maker.json") if base else None)
        mk = self.maker

        def say(line: str) -> bool:
            self._wonder_say(ev, type("R", (), {"say": line, "outcome": "desktop"})())
            return True
        w = maker.parse_cant_get(text)
        if w:
            mk.cant_get(w)
            return say(f"Noted: {w} don't reach you. I'll check what you want to buy against that.")
        parts = maker.parse_have(text)
        if parts:
            mk.have(parts)
            return say(f"Added to your parts: {', '.join(parts)} ({len(mk.d['have'])} in all). Ask “what can I build with what I have”.")
        n = maker.parse_budget(text)
        if n is not None:
            mk.budget(n)
            return say(f"Budget set to {n}. I'll tell you when something is over it.")
        b = maker.parse_buy(text)
        if b is not None and (mk.d["cant"] or mk.d.get("budget")):
            warn = mk.check_buy(b["thing"], b["where"], b["price"])
            if warn:
                return say(warn)
            return False                                       # nothing against it: an ordinary question, the other handlers go on
        route = self._meaning_route(text) if len(text.split()) <= 14 else None
        if route is not None and route.sure and route.label == "maker_builds" and re.search(r"\b(?:build|make|project|parts?|components?|box|salvaged|spare|electronics|gadget|circuit|prototype)\b", str((getattr(ev, "meta", None) or {}).get("heard_as") or text), re.I):
            return say(mk.say_builds())
        return False

    def _wish_request(self, ev, now: float) -> bool:
        """'I want you to be able to read my mail aloud' is kept as a request (wishes.py); if a feature of mine already does it, I say which. 'What have I asked you to add' lists them; 'forget wish 2'."""
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")) or not self._meant_for_ash(ev):
            return False
        from ..memory import wishes
        text = str(getattr(ev, "text", "") or "").strip()
        if not text:
            return False
        from ..memory import wondering as _wd
        if _wd._ASK_ME.search(text) and len(text.split()) <= 12:
            return False                   # 'what do you want to ask me' is the question queue's, not 'what have I asked you to add' (5 Dec 13:56, 15:19)

        def say(line: str) -> bool:
            self._wonder_say(ev, type("R", (), {"say": line, "outcome": "desktop"})())
            return True
        if getattr(self, "wishes", None) is None:
            base = getattr(self.cfg, "corpus_path", None)
            self.wishes = wishes.Wishes(os.path.join(os.path.dirname(base), "wishes.json") if base else None, clock=lambda: self.clock())
        many = wishes.forget_many(text, bare_ok=now - getattr(self, "_wish_listed", -1e9) < 600, count=len(self.wishes.items))
        if many:
            gone = [n for n in sorted(many, reverse=True) if self.wishes.remove(n)]
            return say(f"Dropped {len(gone)} wish{'es' if len(gone) != 1 else ''}." if gone else "There's no wish with those numbers. Say \u201cwhat have I asked you to add\u201d.")
        n = wishes.forget_n(text)
        if n is not None:
            it = self.wishes.remove(n)
            return say(f"Dropped wish {n}: {it['text']}." if it else f"There's no wish {n}. Say “what have I asked you to add”.")
        n = wishes.about_n(text)
        if n is not None:
            if not 1 <= n <= len(self.wishes.items):
                return say(f"There's no request {n}. Say “what have I asked you to add”.")
            how = re.search(r"\bhow\b", text, re.I)
            return say(f"Request {n} is: {self.wishes.items[n - 1]['text']}." + (" I can't add it to myself -- it's kept on the list for whoever works on my code next." if how else ""))
        route = self._meaning_route(text) if len(text.split()) <= 16 else None
        if wishes.asks_list(text) or (route is not None and route.sure and route.label == "wish_list"):
            self._wish_listed = now
            line = self._compose_store().missing_line()
            return say(self.wishes.say_list() + (" " + line if line else ""))
        w = wishes.capture(text)
        if w is None and route is not None and route.sure and route.label == "wish":
            m = re.search(r"(?:be\s+able\s+to|if\s+you\s+could|you\s+could|would\s+you\s+(?:ever\s+)?(?:learn|add)\s+(?:to|a\s+way\s+to))\s+(.{4,160})$", text, re.I)
            w = re.sub(r"\s+", " ", m.group(1)).strip(" .!?") if m else None
        if not w:
            return False
        have = self._meaning_route(w)
        if have is not None and have.sure and have.label not in ("wish", "wish_list"):
            return say(f"I can already do that -- say “{have.phrase}”.")
        it = self.wishes.add(w)
        i = self.wishes.items.index(it) + 1
        return say(f"Noted as request {i}: {w}." + (f" (You've asked {it['n']} times.)" if it.get("n", 1) > 1 else "") + " Say “what have I asked you to add” to see them all.")

    def _constraints_request(self, ev, now: float) -> bool:
        """'What are your rules' lists my own hard rules; 'would it break a rule if you sent that for me' checks an action against them; 'what would that break if I asked you to X' adds the tests that share its
        words (constraints.py). Reached by meaning; the action is whatever follows the frame."""
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")) or not self._meant_for_ash(ev):
            return False
        text = str(getattr(ev, "text", "") or "").strip()
        if not text or len(text.split()) > 30:
            return False
        _heard = str(((getattr(ev, "meta", None) or {}).get("heard_as")) or text)
        if re.search(r"\bfollows?\b|^\W*(?:ash[,\s]+)?why\b", _heard, re.I):
            return False  # 'why does that follow' is the logic engine's proof
        route = self._meaning_route(text)
        if route is None or not route.sure or route.label not in ("my_rules", "would_break", "rule_check"):
            return False
        if route.label != "my_rules" and not re.search(r"\b(?:rules?|allowed|permitted|break|breaks|violate|against|supposed|may|without(?:\s+(?:asking|permission|telling))?|ok(?:ay)? to)\b", _heard, re.I):
            return False  # a command ("privacy mode for 10 minutes") is not a question about my rules
        from ..companion import constraints

        def say(line: str) -> bool:
            self._wonder_say(ev, type("R", (), {"say": line, "outcome": "desktop"})())
            return True
        self._last_why = {"kind": "self", "about": "my rules"}
        if route.label == "my_rules":
            return say(constraints.say_rules())
        action = re.sub(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:would|will|does|do|is|are|can|could)\s+(?:it|that|this)\s+(?:break|touch|go\s+against|violate|conflict\s+with)\s+(?:any\s+(?:of\s+)?)?(?:your|my|the)\s+rules?\s+(?:if|when|for\s+you\s+to|to)?\s*", "", text, flags=re.I)
        action = re.sub(r"^(?:what\s+would\s+(?:that|it)\s+break\s+(?:if|when)\s+)", "", action, flags=re.I)
        if route.label == "would_break":
            root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
            return say(constraints.say_break(action, root))
        return say(constraints.say_check(action))

    def _hygiene_request(self, ev, now: float) -> bool:
        """'Check my memory' -- a read-only report of what is wrong in it; 'clean up my memory' -- says what it will do, and on a yes backs both files up and does it (hygiene.py)."""
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        from ..memory import hygiene
        from ..nlu import yesno
        text = str(getattr(ev, "text", "") or "").strip()

        def say(line: str) -> bool:
            self._wonder_say(ev, type("R", (), {"say": line, "outcome": "desktop"})())
            return True
        epi = getattr(self.ash, "episodic_memory", None)
        ent = getattr(self.ash, "entity_memory", None)
        pend = getattr(self, "_hygiene_pending", None)
        if pend is not None and (yesno.is_yes(text) or yesno.is_no(text)):
            self._hygiene_pending = None
            if now - pend > 120.0 or yesno.is_no(text):
                return say("Okay, leaving my memory as it is.")
            try:
                done = hygiene.clean_live(epi, ent)
                self._last_clean_backups = list(done.get("backups") or [])
                extra = ""
                try:
                    n_c = int(self.brain.concepts.net.prune_requests())       # concepts that are only a question or an order said to ASH
                    extra = f" I also dropped {n_c} concept{'s' if n_c != 1 else ''} that were only things you had asked me." if n_c else ""
                except Exception:
                    pass
                return say(hygiene.say_cleaned(done) + extra + " Say “undo the cleanup” to put the memory back.")
            except Exception:
                logger.exception("memory clean failed")
                return say("I couldn't clean it -- the backup is next to the files.")
        if self._meant_for_ash(ev) and hygiene.asks_undo(text):
            bk = getattr(self, "_last_clean_backups", None)
            if not bk:
                return say("I haven't cleaned my memory in this run, so there's nothing of mine to undo.")
            try:
                r = hygiene.restore_live(epi, ent, bk)
            except Exception:
                logger.exception("memory restore failed")
                return say("I couldn't put it back -- the backup files are next to the memory files.")
            self._last_clean_backups = None
            return say(f"Put back: {r['episodes']} episodes and {r['entities']} people and things, as they were before the cleanup.")
        k = hygiene.asks(text) if self._meant_for_ash(ev) else None
        if k is None:
            return False
        if epi is None or ent is None:
            return say("I can't reach my memory from here.")
        a = hygiene.audit_live(epi, ent)
        if k == "check":
            return say(hygiene.describe(a))
        if not (a["junk_episodes"] or a["junk_entities"] or a["tools_typed_as_things"] or a["misheard"]):
            return say("My memory looks clean -- nothing to remove.")
        self._hygiene_pending = now
        return say(hygiene.describe(a) + " I'll back both files up, drop the junk and fix the types. Go ahead?")

    def _pocket_request(self, ev, now: float) -> bool:
        """BMO's side (pocket.py): coin, dice, a number, rock-paper-scissors, the 8 ball; what to play; ASH's own day; a hype that is only facts;
        a quiz from the person's notes; the music that fits. All by rule."""
        if not self._user_source(ev):
            return False
        from ..companion import pocket
        text = str(getattr(ev, "text", "") or "").strip()
        guest = bool((getattr(ev, "meta", None) or {}).get("guest"))

        def say(line: str, outcome: str = "play") -> bool:
            self._wonder_say(ev, type("R", (), {"say": line, "outcome": outcome})())
            return True

        q = getattr(self, "_quiz", None)
        if q is not None:
            if q.done or now - getattr(self, "_quiz_at", now) > 600.0:
                self._quiz = None
            elif not text.endswith("?") or len(text.split()) <= 6:
                self._quiz_at = now
                line = q.hear(text)
                if q.done:
                    self._quiz = None
                return say(line)
        pk = getattr(self, "_pocket", None)
        if pk is None:
            pk = self._pocket = pocket.Pocket(clock=lambda: self.clock())
        got = pk.hear(text)
        if got:
            return say(got)
        if pocket._WHAT_PLAY.match(text):
            games = [i["name"] for i in (getattr(self.inventory, "items", None) or []) if i.get("kind") == "game"] if self.inventory is not None else []
            last: Dict[str, float] = {}
            try:
                from ..activity import norm
                with self.activity._lock:
                    topics = list(self.activity.topics.values())
                for g in games:
                    gn = norm(g)
                    seen = [t.last for t in topics if gn and (gn in norm(t.name) or norm(t.name) in gn) and len(norm(t.name)) >= 3]
                    if seen:
                        last[g] = max(seen)
            except Exception:
                pass
            return say(pocket.what_to_play(games, last, time.time()), "answer")
        if pocket._MY_DAY.match(text):
            mem = getattr(self.governor, "mem", None) if self.governor is not None else None
            n = 0
            try:
                n = len(self.wonder.pending()) if self.wonder is not None else 0
            except Exception:
                pass
            return say(pocket.my_day(self.stats, n, getattr(self, "_last_sleep", None), bool(mem is not None and mem >= 90)), "answer")
        if pocket._HYPE.match(text) and not guest:
            from .. import working
            week = working.top(self.activity, time.time(), 7, 1, min_s=600.0)
            streak = None
            try:
                from datetime import date, timedelta
                with self.activity._lock:
                    projects = [t for t in self.activity.topics.values() if t.kind == "project"]
                best = (None, 0)
                for t in projects:
                    days = {k for k, v in (t.by_day or {}).items() if v >= 900}
                    k, d = 0, date.today()
                    while d.isoformat() in days:
                        k, d = k + 1, d - timedelta(days=1)
                    if k > best[1]:
                        best = (t.name, k)
                streak = best if best[0] else None
            except Exception:
                pass
            good = None
            try:
                gm = self.cheer.good_moments(time.time(), 60) if self.cheer is not None else []
                good = f"your {gm[0]['noun'] or gm[0]['what']} went well" if gm else None
            except Exception:
                pass
            return say(pocket.hype(week, streak, good), "moment")
        subj = pocket.quiz_subject(text)
        if subj and not guest:
            texts: List[str] = []
            try:
                if self.samsung is not None and self.samsung.db.available:
                    for n in self.samsung.db.search(subj, 6):
                        texts.append(self.samsung.db.text_of(n["uuid"]))
            except Exception:
                logger.debug("quiz: Samsung Notes failed", exc_info=True)
            try:
                from ..activity import norm
                texts += [n.said for n in (getattr(self.notes, "items", None) or []) if norm(subj) in norm(n.said)]
                if self.wonder is not None:
                    texts += [f"{t.get('term')} is {t.get('definition')}" for t in self.wonder.kb.terms.values()
                              if norm(subj) in norm(str(t.get("term")) + " " + str(t.get("definition")))]
            except Exception:
                pass
            cards = pocket.cards_from(texts)
            if len(cards) < 2:
                return say(f"I couldn't find enough in your notes on {subj} to quiz you -- I need lines like \u201cX is Y\u201d.", "answer")
            self._quiz, self._quiz_at = pocket.Quiz(cards, subj), now
            return say(f"{len(cards)} questions from your notes on {subj}. \u201cHint\u201d, \u201cI give up\u201d or \u201cstop\u201d any time. "
                       + self._quiz.ask())
        occ = pocket.music_ask(text)
        if occ is not None and self._meant_for_ash(ev) and not guest:
            from ..memory.taste import occasion_of
            from ..agenda.websearch import url_for
            items = {}
            try:
                if self.taste is not None:
                    items = dict((self.taste.kb.tastes.get(self.taste.user_key) or {}).get("items") or {})
            except Exception:
                items = {}
            item = pocket.pick_music(items, occ, occasion_of)
            if not item:
                return say((f"I don't know what you play while {occ} yet -- play something while you're at it and I'll learn, or tell me "
                            f"(\u201cI listen to lo-fi while {occ}\u201d).") if occ else
                           "I don't know what you like yet -- tell me (\u201cI love Radiohead\u201d) or play something and I'll learn.", "answer")
            ok = self.desktop is not None and self.desktop.ex.open(url_for("youtube", item))
            return say(f"Putting on {item}." if ok else f"I'd put on {item}, but I couldn't open YouTube.", "desktop")
        return False

    def _ritual_request(self, ev, now: float) -> bool:
        """"Good morning" / "good night": a greeting by the real clock, with the
        briefing the first time. Only to ASH."""
        if not self.cfg.rituals or not self._user_source(ev) or not self._meant_for_ash(ev):
            return False
        from src.senses.mic import MicrophoneSensor
        kind = rituals.kind_of(MicrophoneSensor.strip_address(str(getattr(ev, "text", "") or "")))
        if kind is None:
            return False
        b = self.briefings
        compose = b.compose if b is not None else None
        given = bool(b is not None and b.given.get("morning") == b._date(now))
        say = rituals.greet(kind, now, str(getattr(self.brain, "user", "") or ""), compose, given)
        plain = rituals.greet(kind, now, str(getattr(self.brain, "user", "") or ""), None, True)
        if b is not None and kind == "morning" and not given and say != plain:
            b.mark("morning", now)                # the briefing was in the greeting: not owed again today
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "briefing" if len(say) > 60 else "desktop"})())
        return True

    def _persona_request(self, ev, now: float) -> bool:
        """"Be a pirate for ten minutes" / "be yourself": the model's voice changes
        for a while; rule-made answers are untouched."""
        if not self.cfg.personas or not self._user_source(ev) or not self._meant_for_ash(ev):
            return False
        from src.senses.mic import MicrophoneSensor
        got = personas.parse(MicrophoneSensor.strip_address(str(getattr(ev, "text", "") or "")), now)
        if got is None:
            return False
        if got[0] == "end":
            if self._persona is None:
                return self._control_say(ev, "I'm not pretending anything.")
            self._persona = None
            return self._control_say(ev, "Okay, back to my normal self.")
        _k, name, style, opener, until = got
        self._persona = (name, style, until)
        self._scene_face("very_happy")
        mins = int(round((until - now) / 60.0))
        return self._control_say(ev, f"{opener} ({name} voice for {mins} min; say “be yourself” to stop.)")

    def _persona_context(self, now: float) -> str:
        p = self._persona
        if p is None:
            return ""
        if now >= p[2]:
            self._persona = None
            return ""
        return personas.context_line(p[0], p[1])

    _GRAPH_Q = re.compile(r"^\W*how\s+is\s+(?P<a>.+?)\s+connected\s+to\s+(?P<b>.+?)\W*$", re.I)

    _GOES_Q = re.compile(r"^\W*(?:what|which)\s+(?:else\s+)?(?:goes|go|pairs?|works?)\s+(?:well\s+)?with\s+(?P<x>.+?)\W*$", re.I)
    _WHY_Q = re.compile(r"^\W*(?:why|how)\s+(?:do|does|would)\s+you\s+(?:think|say|believe|know)\s+(?:that\s+)?(?P<a>.+?)\s+(?:goes|go|pairs?|works?)\s+(?:well\s+)?with\s+(?P<b>.+?)\W*$", re.I)
    _DOES_Q = re.compile(r"^\W*(?:does|do|would)\s+(?P<a>.+?)\s+(?:go|pair|work)\s+(?:well\s+)?with\s+(?P<b>.+?)\W*$", re.I)
    _LEADS_Q = re.compile(r"^\W*what\s+(?:does|do|would)\s+(?P<x>.+?)\s+(?:lead\s+to|imply|cause)\W*$", re.I)
    _UNSURE_Q = re.compile(r"^\W*(?:what\s+are\s+you\s+(?:unsure|not\s+sure)\s+about|do\s+you\s+have\s+(?:any\s+)?questions\s+for\s+me|what\s+do\s+you\s+want\s+to\s+(?:check|confirm))\W*$", re.I)
    _TELL_Q = re.compile(r"^\W*(?:yes|no)?[,\s]*(?P<a>[\w' -]+?)\s+(?P<neg>doesn'?t|does\s+not|don'?t|do\s+not)?\s*(?:goes|go|pairs?)\s+(?:well\s+)?with\s+(?P<b>[\w' -]+?)\W*$", re.I)

    def _discovery_say(self, text: str) -> str:
        """Answers from what ASH noticed and worked out (discovery.py): what goes with X, why it thinks so, what follows from X, what it is unsure of; and a yes or no to that. '' when the line is none of these
        or the things are not in the graph (it then goes on, to the model, as before)."""
        d = self._discovery()
        m = self._GOES_Q.match(text)
        if m:
            return d.say_goes_with(m.group("x").strip())
        m = self._WHY_Q.match(text)
        if m:
            a, b = m.group("a").strip(), m.group("b").strip()
            return d.explain(a, b) or d.explain(b, a)
        m = self._DOES_Q.match(text)
        if m:
            a, b = m.group("a").strip(), m.group("b").strip()
            if d._find(a) is None or d._find(b) is None:
                return ""
            return d.explain(a, b) or d.explain(b, a) or f"I haven't seen {a} and {b} together, and nobody told me they go."
        m = self._LEADS_Q.match(text)
        if m:
            return d.say_leads_to(m.group("x").strip())
        if self._UNSURE_Q.match(text):
            q = d.ask_next()
            return (q["text"] + " Say yes or no, like “yes, " + q["a"] + " goes with " + q["b"] + "”.") if q else "Nothing I'm unsure about right now."
        m = self._TELL_Q.match(text)
        if m and not re.match(r"^\W*(?:does|do|what|which|why|how|is|are|can|would)\b", text, re.I):
            a, b, neg = m.group("a").strip(), m.group("b").strip(), bool(m.group("neg"))
            if d._find(a) is not None and d._find(b) is not None and (d.reject(a, b) if neg else d.confirm(a, b)):
                return f"Got it: {a} {'does not go' if neg else 'goes'} with {b}."
        return ""

    def _graph_request(self, ev, now: float) -> bool:
        """"How is Omar connected to the chip project?" (and 'how do I know Omar'): the shortest chain between two things in what ASH knows, each link said as it was told (graphstore.py)."""
        if not self._user_source(ev) or self._is_guest(ev) or not self._meant_for_ash(ev):
            return False
        text = str(getattr(ev, "text", "") or "").strip()
        m = self._GRAPH_Q.match(text)
        if not m:
            try:
                say = self._discovery_say(text)
            except Exception:
                logger.exception("Discovery answer failed")
                return False
            if not say:
                return False
            self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
            self._last_why = {"kind": "memory"}
            return True
        user = str(getattr(self.brain, "user", "") or "me")
        a, b = (user if x.lower() in ("me", "i", "myself") else x for x in (m.group("a").strip(), m.group("b").strip()))
        try:
            kb = getattr(self.wonder, "kb", None)
            if kb is not None:
                self.graph.import_knowledge(kb, user)
            say = self.graph.say_path(a, b)
        except Exception:
            logger.exception("Graph path failed")
            return False
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        self._last_why = {"kind": "memory"}
        return True

    def _sent_request(self, ev, now: float) -> bool:
        """"What did you send out today?": from the record of every request that left this computer (net.py)."""
        if not self._user_source(ev) or self._is_guest(ev) or not self._meant_for_ash(ev):
            return False
        if not net_mod.asks_sent(str(getattr(ev, "text", "") or "")):
            return False
        self._wonder_say(ev, type("R", (), {"say": net_mod.sent_say(net_mod.recent(self.cfg.network_path, now=time.time())), "outcome": "desktop"})())
        self._last_why = {"kind": "asked", "query": "what left this computer"}
        return True

    def _digest_request(self, ev, now: float) -> bool:
        """"What went wrong today?": the failures and model-bound lines of the last day, counted from the files ASH keeps (digest.py)."""
        if not self._user_source(ev) or self._is_guest(ev) or not self._meant_for_ash(ev):
            return False
        if not digest_mod.asks_digest(str(getattr(ev, "text", "") or "")):
            return False
        line = self._compose_store().missing_line()
        said = digest_mod.say(self.cfg.repair_path, self.cfg.unrouted_path, time.time()) + (" " + line if line else "")
        self._wonder_say(ev, type("R", (), {"say": said, "outcome": "desktop"})())
        self._last_why = {"kind": "asked", "query": str(getattr(ev, "text", ""))[:80]}
        return True

    def _reminder_step(self, now: float):
        """Say the reminders that are due. Asked for, so quiet hours do not
        hold them (an alarm at 7 is meant to wake you); muted or paused does."""
        if self.arrivals is not None and now - self._arrival_at >= 30.0:
            self._arrival_at = now
            try:
                self._reminder_pending.extend(self.arrivals.tick(now))
            except Exception:
                logger.exception("Arrival check failed")
            try:                                       # the places you move between, by network: home, or the network's name (temlink.py, step 31)
                lk = self._tem_link() if not self.privacy.paused else None
                if lk is not None and getattr(self.arrivals, "home", ""):
                    ssid = (self.arrivals.ssid() or "").strip().lower()
                    where = "home" if ssid and ssid == str(self.arrivals.home).lower() else (ssid or "")
                    if where and where != getattr(self, "_tem_place", ""):
                        self._tem_place = where
                        lk.place("arrive", where)
            except Exception:
                logger.debug("place map failed", exc_info=True)
        if self.timetable is not None:
            try:
                self._reminder_pending.extend(self.timetable.tick(now))     # "NoSQL starts in 8 minutes"
            except Exception:
                logger.exception("Timetable tick failed")
        r = self.reminders
        if r is None:
            if self._reminder_pending and not (self.gate.muted or self.privacy.paused):
                while self._reminder_pending:
                    try:
                        self.response_sink(self._reminder_pending.pop(0), {"addressed": False, "source": "reminder",
                                                                          "attention": None, "pathway": "reminder"})
                    except Exception:
                        logger.exception("Response sink failed")
            return
        try:
            # Muted or paused: not ticked at all, so a reminder that comes due stays "set" on disk (a restart before the mute ends
            # would otherwise lose it -- only "set" ones are saved) and is said, late, once ASH can speak again.
            if not (self.gate.muted or self.privacy.paused):
                self._reminder_pending.extend(r.tick(now))
        except Exception:
            self.stats["errors"] += 1
            logger.exception("Reminder tick failed")
        if not self._reminder_pending or self.gate.muted or self.privacy.paused:
            return
        if self.media is not None:
            self.media.cue("reminder")
        while self._reminder_pending:
            text = self._reminder_pending.pop(0)
            self._last_why = {"kind": "asked", "query": "a reminder you set"}
            try:
                self.response_sink(text, {"addressed": False, "source": "reminder",
                                          "attention": None, "pathway": "reminder"})
            except Exception:
                logger.exception("Response sink failed")

    def _arrival_request(self, ev, now: float) -> bool:
        """"Remind me when I get home to ...", "this is home": kept by network name."""
        a = self.arrivals
        if a is None or not self._user_source(ev) or not self._meant_for_ash(ev) or self._is_guest(ev):
            return False
        try:
            say = a.hear(str(getattr(ev, "text", "") or ""), now)
        except Exception:
            logger.exception("Arrival request failed")
            return False
        if not say:
            return False
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        return True

    def _reminder_request(self, ev, now: float) -> bool:
        """"Remind me to ...", "set a timer for ...", "wake me at ...", "snooze":
        kept and acknowledged without the model."""
        r = self.reminders
        if r is None or not self._user_source(ev) or not self._meant_for_ash(ev) or self._is_guest(ev):
            return False                  # TV speech saying "remind me to..." or "wake me at 3" set alarms
        before = set(r.items)
        try:
            say = r.hear(str(getattr(ev, "text", "") or ""), now)
        except Exception:
            logger.exception("Reminder request failed")
            return False
        if not say:
            return False
        for rid in set(r.items) - before:
            it = r.items[rid]
            label = f"the {it.label} timer" if it.kind == "timer" else (
                "the alarm" if it.kind == "alarm" else f"the reminder to {it.text}")
            self.undo.push(label, lambda it=it: (setattr(it, "status", "cancelled"), r.save()), now)
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        return True

    def _timetable_request(self, ev, now: float) -> bool:
        """"My NoSQL class is on Sunday and Tuesday from 10 to 11:30", "when is my next class", "do I have class tomorrow":
        from the timetable the person said aloud. Only their own line."""
        tt = self.timetable
        if tt is None or not self._user_source(ev) or not self._meant_for_ash(ev) or self._is_guest(ev):
            return False
        try:
            say = tt.hear(str(getattr(ev, "text", "") or ""), now)
        except Exception:
            logger.exception("Timetable request failed")
            return False
        if not say:
            return False
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        self._last_why = {"kind": "asked", "query": "your timetable"}
        return True

    def _samsung_request(self, ev, now: float) -> bool:
        """"Write this in Samsung Notes", "what's in my Groceries note": read from the app's database, written through
        the app after a read-back and a yes. Only the person's own line; while a read-back or a dictation is open, their
        next line is for it even when it is not addressed."""
        s = self.samsung
        if s is None or not self._user_source(ev) or self._is_guest(ev):
            return False
        retry_open = s.failed is not None and now - s.failed["t"] <= s.RETRY_S
        if not (self._meant_for_ash(ev) or s.pending is not None or s.dictating is not None or retry_open):
            return False
        text = str(getattr(ev, "text", "") or "")
        s.notify = lambda say, ev=ev: self._said_later.put((ev, say, text))
        try:
            say = s.hear(text, now)
        except Exception:
            logger.exception("Samsung Notes request failed")
            return False
        if say is None:
            return False
        if say:                                       # "" = taken down quietly (dictation)
            self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        return True

    def _free_moment_request(self, ev, now: float) -> bool:
        """"What do you have in store for me for a free moment? This is a free moment." / "I'm free, ask me something": the user
        has opened the moment themselves, so what ASH has been saving for one (a question, a remark, a briefing) is offered now --
        the waiting rules do not apply. If there is nothing, it says so, and what is held back."""
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        text = str(getattr(ev, "text", "") or "")
        # "This is a free moment, ask me." said aloud has no 'Ash' in it and scored 0.17 (room talk), so nothing answered. The words
        # "free moment" are ASH's own feature: nobody says them to somebody else, so they are an address in themselves.
        said_to_ash = self._meant_for_ash(ev) or bool(re.search(r"\bfree\s+moment\b", text, re.I))
        if not said_to_ash:
            return False
        by_rule = (bool(self._FREE_Q.search(text) and self._FREE_ASK.search(text)) and len(text.split()) <= 30) or bool(self._FREE_BARE.match(text))
        from ..companion.freemoment import INVITE_SEEDS
        ch = self.chooser("invite", INVITE_SEEDS, accept=0.62, margin=0.1)
        if by_rule:
            if ch is not None:
                ch.learn(text, "invite")                            # what the patterns caught teaches the chooser
        elif ch is None or len(text.split()) > 16 or ch.classify(text).label != "invite":
            return False                                           # not by the patterns, and not by meaning either
        if self._moment_inflight is not None or self._wonder_inflight is not None:
            # one is already on its way: 8 Dec "Ask." then "Ask me." -- the second went to the model, which answered as if asked to ask itself
            self._wonder_say(ev, type("R", (), {"say": "It's coming -- one moment.", "outcome": "moment"})())
            return True
        self._free_until = now + (self.wonder.cfg.free_moment_s if self.wonder else 180.0)
        idle = self._idle_seconds()
        idle_s = 30.0 if idle is None else max(idle, 30.0)
        asked_me = bool(re.search(r"\bask\b", text, re.I)) and not re.search(r"\bfree\b", text, re.I)
        if asked_me:                                       # 'ask me': the questions ASH has been saving come first, then a mood check or a joke (5 Dec 13:54)
            first = self._wonder_step(now, idle_s, invited=True) or self._moment_step(now, idle_s, invited=True)
        else:
            first = self._moment_step(now, idle_s, invited=True) or self._wonder_step(now, idle_s, invited=True)
        if first:
            self._last_why = {"kind": "free_moment_invited"}
            return True
        held = []
        try:
            held = self.wonder.pending() if self.wonder is not None else []
        except Exception:
            logger.debug("could not list the held questions", exc_info=True)
        if held:
            why = ""
            try:
                why = self.wonder.why_not(self._wonder_env(now, idle_s), now)
            except Exception:
                logger.debug("could not say why", exc_info=True)
            first = held[0]
            say = (f"I have {len(held)} question{'s' if len(held) != 1 else ''} saved up -- the first is about {first.get('subject') or 'something'} -- "
                   + (f"but I can't ask {'them' if len(held) != 1 else 'it'} now: {why}." if why else "but I can't ask now, and I can't tell why."))
        else:
            # Nothing saved is not a reason to go quiet when the person has just said "ask me anything": ask something, from
            # what ASH does not know yet (it said "nothing saved up, ask me something instead", which is the opposite of the invitation).
            say = "Okay, free moment. " + self._curious_question(now)
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "moment"})())
        self._last_why = {"kind": "free_moment_none"}
        return True

    def _search_request(self, ev, now: float) -> bool:
        """"Look up cat pics", "search YouTube for lo-fi", "google segue": the default browser opened on the search page -- a URL and nothing else, nothing read or
        sent by ASH (websearch.py). Through the desktop executor that already opens apps; without it, not taken."""
        d = self.desktop
        if d is None or not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        from ..agenda import websearch
        from src.senses.mic import MicrophoneSensor
        text = str(getattr(ev, "text", "") or "")
        got = websearch.parse(MicrophoneSensor.strip_address(text) or text, self.cfg.search_engine)
        if got is None:
            return False
        engine, query = got
        ok = bool(d.ex.open(websearch.url_for(engine, query)))
        say = websearch.say(engine, query) if ok else "I couldn't open the browser for that."
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        self._last_why = {"kind": "asked", "query": text[:80]}
        return True

    def _define_request(self, ev, now: float) -> bool:
        """"Define segue", "what does ubiquitous mean": a Wiktionary definition, only the word sent, only when said to ASH (define.py). Offline: not answered
        here, and the model answers as before."""
        d = self.define
        if d is None or not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        from src.senses.mic import MicrophoneSensor
        text = str(getattr(ev, "text", "") or "")
        try:
            say = d.hear(MicrophoneSensor.strip_address(text) or text)
        except Exception:
            logger.exception("Define failed")
            return False
        if not say:
            return False
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        self._last_why = {"kind": "facts"}
        return True

    def _facts_request(self, ev, now: float) -> bool:
        """"Who was Ada Lovelace?": a Wikipedia summary, only if switched on and only
        when said to ASH. No connection: not answered here, the model answers."""
        f = self.facts
        if f is None or not f.enabled or not self._user_source(ev) or not self._meant_for_ash(ev):
            return False
        kin = self._kin_asked(str(getattr(ev, "text", "") or ""))
        if kin and not bool((getattr(ev, "meta", None) or {}).get("guest")):
            who, word = kin[0][:1].upper() + kin[0][1:], kin[1]           # nothing that holds people had the answer: said so, and never looked up
            tell = f"“{who}'s brother is ...”" if word in ("family", "relatives", "parents", "siblings", "children", "kids") else f"“{who}'s {word} is ...”"
            self._wonder_say(ev, type("R", (), {"say": f"I don't know {who}'s {word} yet. Say {tell} and I'll keep it.", "outcome": "desktop"})())
            self._last_why = {"kind": "memory"}
            return True
        near = self._sounds_like_someone_known(str(getattr(ev, "text", "") or ""))
        if near:
            self._wonder_say(ev, type("R", (), {"say": near, "outcome": "desktop"})())
            self._last_why = {"kind": "memory"}
            return True
        try:
            say = f.hear(str(getattr(ev, "text", "") or ""))
        except Exception:
            logger.exception("Facts lookup failed")
            return False
        if not say:
            return False
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        self._last_why = {"kind": "facts"}
        return True

    def _kids_request(self, ev, now: float) -> bool:
        """Kids mode on/off (a passphrase if one is set; never by a guest), and while on: grown-up requests refused."""
        k = getattr(self, "kids", None)
        if k is None or not self._user_source(ev):
            return False
        text = str(getattr(ev, "text", "") or "")
        guest = bool((getattr(ev, "meta", None) or {}).get("guest"))
        say = k.passphrase_heard(text, guest)
        if say is None:
            kind = k.parse(text)
            if kind == "on" and self._meant_for_ash(ev):
                say = k.start(text, now)
            elif kind == "off" and self._meant_for_ash(ev):
                say = k.stop_asked(guest)
            elif k.active and self._meant_for_ash(ev):
                say = k.refuse(text)             # only a line said to ASH: overheard speech gets no answer
        if not say:
            return False
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "moment"})())
        return True

    def _is_free_moment(self, now: float) -> bool:
        """A free moment is open (a stretch of work ended, or a long read, or they are simply free) -- and never while they
        can't be talked to (in a call, a game, a presentation, focus mode, away)."""
        a = self._avail
        if self.cfg.free_after_s > 0 and a is not None and not a.can_talk:
            return False
        return (now < self._free_until) or self._free_to_talk(now)

    def _nudge_context(self, now: float, idle_s: Optional[float]):
        """The machine and the calendar, read once per tick: the nudge engine and the anticipator both ask, and each used to probe psutil and read the calendar."""
        memo = getattr(self, "_tick_nudge_context_cache", None)
        if memo is not None and memo[0] == now and memo[1] == idle_s:
            return memo[2]
        w = self._read_nudge_context(now, idle_s)
        self._tick_nudge_context_cache = (now, idle_s, w)
        return w

    def _read_nudge_context(self, now: float, idle_s: Optional[float]):
        from datetime import datetime, timedelta
        from ..agenda.nudger import NudgeContext, birthdays_from
        context = NudgeContext(now=now, idle_s=idle_s, activity=self.occasion.now())
        calendar_source = self.calendar
        if calendar_source is not None and calendar_source.cfg.enabled and (calendar_source.cfg.files or calendar_source.cfg.urls):
            try:
                today = datetime.fromtimestamp(now).date()
                for day in (today, today + timedelta(days=1)):
                    for calendar_event in calendar_source.events_on(day):
                        if not calendar_event.allday:
                            context.events.append((calendar_event.start.timestamp(), calendar_event.summary))
            except Exception:
                logger.exception("Nudge context: reading the calendar failed")
        try:
            if self.cfg.nudger_probe is not None:
                context.battery, context.mem_percent = self.cfg.nudger_probe()
            else:
                import psutil
                battery = psutil.sensors_battery()
                context.battery = (float(battery.percent), bool(battery.power_plugged)) if battery is not None else None
                context.mem_percent = float(psutil.virtual_memory().percent)
        except Exception:
            pass
        if self.governor is not None:
            # One memory notice, not two: with the governor running, _memory_notice says it (20 minutes high, once per three hours, kept across
            # restarts). 26 Nov "Memory is 95% full" came at 20:41 and again at 20:52 after a restart, beside the governor's own.
            context.mem_percent = None
        if self.notes is not None:
            context.birthdays = birthdays_from(self.notes.items)
        return context

    def _nudger_step(self, now: float, idle_s: Optional[float]):
        """Every half minute: the one thing worth saying from everything ASH notices, if there is one -- offered
        through the gate, so muted, paused, quiet hours, focus and the hourly budget still decide."""
        nudger = self.nudger
        if nudger is None or now - self._nudger_last_step_at < 30.0 or self.privacy.paused or self.gate.muted:
            return
        self._nudger_last_step_at = now
        try:
            nudge = nudger.tick(self._nudge_context(now, idle_s))
        except Exception:
            logger.exception("Nudger step failed")
            return
        if nudge is None:
            return
        self.submit(SensorEvent(source="flow", modality=Modality.TEXT, text=nudge.say, salience=0.6, urgency=nudge.urgency,
                                ts=now, persistable=False,
                                meta={"offer": "situation", "offer_strength": nudge.strength, "say": nudge.say,
                                      "topic": "situation", "situation": nudge.key}))

    _IDEAS_Q = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:what(?:'?s|\s+is|\s+was)\s+(?:the\s+|my\s+)?(?:last|latest|newest|most\s+recent)\s+idea(?:\s+(?:i\s+(?:told|talked\s+to|gave|had|said\s+to)\s+you(?:\s+about)?|i\s+had))?"
                           r"|what\s+(?:ideas|plans)\s+(?:have\s+i|did\s+i)\s+(?:told|tell|given|give|talked\s+(?:to\s+)?you\s+about|mentioned|shared)(?:\s+you)?|what\s+were\s+my\s+(?:ideas|plans)|list\s+my\s+ideas)\W*$", re.I)

    _IDEA_LINE = re.compile(r"\b(?:i\s+think\s+(?:we|i)\s+(?:could|should|can|might)|what\s+if\s+(?:we|i)|my\s+idea\s+is|i\s+(?:had|have)\s+an\s+idea|we\s+could\s+(?:build|make|try|use)|"
                            r"i\s+(?:want|plan|'?m\s+going)\s+to\s+(?:build|make|create)|i'?m\s+(?:trying|planning)\s+to\s+(?:build|make))\b", re.I)

    def _ideas_request(self, ev, now: float) -> bool:
        """"What's the last idea I talked to you about?" / "what ideas have I told you?": from what ASH holds -- the person's claims and the lines that put an idea forward
        ("I think we could...", "what if we...", "I'm trying to build..."), newest first. 2 Dec 22:37 it went to the model."""
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        text = str(getattr(ev, "text", "") or "")
        if not self._IDEAS_Q.match(text):
            return False
        ideas: List[str] = []
        norm = lambda x: re.sub(r"[^a-z0-9 ]", "", x.lower()).strip()                         # noqa: E731
        for s_ in reversed(list(self._user_sentences())):
            s_ = re.sub(r"\s*\[mentions:[^\]]*\]", "", s_).strip()
            if self._IDEA_LINE.search(s_) and norm(s_) not in {norm(i) for i in ideas}:
                ideas.append(s_[:160])
        try:
            for c in self._claims().all():
                if c.get("kind") in ("hypothesis", "plan", "idea") and norm(c.get("text", "")) not in {norm(i) for i in ideas}:
                    ideas.append(str(c.get("text", ""))[:160])
        except Exception:
            pass
        last = bool(re.search(r"\b(?:last|latest|newest|most\s+recent)\b", text, re.I))
        if not ideas:
            say = "You haven't told me an idea yet that I still have."
        elif last:
            say = f"The last idea you told me: \u201c{ideas[0]}\u201d."
        else:
            say = "Your ideas, newest first: " + " / ".join(f"\u201c{i}\u201d" for i in ideas[:4]) + "."
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        return True

    def _weekly_request(self, ev, now: float) -> bool:
        """"How was my week?": from what ASH keeps, no model."""
        w = self.weekly
        if w is None or not self._user_source(ev):
            return False
        try:
            say = w.hear(str(getattr(ev, "text", "") or ""), now)
        except Exception:
            logger.exception("Weekly review failed")
            return False
        if not say:
            return False
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "briefing"})())
        return True

    def _polish_draft(self, body: str, how: str) -> Optional[str]:
        """"Make it more formal": the one draft step that uses the language model, and only because it was asked."""
        llm = getattr(self.ash, "llm", None)
        if llm is None or not hasattr(llm, "invoke"):
            return None
        prompt = (f"Rewrite this short email so it is {how}. Keep its meaning, its greeting and its sign-off name; add "
                  f"nothing that is not in it; no subject line; reply with the email text only.\n\n{body}")
        out = llm.invoke(prompt)
        return str(getattr(out, "content", out) or "").strip() or None

    def _drafts_request(self, ev, now: float) -> bool:
        """"Reply to Omar saying I'll be late", "send it": drafted by rule, read back, sent only on "send it" (and only
        with email.allow_send on). Only for lines said to ASH, never a guest; the read-back waits for a stranger."""
        d = getattr(self, "drafts", None)
        if d is None or not self._user_source(ev) or not self._meant_for_ash(ev)                 or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        try:
            say = d.hear(str(getattr(ev, "text", "") or ""), now)
        except Exception:
            logger.exception("Drafts failed")
            return False
        if not say:
            return False
        if say.startswith("Here's the draft"):
            say = self._maybe_hold(say, now)
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        self._last_why = {"kind": "asked", "query": str(getattr(ev, "text", ""))[:80]}
        return True

    def _email_request(self, ev, now: float) -> bool:
        """"Any new email?": the unread count and senders, read-only, no model."""
        b = self.inbox
        if b is None or not self._user_source(ev) or not self._meant_for_ash(ev):
            return False
        try:
            say = b.hear(str(getattr(ev, "text", "") or ""))
        except Exception:
            logger.exception("Email request failed")
            return False
        if not say:
            return False
        say = self._maybe_hold(say, now)
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        return True

    def _weather_request(self, ev, now: float) -> bool:
        """"What's the weather like today?" for the place set, without the model.
        Another place, or no place set, is left to the brain's weather tool."""
        w = self.weather
        if w is None or not self._user_source(ev) or not self._meant_for_ash(ev):
            return False
        try:
            say = w.hear(str(getattr(ev, "text", "") or ""), now)
        except Exception:
            logger.exception("Weather request failed")
            return False
        if not say:
            return False
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "research"})())
        return True

    def _calendar_request(self, ev, now: float) -> bool:
        """"What's on my calendar today?": read from the .ics sources, no model."""
        c = self.calendar
        if c is None or not self._user_source(ev) or not self._meant_for_ash(ev):
            return False
        try:
            say = c.hear(str(getattr(ev, "text", "") or ""), now)
        except Exception:
            logger.exception("Calendar request failed")
            return False
        if not say:
            return False
        say = self._maybe_hold(say, now)
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "research"})())
        return True

    def _research_request(self, ev, now: float) -> bool:
        """"Look into X": a job started, acknowledged without the model."""
        r = self.research
        if r is None or not self._user_source(ev) or not self._meant_for_ash(ev):
            return False                          # a lecture saying "research X" does not start an online job
        try:
            say = r.hear(str(getattr(ev, "text", "") or ""), now)
        except Exception:
            logger.exception("Research request failed")
            return False
        if not say:
            return False
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "research"})())
        return True

    def _briefing_request(self, ev, now: float) -> bool:
        """"Brief me" / "what's my day look like": composed and said there and
        then, without the model."""
        b = self.briefings
        if b is None or not self._user_source(ev):
            return False
        kind = asked_for_briefing(str(getattr(ev, "text", "") or ""))
        if kind is None:
            return False
        text = b.compose(kind, now) or "Nothing much to report: no events I know of, and no questions waiting."
        b.stats["asked"] += 1
        text = self._maybe_hold(text, now)
        self._wonder_say(ev, type("R", (), {"say": text, "outcome": "briefing"})())
        return True

    def _triggers(self):
        t = getattr(self, "_trig", None)
        if t is None:
            from ..agenda.triggers import Triggers
            base = getattr(self.cfg, "corpus_path", None)
            t = self._trig = Triggers(os.path.join(os.path.dirname(base), "triggers.json") if base else None, clock=lambda: self.clock())
        return t

    _TRIG_LIST = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:what\s+are\s+you\s+watching\s+for|what\s+(?:triggers|conditions)\s+(?:do\s+i\s+have|are\s+set)|list\s+(?:my\s+)?triggers)\W*$", re.I)

    _TRIG_CLEAR = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:stop\s+watching\s+for\s+(?:all\s+of\s+)?(?:that|those|them|everything)|clear\s+(?:my\s+|all\s+)?triggers|cancel\s+(?:all\s+)?(?:my\s+)?triggers)\W*$", re.I)

    def _trigger_request(self, ev, now: float) -> bool:
        """"When I open drawio, remind me about the deadline" / "if my battery drops below 20 percent tell me": kept as a trigger, by rule (triggers.py); they went to the
        model, which can only say it will. "What are you watching for" lists them; "clear my triggers" drops them."""
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        from ..agenda import triggers
        text = str(getattr(ev, "text", "") or "")
        tg = self._triggers()
        if self._TRIG_LIST.match(text):
            say = tg.say_all()
        elif self._TRIG_CLEAR.match(text):
            n = tg.clear()
            say = f"Okay, I've stopped watching for {n} thing{'s' if n != 1 else ''}." if n else "I wasn't watching for anything."
        else:
            t = triggers.parse(text)
            if t is None:
                return False
            say = tg.add(t)
            self.undo.push("the reminder " + triggers.describe(t), lambda tt=tg, x=tg.items[-1]: (tt.items.remove(x), tt.save()) if x in tt.items else None, now)
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        self._last_why = {"kind": "asked", "query": text[:80]}
        return True

    def _trigger_step(self, now: float) -> None:
        """Every few seconds: is any condition the person asked about now true? Said once (again only after it stopped being true, for 'whenever')."""
        tg = getattr(self, "_trig", None)
        if tg is None or not tg.items or self.privacy.paused:
            return
        if now - getattr(self, "_trig_at", 0.0) < 3.0:
            return
        self._trig_at = now
        lines: List[str] = []
        if any(t["kind"] == "app" for t in tg.items):
            aw = self.periphery.sensors.get("active_window") if getattr(self, "periphery", None) is not None else None
            front = (self._front_title() + " " + str(getattr(aw, "last_process", "") or "")).lower()
            if front.strip():
                lines += tg.due_app(front)
        if any(t["kind"] == "level" for t in tg.items) and now - getattr(self, "_trig_level_at", 0.0) >= 30.0:
            self._trig_level_at = now
            stats = self._trigger_stats() if hasattr(self, "_trigger_stats") else None
            if stats is None:
                from ..voice import voicectl
                stats = voicectl.read_stats() or {}
            lines += tg.due_level(stats)
        for line in lines:
            self.response_sink(line, {"addressed": False, "source": "reminder", "attention": None, "pathway": "watch"})

    def _ledger_request(self, ev, now: float) -> bool:
        """"How are you doing across the board?" (misslog.matrix; 242) and "what do you keep sending to the model?" (misslog.to_model; 235): from the scored turns."""
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        ml = getattr(self, "misslog", None)
        text = str(getattr(ev, "text", "") or "")
        if ml is None:
            return False
        if self._MATRIX.match(text):
            say = ml.matrix()
        elif self._TO_MODEL.match(text):
            say = ml.to_model()
        else:
            return False
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        self._last_why = {"kind": "asked", "query": text[:80]}
        return True

    def _task_request(self, ev, now: float) -> bool:
        """A multi-step request: show the plan, run it on a yes."""
        tk = self.tasks
        if tk is None or not self._user_source(ev) or self._capture is not None:
            return False
        if tk.awaiting(now) is not None:
            if not self._may_confirm(ev, now):
                return False              # "Go ahead?" is answered by the user, not by whoever is talking nearby
        elif not self._meant_for_ash(ev) or self._is_guest(ev):
            return False                  # overheard "open X then close Y" made a plan, and a "yes" ran it
        try:
            from src.senses.mic import MicrophoneSensor
            text = MicrophoneSensor.strip_address(str(getattr(ev, "text", "") or ""))
            res = tk.hear(text, now)
        except Exception:
            logger.exception("Task request failed")
            return False
        if not res:
            return False
        if "run" in res:
            say = tk.summary(self._run_steps(ev, res["run"], now))
            self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
            return True
        self._wonder_say(ev, type("R", (), {"say": res["say"],
                                             "outcome": "followup" if res.get("asking") else "desktop"})())
        return True

    _STEP_HANDLERS = ("_watch_request", "_reminder_request", "_media_request", "_desktop_request",
                      "_smarthome_request", "_research_request", "_tab_request", "_control_request")

    def _step_why(self, step: str) -> str:
        """Why a plan step could not be done, in plain words (2 Dec 14:49: 'I couldn't do: Close this tab, open YouTube.' and nothing else)."""
        t = str(step or "").lower()
        if self.privacy.paused:
            return "I'm paused for privacy"
        if re.search(r"\b(?:tab|page|browser|window|youtube|site)\b", t):
            try:
                title = str(self._front_title() or "")
            except Exception:
                title = ""
            if not re.search(r"opera|chrome|edge|firefox|brave|youtube", title, re.I):
                return "no browser window is in front"
        c = getattr(self, "control", None)
        if c is not None and not getattr(getattr(c, "cfg", None), "enabled", True) and re.search(r"\b(?:click|press|scroll|type|tab|close|full\s*screen)\b", t):
            return "keyboard and mouse control is off"
        return "I don't know how to do that one yet"

    def _run_steps(self, ev, steps: List[str], now: float) -> List[Dict[str, Any]]:
        """Each step through the part of ASH that does it; what each said is
        kept, not spoken, and said together after."""
        from src.senses.base import Modality, SensorEvent
        out = []
        stopped = False
        for i, step in enumerate(steps):
            if stopped:
                out.append({"step": step, "said": "", "skipped": True})
                continue
            self._wait_for_window(steps, i)
            sub = SensorEvent(source=getattr(ev, "source", "console"), modality=Modality.TEXT, text=step,
                              addressed=True, salience=0.9, urgency=0.6)
            self._capture = []
            try:
                for name in self._STEP_HANDLERS:
                    if getattr(self, name)(sub, now):
                        break
                d = self.desktop
                if d is not None and getattr(d, "_pending", None):
                    # "Close Word?" -- the whole plan was already approved.
                    self._capture = [d.hear("yes", now) or ""]
            except Exception:
                logger.exception("Task step failed: %s", step)
            finally:
                said, self._capture = " ".join(x for x in (self._capture or []) if x), None
            out.append({"step": step, "said": said, **({} if said else {"why": self._step_why(step)})})
            if not said:
                stopped = True
        return out

    def _wait_for_window(self, steps: List[str], i: int, limit: float = 8.0) -> None:
        """'Open Claude, then switch to Claude': the switch waits (up to `limit` s) for the window the step before opened -- it switched before Claude existed."""
        m = re.match(r"^\s*(?:please\s+)?(?:switch|go|change)\s+(?:back\s+)?to\s+(?:the\s+)?(?P<w>[\w .+-]{2,30}?)\s*$", str(steps[i]), re.I)
        if not m or i == 0 or not re.match(r"^\s*(?:open|launch|start|fire\s+up|bring\s+up)\b", str(steps[i - 1]), re.I):
            return
        want = m.group("w").lower()
        t0 = time.time()
        while time.time() - t0 < limit:
            try:
                if want in str(self._front_title() or "").lower() or self._window_open(want):
                    return
            except Exception:
                return
            time.sleep(0.5)

    def _window_open(self, name: str) -> bool:
        d = self.desktop
        try:
            return bool(d is not None and any(name in str(p).lower() for p in (d.ex.running_names() if hasattr(d.ex, "running_names") else [])))
        except Exception:
            return False

    def _focus_request(self, ev, now: float) -> bool:
        """"I'm focusing for an hour" / "I'm done focusing"."""
        f = self.focus
        if f is None or not self._user_source(ev) or not self._meant_for_ash(ev):
            return False          # a TV saying "stop focusing on..." is not "Focus wasn't on."
        was = f.active(now)
        say = f.hear(str(getattr(ev, "text", "") or ""), now)
        if say is None and was and not f.active(now):
            say = self._focus_summary()
            self._focus_was = False
        if not say:
            return False
        if f.active(now):
            self._focus_was = True
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        return True

    def _focus_summary(self) -> str:
        extra = []
        w = self.wonder
        if w is not None:
            n = sum(1 for x in w.wonders.values() if x.status == "pending")
            if n:
                extra.append(f"{n} question{'s are' if n != 1 else ' is'} waiting")
        r = self.research
        if r is not None:
            j = r.ready(self.clock())
            if j is not None:
                extra.append(f"your research on {j.topic} is ready")
        fu = self.followups
        if fu is not None:
            due = fu.status(self.clock()).get("due", 0)
            if due:
                extra.append(f"{due} follow-up{'s' if due != 1 else ''} to ask about")
        return self.focus.summary(extra)

    def _focus_tick(self, now: float):
        """Focus that ran out on its own: say the summary once."""
        f = self.focus
        if self._focus_was and not f.active(now):
            self._focus_was = False
            if self.gate.muted or self.privacy.paused:
                return
            self._last_why = {"kind": "asked", "query": "focus mode"}
            try:
                self.response_sink(self._focus_summary(), {"addressed": False, "source": "focus",
                                                            "attention": None, "pathway": "focus"})
            except Exception:
                logger.exception("Response sink failed")

    # ------------------------------------------------------------------
    def _plan_active(self) -> bool:
        f = getattr(self.brain, "follower", None)
        return bool(f is not None and getattr(f, "active", False)
                    and hasattr(self.brain, "advance_plan"))

    def _drop_plan(self, reason: str):
        if self._plan_active():
            try:
                self.brain.follower.drop(reason)
            except Exception:
                logger.exception("Could not drop plan")

    def _advance_plan(self):
        """Take the next step of the brain's active plan and say what came of it."""
        if not self.cfg.follow_plans or not self._plan_active():
            return
        if self._user_busy >= 1.0:
            return                       # typing right now: wait, the plan keeps
        try:
            response = self.brain.advance_plan()
        except Exception:
            self.stats["errors"] += 1
            logger.exception("Plan step failed; dropping the plan")
            self._drop_plan("error")
            return
        if response is None:
            return
        self.stats["plan_steps"] += 1
        self._last_activity = time.time()
        text = (response.text or "").strip()[: self.cfg.max_response_chars]
        if not text:
            return
        try:
            self.response_sink(text, {
                "addressed": True,
                "source": "plan",
                "attention": None,
                "pathway": response.pathway.value,
                "plan": dict(getattr(response.trace, "plan", None) or {}),
            })
        except Exception:
            logger.exception("Response sink failed")
