"""AmbientRuntime: answers (moved from ambient.py)."""

from __future__ import annotations

import logging
from typing import Any
from typing import Callable
from typing import Dict
from typing import List
from src.senses.base import Modality
from typing import Optional
from src.senses.base import SensorEvent
from src.brain.corrections import default as _corrections
from . import knowledge_base as _wm
from src.senses import address
from .explain import asked_why
from .explain import asks_source
from . import browsing as browsing_mod
from . import clipboard as clipboard_mod
from . import digest as digest_mod
from .explain import explain
from . import honest
import os
import re
from src.brain.corrections import read_correction
from . import remember as remembering
from .explain import source_reply
import tempfile
import threading
import time
import types
from . import uxreport
from . import voicectl
from .forget import wants_forget
from .forget import wants_undo
from .rt_common import (REPHRASED, _as_you, _similar, is_failure_text)

logger = logging.getLogger("ash.daemon.ambient")


class AnswersMixin:
    WATCHING_IDLE_S = 60.0

    def _known_others(self):
        """The first names of the people ASH was told about, so a line said to one of them is not taken as said to ASH."""
        try:
            kb = getattr(self.wonder, "kb", None)
            names = set()
            if kb is not None:
                with kb._lock:
                    for k, p in kb.people.items():
                        for n in (str(p.get("name") or k).split()[:1]):
                            if len(n) >= 3:
                                names.add(n.lower())
            address.KNOWN_OTHERS.clear()
            address.KNOWN_OTHERS.update(names)
        except Exception:
            logger.debug("could not list the people it knows", exc_info=True)

    def _timed_restore(self, now: float):
        """"Mute the microphone for 10 minutes": switched back on when the time is up (voicectl.TIMED)."""
        due = [x for x in getattr(self, "_timed_back", []) if now >= x[0]]
        if not due:
            return
        self._timed_back = [x for x in self._timed_back if x not in due]
        for _t, name in due:
            try:
                if name == "privacy_on":
                    self.privacy.resume()
                else:
                    sensor = {"mic_off": "microphone", "camera_off": "camera", "screen_off": "screenshot"}[name]
                    ok, why = self.set_sensor(sensor, True)
                    logger.info("Timed %s is over: %s %s", name, "back on" if ok else "could not turn it back on:", why or "")
            except Exception:
                logger.exception("Could not undo %s", name)

    def _refresh_about_you(self, now: float):
        """The model is told, in a few lines, what ASH really is and can do (selfmodel.block) -- refreshed once a minute."""
        if now - getattr(self, "_about_at", -1e12) < 60.0:
            return
        self._about_at = now
        try:
            from . import selfmodel
            self.brain.about_you = selfmodel.block(self)
        except Exception:
            logger.debug("about-you block not built", exc_info=True)

    moment = None                                  # ASH at this instant (moment.py): taken at the top of _handle_event, its turn layer refreshed once the line is read

    STARTUP_QUIET_S = 180.0

    def _just_started(self) -> bool:
        """The first three minutes after a start: nothing volunteered (answers, reminders and watches are not volunteered)."""
        st = getattr(self, "started_at", None)
        return bool(st) and 0.0 <= time.time() - st < type(self).STARTUP_QUIET_S

    def _notices(self, **set_) -> Dict[str, Any]:
        """state/notices.json: read it, or set keys in it. Nothing kept when there is no path."""
        p = getattr(self.cfg, "notices_path", None)
        if not p:
            return {}
        from src.memory.atomic import load_json, write_json
        try:
            d = dict(load_json(p, {}) or {})
        except Exception:
            d = {}
        if set_:
            d.update(set_)
            try:
                write_json(p, d)
            except Exception:
                logger.debug("could not write %s", p, exc_info=True)
        return d

    def _back_from_restart(self) -> None:
        """'Restarting. Back in a minute.' -- and when it is: 'I'm back.' (26 Nov the first thing after each restart was a mood question.)"""
        d = self._notices()
        at = d.get("restart_at")
        if at is None:
            return
        self._notices(restart_at=None)
        try:
            if 0.0 <= time.time() - float(at) <= 600.0 and not self.gate.muted and not self.privacy.paused:
                self._speech_say("I'm back.", "control")
        except Exception:
            logger.debug("could not say I'm back", exc_info=True)

    def _welcome_if_new(self) -> None:
        """The first time ASH runs with nothing remembered (a fresh clone: the repository ships no memory), it says hello once and how to start. A machine that already has a memory is marked, silently."""
        if not getattr(self.cfg, "welcome", False) or not getattr(self.cfg, "notices_path", None) or self._notices().get("welcomed"):
            return
        self._notices(welcomed=time.time())
        try:
            store = getattr(getattr(getattr(self.ash, "episodic_memory", None), "store", None), "episodes", None) or {}
            ents = getattr(getattr(getattr(self.ash, "entity_memory", None), "store", None), "entities", None) or {}
            if len(store) > 3 or len(ents) > 1 or self.gate.muted or self.privacy.paused:
                return
            from .welcome import text as _welcome
            self.response_sink(_welcome(str(getattr(self.brain, "user", "") or "")), {"addressed": False, "source": "watch", "attention": None, "pathway": "watch"})
            self.stats["welcomed"] = self.stats.get("welcomed", 0) + 1
        except Exception:
            logger.debug("welcome failed", exc_info=True)

    # "Switch to Gemini's tab" / "go to the YouTube tab" / "open my Gmail tab": a browser tab by what it is called (26 Nov: ignored).
    _TAB = re.compile(r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:please\s+)?(?:(?:can|could)\s+you\s+)?(?:switch|go|change|jump|flip|take\s+me)\s+(?:back\s+)?(?:over\s+)?to\s+(?:the\s+|my\s+)?"
                      r"(?P<w>[\w .'-]{2,40}?)(?:'s)?\s+tab(?:\s+(?:please|now))?\s*[.!?]*\s*$|"
                      r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:open|show(?:\s+me)?|bring\s+up)\s+(?:the\s+|my\s+)?(?P<w2>[\w .'-]{2,40}?)(?:'s)?\s+tab(?:\s+(?:please|now))?\s*[.!?]*\s*$", re.I)

    # "Ash." / "A.S.H." / "hey Ash" on its own -- 26 Nov 20:52 it went to the folder tool ("That doesn't look like an existing folder..") -- and
    # "Ash, are you there?" / "you up?" / "can you hear me?": answered at once, and the next line is taken as said to ASH (its "?" holds the floor).
    _NAME = r"(?:ash|ashe|a\.?\s?s\.?\s?h\.?)"

    _SUMMON = re.compile(r"^\W*(?:(?:hey|yo|hi|ok(?:ay)?|oi)[,\s]+)?" + _NAME + r"\W*$", re.I)

    _THERE = re.compile(r"^\W*(?:(?:hey|yo|hi|ok(?:ay)?)[,\s]+)?(?:" + _NAME + r"[,\s]+)?(?:are\s+you\s+(?:there|here|awake|up|listening|with\s+me|still\s+(?:there|on|up))|"
                        r"you\s+(?:there|up|awake|listening|with\s+me|still\s+there)|can\s+you\s+hear\s+me|do\s+you\s+hear\s+me)(?:[,\s]+" + _NAME + r")?\W*$", re.I)

    # "Its you .. i'm building you as i go and use you to see what i need to improve" (26 Nov, 66 s on the model, which answered "I see you're
    # building me, that's fascinating! ... Now, how can I assist you today?"): the person telling ASH that it is the project. Said back plainly,
    # and A.S.H is kept as ASH itself so it is never asked about.
    _BUILDING = re.compile(r"\b(?:i'?m|im|i\s+am)\s+(?:just\s+)?(?:building|making|coding|programming|developing|improving|fixing|working\s+on|"
                           r"updating|testing)\s+you\b|\bi\s+(?:built|made|created|wrote|coded|programmed)\s+you\b|"
                           r"^\W*(?:a\.?\s?s\.?\s?h\.?|ash)\s+is\s+(?:just\s+)?you\b", re.I)

    def _builder_request(self, ev, now: float) -> bool:
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        text = str(getattr(ev, "text", "") or "")
        if len(text) > 200 or not self._BUILDING.search(text):
            return False
        kb = getattr(getattr(self, "wonder", None), "kb", None)
        try:
            if kb is not None and not kb.term_known("A.S.H"):
                kb.store_term("A.S.H", "ASH itself -- the assistant you are building")
        except Exception:
            logger.debug("could not keep A.S.H as myself", exc_info=True)
        say = ("I know -- I'm the code in A.S.H. When I get something wrong, say so; “what went wrong today” reads back what I "
               "tripped on.")
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "statement"})())
        return True

    def _summons_request(self, ev, now: float) -> bool:
        if not self._user_source(ev):
            return False
        text = str(getattr(ev, "text", "") or "")
        if self._SUMMON.match(text):
            say = "Yes?"
        elif self._THERE.match(text) and self._meant_for_ash(ev):
            say = "I'm here."
        else:
            return False
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "summons"})())
        if say == "I'm here.":
            address.conversation.note_ash_spoke(self.clock(), asked=True)    # "I'm here." has no "?", and the next line is still for ASH
        return True

    # "Ask Gemini about the NPU" / "ask Gemini whether my PC can run GTA 6": the person keeps a Gemini tab for the questions a 3B model on a squeezed
    # machine answers badly. The tab is brought forward (or Gemini opened) and the question put on the clipboard, to paste -- nothing is sent by ASH.
    _ASK_GEMINI = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:please\s+)?(?:(?:can|could)\s+you\s+)?(?:ask|check\s+with|put\s+it\s+to)\s+gemini\s+"
                             r"(?:(?:about|whether|if|for|on)\s+)?(?P<q>.{3,240}?)\s*[?.!]*\s*$", re.I)

    _GEMINI_BARE = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:ok(?:ay)?|yes|yeah|fine)[,\s]+)?(?:ask\s+gemini|(?:send|give|hand|pass|put)\s+(?:it|that|this)"
                              r"(?:\s+over)?\s+to\s+gemini|let\s+gemini\s+(?:answer|do|take)\s+(?:it|that|this)|use\s+gemini)(?:\s+instead)?(?:\s+please)?\W*$", re.I)

    def _relation_of(self, name: str) -> str:
        """'your cousin' for a name ASH knows, '' otherwise (said with a notification's sender)."""
        try:
            w = self.wonder
            if w is None or not name:
                return ""
            from .activity import norm
            p = w.kb.people.get(norm(name)) or w.kb.people.get(norm(name.split()[0]))
            rel = (p or {}).get("relation")
            return f"your {rel}" if rel else ""
        except Exception:
            return ""

    def _label_at(self, x: int, y: int, reach: int = 60) -> str:
        """What the screen says at (x, y): the nearest short on-screen text within `reach` px, so a taught click is replayed by name, not by a spot that may have moved."""
        ex = getattr(getattr(self, "control", None), "ex", None)
        if ex is None or not hasattr(ex, "screen_items"):
            return ""
        best, bd = "", reach * reach + 1
        for t, ix, iy in ex.screen_items(60):
            d = (ix - x) ** 2 + (iy - y) ** 2
            if d < bd:
                best, bd = t, d
        return best

    # ---- speedups.py: the answer cache, "more", the best model for this machine, "why was that slow" ---------------------------------------------
    def _answers(self):
        c = getattr(self, "answer_cache", None)
        if c is None:
            from .speedups import AnswerCache
            c = self.answer_cache = AnswerCache(getattr(self.cfg, "cache_path", None), clock=lambda: self.clock())
        return c

    _BEST_MODEL = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:which|what)\s+(?:language\s+)?model\s+(?:should\s+(?:i|you)\s+use|is\s+best(?:\s+for\s+(?:this|my)\s+(?:pc|computer|machine|laptop))?)|"
                             r"(?:pick|choose|use|switch\s+to)\s+the\s+best\s+model(?:\s+for\s+(?:this|my)\s+(?:pc|computer|machine|laptop))?)\W*$", re.I)

    _CLEAR_CACHE = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:clear|forget|empty|reset)\s+(?:your\s+|the\s+)?(?:answer\s+)?cache\W*$", re.I)

    def _speed_request(self, ev, now: float) -> bool:
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        text = str(getattr(ev, "text", "") or "").strip()
        if not text or len(text) > 120:
            return False
        from . import speedups

        def say(line: str) -> bool:
            self._wonder_say(ev, type("R", (), {"say": line, "outcome": "desktop"})())
            return True
        # "more" right after an answer: the model is asked to expand THAT answer (the line is handed on, rewritten)
        lp = getattr(self, "_last_model_prompt", None)
        if lp is not None:
            rewritten = speedups.more(text, lp[0], lp[1], self.clock())
            if rewritten is not None:
                ev.text = rewritten
                return False
        if not self._meant_for_ash(ev):
            return False
        if speedups.asks_why_slow(text):
            lt = getattr(self, "_last_turn", None) or {}
            g = self.governor
            note = ""
            try:
                rows = list(getattr(self.unrouted, "rows", []) or [])
                note = str(rows[-1].get("note") or "") if rows else ""
            except Exception:
                note = ""
            llm = getattr(getattr(self, "ash", None), "llm", None)
            return say(speedups.why_slow(float(lt.get("took_s") or 0), note, str(getattr(llm, "_ollama_model", "") or ""),
                                         getattr(g, "mem", None), getattr(g, "cpu", None), str(lt.get("pathway") or "")))
        if self._CLEAR_CACHE.match(text):
            return say(f"Cleared {self._answers().forget()} remembered answers.")
        if self._BEST_MODEL.match(text):
            try:
                from src.ui import settings as st
                import psutil
                have = st.choices(self, "llm.model")
                pick, why = speedups.best_model(have, psutil.virtual_memory().total / 1024 ** 3)
            except Exception:
                pick, why = "", "I can't read the installed models"
            if not pick:
                return say(f"I can't pick one: {why}.")
            cur = str(getattr(getattr(getattr(self, "ash", None), "llm", None), "_ollama_model", "") or "")
            if pick == cur:
                return say(f"{cur} is already the best fit here: {why}.")
            return say(f"For this computer I'd use {pick} ({why}); you're on {cur}. Say “use {pick}” to switch.")
        return False

    # "Latest commits in your repo" (27 Nov, 76 s: "I don't have a local repository on your machine"): the real list, read-only, from the folder ASH runs in.
    _COMMITS = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:what(?:'s|\s+are|\s+is)\s+|show\s+me\s+|tell\s+me\s+|read\s+me\s+)?(?:the\s+)?(?:latest|last|recent|newest)\s+"
                          r"(?:git\s+)?commits?(?:\s+(?:in|on|of|to)\s+(?:your|the|ash'?s|a\.s\.h'?s?)\s+(?:repo|repository|code|project|git))?\W*$|"
                          r"^\W*(?:what(?:'s|\s+is)\s+in\s+)?(?:your|the)\s+git\s+(?:log|history)\W*$", re.I)

    def _git_log_line(self) -> str:
        import subprocess
        try:
            r = subprocess.run(["git", "log", "-4", "--no-merges", "--format=%s"], cwd=os.getcwd(), capture_output=True, text=True, timeout=6,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            subjects = [x.strip() for x in (r.stdout or "").splitlines() if x.strip()]
        except Exception:
            subjects = []
        if not subjects:
            return "I can't read the git history from where I'm running."
        out = []
        for sub in subjects[:3]:
            head = re.split(r"[:;]|\s--\s", sub, maxsplit=1)[0].strip()
            out.append((head if 12 <= len(head) <= 90 else sub[:90]).rstrip(".,"))
        return "The latest commits: " + "; ".join(out) + "."

    def _denied_capability(self, text: str):
        from . import capabilities
        try:
            cap = capabilities.denies(text)
            return cap.says if cap is not None else None
        except Exception:
            return None

    def _ungrounded_self_claim(self, text: str):
        from . import selfknow
        try:
            return selfknow.ungrounded(text, selfknow.facts(self), self._memory_has)
        except Exception:
            return None

    def _selfknow_request(self, ev, now: float) -> bool:
        """'What model are you running?', 'what can you see right now?', 'can you hear me?' -- from the live state (selfknow.py), never the model's guess."""
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")) or not self._meant_for_ash(ev):
            return False
        from . import selfknow
        topic = selfknow.asks(str(getattr(ev, "text", "") or ""))
        if topic is None:
            return False
        say = selfknow.answer(topic, selfknow.facts(self))
        if topic == "hear" and say.startswith("Yes") and re.search(r"\bdid\s+you\s+(?:hear|get)\b", str(getattr(ev, "text", "") or ""), re.I):
            # "Did you hear me, Ash?" (4 Dec 13:12, to the model): what was heard last, so they know whether it got through and how
            prev = [x for x in list(getattr(self, "_recent_user", []) or [])[:-1] if not selfknow.asks(x)]
            if prev:
                say = f"Yes -- the last thing I heard from you was \u201c{prev[-1][:140]}\u201d."
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        return True

    def _fast_only(self, prompt: str, image, context: str):
        """The brain's answer when it comes from rules and tools (the clock, the calculator), or None when it would need the model."""
        try:
            return self.ash.think(prompt, image=image, context=context, fast_only=True)
        except TypeError:
            return None                          # a brain without the fast-only switch: keep the old behaviour (held for later)

    def _deferred_step(self, now: float) -> None:
        """Once memory is clearly back under (five points below the limit) and nothing is being said, the oldest kept question is asked, with a line saying so; two hours old, it is dropped."""
        q = self.__dict__.get("_deferred")
        pct = float(getattr(self.cfg, "defer_mem_pct", 0.0) or 0.0)
        if not q or pct <= 0 or self.privacy.paused:
            return
        q[:] = [d for d in q if now - d["at"] < 7200.0]
        if not q or getattr(self, "_thinking", False):
            return
        try:
            if float(self._memory_percent()) > pct - 5.0:
                return
        except Exception:
            return
        d = q.pop(0)
        # 4 Dec 19:07-19:17: a complaint kept at 96% memory was answered 90 s later against whatever screen was then up ("You're in VS Code"),
        # and "tell me what you suggest" 3 minutes late with "I don't have eyes". A kept question is answered only if nothing has happened since:
        # not if the person has said anything else to ASH in the meantime, and never one that is about what is in front of them.
        moved_on = float(getattr(self, "_last_said_t", 0.0) or 0.0) > float(d["at"]) + 5.0
        about_now = bool(re.search(r"\b(?:screen|see|look(?:ing)?|watch(?:ing)?|diagram|window|camera|this|here|now|suggest|code)\b", d["text"], re.I))
        if moved_on or about_now:
            try:
                self.response_sink(f"I couldn't get to “{d['text'][:80]}” in time, and you've moved on, so I won't answer it late. Ask it again if you still want it.",
                                   {"addressed": False, "source": "watch", "attention": None, "pathway": "watch"})
            except Exception:
                logger.exception("Could not drop a kept question")
            return
        try:
            from src.senses.base import Modality, SensorEvent
            self.response_sink(f"You asked me earlier: “{d['text'][:80]}” -- memory has freed up, so here's the answer.",
                               {"addressed": False, "source": "watch", "attention": None, "pathway": "watch"})
            self.submit(SensorEvent(source=d["source"], modality=Modality.TEXT, text=d["text"], addressed=True, salience=0.9, urgency=0.4, meta={"deferred": True}))
        except Exception:
            logger.exception("Could not ask a kept question")

    def _dryrun_request(self, ev, now: float) -> bool:
        """'How would you search a youtube video?' / 'what would you do if I said open chrome?' -- what ASH would do, said by its own readers (pipe stages, command rules, the encoder's features, its
        capability list) and never run (dryrun.py). 28 Nov that went to the model, which described a browser's address bar."""
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")) or not self._meant_for_ash(ev):
            return False
        from . import dryrun, pipeline, capabilities
        x = dryrun.parse(str(getattr(ev, "text", "") or ""))
        if not x:
            return False
        pipeline.ASK_HOOK = self._pipe_askable

        def stage(t):
            st = pipeline.match_stage(t)
            if st is None and voicectl.parse(t) is not None:
                st = types.SimpleNamespace(name="act", arg=t, say=t)
            return st
        ans = dryrun.describe(x, pipeline.parse, stage, self._meaning_route, capabilities.closest)
        self._wonder_say(ev, type("R", (), {"say": ans, "outcome": "answered"})())
        self._last_why = {"kind": "self", "about": "dry run"}
        return True

    def _followup_request(self, ev, now: float) -> bool:
        """"What about now?" asks the last question again; "what does that mean?" looks up the terms in the last answer in what ASH learned and its knowledge pack (followup.py)."""
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")) or not self._meant_for_ash(ev):
            return False
        from . import followup
        k = followup.kind(str(getattr(ev, "text", "") or ""))
        prev = getattr(self, "_prev_line", None)
        out_ = str(getattr(self, "_last_out", "") or "")
        last = (prev[0], out_, prev[1]) if prev else None
        if k is None or last is None or now - last[2] > 900.0:
            return False

        def say(line: str) -> bool:
            self._wonder_say(ev, type("R", (), {"say": line, "outcome": "answered"})())
            return True
        if k == "again":
            self.stats["followup_again"] = self.stats.get("followup_again", 0) + 1
            if self._rules(self._as_said(ev, last[0], "again"), now):
                return True
            # not a rule (a sum, a fact the brain answers): the line becomes the last question, and goes on from here as that
            ev.meta = dict(getattr(ev, "meta", None) or {}, heard_as=str(getattr(ev, "text", "") or ""), read_as="again")
            ev.text = last[0]
            return False
        from . import learnweb
        st = self._learn_store()
        for term in followup.terms(last[1]):
            hit = learnweb.find_learned(st, term)
            if hit:
                return say(f"{term}: " + learnweb.answer_topic(*hit))
            pk = learnweb.pack_lookup(term)
            if pk:
                return say(f"{term}: {pk[:260]}")
        return say("Which part do you mean? Say the word and I'll look it up -- “what is <word>” -- or I'll learn it if you say “learn how to <word>”.")

    def _manualdesk_request(self, ev, now: float) -> bool:
        """The manual as man pages generated from the coverage table (manualpages.py): 'which command is for X', 'how do I ...' (the one example), 'list your features', 'show section learning', 'export what you know', 'no tips'."""
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")) or not self._meant_for_ash(ev):
            return False
        from . import manualpages as mp
        text = str(getattr(ev, "text", "") or "").strip()
        op = mp.parse(text)
        if op is None and 0 < len(text.split()) <= 14:
            route = self._meaning_route(text)
            if (route is not None and route.sure and route.label in ("manual_find", "manual_list", "manual_export")
                    and not re.match(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:can|could|do|does|are|will|would)\s+you\b", text, re.I) and re.search(r"\b(?:features?|commands?|sections?|manual|abilities|how\s+(?:do|can)\s+i|way\s+to|export|file)\b", text, re.I)):
                op = mp.parse(route.phrase)
        if op is None:
            return False
        kind, arg = op

        def say(line: str) -> bool:
            self._wonder_say(ev, type("R", (), {"say": line, "outcome": "desktop"})())
            self._last_why = {"kind": "manual"}
            return True
        if kind == "list":
            return say(mp.features_index())
        if kind == "section":
            return say(mp.section_text(arg))
        if kind == "tips_off" or kind == "tips_on":
            self._tips_on = kind == "tips_on"
            return say("Okay, no more tips. Say “tips on” to bring them back." if kind == "tips_off" else "Okay, I'll tell you about a feature you haven't tried now and then.")
        if kind == "export":
            base = getattr(self.cfg, "life_dir", None) or tempfile.gettempdir()
            path = mp.export_markdown(self, os.path.join(base, "ash-knowledge.md"), now)
            return say(f"Wrote my manual and what you taught me to {path}.")
        ch = self.chooser("manualpages", mp.apropos_seeds(), accept=0.5, margin=0.03)
        page = mp.match(ch, arg)
        if page is None or page.handler in ("_manualdesk_request",):
            return False
        if re.match(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:so|and|ok(?:ay)?)[,\s]+)*how\b", text, re.I):
            return say(mp.how_to(page))
        return say(f"That's {page.title}: {page.name.rstrip('.')}. " + mp.how_to(page))

    def _capability_request(self, ev, now: float) -> bool:
        """'Can you learn new things?', 'how do I teach you a concept?', 'can you chain commands?' -- a question about what ASH can do, answered from capabilities.py, never the model's guess."""
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")) or not self._meant_for_ash(ev):
            return False
        from . import capabilities
        cap = capabilities.match(str(getattr(ev, "text", "") or ""))
        if cap is None:
            return False
        self.stats["capability_answer"] = self.stats.get("capability_answer", 0) + 1
        self._wonder_say(ev, type("R", (), {"say": capabilities.opening(str(getattr(ev, "text", "") or ""), cap.says), "outcome": "desktop"})())
        return True

    def _read_label(self, name: str, seeds, text: str, accept: float = 0.55, margin: float = 0.05):
        ch = self.chooser(name, seeds, accept=accept, margin=margin)
        v = ch.classify(text) if ch is not None else None
        return v.label if v is not None and v.label not in (None, "none") else None

    def _phrase_step(self, text: str, now: float) -> None:
        """Each user line: it is the verdict on the last acknowledgement (thanks +1, 'no, stop' -1) and its tone decides how the next one is worded (phrasebook.py)."""
        t = (text or "").strip()
        if not t or len(t.split()) > 14:
            self._last_tone = None
            return
        from . import phrasebook
        fb = self._read_label("feedback", phrasebook.feedback_seeds(), t, accept=0.6)
        self.phrasebook.feedback(1 if fb == "praise" else (-1 if fb == "complaint" else 0), now)
        self._last_tone = self._read_label("tone", phrasebook.tone_seeds(), t) or ("calm" if self.cfg.chooser_embed is not None else None)      # a line that is none of the other tones is an ordinary calm one

    def _coact_observe(self, ev, now: float) -> None:
        """E0: an app that comes to the front, or a command said to ASH, is one event with a plain token (coactivate.py); nothing while privacy is on, never a title or the words typed."""
        if self.privacy.paused or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return
        src = str(getattr(ev, "source", "") or "").lower()
        src = src[4:] if src.startswith("sim:") else src
        meta = getattr(ev, "meta", None) or {}
        if src == "active_window" and not meta.get("blocked"):
            from .routines import friendly_app
            app = friendly_app(str(meta.get("process") or ""))
            if app and app.lower() not in ("ash", "a.s.h", "explorer", "python"):
                self.coact.note("app:" + app.lower(), now)

    def _declined(self):
        from . import proposals
        if getattr(self, "_declined_store", None) is None:
            base = getattr(self.cfg, "corpus_path", None)
            self._declined_store = proposals.Declined(os.path.join(os.path.dirname(base), "proposals_declined.json") if base else None)
        return self._declined_store

    def _guest_action(self, ev) -> bool:
        """Someone other than the user asked ASH to act for them: said no to,
        politely, without doing it. Anything else they say is answered."""
        from .desktop import _CLOSE, _OPEN, _ROUTINE, _SWITCH
        from .research import parse_request as research_req
        from .smarthome import _DIM, _ON_OFF
        from .watch import parse_request as watch_req, wants_cancel as watch_cancel
        from . import reminders as reminders_mod
        from .media import _PHOTO
        from . import arrival as arrival_mod
        from .voicectl import parse as ctl_parse
        t = str(getattr(ev, "text", "") or "").strip()
        ctl = ctl_parse(t)
        if getattr(self, "_shutdown_asked", None) is not None:
            self._shutdown_asked = None                  # a guest's voice never confirms a shutdown
        if self.desktop is not None:
            self.desktop._pending = None                 # ...nor "Close Word?"
        tk = self.tasks
        acts = (watch_req(t) is not None or research_req(t) is not None
                or (ctl is not None and ctl.name not in ("face", "faces", "face_mix", "status"))
                or clipboard_mod.parse(t) is not None
                or (browsing_mod.parse(t) is not None and self.browsing._on())
                or uxreport.parse(t) is not None
                or (self.looking is not None and self.looking.wants(t))
                or any(rx.match(t) for rx in (arrival_mod._WHEN, arrival_mod._WHEN_END, arrival_mod._SET, arrival_mod._FORGET,
                                              arrival_mod._LIST, arrival_mod._CANCEL))
                or (self.scenes is not None and (self.scenes.parse(t) or (None,))[0] in ("start", "end"))
                or (tk is not None and (tk.awaiting(now_t := self.clock()) is not None or tk.hear_is_task(t)))
                or wants_undo(t) or wants_forget(t) is not None
                or watch_cancel(t) is not None
                or (self.reminders is not None and reminders_mod.is_request(t))
                or (self.samsung is not None and self.samsung.mentions(t))
                or (self.timetable is not None and self.timetable.is_request(t))
                or any(rx.match(t) for rx in (_OPEN, _CLOSE, _SWITCH, _ROUTINE, _ON_OFF, _DIM, _PHOTO))
                or (self.calendar is not None and self.calendar._ASK.search(t)))
        if not acts:
            return False
        user = str(getattr(self.brain, "user", "") or "") or "the person I know"
        self._wonder_say(ev, type("R", (), {"say": f"Sorry, I only do that for {user}.",
                                            "outcome": "desktop"})())
        return True

    def _play_step(self, ev, now: float) -> bool:
        """A game line, a request to play, or a yes to a game or a story.
        True if spent; a story accepted is passed on to the brain to tell."""
        if not self._user_source(ev):
            return False
        pl = self.play
        if not pl.playing:
            # Nothing is being played. Starting one, or answering an offer or the game that just ended, is for a line meant
            # for ASH (a confirmation: the user's, in the conversation the question opened) -- not the TV saying "stop",
            # "let's go" or "next", which started games, used up offers and hijacked "next" while music played.
            live = pl.offered is not None or pl.last is not None
            if not (self._meant_for_ash(ev) or (live and self._may_confirm(ev, now))):
                return False
        text = str(getattr(ev, "text", "") or "")
        sb = self.storybook
        if sb is not None and not self.play.playing:
            # "What happens next?" / "tell me a new story": to the brain, with
            # where the story got to.
            p = sb.hear(text, now)
            if p:
                ev.text, ev.addressed = p, True
                return False
        try:
            r = self.play.hear(text, now)
        except Exception:
            logger.exception("Play failed")
            return False
        if not r:
            return False
        if r.get("story"):
            ev.text = (sb.prompt(now) if sb is not None
                       else "Tell me a short, gentle story -- about two minutes to read aloud.")
            ev.addressed = True
            return False
        self._wonder_say(ev, type("R", (), {"say": r["say"], "outcome": "play"})())
        return True

    def _ctlmore_request(self, ev, now: float) -> bool:
        """What is said about or after a control action: why / that was wrong / a third "never mind" / a frustration remark / a bare number after a volume line / keep pressing a key until X is on the
        screen / read me that list / a mood face (ctlbridge.py). Reached by meaning (meaning_ctl.py labels) and by the plain wording."""
        try:
            from . import ctlbridge
            return bool(ctlbridge.handle(self, ev, now))
        except Exception:
            logger.exception("ctlmore failed")
            return False

    def startup_line(self) -> str:
        """Said once when ASH starts: what it senses, and which of its hands are switched off -- so 'close chrome' answered 'switched off' is never a surprise
        (6 Dec live run: app, keyboard and media control were off and nothing said so until a command failed)."""
        from . import voicectl
        try:
            on = [s.name for s in self.periphery.active_sensors()] if getattr(self, "periphery", None) is not None else []
        except Exception:
            on = []
        off = []
        for attr, words in (("desktop", "opening and closing apps"), ("control", "the keyboard and mouse"), ("media", "music keys")):
            obj = getattr(self, attr, None)
            if obj is None or not getattr(getattr(obj, "cfg", None), "enabled", True):
                off.append(words)
        line = "I'm up. " + (("I'm watching " + voicectl.sense_words(on) + ".") if on else "No senses are on.")
        if off:
            line += " Switched off: " + (", ".join(off[:-1]) + " and " + off[-1] if len(off) > 1 else off[0]) + "."
        return line

    def say_startup(self) -> None:
        try:
            self.response_sink(self.startup_line(), {"addressed": False, "source": "watch", "attention": None, "pathway": "watch"})
        except Exception:
            logger.debug("startup line failed", exc_info=True)

    def _honest_request(self, ev, now: float) -> bool:
        """"What can you do?" from what is really on, and a plain "I can't" for
        things ASH has no way to do (browse the web, send mail, call, buy) --
        so the model never gets to pretend."""
        if not self._user_source(ev) or not self._meant_for_ash(ev):
            return False
        from src.senses.mic import MicrophoneSensor
        text = MicrophoneSensor.strip_address(str(getattr(ev, "text", "") or ""))
        say = None
        asks = honest.asks_capabilities(text)
        about_me = honest.asks_self(text)
        ch = self.chooser("capabilities", honest.SEEDS, accept=0.62, margin=0.1)
        if asks and ch is not None:
            ch.learn(text, "capabilities")                          # what the rule caught teaches the chooser
        elif about_me and ch is not None:
            ch.learn(text, "self")
        elif not asks and not about_me and ch is not None and 2 <= len(text.split()) <= 10:
            label = ch.classify(text).label                         # worded unlike the rules: by meaning
            asks, about_me = label == "capabilities", label == "self"
        if about_me and not asks:
            say = honest.self_intro(self)
        elif not asks and honest.with_subject(self, text):
            say = honest.with_subject(self, text)
        elif asks:
            say = honest.capabilities(self)
        else:
            say = honest.quiet_modes_reply(text) or honest.ports_reply(self, text) or honest.limit_reply(text)
        if not say:
            return False
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        return True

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

    _CURIOUS = (
        ("friend", "I only know a few names -- who's someone close to you?"),
        ("work", "What's the most interesting thing you're working on right now?"),
        ("goal", "What's one thing you want to get done before the day's over?"),
        ("music", "What have you been listening to lately?"),
        ("mind", "Anything on your mind you haven't said out loud yet?"),
        ("day", "What was the best part of your day so far?"),
        ("learn", "Is there something you've been wanting to learn?"),
    )

    def _curious_question(self, now: float) -> str:
        """A question for a free moment the person opened: one ASH has not asked lately, and not about what it already knows
        (nobody close on record -> ask who)."""
        asked = getattr(self, "_curious_asked", None)
        if asked is None:
            asked = self._curious_asked = []
        know_friend = False
        try:
            kb = getattr(self.wonder, "kb", None)
            know_friend = bool(kb is not None and any((p.get("relation") or "") == "friend" for p in kb.people.values()))
            know_friend = know_friend or bool(self.notes is not None and any("friend" in n.keys for n in self.notes.items))
        except Exception:
            pass
        pool = [q for k, q in self._CURIOUS if q not in asked[-4:] and not (k == "friend" and know_friend)]
        q = (pool or [q for _, q in self._CURIOUS])[len(asked) % max(1, len(pool or self._CURIOUS))]
        asked.append(q)
        return q

    def _dispute_request(self, ev, now: float) -> bool:
        """"That's wrong", "what you just said is wrong", "you're making stuff up", said soon after an answer: by rule, never
        to the model -- asked to explain itself it invents a justification ("I meant version 10.1.2"). It says it cannot back the
        answer up and asks for the right one."""
        if not self._user_source(ev) or not self._meant_for_ash(ev):
            return False
        text = str(getattr(ev, "text", "") or "")
        if not honest.disputes_last_answer(text):
            return False
        if self._last_out_at is None or now - self._last_out_at > 15 * 60:
            return False                                  # nothing was just said: "that's wrong" is about something else
        say = honest.DISPUTE_AGAIN if self._last_dispute_of == self._last_out else honest.DISPUTE_FIRST
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        self._last_dispute_of = self._last_out                 # what it said just now, to know a second dispute of the same thing
        self._last_why = {"kind": "correction"}
        return True

    NAME_EVERY_S = 600.0

    @classmethod
    def _no_placeholder_name(cls, text: str, name: str = "User") -> str:
        """With no name set the person is "User" (identity.default_user), a placeholder: never said to them. 6 Dec live run: "Hello, User.",
        "Good night, User.", "That sounds like a great idea for an app, User!"."""
        n = re.escape(name)
        out = re.sub(r",\s*" + n + r"\s*,\s*", " ", text)                  # "A stack, User, is like ..." -> "A stack is like ..."
        out = re.sub(r",\s*" + n + r"(?=\s*[.!?,;:]|\s*$)", "", out)
        out = re.sub(r"^" + n + r",\s*", "", out)
        out = re.sub(r"(?<=[.!?]\s)" + n + r",\s*", "", out)
        return re.sub(r"(^|(?<=[.!?]\s))([a-z])", lambda m: m.group(1) + m.group(2).upper(), out) if out != text else out

    def _known_text(self) -> str:
        """Everything ASH was actually given: what the user said lately and
        what memory returned. An address or number outside it was made up."""
        parts = list(self._recent_user)
        try:
            mem = getattr(self.brain, "memory", None)
            ctx = getattr(mem, "_last_context", None) or {}
            parts += [str(v) for v in ctx.values() if v]
            wb = getattr(mem, "working_block", None)
            if callable(wb):
                parts.append(str(wb()))
        except Exception:
            logger.debug("Could not read the memory context", exc_info=True)
        return "\n".join(parts)

    def _sounds_like_someone_known(self, text: str) -> Optional[str]:
        """"Who is Lai?" / "Who is life?" (heard for "Lieth", a friend who is in the notes) went to Wikipedia: a German municipality. A "who is X" whose X
        is not a person ASH knows but sounds like one (same first letter, close spelling) is answered as that person, with what was heard said back, so a
        wrong guess is corrected at once."""
        m = re.match(r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:who(?:'s|\s+is|\s+was)|do\s+you\s+know)\s+([A-Za-z][A-Za-z'-]{1,20})\s*[?.!]*\s*$", text or "", re.I)
        if not m:
            return None
        heard = m.group(1)
        known = [w for w in self.vocab_hint()[:20] if w.lower() not in ("ash", "port", "console") and " " not in w]
        low = {w.lower(): w for w in known}
        if heard.lower() in low:
            return None                                        # exactly a known name: the other rules answer
        import difflib
        close = [w for k, w in low.items() if k[:1] == heard.lower()[:1] and difflib.SequenceMatcher(None, heard.lower(), k).ratio() >= 0.5]
        if len(close) != 1:
            return None
        name = close[0]
        kb = getattr(self.wonder, "kb", None)
        said = remembering.who_is(kb, f"who is {name}", str(getattr(self.brain, "user", "") or "")) if kb is not None else None
        if not said and getattr(self, "notes", None) is not None:
            said = self.notes.about_name(name)
        if not said:
            return None
        return f"Did you mean {name}? (I heard “{heard}”.) {said}"

    def _log_failure(self, what: str, heard: str, said: str):
        """One line in state/failures.jsonl (the same file repair mode writes): what went wrong, what was heard, what was done about it."""
        path = getattr(self.cfg, "repair_path", None)
        if not path:
            return
        try:
            import json as _json
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(_json.dumps({"t": round(self.clock()), "when": time.strftime("%Y-%m-%d %H:%M"), "what": what, "heard": heard[:200], "said": said[:200]},
                                     ensure_ascii=False) + "\n")
        except OSError:
            pass

    def _availability(self, now: float, idle_s: Optional[float]):
        """Can the user be spoken to right now? Kept as `self._avail`; `self._free_since` is when they last became free."""
        from .availability import judge
        flow, d = self.flow, self.dwell
        process = (d.process if d is not None and d.process else getattr(flow, "process", "")) if (d is not None or flow is not None) else ""
        subject = (d.subject if d is not None else getattr(flow, "subject", "")) or ""
        private = bool(d.private) if d is not None else bool(getattr(flow, "private", False))
        since = (now - self._free_since) if self._free_since is not None else 0.0
        video = bool(getattr(self.occasion, "_browser_front", False) and getattr(self.occasion, "_leisure", False)
                     and getattr(self.occasion, "_page", "") in ("", "video"))
        try:
            a = judge(process, subject, idle_s, since_free_s=since,
                      focus=bool(self.focus is not None and self.focus.active(now)),
                      conversation=address.conversation.openness(now) > 0.2,
                      speaking=self._speaking_now(), away_s=self.cfg.dwell_away_s, private=private, video_page=video,
                      game_up=bool(self.game is not None and self.game.active))
        except Exception:
            logger.exception("Availability failed")
            return
        if a.free:
            if self._free_since is None:
                self._free_since = now
        else:
            self._free_since = None
        self._avail = a

    def _speaking_now(self) -> bool:
        sp = self.periphery.actuators.get("speak") if hasattr(self.periphery, "actuators") else None
        return bool(sp is not None and getattr(sp, "speaking", False))

    def _free_to_talk(self, now: float) -> bool:
        """They are present, not in the middle of anything, and have been for a few seconds: a free moment, whether or not a
        stretch of typing came before it."""
        if self.cfg.free_after_s <= 0:
            return False
        a = self._avail
        return bool(a is not None and a.free and self._free_since is not None and now - self._free_since >= self.cfg.free_after_s)

    def _dwell_step(self, now: float, idle_s: float):
        """Back from being away: welcomed, once. Reading in one window long enough: a free moment (a question about it)."""
        d = self.dwell
        try:
            back = d.tick(now, idle_s)
            if back is not None and back.away_s >= self.cfg.dwell_welcome_min_s:
                self._welcome_due = back                    # said at their first pause: never over typing
                self._prewarm_model()                       # they are back: the first question should not pay for loading the model
            wb = self._welcome_due
            if wb is not None and now - wb.at > 600.0:
                self._welcome_due = None
            elif wb is not None and 5.0 <= idle_s <= 120.0:
                self._welcome_due = None
                env = self._wonder_env(now, idle_s)
                if not (env.muted or env.paused or env.quiet_hours or self._stranger_hold(now)):
                    text = d.welcome_back(wb)
                    try:
                        from . import away
                        extra = away.digest(self, wb.since, now, welcome=True)     # only when something happened (away.py)
                        if extra:
                            text = f"{text} {extra}"
                    except Exception:
                        logger.debug("away digest failed", exc_info=True)
                    self.submit(SensorEvent(source="flow", modality=Modality.TEXT, text=text, salience=0.6, ts=now, persistable=False,
                                            meta={"offer": "moment", "offer_strength": 0.9, "say": text, "moment": "welcome_back",
                                                  "topic": "welcome_back", "accept_context": f"You had just said: {text}"}))
            elif d.reading(now, idle_s) and now - self._reading_at >= 120.0:
                # Reading is a pause worth using: the free-moment chooser (its own budget, gaps and cool-downs) decides what, if anything.
                self._reading_at = now
                self._free_until = now + (self.wonder.cfg.free_moment_s if self.wonder else 180.0)
        except Exception:
            self.stats["errors"] += 1
            logger.exception("Dwell step failed")

    def _redo_request(self, ev, now: float) -> bool:
        """"Do that again" / "one more time": the last thing a rule did for them, run once more -- the line is put back through the same rules, so it does
        exactly what it did (and asks what it asked). Within a couple of minutes; never a guest's."""
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        from src.senses.mic import MicrophoneSensor
        text = str(getattr(ev, "text", "") or "")
        if not self._REDO.match(MicrophoneSensor.strip_address(text) or text):
            return False
        last = getattr(self, "_last_cmd", None)
        if not last or now - last[1] > 150.0:
            if re.match(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:ok(?:ay)?|so|and|please|now)[,\s]+)*(?:try(?:\s+again)?|retry)\W*$", text, re.I):
                # "Try." with nothing to try: said, not sent to the model (4 Dec 19:16 it got a generic model answer)
                self._wonder_say(ev, type("R", (), {"say": "Try what again? I haven't done anything for you in the last couple of minutes.", "outcome": "moment"})())
                return True
            return False                          # nothing to redo: the line goes on (a game's "again", a joke's "one more time")
        again = SensorEvent(source=ev.source, modality=ev.modality, text=last[0], addressed=True, salience=getattr(ev, "salience", 0.9),
                            urgency=getattr(ev, "urgency", 0.6), meta=dict(getattr(ev, "meta", None) or {}))
        self._last_cmd = (last[0], now)
        return bool(self._rules(again, now))

    def _word_request(self, ev, now: float) -> bool:
        """"Spell Segway", "how do you spell segue", "spell it again": a letter at a time, by rule (wordtools.py) -- it went to the model (28 s, and wrong)."""
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        wt = getattr(self, "_wordtools", None)
        if wt is None:
            from .wordtools import WordTools
            wt = self._wordtools = WordTools()
        from src.senses.mic import MicrophoneSensor
        text = str(getattr(ev, "text", "") or "")
        say = wt.spell(MicrophoneSensor.strip_address(text) or text)
        if not say:
            return False
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        self._last_why = {"kind": "asked", "query": text[:80]}
        return True

    def _misheard_request(self, ev, now: float) -> bool:
        """"I said Opera, not Obra": kept, and every later transcript has it put right (misheard.py)."""
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        say = self.misheard.hear(str(getattr(ev, "text", "") or ""))
        if not say:
            return False
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        self._last_why = {"kind": "correction"}
        return True

    def _usage_request(self, ev, now: float) -> bool:
        """"How often do you use the model?": from the ledger's own numbers (unrouted.py)."""
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        text = str(getattr(ev, "text", "") or "")
        if not self.unrouted.asks_usage(text):
            return False
        self._wonder_say(ev, type("R", (), {"say": self.unrouted.usage_reply(), "outcome": "desktop"})())
        self._last_why = {"kind": "asked", "query": text[:80]}
        return True

    def _away_request(self, ev, now: float) -> bool:
        """"What's new?", "what did I miss?", "catch me up": from what really happened since they left -- the reminders that fired, the questions
        saved, a shutdown, the window left open -- never the model's guess (away.py)."""
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        from . import away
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
        from . import working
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

    def _dwell_request(self, ev, now: float) -> bool:
        """"How long have I been on this?" / "what have I been doing today?" / "how long was I away?": from where they were."""
        d = self.dwell
        if d is None or not self._user_source(ev) or not self._meant_for_ash(ev):
            return False
        kind = d.parse(str(getattr(ev, "text", "") or ""))
        if kind is None:
            return False
        self._wonder_say(ev, type("R", (), {"say": d.answer(kind, now), "outcome": "desktop"})())
        self._last_why = {"kind": "asked", "query": str(getattr(ev, "text", ""))[:80]}
        return True

    @staticmethod
    def _spawn_job(job: Callable[[], None]) -> None:
        threading.Thread(target=job, name="ash-job", daemon=True).start()

    def _recent_people(self, now: float) -> List[str]:
        """Names that came up lately, newest last: who "he" and "she" are."""
        c = getattr(self, "context", None)
        try:
            return [n for t, n in c.people if now - t <= c.window_s] if c is not None else []
        except Exception:
            return []

    HOLD_LINE = "Someone I don't know is in view, so I'll hold that -- ask me again when it's just you."

    def _stranger_hold(self, now: float) -> bool:
        """An unknown face is in view (vision.hold_when_stranger): private things are not read aloud."""
        lk = self.looking
        try:
            return bool(lk is not None and lk.stranger_present(now))
        except Exception:
            return False

    def _maybe_hold(self, say: str, now: float) -> str:
        return self.HOLD_LINE if self._stranger_hold(now) else say

    _CODE_Q = re.compile(
        r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:please\s+)?(?:(?:can|could|would)\s+you\s+)?(?:what\s+do\s+you\s+think\s+(?:of|about)|"
        r"what'?s\s+your\s+(?:take|opinion|view)\s+(?:on|of)|(?:have\s+a\s+|take\s+a\s+)?look\s+(?:at|over)|go\s+(?:through|over)|"
        r"review|check(?:\s+out)?|read|explain|critique|rate|debug|fix|summari[sz]e|proofread)\s+"
        r"(?:(?:my|this|the|that|our)\s+)(?:(?:current|open|whole|entire)\s+)?(?:code|script|program|function|class|file|project|"
        r"page|document|essay|report|work|paper)\b[^.?!]{0,40}[.?!]*\s*$", re.I)

    def _about_my_code_request(self, ev, now: float) -> bool:
        """"What do you think of my code?" / "explain the code to me": ASH can only see the window's name unless the screen
        reader is on. It answered (from the model, 66 s) "I've taken a quick look at your code... your syntax is clean", and a minute
        later "I'm unable to see it". With the reader off it says so at once, with what it does know; with it on the model gets the
        question as before."""
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        text = str(getattr(ev, "text", "") or "")
        if len(text.split()) > 14 or not self._CODE_Q.match(text):
            return False
        reader = self.periphery.sensors.get("screenshot")
        if reader is not None and getattr(getattr(reader, "state", None), "value", "") == "active":
            return False                                      # it can see: the model is given what was read
        what = ""
        try:
            cur = getattr(self.activity, "_cur", None) if self.activity is not None else None
            if cur is not None and cur.subject:
                what = f" -- I can only tell you have {cur.subject}" + (f" open in {cur.project}" if cur.project else " open")
        except Exception:
            logger.debug("no current window to mention", exc_info=True)
        say = (f"I can't see it: the screen reader is off{what}. Say \u201clook at my screen\u201d and I'll take a look, or paste "
               f"the part you mean and I'll go through it.")
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        self._last_why = {"kind": "asked", "query": text[:80]}
        return True

    def _ux_request(self, ev, now: float) -> bool:
        """"How are your nudges landing?", "forget how I react": what the social learner has learned, by rule."""
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        kind = uxreport.parse(str(getattr(ev, "text", "") or ""))
        if kind is None:
            return False
        say = uxreport.reset(self.learner) if kind == "reset" else uxreport.describe(self.learner, now)
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        return True

    def _crash_request(self, ev, now: float) -> bool:
        """"Did my computer crash?": from the Windows event log, no model."""
        c = self.crashwatch
        if c is None or not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False                      # an explanation changes what is counted: not from the room, not from a guest
        try:
            say = c.hear(str(getattr(ev, "text", "") or ""), now)
        except Exception:
            logger.exception("Crash question failed")
            return False
        if not say:
            return False
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        return True

    def _played(self, ev, now: float):
        """A play has ended (finished, replaced or stopped): what it says about
        what the user likes goes to the profile, the same one what they say
        goes to. Not an utterance, so it never reaches wondering or the model."""
        if self.taste is None:
            return
        try:
            meta = getattr(ev, "meta", None) or {}
            occ = ""
            if meta.get("finished_end"):
                occ = self.occasion.during(float(meta.get("finished_start") or 0), float(meta["finished_end"]), now)
            said = self.taste.watch(meta, now, occasion=occ)
            if said:
                self._wonder_learn(said)
                if self.taste.last_undo is not None:
                    self.undo.push(_as_you(said[0]), self.taste.last_undo, now)
        except Exception:
            logger.exception("Taste failed on what was played")

    def _safe_unload(self):
        try:
            self._unload_model()
        except Exception:
            logger.exception("Idle unload failed")

    _ZONES = {"tokyo": "Asia/Tokyo", "japan": "Asia/Tokyo", "london": "Europe/London", "uk": "Europe/London", "england": "Europe/London", "paris": "Europe/Paris", "france": "Europe/Paris",
              "berlin": "Europe/Berlin", "germany": "Europe/Berlin", "new york": "America/New_York", "nyc": "America/New_York", "los angeles": "America/Los_Angeles", "la": "America/Los_Angeles",
              "california": "America/Los_Angeles", "chicago": "America/Chicago", "toronto": "America/Toronto", "dubai": "Asia/Dubai", "uae": "Asia/Dubai", "riyadh": "Asia/Riyadh",
              "saudi arabia": "Asia/Riyadh", "amman": "Asia/Amman", "jordan": "Asia/Amman", "cairo": "Africa/Cairo", "egypt": "Africa/Cairo", "istanbul": "Europe/Istanbul", "turkey": "Europe/Istanbul",
              "moscow": "Europe/Moscow", "beijing": "Asia/Shanghai", "china": "Asia/Shanghai", "shanghai": "Asia/Shanghai", "hong kong": "Asia/Hong_Kong", "seoul": "Asia/Seoul", "korea": "Asia/Seoul",
              "singapore": "Asia/Singapore", "sydney": "Australia/Sydney", "australia": "Australia/Sydney", "delhi": "Asia/Kolkata", "india": "Asia/Kolkata", "mumbai": "Asia/Kolkata",
              "jerusalem": "Asia/Jerusalem", "beirut": "Asia/Beirut", "baghdad": "Asia/Baghdad", "doha": "Asia/Qatar", "qatar": "Asia/Qatar", "kuwait": "Asia/Kuwait", "madrid": "Europe/Madrid",
              "rome": "Europe/Rome", "amsterdam": "Europe/Amsterdam", "mexico city": "America/Mexico_City", "sao paulo": "America/Sao_Paulo", "brazil": "America/Sao_Paulo",
              "san francisco": "America/Los_Angeles", "seattle": "America/Los_Angeles", "utc": "UTC", "gmt": "UTC"}

    _WORLD_TIME = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:what(?:'s|\s+is)\s+the\s+time|what\s+time\s+is\s+it|(?:what\s+)?time)\s+(?:now\s+)?in\s+(?P<p>[a-z .'-]{2,30}?)(?:\s+(?:now|right\s+now))?\W*$", re.I)

    def _world_time_request(self, ev, now: float) -> bool:
        """"What time is it in Tokyo?": from the clock and the time-zone table, by rule. A place not in the table is said to be unknown, never guessed."""
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        m = self._WORLD_TIME.match(str(getattr(ev, "text", "") or ""))
        if not m:
            return False
        place = re.sub(r"^the\s+", "", m.group("p").strip(" .").lower())
        zone = self._ZONES.get(place)
        if not zone:
            say = f"I don't know the time zone for {m.group('p').strip(' .')}. Name a nearby big city and I'll tell you."
        else:
            import datetime as _dt
            from zoneinfo import ZoneInfo
            here = _dt.datetime.fromtimestamp(self.clock()).astimezone()
            t = here.astimezone(ZoneInfo(zone))
            d = (t.replace(tzinfo=None) - here.replace(tzinfo=None)).total_seconds() / 3600.0
            day = "" if t.date() == here.date() else (" tomorrow" if t.date() > here.date() else " yesterday")
            ahead = "the same as here" if abs(d) < 0.01 else f"{abs(d):g} hour{'s' if abs(d) != 1 else ''} {'ahead of' if d > 0 else 'behind'} you"
            say = f"It's {t.strftime('%I:%M %p').lstrip('0')}{day} in {m.group('p').strip(' .').title()} -- {ahead}."
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        self._last_why = {"kind": "asked", "query": str(getattr(ev, "text", ""))[:80]}
        return True

    _CLOCK_TYPOS = {"teh": "the", "tiem": "time", "tme": "time", "dat": "date", "dtae": "date", "dae": "date", "yera": "year", "yaer": "year", "wat": "what", "waht": "what", "whats": "what's", "wats": "what's",
                    "tody": "today", "todya": "today", "whta": "what", "is't": "is it"}

    _CLOCK_Q = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:what(?:'s|\s+is)?|which|tell\s+me)\s+(?:the\s+|is\s+the\s+)?(?:current\s+|today'?s\s+)?(?P<w>year|date|day|time|month)(?:\s+(?:is\s+it|it\s+is|now|today|right\s+now))*\W*$", re.I)

    def _clock_request(self, ev, now: float) -> bool:
        """"What year is it?" and typos of the date and time questions ("whats teh date"): answered from the clock, by rule. Live run, real model: 'what year is it' went to the model and its reply
        was replaced with a false 'I haven't actually done that', and 'whats teh date' got 'I don't know that one.'."""
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        text = str(getattr(ev, "text", "") or "").strip()
        if len(text) > 60:
            return False
        words = [self._CLOCK_TYPOS.get(w.lower(), w) for w in text.split()]
        fixed = " ".join(words)
        m = self._CLOCK_Q.match(fixed)
        if not m:
            return False
        what = m.group("w").lower()
        if what == "time" or (what in ("date", "day", "month") and fixed == text):
            return False                        # spelled right, or the time (the loose-command repair already sends "whats the tiem" to the time tool)
        import datetime as _dt
        t = _dt.datetime.fromtimestamp(self.clock())
        say = {"year": f"It's {t.year}.", "month": f"It's {t.strftime('%B %Y')}.", "date": f"It's {t.strftime('%A, %B')} {t.day}, {t.year}.", "day": f"It's {t.strftime('%A')}.",
               "time": f"It's {t.strftime('%I:%M %p').lstrip('0')}."}[what]
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        self._last_why = {"kind": "asked", "query": text[:80]}
        return True

    _IM_BACK = re.compile(r"^\W*(?:(?:hey|hi|hello|ok(?:ay)?)[,\s]+)?(?:ash[,\s]+)?(?:i'?m|i\s+am)\s+(?:back|home|here\s+again)(?:\s+(?:now|again))?(?:[,\s]+ash)?\W*$", re.I)

    def _im_back_request(self, ev, now: float) -> bool:
        """"I'm back": one welcome, by rule. Before this the model answered "I'm back" and then the welcome-back moment came as well -- two greetings. A welcome that
        was waiting is said now, in answer, with what happened while they were away, and is not said again."""
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        if not self._IM_BACK.match(str(getattr(ev, "text", "") or "")):
            return False
        if getattr(getattr(self, "guard", None), "active", False):
            return False                         # guard mode is on: "I'm back" is what turns it off (guard.py), with what happened while they were away
        wb = getattr(self, "_welcome_due", None)
        self._welcome_due = None
        say = "Welcome back."
        d = getattr(self, "dwell", None)
        if wb is not None and d is not None:
            try:
                say = d.welcome_back(wb)
                from . import away
                extra = away.digest(self, wb.since, now, welcome=True)
                if extra:
                    say = f"{say} {extra}"
            except Exception:
                logger.debug("welcome on 'I'm back' failed", exc_info=True)
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        self._last_why = {"kind": "asked", "query": "I'm back"}
        return True

    _SELF_REPORT = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:how\s+(?:did|have)\s+you\s+(?:do|done|been\s+doing)(?:\s+so\s+far)?\s+today|(?:give\s+me\s+|what'?s\s+)?your\s+(?:daily\s+)?report(?:\s+(?:for\s+)?today)?"
                              r"|how\s+many\s+(?:of\s+my\s+)?(?:questions|lines|things)\s+(?:went|did\s+you\s+send)\s+to\s+the\s+(?:language\s+)?model(?:\s+today)?|how\s+often\s+did\s+you\s+(?:use|need)\s+the\s+(?:language\s+)?model(?:\s+today)?)\W*$", re.I)

    _HOW_GOOD = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:how\s+good\s+are\s+you\s+(?:at|with)|how\s+well\s+do\s+you\s+(?:do|handle|manage)|are\s+you\s+(?:any\s+)?good\s+(?:at|with)|"
                           r"how\s+reliable\s+are\s+you\s+(?:at|with))\s+(?:my\s+|the\s+)?(?P<x>[\w\s]{2,30}?)\W*$", re.I)

    _AREA_STEMS = (("remind|timer|alarm", ("remind", "timer", "alarm"), "reminders and timers"), ("music|song|media|play", ("media", "music"), "music requests"),
                   ("note|memor|remember", ("note", "remember", "memdesk", "recall"), "notes and memory requests"), ("time|date|clock", ("clock", "time"), "clock questions"),
                   ("app|open|switch|window", ("desktop", "switch", "app"), "app commands"), ("keyboard|mouse|click|press|scroll|control", ("control",), "keyboard and mouse commands"),
                   ("math|sum|calcul|maths", ("calc", "math"), "sums"), ("learn|lookup|look", ("learn", "facts", "lookup"), "lookups"), ("screen|see|look", ("screen", "look", "vision"), "screen questions"))

    _DECISIONS = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:show|tell|give|list|read)\s+(?:me\s+)?(?:your|the)\s+last\s+(?:(?P<n>\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten)\s+)?"
                            r"(?:decisions|choices|calls|routes)(?:\s+you\s+made)?\W*$|^\W*(?:(?:hey\s+)?ash[,\s]+)?what\s+(?:were|are)\s+your\s+last\s+(?:few\s+)?(?:decisions|choices)\W*$", re.I)

    _NUMW = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}

    _CALIBRATION = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:how\s+(?:accurate|good|right|reliable)\s+are\s+your\s+(?:guesses|predictions|forecasts)|how\s+often\s+are\s+you\s+(?:right|wrong)(?:\s+when\s+you(?:'re|\s+are)\s+sure)?|"
                              r"how\s+(?:well\s+)?calibrated\s+are\s+you|how\s+well\s+do\s+you\s+(?:predict|know)\s+(?:yourself|how\s+(?:well\s+)?you(?:'ll|\s+will)\s+do)|are\s+you\s+(?:over|under)confident)\W*$", re.I)

    _UNSURE = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:what\s+are\s+you\s+(?:unsure|uncertain|least\s+sure|not\s+sure)\s+(?:about|of)|where\s+are\s+you\s+(?:unsure|shaky|unproven)|"
                         r"what\s+(?:can'?t|cannot)\s+you\s+do\s+well|what\s+are\s+you\s+(?:bad|worst|not\s+(?:good|great))\s+at)\W*$", re.I)

    _LATENCY = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:how\s+(?:fast|quick|slow)\s+are\s+you|what(?:'s|\s+is)\s+(?:slow|slowest)\s+(?:about|in)\s+you|"
                        r"what\s+(?:takes|slows)\s+you\s+(?:the\s+)?(?:longest|down)|how\s+long\s+do\s+you\s+(?:take|usually\s+take)(?:\s+to\s+answer)?)\W*$", re.I)

    _MATRIX = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:how\s+are\s+you\s+doing\s+(?:across\s+the\s+board|overall|in\s+(?:every|each)\s+area)|(?:give\s+me\s+|show\s+(?:me\s+)?)?your\s+(?:capability\s+matrix|scorecard|grades)|"
                         r"grade\s+yourself|how\s+(?:good|well)\s+are\s+you\s+(?:at\s+everything|overall|across\s+the\s+board))\W*$", re.I)

    _TO_MODEL = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:what\s+(?:do|did)\s+you\s+(?:keep\s+)?(?:send(?:ing)?|hand(?:ing)?|pass(?:ing)?)\s+(?:to|on\s+to)\s+the\s+(?:language\s+)?model|"
                           r"what\s+(?:goes|went|ends\s+up)\s+to\s+the\s+(?:language\s+)?model(?:\s+most)?|what\s+should\s+(?:i|we)\s+(?:make|write|add)\s+(?:a\s+)?(?:new\s+)?rules?\s+for|"
                           r"what\s+(?:do\s+you\s+)?need\s+(?:a\s+)?new\s+rules?(?:\s+for)?)\W*$", re.I)

    _KNOWN = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:do\s+you\s+have\s+)?any\s+known\s+(?:issues|bugs|problems)|what\s+are\s+your\s+known\s+(?:issues|bugs|problems)|"
                        r"(?:what(?:'s|\s+is)|anything)\s+(?:still\s+)?(?:broken|not\s+built|missing)\s+(?:in|about|with)\s+you|what\s+(?:don'?t|do\s+you\s+not)\s+you\s+have\s+yet)\W*$", re.I)

    def _known_issues_request(self, ev, now: float) -> bool:
        """"Any known issues?": what the newest status note lists as not built, and the weakest part of the code -- read from the source (codegraph.next_steps; 230)."""
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        if not self._KNOWN.match(str(getattr(ev, "text", "") or "")):
            return False
        from . import codegraph
        try:
            say = codegraph.answer("code_next", "")
        except Exception:
            logger.exception("Reading the status note failed")
            say = "I couldn't read my own status note just now."
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        self._last_why = {"kind": "self", "about": "known issues"}
        return True

    def _latency_request(self, ev, now: float) -> bool:
        """"How fast are you?" / "what's slow about you?": the measured time per route, and which went over budget (misslog.speed; 228)."""
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        ml = getattr(self, "misslog", None)
        if ml is None or not self._LATENCY.match(str(getattr(ev, "text", "") or "")):
            return False
        self._wonder_say(ev, type("R", (), {"say": ml.speed(), "outcome": "desktop"})())
        self._last_why = {"kind": "asked", "query": str(getattr(ev, "text", ""))[:80]}
        return True

    def _unsure_request(self, ev, now: float) -> bool:
        """"What are you unsure about?": the unproven and shaky parts, from the scored outcomes (misslog.unsure; P9)."""
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        ml = getattr(self, "misslog", None)
        if ml is None or not self._UNSURE.match(str(getattr(ev, "text", "") or "")):
            return False
        self._wonder_say(ev, type("R", (), {"say": ml.unsure(), "outcome": "desktop"})())
        self._last_why = {"kind": "asked", "query": str(getattr(ev, "text", ""))[:80]}
        return True

    def _calibration_request(self, ev, now: float) -> bool:
        """"How often are you right when you're sure?": the forecasts made before each answer, scored against what happened (misslog.calibration) -- ASH's measured
        confidence, never the model's (P35, P36). "How sure are you about that" is about one answer, and is left to the rules for it."""
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        ml = getattr(self, "misslog", None)
        if ml is None or not self._CALIBRATION.match(str(getattr(ev, "text", "") or "")):
            return False
        self._wonder_say(ev, type("R", (), {"say": ml.calibration_say(), "outcome": "desktop"})())
        self._last_why = {"kind": "asked", "query": str(getattr(ev, "text", ""))[:80]}
        return True

    def _decisions_request(self, ev, now: float) -> bool:
        """"Show your last 5 decisions": from the forecast-and-miss ledger (misslog.py) -- what each line was read as, what took it, how long, how it landed (232)."""
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        m = self._DECISIONS.match(str(getattr(ev, "text", "") or ""))
        ml = getattr(self, "misslog", None)
        if not m or ml is None:
            return False
        w = (m.groupdict().get("n") or "5").lower()
        n = int(w) if w.isdigit() else self._NUMW.get(w, 5)
        self._wonder_say(ev, type("R", (), {"say": ml.last_decisions(n), "outcome": "desktop"})())
        self._last_why = {"kind": "asked", "query": str(getattr(ev, "text", ""))[:80]}
        return True

    def _how_good_request(self, ev, now: float) -> bool:
        """"How good are you at reminders?": answered from the forecast-and-miss ledger (misslog.py) -- how many were scored and how many went badly; under five is said to be
        unproven. ASH's own measured record, never the model's opinion of itself (P8, P9)."""
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        m = self._HOW_GOOD.match(str(getattr(ev, "text", "") or ""))
        ml = getattr(self, "misslog", None)
        if not m or ml is None:
            return False
        x = m.group("x").lower().strip()
        hit = next(((stems, what) for rx, stems, what in self._AREA_STEMS if re.search(r"\b(?:" + rx + r")", x)), None)
        stems, what = hit if hit else ((re.sub(r"(?:ing|s)$", "", x.split()[-1]),), x)
        self._wonder_say(ev, type("R", (), {"say": ml.how_good(what, list(stems)), "outcome": "desktop"})())
        self._last_why = {"kind": "asked", "query": str(getattr(ev, "text", ""))[:80]}
        return True

    def _selfreport_request(self, ev, now: float) -> bool:
        """"How did you do today?": what ASH answered by its own rules, what it had to hand to the language model, and how many answers it corrected -- counted as they went
        out, never guessed. The goal is that the model only writes; this says how close today was."""
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        if not self._SELF_REPORT.match(str(getattr(ev, "text", "") or "")):
            return False
        import datetime as _dtm
        d = (getattr(self, "_day_stats", None) or {}).get(_dtm.date.fromtimestamp(self.clock()).isoformat())
        if not d or not (d["rule"] or d["model"]):
            say = "I haven't answered anything yet today."
        else:
            n = d["rule"] + d["model"]
            pct = round(100.0 * d["rule"] / n)
            say = (f"Today I answered {n} line{'s' if n != 1 else ''}: {d['rule']} by my own rules ({pct}%) and {d['model']} with the language model. "
                   + (f"I corrected {d['corrected']} of my answers before they went out -- ask \u201cwhy do you keep correcting yourself\u201d for why." if d["corrected"]
                      else "I didn't have to correct any of them."))
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        self._last_why = {"kind": "self", "about": "daily report"}
        return True

    _SHOW_SELF = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:please\s+)?(?:(?:switch|go|change|take\s+me)\s+(?:back\s+)?to\s+(?:ash|a\.?s\.?h\.?|yourself|you|your\s+(?:window|console|screen|face))"
                            r"|(?:show|bring\s+up|open)\s+(?:yourself|your\s+(?:window|console|face))|(?:show|bring)\s+yourself(?:\s+up)?|come\s+(?:back\s+)?(?:up|to\s+the\s+front))(?:[,\s]+ash)?(?:\s+please)?\W*$", re.I)

    CONSOLE_TITLE = "A.S.H"

    def _show_self_request(self, ev, now: float) -> bool:
        """"Switch to Ash" / "switch to yourself" / "show yourself": ASH's own console window brought to the front (opened again if it was closed), checked, then said.
        4 Dec 20:27 "Switch to Ash." got "Switch to what?" and "Switch to yourself." went to the model."""
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        if not self._SHOW_SELF.match(str(getattr(ev, "text", "") or "")):
            return False
        ex = getattr(getattr(self, "desktop", None), "ex", None)
        ok = False
        try:
            ok = bool(ex is not None and hasattr(ex, "focus_title") and ex.focus_title(self.CONSOLE_TITLE))
        except Exception:
            logger.exception("Bringing the console forward failed")
        if ok:
            say = "Here I am."
        elif self.console_opener is not None:
            try:
                how = self.console_opener()
            except Exception:
                logger.exception("Opening the console failed")
                how = "none"
            say = "My window was closed, so I opened it again." if how in ("app", "tab") else "I couldn't open my window -- it's at the console address in the settings."
        else:
            say = "I couldn't find my window to bring it forward."
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        self._last_why = {"kind": "asked", "query": "switch to ASH"}
        return True

    _GO_AHEAD = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:ok(?:ay)?[,\s]+|yes[,\s]+|yeah[,\s]+)?(?:go\s+ahead|go\s+on|do\s+it|proceed|carry\s+on|continue|you\s+can\s+go(?:\s+ahead)?)(?:\s+(?:please|then|now))*\W*$", re.I)

    def _go_ahead_request(self, ev, now: float) -> bool:
        """"Go ahead." / "do it" / "continue" that nothing waiting took (no offer, no question of ASH's, no step to confirm): asked what for, by rule. 5 Dec 22:51 it was parked for
        memory, replayed two minutes later to an empty room, and answered with the machine's CPU figures. Every handler that is waiting for a yes runs before this one."""
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        if not self._GO_AHEAD.match(str(getattr(ev, "text", "") or "")):
            return False
        self._wonder_say(ev, type("R", (), {"say": "Go ahead with what? I'm not waiting on anything right now -- say what you'd like me to do.", "outcome": "desktop"})())
        self._last_why = {"kind": "asked", "query": "go ahead"}
        return True

    _BARE_STOP = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:ok(?:ay)?[,\s]+)?(?:please\s+)?stop(?:\s+(?:it|that|this|now|please))*\W*$", re.I)

    def _bare_stop_request(self, ev, now: float) -> bool:
        """A bare "stop" that no other rule took (nothing playing, no job to cancel, nothing being said): said plainly, by rule. Live run, real model: it took 25-45 s and answered
        "Alright, I'll stop for now. If you have any more questions, feel free to ask." -- sounding like something had been stopped. Everything that CAN stop something runs before this."""
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        if not self._BARE_STOP.match(str(getattr(ev, "text", "") or "")):
            return False
        self._wonder_say(ev, type("R", (), {"say": "There's nothing running that I can stop -- I'm not talking, playing anything or working on a job.", "outcome": "desktop"})())
        self._last_why = {"kind": "asked", "query": "stop"}
        return True

    def _answer_tail(self, ev, answer: str) -> Optional[str]:
        """After an answer about a subject, at most one more thing -- a memory of it, an offer to look further, a curious question -- by the engagement dial
        (tail.py, userstate.py). Only for a question or an opinion about a subject said to ASH, never after a command or ASH's own question."""
        if not self._user_source(ev) or self._is_guest(ev) or not self._meant_for_ash(ev) or self.privacy.paused:
            return None
        rd = getattr(self, "_last_reading", None)
        topic = str(getattr(rd, "focus", "") or "").strip()
        if not topic or getattr(rd, "act", "") not in ("question", "opinion", "hypothesis", "answer"):
            return None
        a = (answer or "").strip()
        if not a or a.endswith("?") or is_failure_text(a):
            return None
        from .tail import Tails
        tl = getattr(self, "_tails", None)
        if tl is None:
            tl = self._tails = Tails(clock=lambda: self.clock())
            self._mind_state_load()
        now = self.clock()
        us = self._ustate()
        us.lapse(now)
        busy = bool(self.focus is not None and self.focus.active(now))
        mods = us.modulators(now)
        if mods["arousal"] >= 0.8:
            return None                                              # quick short lines: the person is busy, nothing extra
        sources = {"callback": self._tail_callback, "suggest": self._tail_suggest}
        got = tl.pick(topic, us.tier(busy=busy, now=now), sources, now)
        if not got:
            return None
        us.tail_offered(now)
        self.stats["tails"] = self.stats.get("tails", 0) + 1
        return got[1]

    def _tail_callback(self, topic: str) -> Optional[str]:
        """When this subject came up on an earlier day (the where-engine's day maps, or an episode from before today): said only if it really did."""
        try:
            eps = self._episode_store()
            today0 = __import__("datetime").datetime.fromtimestamp(self.clock()).replace(hour=0, minute=0, second=0).timestamp()
            old = eps.search(topic, k=1, before=today0)
            if old and old[0].sure and old[0].score >= 0.5:
                when = __import__("datetime").datetime.fromtimestamp(old[0].at).strftime("%d %B").lstrip("0")
                return f"Last time, on {when}, {old[0].text}."
            if topic.strip().lower() in (getattr(eps, "interests", None) or []):
                return f"You keep coming back to {topic} -- what's the latest with it?"
        except Exception:
            logger.debug("episode callback failed", exc_info=True)
        lk = self._tem_link()
        emb = getattr(self.cfg, "chooser_embed", None)
        if lk is None or emb is None:
            return None
        today = __import__("datetime").datetime.fromtimestamp(self.clock()).date().isoformat()
        hits = [(d, t) for d, t in lk.talked_about(emb([topic])[0], n=2) if d != today]
        if not hits:
            return None
        d, t = hits[0]
        try:
            when = __import__("datetime").date.fromisoformat(d).strftime("%-d %B") if os.name != "nt" else __import__("datetime").date.fromisoformat(d).strftime("%#d %B")
        except Exception:
            when = d
        return f"We talked about {t} on {when} too."

    def _tail_suggest(self, topic: str) -> Optional[str]:
        """An offer to look further; the yes really starts the look-up (jarvis.pending_set)."""
        r = getattr(self, "research", None)
        if r is None:
            return None
        from . import jarvis
        jarvis.pending_set(self, "look into " + topic, lambda t=topic: (r.ask(t, self.clock()) or f"Looking into {t}."), self.clock(), no="Okay.")
        return f"Want me to look into {topic} more and tell you what I find?"

    _WHICH_PART = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:which|what)\s+(?:part\s+of\s+you|handler|rule|bit\s+of\s+you)\s+(?:answered|handled|took|said)\s+(?:that|it|this)\W*$", re.I)

    def _trace_turn(self, ev, handler: str, said: Any) -> None:
        """One line per turn in the log: what was heard, how it was read, which handler took it, and the dial -- so 'why did it do that' is answerable
        from the log alone, and 'which part of you answered that?' from ASH."""
        text = str(getattr(ev, "text", "") or "")
        key = (text, handler)
        if getattr(self, "_trace_last", None) == key:
            return
        self._trace_last = key
        rd = getattr(self, "_last_reading", None)
        us = getattr(self, "_userstate", None)
        try:
            tier = us.tier(now=self.clock()) if us is not None else "-"
        except Exception:
            tier = "-"
        if handler.strip("_") in ("how_sure", "which_part"):          # questions about the last answer are not themselves "the last answer"
            logger.info("Turn: %r -> %s: %r", text[:80], handler, str(said or "")[:80])
            return
        prev = getattr(self, "_route_now", None)
        if prev and prev.get("text") != text:
            self._route_prev = prev
        self._route_now = {"text": text, "handler": handler, "act": str(getattr(rd, "act", "") or ""), "focus": str(getattr(rd, "focus", "") or "")}
        try:
            if self._user_source(ev) and not self._is_guest(ev) and not self.privacy.paused:
                self._episode_store().add(text, str(said or ""), self._route_now["focus"], str(getattr(self, "_last_title", "") or ""), handler,
                                          sure=not self._heard_doubtful(ev))
        except Exception:
            logger.debug("episode failed", exc_info=True)
        logger.info("Turn: %r -> %s (act=%s focus=%r dial=%s): %r", text[:80], handler, self._route_now["act"], self._route_now["focus"][:40], tier, str(said or "")[:80])

    def _which_part_request(self, ev, now: float) -> bool:
        """"Which part of you answered that?": the handler that took the last line, and how the line was read."""
        if not self._user_source(ev) or not self._WHICH_PART.match(str(getattr(ev, "text", "") or "")):
            return False
        r = getattr(self, "_route_now", None)
        if r and r.get("text") == str(getattr(ev, "text", "") or ""):
            r = getattr(self, "_route_prev", None)
        if not r:
            line = "Nothing has been answered yet."
        else:
            who = "the language model" if r["handler"] == "model" else f"my {r['handler'].strip('_').replace('_', ' ')} rule"
            line = f"{who[0].upper() + who[1:]} answered “{r['text'][:60]}”" + (f" -- I read it as a {r['act']}" + (f" about {r['focus']}" if r['focus'] else "") if r["act"] else "") + "."
        self._wonder_say(ev, type("R", (), {"say": line, "outcome": "answered"})())
        return True

    _HOW_SURE = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:how\s+(?:sure|confident|certain)\s+are\s+you(?:\s+(?:about|of)\s+(?:that|it|this))?|are\s+you\s+sure(?:\s+about\s+that)?|is\s+that\s+(?:true|right|correct)\s+for\s+sure)\W*$", re.I)

    _WHERE_WAS_I = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:so|ok(?:ay)?|right)[,\s]+)?(?:where\s+was\s+i|what\s+was\s+i\s+(?:doing|on|working\s+on)|what\s+were\s+we\s+doing)(?:\s+before\s+(?:the\s+break|that|this))?\W*$", re.I)

    def _how_sure_request(self, ev, now: float) -> bool:
        """"How sure are you?": how the last answer was made says how far to trust it (brain-50-changes.md #10) -- a rule from what ASH holds, or the language model with or
        without anything ASH holds on the subject."""
        if not self._HOW_SURE.match(str(getattr(ev, "text", "") or "")) or not self._meant_for_ash(ev):
            return False
        r = getattr(self, "_route_now", None)
        if r and r.get("text") == str(getattr(ev, "text", "") or ""):
            r = getattr(self, "_route_prev", None)
        if not r:
            return False
        if r["handler"] == "model":
            from .memrecall import recall
            held = [h for h in (recall(self, r.get("focus") or r["text"], k=4, before=now - 1) if (r.get("focus") or r["text"]) else [])
                    if r["text"][:60] not in h.text]                     # the question itself is not something held about it
            line = ("Not very -- that came from the language model, and I hold nothing of my own on it to check it against." if not held else
                    "Fairly, not fully -- the language model wrote it; what I hold on it (" + held[0].text[:80] + ") doesn't contradict it, but I didn't check every part.")
        else:
            line = f"Sure -- my {r['handler'].strip('_').replace('_', ' ')} rule answered it from what I hold, not a guess."
        self._wonder_say(ev, type("R", (), {"say": line, "outcome": "answered"})())
        self._last_why = {"kind": "confidence"}
        return True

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

    def _may_volunteer(self, text: str, now: float) -> bool:
        """Inhibition for anything said unasked (brain-50-changes.md #32): not the same line twice in six hours, not while the person is in a quick run of short lines."""
        said = self.__dict__.setdefault("_volunteered", {})
        key = re.sub(r"\W+", " ", (text or "").lower()).strip()[:120]
        if key and now - said.get(key, -1e9) < 6 * 3600:
            logger.info("Held back a repeat of something already said unasked: %r", text[:60])
            return False
        us = getattr(self, "_userstate", None)
        try:
            if us is not None and us.modulators(now)["arousal"] >= 0.8:
                logger.info("Held back a remark: the person is busy: %r", text[:60])
                return False
        except Exception:
            pass
        said[key] = now
        return True

    _DID_IT_MYSELF = re.compile(r"^\W*(?:(?:never\s*mind|forget\s+it|ugh|ok(?:ay)?)[,.\s]+)?(?:i'?ll\s+do\s+it\s+myself|i\s+did\s+it\s+(?:myself|already)|i'?ll\s+just\s+do\s+it|never\s*mind,?\s+i\s+(?:got|found)\s+it)\W*$", re.I)

    def _clip_busy(self, text: str) -> str:
        """A quick run of short lines: the answer is cut to its first two sentences (brain-50-changes.md #45) -- the rest is one "more" away."""
        us = getattr(self, "_userstate", None)
        if us is None or us.modulators(self.clock())["arousal"] < 0.8:
            return text
        parts = re.split(r"(?<=[.!?])\s+", (text or "").strip())
        if len(parts) <= 2:
            return text
        self._wmem().put("last_answer", text)                   # the whole of it, for "more" / "say the rest"
        return " ".join(parts[:2])

    _BRAIN_SCAN = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:give\s+me\s+|show\s+me\s+|do\s+)?a\s+)?(?:brain|mind)\s+(?:scan|status|check)|how(?:'s|\s+is)\s+your\s+(?:brain|mind)(?:\s+doing)?\W*$", re.I)

    def _brain_scan_request(self, ev, now: float) -> bool:
        """"Brain scan": the state of ASH's own workings in one line (brain-50-changes.md #49) -- the dial and the three modulators, what working memory holds, episodes and
        interests, the handlers held back, which kind of extra the person takes up."""
        if not self._BRAIN_SCAN.match(str(getattr(ev, "text", "") or "").strip()) or not self._meant_for_ash(ev):
            return False
        us = self._ustate()
        m = us.modulators(now)
        wm = self._wmem().snapshot(now)
        eps = self._episode_store()
        held = sum(1 for n in (getattr(self, "_rewards", None) or {}).values() if n >= 2)
        tl = getattr(self, "_tails", None)
        liked = max(tl.accepted, key=lambda k: tl.accepted[k]) if tl is not None and any(tl.accepted.values()) else "none yet"
        line = (f"Dial: {us.tier(now=now)} (engagement {us.engagement:.2f}); curiosity {m['curiosity']:.2f}, arousal {m['arousal']:.2f}, patience {m['patience']:.2f}. "
                f"Holding in mind: {', '.join(f'{k}={str(v)[:30]}' for k, v in wm.items() if k in ('topic', 'last_command', 'open_question')) or 'nothing'}. "
                f"{len(eps.items)} episodes, {len(eps.interests)} interests; {held} handler{'s' if held != 1 else ''} held back on lines that went wrong; extra you take up most: {liked}.")
        self._wonder_say(ev, type("R", (), {"say": line, "outcome": "answered"})())
        return True

    def _wmem(self):
        """Working memory: a few fading slots (topic, last answer, last command, open question, screen target, task) -- situation.py."""
        wm = getattr(self, "_wm", None)
        if wm is None:
            from .turnstate import WorkingMemory
            wm = self._wm = WorkingMemory(clock=lambda: self.clock())
        return wm

    def _ustate(self):
        """The one record of how the person is now (userstate.py): the engagement dial and the mood, read by whatever decides how much ASH says."""
        us = getattr(self, "_userstate", None)
        if us is None:
            from .userstate import UserState
            us = self._userstate = UserState(clock=lambda: self.clock())
            self._mind_state_load()
        return us

    def _after_answer(self, prompt: str, response):
        """Remember what was just answered, and as what; finish a correction."""
        now = self.clock()
        intent = getattr(response, "intent", None)
        pc = self._pending_correction
        if pc is not None:
            self._pending_correction = None
            right = intent if intent and intent != pc["wrong"] else ""
            try:
                c = _corrections().record(pc["query"], pc["wrong"], right or "", now)
                if c is not None:
                    self.undo.push("the correction", lambda c=c: self._drop_correction(c), now)
            except Exception:
                logger.exception("Recording a correction failed")
        self._last_turn = {"query": prompt, "intent": intent,
                           "tool": getattr(response, "tool_used", None), "t": now}
        self._follow_mood(now)
        pw = getattr(response, "pathway", None)
        nar = getattr(getattr(self.brain, "system2", None), "last_narration", None) or {}
        self._last_why = {"kind": "answer", "query": prompt[:80], "intent": intent,
                          "tool": getattr(response, "tool_used", None),
                          "pathway": str(getattr(pw, "value", pw or "")),
                          # whether a model call really wrote the words ("verbatim"/"rule": no; "llm": yes), from the narration itself
                          "narration": str(nar.get("mode", "")), "model_calls": nar.get("calls")}
        try:                                           # what the answer stood on: where it came from, what was cleaned out of it, what the line brought to mind (knowledge_base.py, groundcheck.py, hubs.py)
            from . import knowledge_base as _wm
            _rd2 = getattr(self, "_last_reading", None)
            _focus = (_rd2.focus if _rd2 is not None else "") or ""
            self._last_why["sources"] = _wm.KnowledgeBase(self).sources_line(_focus) if _focus else ""
            self._last_why["ground"] = str(getattr(self, "_last_ground", "") or "") if self._last_why["pathway"] in ("slow", "escalated") else ""
            self._last_why["evoked"] = [e[1] for e in (getattr(self.brain, "last_evoked", None) or [])][:3]
            self._last_why["read"] = _rd2.brief() if _rd2 is not None else ""               # what the line was understood to be (act, subject)
            self._last_why["frame"] = self._frame.trace() if getattr(self, "_frame", None) else ""     # what it asks ASH to do and what that needs
        except Exception:
            pass

    def _why_volunteered(self, ev, decision, offer, meta) -> Dict[str, Any]:
        """The facts behind something ASH said unasked, for "why did you say that?"."""
        if offer == "wonder":
            w = self.wonder.wonders.get(str(meta.get("wonder_id", ""))) if self.wonder else None
            return {"kind": "wonder", "free": self.clock() < self._free_until,
                    "wonder": ({"kind": w.kind, "subject": w.subject, "mentions": w.mentions} if w else {})}
        if offer == "moment":
            return {"kind": "moment", "moment": str(meta.get("moment", ""))}
        if offer == "briefing":
            return {"kind": "briefing", "briefing": str(meta.get("briefing", ""))}
        if offer == "free_moment":
            return {"kind": "check_in", "minutes": meta.get("minutes")}
        reasons = list(getattr(decision, "reasons", []) or [])
        return {"kind": "observation", "noticed": str(getattr(ev, "text", "") or "")[:80], "reasons": reasons}

    def _stuck_help(self, error: str) -> Optional[str]:
        """Where this error was met before in the user's files, and a look-up
        started; None (the model answers) if neither is possible."""
        from . import stuck
        roots = tuple(getattr(getattr(self.lookup_engine, "cfg", None), "roots", ()) or ())
        try:
            hits = stuck.find_in_files(error, roots) if roots else []
        except Exception:
            logger.exception("Searching files for the error failed")
            hits = []
        started = False
        topic = stuck.research_topic(error)
        if self.research is not None and topic:
            try:
                said = self.research.ask(topic, self.clock()) or ""
                started = said.startswith(("Okay, I'll look into", "I'm already looking"))
            except Exception:
                logger.exception("Starting the look-up failed")
        if not roots and not started:
            return None
        self.stats["stuck_helped"] = self.stats.get("stuck_helped", 0) + 1
        return stuck.describe(error, hits, started)

    def _context_step(self, ev, now: float) -> bool:
        """True if answered here; a rewrite carries on with the new text."""
        c = self.context
        src = str(getattr(ev, "source", "") or "")
        if src == "active_window":
            meta = getattr(ev, "meta", None) or {}
            if not meta.get("blocked"):
                c.window(str(meta.get("process") or ""), now)
            return False
        if not self._user_source(ev):
            return False
        try:
            from src.senses.mic import MicrophoneSensor
            text = MicrophoneSensor.strip_address(str(getattr(ev, "text", "") or ""))
            res = c.resolve(text, now)
            c.heard(text, now)
        except Exception:
            logger.exception("Context failed")
            return False
        if not res:
            return False
        if "say" in res:
            self._wonder_say(ev, type("R", (), {"say": res["say"], "outcome": "answered"})())
            return True
        logger.info("Context: %r -> %r", text, res["text"])
        ev.text = res["text"]
        # Not made "addressed" here: an overheard "close it" must not become
        # a command just because it could be resolved.
        return False

    def _lane_loop(self):
        while not self._stop.wait(0.25):
            try:
                self._lane_step()
            except Exception:
                logger.exception("Fast lane failed")

    def _lane_step(self):
        """One pass of the fast lane. Does nothing unless the main loop is
        stuck in a model answer."""
        if not self._thinking:
            return
        mic = self.periphery.sensors.get("microphone")
        if mic is not None:
            now_t = time.time()
            if mic.due(now_t) and self.privacy.allows(mic):
                for ev in mic.poll():
                    self.privacy.scrub_event(ev)
                    self.submit(ev)
        with self._qlock:
            take = [e for e in self._queue if self._is_immediate(e)]
            for e in take:
                self._queue.remove(e)
        now = self.clock()
        for ev in take:
            try:
                self.journal.append(ev)
            except Exception:
                logger.exception("Journal failed in the fast lane")
            if getattr(ev, "addressed", False):
                address.conversation.note_user_turn(now)
            done = False
            try:
                # The same refusal the main loop gives: a guest's voice cannot turn privacy, the mic, the camera or ASH off
                # just because the model happens to be busy. (Marked here, never learned from: the loop's voice step still
                # sees the event if this one passes it on.)
                v = self.voice
                vec = (getattr(ev, "meta", None) or {}).get("voice")
                if v is not None and vec and v.enrolled and not v.learning and v.who(vec) == "guest":
                    ev.meta["guest"] = True
                    if self._guest_action(ev):
                        self.stats["lane"] = self.stats.get("lane", 0) + 1
                        continue
                done = bool(self._speech_step(ev, now) or self._voice_command(ev, now))
            except Exception:
                logger.exception("A command failed in the fast lane")
            if done:
                self._repair_hear(ev, now)          # "never mind" said while it was thinking is a signal too (and not seen by _handle)
                self.stats["lane"] = self.stats.get("lane", 0) + 1
                logger.info("Ran %r while the model was still answering", str(ev.text)[:60])
            else:
                ev._lane_skip = True              # not for us after all: the loop gets it, in order
                self.submit(ev)

    def _habit_offer(self, now: float) -> None:
        """A sitting began with an app that usually has another one going with it (routines.py: sets seen together on several days): offered, once a day
        per app -- "You usually have Spotify going with VS Code. Open it?" -- and done on a yes, through the desktop's own say-back. Not muted, paused, quiet."""
        r, d = self.routines, self.desktop
        app = getattr(r, "opened_with", None)
        if r is None or not app:
            return
        r.opened_with = None
        if (d is None or not getattr(d.cfg, "enabled", False) or self.gate.muted or self.privacy.paused or self.gate._in_quiet_hours(now)
                or getattr(self, "_capture", None) is not None):
            return
        got = r.rest_for(app, now, running=lambda a: bool(d._app(a) and d._running(d._app(a)[2])))
        if not got or d._app(got["app"]) is None or getattr(d, "_pending", None) is not None:
            return
        shown = d._app(got["app"])[0]
        d._say_back = (f"open {shown}", now)
        say = f"You usually have {got['app']} going with {got['with']}. Open it?"
        self.response_sink(say, {"addressed": False, "source": "habit", "attention": None, "pathway": "wonder", "outcome": "habit"})
        self._last_why = {"kind": "habit", "query": got["with"]}

    def _one_at_a_time(self, ev) -> None:
        """The old question was dropped for the newer one: say so, once in a while, so the silence is not a mystery (not every time: it is a nudge)."""
        now = self.clock()
        if now - getattr(self, "_told_one_at_a_time", -1e9) < 600.0:
            return
        self._told_one_at_a_time = now
        try:
            self._wonder_say(ev, type("R", (), {"say": "One at a time -- I'll answer the latest.", "outcome": "moment"})())
        except Exception:
            logger.debug("could not say the one-at-a-time notice", exc_info=True)

    def _overtaken(self, ev) -> bool:
        """A question the user has already said again (or corrected) while ASH
        was busy with the one before: answering the old one first made the
        replies arrive late, to things they had moved past."""
        if not (getattr(ev, "addressed", False) and self._user_source(ev)):
            return False
        with self._qlock:
            later = list(self._rest) + list(self._queue)
        for n in later:
            if n is ev or not (getattr(n, "addressed", False) and self._user_source(n)):
                continue
            if getattr(n, "ts", 0) < getattr(ev, "ts", 0):
                continue
            t = str(getattr(n, "text", "") or "")
            if _similar(ev.text, t) >= REPHRASED or read_correction(t) is not None:
                return True
        return False

    def _owned_elsewhere(self, text: str) -> bool:
        """A line that another feature has a rule for. The sentence encoder reads "check my memory" and "clean up my memory" as "give me the CPU and battery numbers" (the status class);
        on the real classifier, 29 Nov, ASH answered both with the machine's numbers instead of checking and cleaning its memory. The rules that know a wording come first."""
        try:
            from . import hygiene, selftest, capabilities, learnweb, digest as _digest
            fixed = self._commands.spelled(text) if self._commands is not None else text            # "claen up my memory" is owned too
            for t in dict.fromkeys((text, fixed)):
                if (hygiene.asks(t) or hygiene.asks_undo(t) or selftest.asks(t) or capabilities.match(t) or learnweb.topic_of(t)
                        or _digest.asks_digest(t) or learnweb.asks_status(t, active=True)):
                    return True
            # ...and by meaning: the sentence encoder knows these features by example (meaning.py), so a wording no rule has still counts as theirs.
            from . import meaning
            route = self._meaning_route(text)
            if route is not None and route.sure and route.label in meaning.NEW_FEATURES:
                return True
            return False
        except Exception:
            return False

    def _unwrite_turn(self, since: float, text: str):
        """"Never mind" is a real undo: the episode the turn wrote, what wondering learned from it (people, tastes, facts, the
        entities they made), the working-memory lines and the line kept for the honesty checks all go -- a cancelled turn used to
        leave all of that behind, and the next answers were built on something the user had taken back."""
        gone: Dict[str, int] = {}
        try:
            epi = getattr(self.ash, "episodic_memory", None)
            if epi is not None and hasattr(epi, "forget_since"):
                gone["episodes"] = epi.forget_since(since)
        except Exception:
            logger.exception("Could not forget the cancelled turn's episode")
        try:
            gone["learned"] = self.undo.undo_since(since)
        except Exception:
            logger.exception("Could not undo what the cancelled turn learned")
        try:
            wm = getattr(getattr(self.brain, "memory", None), "wm", None)
            if wm is not None:
                keep = [s for s in wm if getattr(s, "ts", 0.0) < since]
                gone["working"] = len(wm) - len(keep)
                wm.clear()
                wm.extend(keep)
        except Exception:
            logger.exception("Could not clear the cancelled turn from working memory")
        try:
            if self._recent_user and str(self._recent_user[-1]) == text:
                self._recent_user.pop()
        except Exception:
            logger.debug("recent_user not trimmed", exc_info=True)
        self.stats["unwritten"] = self.stats.get("unwritten", 0) + 1
        logger.info("A cancelled turn was unwritten: %s", gone)

    def _explain_request(self, ev, now: float) -> bool:
        """"Why did you say that?": answered from the note left when it was
        said, without the model. The explanation itself leaves no note, so
        asking twice explains the same thing."""
        text = str(getattr(ev, "text", "") or "")
        from . import explain as explain_mod
        did_it, slow = explain_mod.asks_did_it(text), explain_mod.asks_slow(text)
        before = explain_mod.asks_before(text)
        if self._user_source(ev) and explain_mod.asks_mismatch(text):
            sp = getattr(self, "speech", None)
            say = explain_mod.mismatch_reply(bool(getattr(sp, "brief", False)), int((getattr(sp, "stats", {}) or {}).get("brief_spoken", 0)))
            pair = getattr(self, "_last_said_pair", None)
            if pair and re.match(r"^(?:Two things make my voice|Out loud I said|The last thing I said was the same)", pair[0]):
                pair = None                                   # the last line was this very explanation: nothing to compare
            if pair:
                if pair[0] != pair[1]:
                    say = f"Out loud I said: “{pair[1][:150]}”. On the screen it says: “{pair[0][:150]}”. " + say
                elif not getattr(sp, "brief", False):
                    say = f"The last thing I said was the same out loud and on the screen: “{pair[0][:150]}”. If you heard something else, it was the voice reading it -- tell me which word and I'll fix how I say it."
            _lc = getattr(self, "_last_correction", None)
            if _lc:
                say = (f"I corrected my last answer before showing it ({'; '.join(_lc['steps'][:3])}). The model had said: “{_lc['raw'][:150]}”. What is shown and what I say is the corrected line. ") + say
            self.response_sink(say, {"addressed": True, "source": "explain", "attention": None, "pathway": "explain"})
            address.conversation.note_ash_spoke(self.clock(), asked=False)
            self.gate.note_user_turn()
            self._log_failure("spoken and written differ", text, say)
            return True
        if not self._user_source(ev) or not (before or asked_why(text) or asks_source(text) or did_it or slow):
            return False
        try:
            if before:
                hist = list(getattr(self, "_why_hist", ()))
                say = explain(hist[-2][1]) if len(hist) >= 2 else "I haven't said anything before that that I can explain."
                self.response_sink(say, {"addressed": True, "source": "explain", "attention": None, "pathway": "explain"})
                address.conversation.note_ash_spoke(self.clock(), asked=False)
                self.gate.note_user_turn()
                return True
            if did_it or slow:
                mem = None
                try:
                    import psutil
                    mem = float(psutil.virtual_memory().percent)
                except Exception:
                    mem = None
                say = (explain_mod.did_reply(self._last_why, getattr(self, "_last_turn", None)) if did_it
                       else explain_mod.slow_reply(getattr(self, "_last_turn", None), mem))
            else:
                _w = dict(self._last_why or {})
                _hl = list(getattr(self, "_why_hist", ()))
                if _hl and _hl[-1][1]:                  # the record made when it was said carries the concepts and the reading
                    for _k in ("concepts", "read", "frame"):
                        if _hl[-1][1].get(_k) and not _w.get(_k):
                            _w[_k] = _hl[-1][1][_k]
                say = explain(_w or None) if asked_why(text) else source_reply(self._last_why)
            lw = (self._last_why or {}).get("learn")
            if lw and asked_why(text):
                more = uxreport.about(self.learner, lw["kind"], lw["ctx"], now)
                say = f"{say} {more}" if more else say
            self.response_sink(say, {"addressed": True, "source": "explain",
                                                         "attention": None, "pathway": "explain"})
            address.conversation.note_ash_spoke(self.clock(), asked=False)
            self.gate.note_user_turn()
        except Exception:
            logger.exception("Explaining failed")
        return True

    # ------------------------------------------------------------------
    def _update_busy(self):
        """0..1 estimate of how interruptible the user is."""
        idle_sensor = self.periphery.sensors.get("idle")
        if idle_sensor is None:
            self._user_busy = 0.35
            return
        try:
            idle = idle_sensor.seconds_idle()
        except Exception:
            return
        if idle < 5:
            self._user_busy = 1.0        # actively typing
        elif idle < 60:
            self._user_busy = 0.6
        elif idle < 300:
            self._user_busy = 0.25
        else:
            self._user_busy = 0.0        # away

    def _maybe_sleep(self, now: float):
        """Trigger the consolidation phase when the machine goes quiet.

        Unlike the original idle scheduler this has real evidence to work
        with: it knows whether the user is at the keyboard, and (via the
        system sensor) whether the machine is on mains power -- which is what
        the README always wanted 'sleep mode' to key off.
        """
        idle_for = now - self._last_activity
        if self._user_busy > 0.3:
            return
        if idle_for < self.cfg.sleep_after_idle_s:
            if idle_for >= self.cfg.nap_after_idle_s and now - getattr(self, "_last_nap", 0.0) >= self.cfg.nap_min_interval_s \
                    and now - self.last_sleep >= self.cfg.nap_min_interval_s:
                self._last_nap = now
                threading.Thread(target=self._nap, daemon=True, name="ash-nap").start()
            return
        if now - self.last_sleep < self.cfg.sleep_min_interval_s:
            return
        self.last_sleep = now
        threading.Thread(target=self._sleep_phase, daemon=True,
                         name="ash-sleep").start()

    def _nap(self):
        """The light consolidation (brain.nap): what was learned since the last one is replayed and written down."""
        try:
            rep = self.brain.nap(min_gap_s=self.cfg.nap_min_interval_s / 2)
            self.stats["naps"] = self.stats.get("naps", 0) + 1
            logger.info("Nap complete: %s", {k: v for k, v in rep.items() if k in ("light", "skipped", "persisted", "duration_ms")})
        except Exception:
            logger.exception("Nap failed")
        self._compile_entity_facets()

    def _sleep_phase(self, force: bool = False):
        logger.info("Sleep phase starting")
        report: Dict[str, Any] = {}
        try:
            report["brain"] = self.brain.sleep(seconds_idle=self.cfg.sleep_after_idle_s,
                                               min_gap_s=0.0 if force else self.cfg.sleep_brain_gap_s)
        except Exception:
            logger.exception("Brain consolidation failed")
        try:
            report["rollup"] = self.journal.rollup_pending(
                episodic=getattr(self.ash, "episodic_memory", None))
        except Exception:
            logger.exception("Journal rollup failed")
        try:
            # The lines that kept reaching the language model, grouped by meaning: the next things to answer without it (unrouted.py).
            report["unrouted_groups"] = self.unrouted.write_suggestions(getattr(self.cfg, "chooser_embed", None))
        except Exception:
            logger.exception("Writing the unrouted suggestions failed")
        try:
            if self.cfg.repair_path:                    # the day's failures and model-bound lines as a file (digest.py)
                report["digest"] = digest_mod.write(os.path.join(os.path.dirname(os.path.abspath(self.cfg.repair_path)), "digest"),
                                                    self.cfg.repair_path, self.cfg.unrouted_path, extra=self._taught_digest())
        except Exception:
            logger.exception("Writing the digest failed")
        try:
            lk = self._tem_link()
            if lk is not None:
                if self.wonder is not None:
                    lk.sync_people(self.wonder.kb)
                report["tem"] = lk.sleep()
        except Exception:
            logger.exception("Where-engine consolidation failed")
        try:
            report["episodes"] = self._episode_store().consolidate()
        except Exception:
            logger.exception("Episode consolidation failed")
        try:
            from ..senses.screen import SCREEN_DIR
            report["privacy_sweep"] = self.privacy.sweep(self.journal.dir, SCREEN_DIR)
        except Exception:
            logger.exception("Privacy sweep failed")
        logger.info("Sleep phase complete: %s", report)
        try:
            rep = (report.get("brain") or {}).get("replay") or {}
            self._last_sleep = {"at": time.time(), "trained": int(rep.get("trained") or 0)}       # "what did you do while I was away?"
        except Exception:
            pass
        return report
