"""
AmbientRuntime: building a task out of what ASH already does (compose/), and not saying what nothing observed.

Any request that could be a task -- something to watch for, to do when something happens, to do at a time or now and then, a question about what was observed -- is looked at by the planner (compose/planner.py),
which writes a plan in the plan language using only the registered blocks. A plan that validates is read back and, on a yes, run by the one interpreter (compose/runner.py). A request that is not a task goes on
as it always did; one that needs a block that does not exist says what is missing. No phrase is special: the room watch is one request among any others.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time

logger = logging.getLogger("ash.daemon.ambient")


class ComposeMixin:
    _COMPOSE_STATUS = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:what\s+are\s+you\s+(?:watching|running)|are\s+you\s+(?:still\s+)?(?:watching|running\s+anything)|is\s+the\s+(?:room\s+)?watch\s+(?:still\s+)?on)\s*\??\s*$", re.I)
    _COMPOSE_STOP = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:stop|cancel|end)\s+(?:the\s+|my\s+)?(?:(?:room\s+)?watch(?:ing)?|guard(?:ing)?|task|that|it)\W*$", re.I)
    _OBS_CLAIM = re.compile(r"\b(?:no\s*one|nobody|no-one)\s+(?:has\s+|had\s+|else\s+)?(?:came|come|entered|enter|got\s+in|walked\s+in|was\s+in|were\s+in)\b|"
                            r"\b(?:no\s*one|nobody|no-one)\b[^.?!]{0,30}\bin\s+the\s+(?:room|house|flat|apartment|office)\b|"
                            r"\bi\s+(?:didn'?t|did\s+not|haven'?t|have\s+not|never)\s+(?:see|saw|seen|notice(?:d)?|hear|heard|detect(?:ed)?)\s+(?:anyone|anybody|any\s+one|a\s+soul)\b", re.I)

    # -- the parts, made when first needed ---------------------------------------------------------------------------------------------------------------------------
    def _compose_dir(self):
        base = getattr(self.cfg, "corpus_path", None)
        return os.path.join(os.path.dirname(os.path.abspath(base)), "ledger") if base else None

    def _obs(self):
        o = self.__dict__.get("obs")
        if o is None:
            from ..compose.ledger import Ledger
            d = self._compose_dir()
            o = self.__dict__["obs"] = Ledger(os.path.join(d, "observations.jsonl") if d else None, clock=lambda: self.clock())
        return o

    def _runner(self):
        r = self.__dict__.get("_compose_runner")
        if r is None:
            from ..compose.runner import Runner
            d = self._compose_dir()
            self._obs()
            r = self.__dict__["_compose_runner"] = Runner(os.path.join(d, "compose.json") if d else None, clock=lambda: self.clock())
        return r

    def _compose_store(self):
        s = self.__dict__.get("_compose_plans")
        if s is None:
            from ..compose.store import PlanStore
            d = self._compose_dir()
            s = self.__dict__["_compose_plans"] = PlanStore(os.path.join(d, "plans.jsonl") if d else None, os.path.join(d, "missing.jsonl") if d else None, clock=lambda: self.clock())
        return s

    def _compose_llm(self, query: str = ""):
        """The model, for a plan or a list of suggestions. Asked the way an answer is: a word after a few seconds, "Still working on it" at half a minute, and "stop" drops it.
        26 Dec 15:49: "Recommend features to add to Ash." and then almost four minutes with nothing said and nothing heard -- only an answer had those lines, a plan did not."""
        s2 = getattr(getattr(self, "brain", None), "system2", None)
        call = getattr(s2, "_call_llm", None)
        if call is None or getattr(s2, "llm", None) is None:
            return None
        self.__dict__["_compose_dropped"] = False
        if getattr(self, "_cancel_lock", None) is None:
            return lambda prompt, system="": call(prompt, system=system)

        def ask(prompt, system=""):
            if self.__dict__.get("_compose_dropped"):
                return ""                                                  # dropped during the first try: no second one
            with self._cancel_lock:
                self._resume_model()                                       # (a block left by an earlier "stop" must not outlive it)
                before = (self._think_started, self._respond_thread)
                self._thinking += 1
                self._cancelled = False
            self._think_started, self._think_query, self._respond_thread = time.time(), query[:80], threading.current_thread()
            cue = self._thinking_cue(True)
            try:
                return call(prompt, system=system)
            finally:
                if cue is not None:
                    cue.cancel()
                with self._cancel_lock:
                    self.__dict__["_compose_dropped"] = bool(self._cancelled)
                    self._thinking -= 1
                    self._think_started, self._respond_thread = before
                    self._cancelled = False
                    self._resume_model()
        return ask

    def _compose_was_dropped(self) -> bool:
        """Was the last plan cut off by a "stop"? Then the line is finished with: nothing is said, and it does not go on to the model."""
        return bool(self.__dict__.pop("_compose_dropped", False))

    def _say_plain(self, ev, line: str) -> bool:
        self._wonder_say(ev, type("R", (), {"say": line, "outcome": "desktop"})())
        return True

    # -- a request ------------------------------------------------------------------------------------------------------------------------------------------------------
    def _compose_request(self, ev, now: float) -> bool:
        """A line that could be a task: planned from the blocks, read back, run on a yes. Anything else is left alone."""
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        text = str(getattr(ev, "text", "") or "").strip()
        if not text or len(text) > 240:
            return False
        from ..vision.guard import Guard
        runner = self._runner()
        if runner.active():
            back = Guard.parse(text) == "off"
            if back or self._COMPOSE_STOP.match(text):
                last = runner.latest()
                if last is not None and now - float(last["started"]) < 600.0 and not back:
                    self._compose_store().mark_last("stopped_early")          # stopped within ten minutes: the plan was probably not what was meant
                runner.stop(self, now, "back" if back else "asked")
                return True if back else self._say_plain(ev, "Okay, stopped.")
        if self._COMPOSE_STATUS.match(text):
            return self._say_plain(ev, runner.status(now))
        from ..compose import gate, plan as plan_mod, planner
        if not gate.looks_like_task(self, text):
            return False
        kept = self._compose_store().exact(text)
        if kept is not None:
            old, _errors = plan_mod.validate(kept, self, now)          # checked again: what was possible then may not be now
            if old is not None:
                return self._compose_go(ev, old, kept, text, now)
        llm = self._compose_llm(text)
        if llm is None:
            return False
        res = planner.plan_request(self, text, now, llm, store=self._compose_store(), embed=getattr(self.cfg, "chooser_embed", None))
        if self._compose_was_dropped():
            return True
        if not res.ok:
            if res.reason == "missing":
                self._compose_store().note_missing(text, res.missing)
                return self._say_plain(ev, "I can't build that out of what I can do yet. I'd need: " + "; ".join(res.missing[:3]) + ".")
            return False                                                   # not a task, or no usable plan: the line goes on as it would have
        return self._compose_go(ev, res.plan, res.raw, text, now)

    # -- the loop: check, act, verify, adjust, keep -----------------------------------------------------------------------------------------------------------------------
    MAX_REPLANS = 2

    def _compose_go(self, ev, p, raw, request: str, now: float, attempt: int = 0) -> bool:
        """A valid plan: run at once when it only reads, else read back and wait for a yes."""
        from ..compose import plan as plan_mod
        if not p.rules and not p.finally_steps and p.now_steps and not p.acts:
            return self._compose_run(ev, p, raw, request, now, attempt)
        self.__dict__["_compose_pending"] = {"plan": p, "raw": raw, "request": request, "t": now, "attempt": attempt}
        return self._say_plain(ev, plan_mod.describe(p, now))

    def _compose_run(self, ev, p, raw, request: str, now: float, attempt: int = 0) -> bool:
        from ..compose import planner
        runner = self._runner()
        out = runner.run_now(self, p, now)
        last = runner.last
        if last.get("ask"):
            self.__dict__["_compose_choice"] = {"raw": raw, "request": request, "t": now, "attempt": attempt, **last["ask"]}
            return self._say_plain(ev, out)
        failures = last.get("failures") or []
        if not failures:
            self._compose_store().record(request, raw, "accepted")            # kept only once it has worked
            return self._say_plain(ev, out or "Done.")
        self._compose_store().record(request, raw, "failed")
        llm = self._compose_llm(request)
        if llm is None or attempt >= self.MAX_REPLANS or last.get("acted"):      # something was already changed: doing it over could do it twice
            return self._say_plain(ev, out or "That didn't work.")
        told = f"{request}\n(A first plan was tried and failed: {'; '.join(failures[:3])}. Use a different way, or answer compose=false.)"
        res = planner.plan_request(self, told, now, llm, store=self._compose_store(), embed=getattr(self.cfg, "chooser_embed", None))
        if self._compose_was_dropped():
            return True
        if not res.ok:
            if res.reason == "missing":
                self._compose_store().note_missing(request, res.missing)
            return self._say_plain(ev, out or "That didn't work.")
        if res.raw == raw or res.plan.rules:
            return self._say_plain(ev, out or "That didn't work.")
        return self._compose_go(ev, res.plan, res.raw, request, now, attempt + 1)

    def _compose_chosen(self, ev, now: float) -> bool:
        """The answer to "which one?": the plan goes on with that value in place of the step that could not decide."""
        ch = self.__dict__.pop("_compose_choice", None)
        if not ch or now - ch["t"] > 180.0 or not self._user_source(ev):
            return False
        from ..compose import plan as plan_mod
        said = str(getattr(ev, "text", "") or "").strip().lower().strip(" .!")
        words = {"first": 1, "the first one": 1, "second": 2, "the second one": 2, "third": 3, "the third one": 3}
        n = words.get(said) or (int(said) if said.isdigit() else 0)
        options = ch["options"]
        value = options[n - 1] if 0 < n <= len(options) else next((o for o in options if o.lower() == said), None)
        if value is None:
            return False                                         # some other line: the question is dropped
        raw = dict(ch["raw"])
        steps = [dict(s) for i, s in enumerate(raw.get("now") or []) if i != ch["step"]]
        for s in steps:
            s["params"] = {k: v.replace("{" + ch["out"] + "}", value) if ch["out"] and isinstance(v, str) else v for k, v in (s.get("params") or {}).items()}
        raw["now"] = steps
        p, _errors = plan_mod.validate(raw, self, now)
        if p is None:
            return self._say_plain(ev, "I couldn't carry on with that one.")
        # the person has just picked the value, and had already said yes to the plan. Not remembered: next time the page may differ.
        runner = self._runner()
        return self._say_plain(ev, runner.run_now(self, p, now) or "Done.")

    def _compose_reply_step(self, ev, now: float) -> bool:
        """The yes or no to a plan just read back. Any other line cancels it, so a later "yes" cannot start it."""
        if self.__dict__.get("_compose_choice") and self._compose_chosen(ev, now):
            return True
        pend = self.__dict__.get("_compose_pending")
        if not pend:
            return False
        if now - pend["t"] > 180.0:
            self.__dict__["_compose_pending"] = None
            return False
        if not self._user_source(ev):
            return False
        from ..nlu import yesno
        text = str(getattr(ev, "text", "") or "").strip()
        if yesno.is_yes(text):
            self.__dict__["_compose_pending"] = None
            p = pend["plan"]
            if p.rules:
                self._compose_store().record(pend["request"], pend["raw"], "accepted")
                t = self._runner().add(p, pend["request"], now)
                return self._say_plain(ev, f"Okay, running until {time.strftime('%H:%M', time.localtime(t['until']))}.")
            return self._compose_run(ev, p, pend["raw"], pend["request"], now, pend.get("attempt", 0))
        if yesno.is_no(text):
            self.__dict__["_compose_pending"] = None
            self._compose_store().record(pend["request"], pend["raw"], "declined")
            return self._say_plain(ev, "Okay, I won't.")
        self.__dict__["_compose_pending"] = None
        return False

    # -- the tick -------------------------------------------------------------------------------------------------------------------------------------------------------
    def _compose_step(self, now: float) -> None:
        runner = self._runner()
        if runner.active():
            runner.tick(self, now)

    # -- what the model may not claim -------------------------------------------------------------------------------------------------------------------------------------
    def _ungrounded_observation(self, text: str) -> str:
        """"No one came in", "I didn't see anyone": a first-person claim about what happened, with nothing having watched. Replaced by what was recorded, or by "I wasn't watching"."""
        if not self._OBS_CLAIM.search(text or ""):
            return ""
        obs, now = self._obs(), time.time()
        if obs.watched(now - 6 * 3600, now):
            return obs.say(now - 6 * 3600, now)
        return "I wasn't watching, so I can't say. Tell me what to watch for and until when, and I'll build it from what I can do."
