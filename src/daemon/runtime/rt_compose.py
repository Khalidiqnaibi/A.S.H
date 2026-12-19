"""
AmbientRuntime: building a task out of what ASH already does (compose/), and not saying what nothing observed.

    "I'm going to be away till 7, tell me if you see anyone get into the room"  -> a plan (camera, until 19:00, a report from the ledger), read back, run on a yes
    "did anyone come in?" / "what are you watching?" / "I'm back" / "stop watching"  -> answered from the ledger and the running watches
    a model reply that says "no one got in" with nothing having watched         -> replaced with "I wasn't watching" (_ungrounded_observation)
"""

from __future__ import annotations

import logging
import os
import re
import time

logger = logging.getLogger("ash.daemon.ambient")


class ComposeMixin:
    _COMPOSE_ASKBACK = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:did|has|was|were)\s+(?:anyone|anybody|someone|somebody|there\s+(?:anyone|anybody))\s+(?:come|came|get|got|enter|entered|walk|walked|in|here)\b[^?]*|"
                                  r"who\s+(?:came|got|walked|entered)\s+(?:in|into)\b[^?]*|what\s+happened\s+(?:in|at)\s+(?:the\s+)?(?:room|house|flat|apartment|office)\b[^?]*|"
                                  r"(?:did|have)\s+you\s+(?:see|hear|notice)\s+(?:anything|anyone|anybody)\b[^?]*)\s*\??\s*$", re.I)
    _COMPOSE_STATUS = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:what\s+are\s+you\s+watching|are\s+you\s+(?:still\s+)?watching(?:\s+the\s+room)?|is\s+the\s+(?:room\s+)?watch\s+(?:still\s+)?on)\s*\??\s*$", re.I)
    _COMPOSE_STOP = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:stop|cancel|end)\s+(?:the\s+|my\s+)?(?:room\s+)?(?:watch(?:ing)?|guard(?:ing)?)(?:\s+(?:of\s+)?(?:the\s+)?room)?\W*$", re.I)
    _OBS_CLAIM = re.compile(r"\b(?:no\s*one|nobody|no-one)\b[^.?!]{0,50}\b(?:came|come|entered|enter|got\s+in|walked|was\s+in|were\s+in|in\s+the\s+(?:room|house|flat|apartment|office))\b|"
                            r"\bi\s+(?:didn'?t|did\s+not|haven'?t|have\s+not|never)\s+(?:see|saw|seen|notice(?:d)?|hear|heard|detect(?:ed)?)\s+(?:anyone|anybody|anything|any\s+one|a\s+soul)\b|"
                            r"\b(?:the\s+)?(?:room|house|flat|apartment|place)\s+(?:was|has\s+been|remained|stayed)\s+(?:empty|quiet|still)\b", re.I)

    # -- the parts, made when first needed ---------------------------------------------------------------------------------------------------------------------------
    def _obs(self):
        o = self.__dict__.get("obs")
        if o is None:
            from ..compose.ledger import Ledger
            base = getattr(self.cfg, "corpus_path", None)
            d = os.path.join(os.path.dirname(os.path.abspath(base)), "ledger") if base else None
            o = self.__dict__["obs"] = Ledger(os.path.join(d, "observations.jsonl") if d else None, clock=lambda: self.clock())
        return o

    def _runner(self):
        r = self.__dict__.get("_compose_runner")
        if r is None:
            from ..compose.runner import Runner
            base = getattr(self.cfg, "corpus_path", None)
            d = os.path.join(os.path.dirname(os.path.abspath(base)), "ledger") if base else None
            self._obs()
            r = self.__dict__["_compose_runner"] = Runner(os.path.join(d, "compose.json") if d else None, clock=lambda: self.clock())
        return r

    def _say_plain(self, ev, line: str) -> bool:
        self._wonder_say(ev, type("R", (), {"say": line, "outcome": "desktop"})())
        return True

    # -- a request ------------------------------------------------------------------------------------------------------------------------------------------------------
    def _compose_request(self, ev, now: float) -> bool:
        """A request to watch for something over a stretch of time, built from the camera and the microphone ASH already has -- and the questions that follow it."""
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        text = str(getattr(ev, "text", "") or "").strip()
        if not text or len(text) > 240:
            return False
        from ..vision.guard import Guard
        from ..compose import composer, goals
        runner = self._runner()
        if runner.active() and (Guard.parse(text) == "off" or self._COMPOSE_STOP.match(text)):
            return self._say_plain(ev, " ".join(runner.stop(self, now, "back" if Guard.parse(text) == "off" else "asked")))
        if self._COMPOSE_STATUS.match(text):
            return self._say_plain(ev, runner.status(now))
        if self._COMPOSE_ASKBACK.match(text):
            return self._say_plain(ev, self._observed_answer(now))
        g = goals.parse(text, now)
        if g is None:
            return False
        p = composer.plan(self, g, now)
        if not p.sources:
            return self._say_plain(ev, "I can't do that: " + "; ".join(p.problems) + ".")
        self.__dict__["_compose_pending"] = {"goal": g, "plan": p, "t": now}
        return self._say_plain(ev, p.say())

    def _observed_answer(self, now: float) -> str:
        """Who came in, from what was observed -- or that nothing was watching."""
        obs, runner = self._obs(), self._runner()
        t = runner.latest()
        if t is not None:
            end = float(t.get("ended") or now)
            srcs = tuple(("camera" if b == "room_people" else "microphone") for b in t["watch"])
            return obs.say(float(t["started"]), end, srcs)
        if obs.watched(now - 6 * 3600, now):
            return obs.say(now - 6 * 3600, now)
        return "I wasn't watching, so I can't say. Tell me \u201cwatch the room until 7\u201d and I'll watch and report what I see."

    def _compose_reply_step(self, ev, now: float) -> bool:
        """The yes or no to a plan just read back."""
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
            t = self._runner().add(pend["goal"], pend["plan"].sources, now)
            return self._say_plain(ev, f"Okay, watching until {time.strftime('%H:%M', time.localtime(t['until']))}. I'll give you a report when it's over or when you're back.")
        if yesno.is_no(text):
            self.__dict__["_compose_pending"] = None
            return self._say_plain(ev, "Okay, I won't.")
        return False

    # -- the tick -------------------------------------------------------------------------------------------------------------------------------------------------------
    def _compose_step(self, now: float) -> None:
        runner = self._runner()
        if not runner.active():
            return
        for line in runner.tick(self, now):
            try:
                self.response_sink(line, {"addressed": False, "source": "compose", "attention": None, "pathway": "wonder", "outcome": "compose"})
            except Exception:
                logger.exception("Watch report failed")

    # -- what the model may not claim -------------------------------------------------------------------------------------------------------------------------------------
    def _ungrounded_observation(self, text: str) -> str:
        """"No one got into the room", "I didn't see anyone", "the room was quiet": a claim about what happened, with nothing having watched. Replaced by what was recorded, or by "I wasn't watching"."""
        if not self._OBS_CLAIM.search(text or ""):
            return ""
        obs, now = self._obs(), time.time()
        if obs.watched(now - 6 * 3600, now):
            return obs.say(now - 6 * 3600, now)
        return "I wasn't watching, so I can't say. Tell me \u201cwatch the room until 7\u201d and I'll watch and report what I see."
