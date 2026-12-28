"""
Recommendations: "what should you add", "what's the next step for X", "step 2 failed" (src/daemon/recommender).

One handler for every kind. The state comes from what ASH holds on this machine, the candidates from the local language model when it is free (and straight from the evidence when it is not), the
checking and ranking are code. It needs no connection. Three at most, each with where it came from, a model guess marked as one; "keep 2" puts a feature on the wish list, "not 3" stops it being offered.
"""

from __future__ import annotations

import logging
import os
import re

logger = logging.getLogger("ash.daemon.ambient")

_LEAD = r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:ok(?:ay)?|so|please)[,\s]+)*"
# The same question the way it was really asked, 22-28 Dec: "What features do you recommend adding to Ash that are not there?", "Recommend stuff to add to Ash.", "Recommend features to
# attach.", "Ash suggests 10 additions to your features.", "What can we add into your capabilities to make you better, Ash?". Each went to the model and took one to four minutes.
_ADD_WHAT = r"(?:features?|additions?|improvements?|abilit(?:y|ies)|capabilit(?:y|ies)|skills?|things?|stuff|ideas?)"
_ADD_TO = r"\s+(?:to|into|for)\s+(?:you|yourself|ash|your\s+(?:features?|capabilit(?:y|ies)|abilit(?:y|ies)|skills?))"
_ADD_REST = (r"(?:\s*,?\s*(?:to\s+make\s+you\s+\w+(?:\s+\w+)?|that\s+(?:are|is)(?:n'?t|\s+not)\s+(?:already\s+)?there(?:\s+yet)?|that\s+you\s+(?:don'?t|do\s+not)\s+have(?:\s+yet)?))?"
             r"(?:\s*,?\s*ash)?")
_ADD_MORE = (r"what\s+(?:(?:other|new|more|else)\s+)*" + _ADD_WHAT + r"\s+(?:do|would|can|could)\s+you\s+(?:recommend|suggest)\s+(?:adding|attaching|(?:(?:we|i|to)\s+)?(?:add|attach))(?:" + _ADD_TO + r")?" + _ADD_REST + r"|"
             r"what\s+(?:else\s+)?(?:do|would|can|could)\s+you\s+(?:recommend|suggest)\s+(?:adding|attaching|(?:(?:we|i|to)\s+)?(?:add|attach))" + _ADD_TO + _ADD_REST + r"|"
             r"what\s+(?:(?:other|new|more|else)\s+)*(?:" + _ADD_WHAT + r"\s+)?(?:(?:can|could|should)\s+(?:we|i)|(?:we|i)\s+(?:can|could|should))\s+(?:add|attach)" + _ADD_TO + _ADD_REST + r"|"
             r"(?:suggests?|recommends?)\s+(?:me\s+)?(?:(?:some|a\s+few|\d{1,2}|two|three|five|ten)\s+)?(?:(?:new|more|other)\s+)*" + _ADD_WHAT
             + r"(?:\s+to\s+(?:add|attach)(?:" + _ADD_TO + r")?|" + _ADD_TO + r")" + _ADD_REST)
_NUM = {"one": 1, "two": 2, "three": 3, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5}


class SuggestMixin:
    _SUG_ADD = re.compile(_LEAD + r"(?:what\s+(?:features?|abilities|skills|things)\s+(?:should|could|would)\s+(?:you|i|we)\s+(?:add|get|have|learn|teach\s+you)|"
                          r"what\s+(?:should|could)\s+(?:i|we)\s+(?:add|teach\s+you)(?:\s+to\s+you)?|what\s+(?:should|could)\s+you\s+(?:learn|add|be\s+able\s+to\s+do)(?:\s+next)?|"
                          r"(?:suggest|recommend)\s+(?:me\s+)?(?:(?:some|a\s+few)\s+)?(?:(?:new|current|more)\s+)*(?:features?|additions?|improvements?|abilit(?:y|ies)|skills|things)"
                          r"(?:\s+to\s+(?:add|teach|give))?(?:\s+(?:for|to)\s+(?:you|yourself|ash))?|what\s+are\s+you\s+missing|" + _ADD_MORE + r")\W*$", re.I)
    _SUG_NEXT = re.compile(_LEAD + r"(?:what(?:'s|\s+is)\s+the\s+next\s+step|what\s+(?:should|do)\s+(?:i|we)\s+do\s+next|next\s+steps?|what\s+step\s+(?:is\s+)?next)"
                           r"(?:\s+(?:for|on|in|towards?|to)\s+(?P<g>[^,.?!]{3,120}))?(?P<rest>.*)$", re.I)
    _SUG_STEPSTO = re.compile(_LEAD + r"(?:give\s+me\s+|list\s+)?(?:the\s+)?steps\s+(?:to|for)\s+(?P<g>[^?!]{3,120}?)\W*$", re.I)
    _SUG_FIX = re.compile(_LEAD + r"(?:step\s+(?P<s>\w+)|that\s+step)\s+(?:failed|didn'?t\s+work|did\s+not\s+work|went\s+wrong|is\s+wrong)(?:\s+(?:for|in|on)\s+(?P<g>[^,.?!]{3,120}))?\W*$", re.I)
    _SUG_KEEP = re.compile(_LEAD + r"(?:(?:keep|take|i'?ll\s+take|go\s+with)\s+(?:number\s+|option\s+)?(?P<k>[1-5]|one|two|three)|"
                           r"(?:not|drop|skip|no\s+not)\s+(?:number\s+|option\s+)?(?P<d>[1-5]|one|two|three)(?:\s+one)?)\W*$", re.I)

    def _wishes_obj(self):
        if getattr(self, "wishes", None) is None:
            from ..memory import wishes
            base = getattr(self.cfg, "corpus_path", None)
            self.wishes = wishes.Wishes(os.path.join(os.path.dirname(base), "wishes.json") if base else None, clock=lambda: self.clock())
        return self.wishes

    def _suggest_store(self):
        s = self.__dict__.get("_suggest_fb")
        if s is None:
            from ..recommender.store import FeedbackStore
            base = getattr(self.cfg, "corpus_path", None)
            s = self.__dict__["_suggest_fb"] = FeedbackStore(os.path.join(os.path.dirname(os.path.abspath(base)), "recommender.jsonl") if base else None, clock=lambda: self.clock())
        return s

    def _suggest_llm(self, query: str = ""):
        """The local model when the machine can spare it; None otherwise, and the answer is the evidence as recorded. Never the network."""
        try:
            if float(self._memory_percent()) >= 90.0:
                return None
        except Exception:
            pass
        return self._compose_llm(query)

    def _suggest_say(self, ev, line: str) -> bool:
        self._wonder_say(ev, type("R", (), {"say": line, "outcome": "answered"})())
        return True

    def _suggest_request(self, ev, now: float) -> bool:
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")) or not self._meant_for_ash(ev):
            return False
        text = str(getattr(ev, "text", "") or "").strip()
        if not text or len(text) > 240:
            return False
        from ..recommender import kinds as K
        pend = getattr(self, "_suggest_pending", None)
        if pend is not None and now - pend["at"] > 900.0:
            pend = self._suggest_pending = None
        # -- the goal, asked for once ---------------------------------------------------------------------------------------------------------------------------
        if pend is not None and pend.get("await_goal") and not text.endswith("?") and len(text.split()) <= 24:
            self._suggest_pending = None
            return self._suggest_run(ev, now, "steps", re.sub(r"^(?:it'?s|to|i\s+want\s+to|i'?m\s+trying\s+to)\s+", "", text, flags=re.I).strip(" .!"), pend.get("done", []), pend.get("broken", ""))
        # -- keep / not that one --------------------------------------------------------------------------------------------------------------------------------
        m = self._SUG_KEEP.match(text)
        if m and pend is not None and pend.get("items"):
            n = _NUM[(m.group("k") or m.group("d")).lower()]
            if not 1 <= n <= len(pend["items"]):
                return self._suggest_say(ev, f"There's no number {n} in that list.")
            it = pend["items"][n - 1]
            fb = self._suggest_store()
            if m.group("k"):
                fb.record(pend["kind"], it.title, "kept")
                if pend["kind"] == "additions":
                    w = self._wishes_obj().add(it.title)
                    return self._suggest_say(ev, f"Kept: {it.title}. It's on your wish list as number {self._wishes_obj().items.index(w) + 1}.")
                return self._suggest_say(ev, f"Noted: {it.title}.")
            fb.record(pend["kind"], it.title, "turned_down")
            return self._suggest_say(ev, f"Okay, I won't offer “{it.title}” again.")
        # -- a request ------------------------------------------------------------------------------------------------------------------------------------------
        if self._SUG_ADD.match(text):
            return self._suggest_run(ev, now, "additions", "", [], "")
        m = self._SUG_FIX.match(text)
        if m:
            goal = (m.group("g") or getattr(self, "_suggest_goal", {}).get("g", "")).strip()
            return self._suggest_run(ev, now, "steps", goal, [], f"step {m.group('s') or 'the last one'}")
        m = self._SUG_NEXT.match(text) or self._SUG_STEPSTO.match(text)
        if m:
            goal = (m.group("g") or "").strip(" .!")
            last = getattr(self, "_suggest_goal", None)
            if not goal and last and now - last["at"] < 3600.0:
                goal = last["g"]
            rest = m.group("rest") if "rest" in m.groupdict() else ""
            return self._suggest_run(ev, now, "steps", goal, K.done_in(f"{text} {rest}"), "")
        return False

    def _suggest_run(self, ev, now: float, kind_name: str, goal: str, done, broken: str) -> bool:
        from ..recommender import engine, kinds as K
        kind = K.KINDS[kind_name]
        if kind.goal_required and not goal:
            self._suggest_pending = {"kind": kind_name, "at": now, "await_goal": True, "done": list(done), "broken": broken, "items": []}
            return self._suggest_say(ev, kind.goal_question)
        if goal:
            self._suggest_goal = {"g": goal, "at": now}
        if kind_name == "additions":
            self._wishes_obj()
            evidence, have = K.additions_state(self)
        else:
            evidence, have = K.steps_state(self, goal, done, broken)
        down = self._suggest_store().turned_down(kind_name)
        res = engine.run(kind, goal, evidence, have, down, self._suggest_llm(str(getattr(ev, "text", "") or "")))
        if self._compose_was_dropped():
            return True                                                    # "stop" while it was being worked out: nothing said
        if not res.items:
            self._suggest_pending = None
            if kind_name == "additions":
                return self._suggest_say(ev, "I haven't recorded anything yet that points to something new to add. Tell me “I want you to be able to ...” and I'll keep it.")
            return self._suggest_say(ev, "I can't work out the steps without the language model right now, and I haven't recorded anything about this goal.")
        self._suggest_pending = {"kind": kind_name, "at": now, "items": res.items, "goal": goal}
        head = ("Here's what I'd add, strongest first:" if kind_name == "additions"
                else (f"For {goal}, here's what I'd do next:" if not broken else f"{broken.capitalize()} went wrong. The likeliest fixes:"))
        if not res.used_model:
            head = "The language model isn't free right now, so this is straight from what I recorded. " + head
        lines = [f"{i}. {it.title} -- {it.why}" + ("" if it.sourced else " (my guess)") for i, it in enumerate(res.items, 1)]
        tail = ("Say “keep 2” to put one on your wish list, or “not 3” and I won't offer it again." if kind_name == "additions"
                else "Say “keep 1” to note one, or “not 2” if a step is wrong.")
        return self._suggest_say(ev, head + "\n" + "\n".join(lines) + "\n" + tail)
