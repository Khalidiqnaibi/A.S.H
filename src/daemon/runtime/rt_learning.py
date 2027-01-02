"""AmbientRuntime: learning (moved from ambient.py)."""

from __future__ import annotations

import logging
from src.senses.base import Modality
from src.senses.base import SensorEvent
from collections import deque
from ..agenda.jobs import asks_status as jobs_status
from ..agenda.jobs import asks_stop as jobs_stop
from ..agenda import net as net_mod
import os
import re
import threading
import time
from ..memory.forget import wants_forget

logger = logging.getLogger("ash.daemon.ambient")


class LearningMixin:
    # "Call me Khalid" / "my name is Khalid": the name ASH uses, set by voice (it was only in the console's settings) -- saved where the settings
    # panel saves it, the old one kept as an alias, and undoable. Not "call me back / later / when ..." (those are reminders).
    _CALL_ME = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:from\s+now\s+on|please)[,\s]+)?(?:call\s+me|my\s+name\s+is|you\s+can\s+call\s+me)\s+"
                          r"(?!(?:back|later|when|tomorrow|in|at|if|after|before|on|tonight|soon|again|a|an|the|now)\b)"
                          r"(?P<n>[A-Za-z][A-Za-z'-]{1,20}(?:\s+[A-Za-z][A-Za-z'-]{1,20})?)(?:[,\s]+(?:please|from\s+now\s+on|instead))*\W*$", re.I)

    # "Lieth is pronounced leeth" / "say Lieth like leeth" / "pronounce Iqnaibi as ick-nay-bee": how ASH says a word (hearing it is misheard.py's).
    _PRONOUNCE = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?P<w1>[A-Za-z][\w'-]{1,24})\s+is\s+pronounced\s+(?:like\s+|as\s+)?|"
                            r"(?:say|pronounce)\s+(?P<w2>[A-Za-z][\w'-]{1,24})\s+(?:like|as)\s+)[\u201c\"']?(?P<p>[A-Za-z][\w' -]{1,30}?)[\u201d\"']?\W*$", re.I)

    # ---- taught skills (skills.py): concepts out of tools ASH already has -------------------------------------------------------------------
    _SK_LIST = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:what(?:'s|\s+have|\s+did)\s+(?:i\s+)?(?:taught|teach)(?:\s+you)?|what\s+(?:things\s+|skills\s+)?(?:do\s+you\s+know\s+how\s+to\s+do|can\s+you\s+do\s+that\s+i\s+(?:taught|showed)\s+you)|"
                          r"(?:list|show)\s+(?:me\s+)?(?:the\s+)?(?:things\s+)?(?:i'?ve\s+|i\s+)?(?:taught\s+you|lessons|skills))\W*$", re.I)

    _SK_HOW = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:how\s+do\s+you|walk\s+me\s+through|show\s+me\s+how\s+you|explain\s+how\s+you)\s+(?P<n>.{3,60}?)\W*$", re.I)

    _SK_FORGET = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:forget|unlearn)\s+(?:how\s+to\s+)?(?P<n>.{3,60}?)\W*$", re.I)

    _SK_AMEND = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:in|for)\s+(?P<n>.{3,50}?),?\s+(?:change\s+)?step\s+(?P<i>\d|one|two|three|four|five|six)\s+(?:should\s+be|to|is)\s+(?P<c>.{3,80}?)\W*$", re.I)

    _SK_ALIAS = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:you\s+can\s+(?:also\s+)?say|also\s+(?:say|call\s+it)|it'?s\s+also\s+(?:called|said))\s+(?P<p>.{4,70}?)\W*$", re.I)

    _SK_WATCH = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:watch\s+me|let\s+me\s+show\s+you(?:\s+something)?|i'?ll\s+show\s+you(?:\s+how)?)\W*$", re.I)

    _SK_THATS = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:that'?s|this\s+is|that\s+was)\s+how\s+(?:you|to)\s+(?P<n>.{3,60}?)\W*$", re.I)

    _SK_STOP = re.compile(r"^\W*(?:stop|cancel|abort|never\s*mind|hold\s+on)\W*$", re.I)

    def _skills_obj(self):
        sk = getattr(self, "skills", None)
        if sk is None:
            from ..learn import skills as _sk
            p = getattr(self.cfg, "skills_path", None)
            sk = self.skills = _sk.Skills(p, clock=lambda: self.clock())
        return sk

    def _tem_link(self):
        """The where-engine's door (temlink.py): None when ASH_TEM=0 or it could not start."""
        lk = getattr(self, "_temlink", None)
        if lk is None and not getattr(self, "_temlink_failed", False):
            try:
                from ..learn import temlink
                if not temlink.enabled():
                    return None
                state = os.environ.get("ASH_BRAIN_STATE", os.path.join(os.getcwd(), "state", "brain"))
                logs = os.path.dirname(os.path.abspath(self.cfg.repair_path)) if getattr(self.cfg, "repair_path", None) else None
                if logs and os.path.isdir(os.path.join(os.path.dirname(logs), "logs")):
                    logs = os.path.join(os.path.dirname(logs), "logs")   # the review reads logs/tem_shadow.jsonl
                lk = self._temlink = temlink.Link(state, clock=lambda: self.clock(), log_dir=logs)
            except Exception:
                logger.exception("The where-engine could not start")
                self._temlink_failed = True
                return None
        return lk

    def _tem_gap(self, env, now: float):
        lk = self._tem_link()
        if lk is None or self.wonder is None:
            return None
        lk.sync_people(self.wonder.kb)
        q = lk.question()
        if not q:
            return None
        lk.last_guess["at"] = now
        return q, 0.55

    def _tem_gap_answer(self, text: str, now: float):
        lk = self._tem_link()
        if lk is None or not lk.last_guess:
            return None
        from ..nlu import yesno
        m = self._TEM_NO_IS.match(text or "")
        if not (m or yesno.is_yes(text) or yesno.is_no(text)):
            return None
        return lk.confirm(bool(not m and yesno.is_yes(text)), self.wonder.kb if self.wonder is not None else None, m.group("r") if m else None)

    _ANALOGY_NOT = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:what|what's|whats|how|why|who|whom|when|where|which|is|are|do|does|did|can|could|would|will|should|tell\s+me|explain|describe|list)\b", re.I)

    def _skill_analogy_request(self, ev, now: float) -> bool:
        """"search spotify for jazz" when only the YouTube one was taught: taught by analogy, then read back like any
        new skill (a yes runs it). Late in the rules, so anything that already handles the line keeps it."""
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        text0 = str(getattr(ev, "text", "") or "").strip()
        if self._ANALOGY_NOT.match(text0) or text0.endswith("?") or len(text0.split()) > 14:
            return False                                       # a question or a long sentence is not "the same as the one I taught, with another word in it"
        lk = self._tem_link()
        sk = self._skills_obj()
        if lk is None or not sk.skills:
            return False
        a = lk.analogy(str(getattr(ev, "text", "") or ""), sk.skills)
        from ..learn import skills as sk_mod
        if not a or sk_mod.by_accident(a["phrase"], "analogy"):
            return False                                       # one word with the one word swapped has nothing in common with what was taught
        sk.teach({"phrase": a["phrase"], "slots": a["slots"], "steps": a["steps"]}, source="analogy")
        if not self._skill_request(ev, now):
            sk.forget(a["phrase"])
            return False
        self._last_why = {"kind": "structure", "because": f"you taught me “{a['from']}”, and this is the same with {a['new']} instead of {a['old']}"}
        return True

    def _tem_surprise(self, s: float) -> None:
        """What the where-engine did not see coming raises surprise, which turns up how strongly the moment is kept (step 32)."""
        try:
            nm = getattr(getattr(getattr(self.ash, "concepts", None), "bindings", None), "neuromod", None) or getattr(getattr(self.ash, "concepts", None), "neuromod", None)
            if nm is not None and s >= 1.0:
                nm.update(novelty=0.5, surprise=1.0)
        except Exception:
            logger.debug("surprise hand-off failed", exc_info=True)

    _TEM_WHO = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:who|what)\s+is\s+(?P<a>[\w' -]{2,30}?)\s+to\s+me|how\s+am\s+i\s+related\s+to\s+(?P<b>[\w' -]{2,30}?)|"
                          r"how\s+is\s+(?P<c>[\w' -]{2,30}?)\s+related\s+to\s+me)\W*$", re.I)

    _TEM_POSS_Q = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:who(?:'s|\s+is)|whos|what(?:'s|\s+is))\s+(?P<x>[A-Za-z][\w -]{1,28}?)'s\s+(?P<r>[a-z]{3,12})\W*$", re.I)

    # "Who is the brother of Linda?" is the same question the other way round (28 Dec: looked up on Wikipedia twice, with Hadi on record).
    _TEM_OF_Q = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:do\s+you\s+know\s+)?(?:who(?:['\u2019]s|\s+is)|whos|what(?:['\u2019]s|\s+is))\s+(?:the\s+)?(?P<r>[a-z]{3,12})\s+of\s+"
                           r"(?P<x>[A-Za-z][\w -]{1,28}?)(?:\s*,\s*ash)?\W*$", re.I)

    _TEM_POSS_S = re.compile(r"^\W*(?P<x>[A-Za-z][\w -]{1,28}?)'s\s+(?P<r>[a-z]{3,12})\s+is\s+(?P<y>[A-Za-z][\w -]{1,28}?)\W*$", re.I)

    # "Where were we?" is the topic stack's (it says the subjects still open); this is the one before the current one.
    _TEM_WHERE_WERE = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:so[,\s]+|anyway[,\s]+|okay[,\s]+)?(?:what\s+were\s+we\s+(?:talking\s+about|on)\s+before\s+(?:this|that)|"
                                 r"(?:what\s+was|go\s+back\s+to)\s+the\s+(?:last|previous|other)\s+(?:thing|topic|subject))\W*$", re.I)

    _TEM_AFTER_APP = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?what\s+do\s+i\s+(?:usually|normally)\s+(?:open|use|go\s+to|switch\s+to)\s+after\s+(?P<a>[\w .+-]{2,30}?)\W*$", re.I)

    _TEM_NEIGHBOUR = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?what\s+(?:comes|came|did\s+(?:he|she|they|it)\s+say|was\s+said)\s+(?:right\s+|just\s+)?(?P<d>after|before)\s+"
                                r"(?:the\s+(?:part|bit|line)\s+(?:about|on)\s+)?(?P<x>.{3,60}?)\W*$", re.I)

    _TEM_ROUTE = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?how\s+(?:is|are)\s+(?P<a>[\w' -]{2,30}?)\s+(?:and\s+(?P<b2>[\w' -]{2,30}?)\s+(?:connected|related)|(?:connected|related)\s+to\s+(?P<b>[\w' -]{2,30}?))\W*$", re.I)

    _TEM_WHEN = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:when\s+did\s+(?:we|i)\s+(?:last\s+)?(?:talk|speak|chat)\s+about|have\s+we\s+(?:ever\s+)?talked\s+about)\s+(?P<x>.{2,60}?)(?:\s+before)?\W*$", re.I)

    _TEM_STATUS = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?what\s+(?:have\s+you\s+mapped|(?:structures?|maps?)\s+have\s+you\s+(?:learned|learnt|built|made))\W*$", re.I)

    _TEM_FORGET = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?forget\s+(?:what\s+happened|everything|the\s+map)\s+(?:at|in|on|for)\s+(?P<x>[\w .-]{2,40}?)\W*$", re.I)

    _TEM_NO_IS = re.compile(r"^\W*no\W+(?:(?:she|he|they)(?:'s|\s+is|\s+are|'re)|it'?s)\s+(?:my|your)\s+(?P<r>[a-z -]{3,20}?)\W*$", re.I)

    def _tem_request(self, ev, now: float) -> bool:
        """The where-engine's questions (temlink.py): who someone is to you when it was never said, where the
        conversation was, what usually comes after an app, what came before or after a part of something read."""
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        text = str(getattr(ev, "text", "") or "").strip()
        lk = self._tem_link() if text else None
        if lk is None:
            return False

        def out(line: str, why: str = "") -> bool:
            self._wonder_say(ev, type("R", (), {"say": line, "outcome": "desktop"})())
            self._last_why = {"kind": "structure", "because": why}
            return True
        g = lk.last_guess
        if g and now - float(g.get("at", now)) <= 180:
            from ..nlu import yesno
            m = self._TEM_NO_IS.match(text)
            if m or yesno.is_no(text) or yesno.is_yes(text):
                line = lk.confirm(bool(not m and yesno.is_yes(text)), self.wonder.kb if self.wonder is not None else None, m.group("r") if m else None)
                if line:
                    return out(line, "you answered my guess about " + g["name"])
        m = self._TEM_WHO.match(text)
        if m:
            name = (m.group("a") or m.group("b") or m.group("c") or "").strip()
            if self.wonder is not None:
                lk.sync_people(self.wonder.kb)
            known = ((getattr(self.wonder.kb, "people", {}) or {}).get(name.lower()) or {}) if self.wonder is not None else {}
            if known.get("relation"):
                return False                                           # said outright: the people memory answers it
            line = lk.relation_line(name)
            if not line:
                return False
            lk.last_guess["at"] = now
            return out(line, "I worked it out from the relations you told me, by rules I learned for how families fit together")
        m = self._TEM_POSS_Q.match(text) or self._TEM_OF_Q.match(text)
        if m:
            if self.wonder is not None:
                lk.sync_people(self.wonder.kb)
            line = lk.relative_of(m.group("x"), m.group("r"), self.wonder.kb if self.wonder is not None else None)
            if line:
                return out(line, "it is in the family I hold, said or worked out by the rules for how families fit together")
        m = self._TEM_POSS_S.match(text)
        if m and self.wonder is not None:
            lk.sync_people(self.wonder.kb)
            line = lk.told_relative(m.group("x"), m.group("r"), m.group("y"), self.wonder.kb)
            if line:
                return out(line, "you told me, so I kept it as a link between them")
        if self._TEM_WHERE_WERE.match(text):
            t = lk.where_were_we(str(getattr(getattr(self, "_last_reading", None), "focus", "") or ""))
            if not t:
                return False
            return out(f"We were on {t}.", "it is the subject we were on before this one")
        m = self._TEM_AFTER_APP.match(text)
        if m:
            chain = lk.usual_after(m.group("a"))
            if not chain:
                return out(f"I haven't seen what you open after {m.group('a')} yet.")
            first, n = chain[0]
            rest = [a for a, _n in chain[1:]]
            return out(f"After {m.group('a')} you usually open {first} ({n} times)" + (", then " + ", then ".join(rest) if rest else "") + ".",
                       "that is the path you took most often from there")
        m = self._TEM_NEIGHBOUR.match(text)
        if m:
            hit = lk.neighbour(m.group("x"), after=m.group("d").lower() == "after")
            if not hit:
                return False
            src, part = hit
            return out(f"{'Right after' if m.group('d').lower() == 'after' else 'Right before'} that, in {src}: {part}", "it is the next part in the order it was read")
        m = self._TEM_ROUTE.match(text)
        if m and (m.group("b") or m.group("b2") or "").strip().lower() not in ("me", "you"):
            if self.wonder is not None:
                lk.sync_people(self.wonder.kb)
            line = lk.people_route(m.group("a"), m.group("b") or m.group("b2"))
            if line:
                return out(line[0].upper() + line[1:] + ".", "it is the shortest chain of relations I hold between them")
        m = self._TEM_WHEN.match(text)
        if m:
            emb = getattr(self.cfg, "chooser_embed", None)
            if emb is None:
                return False
            hits = [(d, t) for d, t in lk.talked_about(emb([m.group("x")])[0]) if d != __import__("datetime").datetime.fromtimestamp(now).date().isoformat() or t.strip().lower() != m.group("x").strip().lower()]
            if not hits:
                return False
            return out("We talked about " + "; ".join(f"{t} on {d}" for d, t in hits) + ".", "I keep each day's subjects with where they came up, and found the closest by meaning")
        if self._TEM_STATUS.match(text):
            if self.wonder is not None:
                lk.sync_people(self.wonder.kb)
            return out(lk.status_line(), "you asked what I've mapped")
        m = self._TEM_FORGET.match(text)
        if m:
            gone = lk.forget(m.group("x"))
            if gone:
                return out(f"Forgotten -- the map of {m.group('x')} is gone; what I learned about how things fit together stays.")
        return False

    def _skill_hands(self):
        h = getattr(self, "_hands", None)
        return h if h is not None else __import__("src.daemon.learn.skills", fromlist=["RealHands"]).RealHands(self)

    def _skill_say_later(self, line: str) -> None:
        try:
            self.response_sink(line, {"addressed": True, "source": "skill", "attention": None, "pathway": "wonder", "outcome": "desktop"})
        except Exception:
            logger.exception("Skill line failed")

    def _run_skill(self, name: str, args: dict) -> None:
        """Runs on its own thread (a step can wait for a page), and says how it went."""
        sk = self._skills_obj()
        say = self._skill_say_later

        def go():
            try:
                res = sk.run(self._skill_hands(), name, args, say)
                say(sk.outcome_line(name, res, args))
                try:
                    lk = self._tem_link()
                    extra = lk.skill_ran(name, list((sk.skills.get(name) or {}).get("steps") or []), res) if lk is not None else None
                    if extra:
                        say(extra)
                except Exception:
                    logger.debug("skill map failed", exc_info=True)
            except Exception:
                logger.exception("A taught skill failed")
                say("Something went wrong running that.")
        if getattr(self, "_skills_sync", False):
            go()
        else:
            threading.Thread(target=go, name="ash-skill", daemon=True).start()

    def _skill_request(self, ev, now: float) -> bool:
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        text = str(getattr(ev, "text", "") or "").strip()
        if not text or len(text) > 700:
            return False
        from ..learn import skills as sk_mod
        from ..nlu import yesno
        sk = self._skills_obj()
        acts = self._meant_for_ash(ev)
        if not acts:
            return False

        def say(line: str) -> bool:
            self._wonder_say(ev, type("R", (), {"say": line, "outcome": "desktop"})())
            return True
        pend = sk.pending
        if pend is not None and now - pend.get("at", 0) > 180.0:
            pend = sk.pending = None
        if pend is not None:
            if pend["kind"] == "confirm":
                if yesno.is_yes(text):
                    sk.pending = None
                    self._run_skill(pend["name"], pend["args"])
                    return say("Okay -- doing it.")
                if yesno.is_no(text) or self._SK_STOP.match(text):
                    sk.pending = None
                    return say("Okay, not doing it.")
            elif pend["kind"] == "watch":
                m = self._SK_THATS.match(text)
                if m:
                    tabs = self._open_tab_urls()
                    show = pend["show"]
                    rec = getattr(show, "rec", None)
                    if rec is not None:
                        rec.stop = True
                    steps = show.steps(tabs) + (rec.steps() if rec is not None else [])
                    steps = steps[:sk_mod.MAX_STEPS]
                    sk.pending = None
                    if not steps:
                        return say("I didn't see anything while I watched -- no program, page, keys or clicks. Try again and do it once.")
                    name = m.group("n").strip().lower()
                    again = pend.get("again")
                    if again and again in sk.skills:
                        merged = sk_mod.merge_demos(sk.skills[again]["steps"], steps)
                        if merged is None:
                            return say(f"That second time wasn't the same steps as the first, so I can't tell what changes. {again} stays as it was.")
                        sk.skills[again]["steps"], sk.skills[again]["slots"] = merged[0], merged[1]
                        sk.skills[again]["good"] = 0
                        sk.save()
                        return say(f"Got it -- {again} now takes {' and '.join(merged[1])}: " + sk.read_back(again).split(': ', 1)[1])
                    try:
                        sk_mod.check_allowed(steps)
                    except sk_mod.LessonError as e:
                        return say(str(e))
                    msg, undo = sk.teach({"phrase": name, "slots": [], "steps": steps}, source="shown", now=now)
                    self.undo.push(f"how to {name}", undo, now)
                    self._last_shown = name
                    return say(msg + " Say “let me show you again” with something different and I'll work out what changes.")
                if self._SK_STOP.match(text):
                    sk.pending = None
                    r0 = getattr(pend["show"], "rec", None)
                    if r0 is not None:
                        r0.stop = True
                    return say("Okay, I've stopped watching.")
        again = bool(re.match(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:let\s+me\s+show\s+you\s+again|watch\s+me\s+again|one\s+more\s+time,?\s+watch\s+me)\W*$", text, re.I))
        if self._SK_WATCH.match(text) or again:
            show = sk_mod.Showing(self._open_tab_urls())
            rec = show.rec = sk_mod.KeyRecorder(getattr(self, "_key_poll", None))
            rec.stop = False
            rec.anchor = self._label_at
            if not getattr(self, "_skills_sync", False):
                def pump(r=rec):
                    while not r.stop:
                        r.tick()
                        time.sleep(0.03)
                threading.Thread(target=pump, name="ash-keys", daemon=True).start()
            sk.pending = {"kind": "watch", "show": show, "at": now, "again": (getattr(self, "_last_shown", None) if again else None)}
            return say("Okay, I'm watching -- the programs and pages that open, what you type and press, and where you click. Say \u201cthat's how you ...\u201d "
                       "and what to call it when you're done." + (" Do it with something different this time." if again else ""))
        trig = sk_mod.parse_trigger(text)
        if trig is not None:
            key = sk.match_name(trig["name"])
            if key is None:
                return say(f"I don't know how to {trig['name']} yet -- teach me that first.")
            trig["name"] = key
            sk.triggers.append(trig)
            sk.save()
            self.undo.push("a trigger", lambda t=trig: (sk.triggers.remove(t) if t in sk.triggers else None, sk.save()), now)
            return say((f"Okay -- when you open {trig['app']}, I'll do {key}." if trig["kind"] == "open" else f"Okay -- every day from {trig['at']}, I'll do {key}.")
                       + ("" if sk.trusted(key) else " I'll ask first until it has worked twice."))
        m = re.match(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:export|save)\s+(?:all\s+)?(?:my\s+)?(?:the\s+)?(?:skills|lessons|things\s+i\s+taught\s+you)\W*$", text, re.I)
        if m and sk.skills:
            import json as _json
            folder = os.path.join(os.path.expanduser("~"), "Documents", "ASH")
            os.makedirs(folder, exist_ok=True)
            path = os.path.join(folder, "ash-skills.json")
            with open(path, "w", encoding="utf-8") as fh:
                _json.dump(sk_mod.export_pack(sk.skills), fh, indent=2)
            return say(f"Saved {len(sk.skills)} skills to {path}. Copy it to another computer and say \u201cimport my skills\u201d there.")
        if re.match(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?import\s+(?:my\s+|the\s+)?(?:skills|lessons)(?:\s+file)?\W*$", text, re.I):
            import json as _json
            cands = [os.path.join(os.path.expanduser("~"), d, n) for d in ("Documents/ASH", "Downloads", "Desktop") for n in ("ash-skills.json",)]
            path = next((c for c in cands if os.path.exists(c)), "")
            if not path:
                return say("I don't see an ash-skills.json in Documents/ASH, Downloads or the Desktop.")
            try:
                added, refused = sk_mod.import_pack(sk.skills, _json.load(open(path, encoding="utf-8")), now)
            except Exception:
                return say("I couldn't read that file.")
            sk.save()
            return say(f"Imported {len(added)} skill{'s' if len(added) != 1 else ''}" + (f"; refused {len(refused)} that had steps I never take" if refused else "") + ". They'll ask first.")
        if getattr(self, "tasks", None) is not None and re.match(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:when(?:ever)?|if)\s+i\s+say\b", text, re.I):
            return False                  # with the task planner on, "when I say X, ..." is a task it reads back (tasks.py)
        try:
            lesson = sk_mod.parse_lesson(text)
        except sk_mod.LessonError as e:
            return say(str(e))
        _ask = sk_mod.ASK_STEPS.match(text) if lesson is None else None
        if _ask:
            ph = _ask.group("phrase").strip(" .")
            return say(f"Go ahead -- say it in one line: “to {ph}: open …, then …”. I can open apps and pages, press keys, type, click what's on the screen, wait and read.")
        if lesson is not None:
            msg, undo = sk.teach(lesson, now=now)
            self.undo.push(f"how to {lesson['phrase']}", undo, now)
            return say(msg)
        if sk.skills:
            if self._SK_LIST.match(text):
                return say(sk.listing())
            m = self._SK_AMEND.match(text)
            if m and sk.match_name(m.group("n")):
                i = m.group("i").lower()
                n = int(i) if i.isdigit() else {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}[i]
                return say(sk.amend(m.group("n"), n, m.group("c")))
            m = self._SK_ALIAS.match(text)
            last = getattr(self, "_last_skill", None)
            if m and last in sk.skills and now - getattr(self, "_last_skill_at", 0) < 600:
                sk.skills[last].setdefault("aliases", []).append(m.group("p").strip().lower())
                sk.save()
                return say(f"Okay -- \u201c{m.group('p').strip()}\u201d does the same as {last}.")
            m = self._SK_FORGET.match(text)
            if m:
                n = re.sub(r"^(?:the\s+)?(?:skills?|lessons?)\s*[:\-]?\s*", "", m.group("n").strip(), flags=re.I).strip(" :.-")
                if re.search(r"\banalog", n, re.I):               # "forget all the skills you made by analogy"
                    keys = [k for k, v in sk.skills.items() if v.get("source") == "analogy"]
                    for k in keys:
                        sk.forget(k)
                    return say(f"Forgot {len(keys)} skill{'s' if len(keys) != 1 else ''} I had guessed by analogy." if keys else "I haven't guessed any skills by analogy.")
                if sk.match_name(n):
                    got = sk.forget(n)
                    if got:
                        self.undo.push("forgetting a skill", got[1], now)
                        return say(got[0])
                elif sk.skills and re.match(r"^(?:the\s+)?(?:skill|lesson)\b", m.group("n"), re.I):
                    return say("I don't have a skill called \u201c" + n + "\u201d. I know: " + ", ".join(list(sk.skills)[:8]) + ". Which one?")
            m = self._SK_HOW.match(text)
            if m and sk.match_name(m.group("n")):
                key = sk.match_name(m.group("n"))
                walk = bool(re.match(r"^\W*(?:walk|show|explain)", text, re.I))
                return say(sk.read_back(key) if not walk else sk.read_back(key) + (" Say it for real and I'll do it." if sk.skills[key]["slots"] else ""))
            trig = sk.trigger(text)
            if trig is not None:
                name, args = trig
                self._last_skill, self._last_skill_at = name, now
                if sk.trusted(name):
                    self._run_skill(name, args)
                    return say("Doing " + name + (" for " + ", ".join(args.values()) if args else "") + ".")
                sk.pending = {"kind": "confirm", "name": name, "args": args, "at": now}
                return say(sk.plan_line(name, args))
        return False

    def _taught_digest(self) -> list:
        """What was taught and how it went today, for the nightly digest: "2 taught skill runs, 1 stopped (most often X, step 3)"."""
        sk = getattr(self, "skills", None)
        if sk is None or not sk.skills:
            return []
        out = []
        line = sk.digest_line(self.clock() - 86400.0)
        if line:
            out.append(line)
        new = [k for k, v in sk.skills.items() if self.clock() - float(v.get("created", 0)) < 86400.0]
        if new:
            out.append("learned today: " + ", ".join(new[:5]))
        for k, v in sk.skills.items():
            if v.get("fails", 0) >= 2 and v.get("fails", 0) > v.get("good", 0):
                lf = v.get("last_fail") or {}
                out.append(f"{k} keeps failing at step {lf.get('step', '?')}: {lf.get('why', '')}")
        return out

    def _skill_trigger_step(self, now: float) -> None:
        """'When I open Word, do my setup' / 'every day at 9, do research': a trusted skill is run; one that has not yet worked twice is offered (a yes runs it)."""
        sk = getattr(self, "skills", None)
        if sk is None or not sk.triggers or self.privacy.paused or self.gate.muted:
            return
        from ..learn import skills as sk_mod
        proc = str(getattr(getattr(self, "dwell", None), "process", "") or "")
        prev = getattr(self, "_trig_prev", "")
        self._trig_prev = proc
        if self._just_started():
            return
        wall = time.time()
        idle = getattr(self, "_idle_now", None)
        for t in sk_mod.due_triggers(sk.triggers, proc, prev, wall):
            if t["kind"] == "daily" and idle is not None and idle > 300.0:
                continue                                   # not while they are away: it waits for them
            if t["name"] not in sk.skills:
                continue
            t["last_at"], t["last"] = wall, time.strftime("%Y-%m-%d", time.localtime(wall))
            sk.save()
            args: dict = {}
            if sk.trusted(t["name"]):
                self._skill_say_later(f"Doing {t['name']}.")
                self._run_skill(t["name"], args)
            else:
                sk.pending = {"kind": "confirm", "name": t["name"], "args": args, "at": now}
                self._skill_say_later(sk.plan_line(t["name"], args))

    def _teach_request(self, ev, now: float) -> bool:
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        text = str(getattr(ev, "text", "") or "").strip()

        def say(line: str) -> bool:
            self._wonder_say(ev, type("R", (), {"say": line, "outcome": "followup"})())
            return True
        from .. import working
        got = working.going(self, text, time.time()) or working.answer_day(self, text, time.time())
        if got:
            return say(got)
        if self._COMMITS.match(text):
            return say(self._git_log_line())
        sw = self._model_switch_request(ev, now, text)
        if sw:
            return say(sw)
        if self._CODE_ME.match(text) and len(text.split()) <= 25:
            self._pending_gemini = (text, now)
            return say("I don't write programs and run them -- that's the one thing I leave to a bigger model. I can make an empty game.py on your Desktop "
                       "(say \u201ccreate a python file called game\u201d), or say \u201cask Gemini\u201d and I'll put the request on your clipboard and open it.")
        if re.match(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?what\s+(?:did|have)\s+i\s+(?:tell|told|said|say|mention(?:ed)?)\s+(?:you|to\s+you)(?:\s+(?:today|so\s+far|earlier|in\s+this\s+session|this\s+session|just\s+now))?\W*$", text, re.I):
            told = [t for _at, t in list(self._told)[-4:]]
            if not told:
                return say("You haven't told me anything this session -- only asked.")
            return say("This session you told me: " + "; ".join(f"\u201c{t[:80]}\u201d" for t in told) + ".")
        from ..memory import relations
        rel = relations.parse(text)
        if rel is not None and self.wonder is not None:
            return say(relations.answer(self.wonder.kb, str(getattr(self.ash, "user", "") or ""), rel[0], rel[1], aliases=tuple(getattr(self.ash, "user_aliases", ()) or ())))
        last = str(getattr(self, "_last_out", "") or "")
        recent = self._last_out_at is not None and now - self._last_out_at <= 120.0
        if recent and re.match(r"^(?:About|Under a minute|Right now|Today so far|Today:)", last) and working._WHICH_PROJ.match(text):
            return say(working.which_project(self, time.time()))
        if recent and ("Emotions (out of" in last or re.match(r"^(?:A little|Mostly|Feeling|I'm feeling|I feel)", last)) and re.match(
                r"^\W*(?:why(?:'s|\s+is)?(?:\s+that|\s+is\s+that|\s+so)?|how\s+come|why\s+is\s+that)\s*[?.!]*$", text, re.I):
            return say(self._why_feeling())
        m = self._CALL_ME.match(text)
        if m:
            name = " ".join(w[:1].upper() + w[1:] for w in m.group("n").split())
            a = self.ash
            old = str(getattr(a, "user", "") or "")
            if old and old.lower() == name.lower():
                return say(f"I already call you {name}.")
            if old and hasattr(a, "user_aliases"):
                try:
                    a.user_aliases.add(old)               # before saving, so the old name is kept as one used before
                except Exception:
                    pass
            live = saved = False
            try:
                from src.ui import settings as st
                r = st.change(self, getattr(self, "config_path", None), "identity.user_name", name)
                live, saved = bool(r.get("ok") and r.get("live")), bool(r.get("ok") and r.get("saved"))
            except Exception:
                logger.debug("could not save the name", exc_info=True)
            if not live and not saved:
                return say("I couldn't change the name from here -- it's in the console's settings.")

            def back(old=old):
                try:
                    from src.ui import settings as st
                    st.change(self, getattr(self, "config_path", None), "identity.user_name", old)
                except Exception:
                    if hasattr(self.ash, "set_user_name"):
                        self.ash.set_user_name(old)
            if old:
                self.undo.push(f"your name ({name} back to {old})", back, now)
            return say(f"Okay -- I'll call you {name}." if live else f"Saved -- I'll call you {name} after a restart.")
        m = self._PRONOUNCE.match(text)
        if m:
            word, spoken = (m.group("w1") or m.group("w2")), m.group("p").strip()
            if word.lower() in ("it", "that", "this"):
                return False
            from src.senses import actuators as act
            prev = act.LEXICON.get(word.lower())
            act.LEXICON[word.lower()] = spoken
            self._save_lexicon()

            def back(w=word.lower(), prev=prev):
                if prev is None:
                    act.LEXICON.pop(w, None)
                else:
                    act.LEXICON[w] = prev
                self._save_lexicon()
            self.undo.push(f"how I say {word}", back, now)
            return say(f"Got it -- I'll say {word} like \u201c{spoken}\u201d.")
        return False

    def _teach_step(self, now: float) -> None:
        """'Teach me X': the first quiz question (study.py) at the next free moment after X is learned; the review after that is study.due's (1, 3, 7 ... days)."""
        td = getattr(self, "_teach_due", None)
        if td is None or self.privacy.paused or not self._is_free_moment(now):
            return
        from ..learn import study
        st = self._learn_store()
        for name in td[0]:
            if name in st.items:
                q = study.make_question(name, str(st.items[name].get("summary", "")))
                if q is not None:
                    self._teach_due = None
                    self._study_quiz = {"q": q, "at": now}
                    self.response_sink("Ready for the first question? " + q["text"], {"addressed": False, "source": "watch", "attention": None, "pathway": "watch"})
                    return
        self._teach_due = None

    def _passages(self):
        """What the documents ASH read SAY, as passages with their page, searchable (passages.py): the answer to 'what does the book say about X', and a note for the model."""
        p = getattr(self, "_passages_obj", None)
        if p is None:
            from ..learn.passages import PassageStore
            base = getattr(self.cfg, "life_dir", None)
            p = self._passages_obj = PassageStore(os.path.join(base, "passages.db") if base else None, clock=lambda: self.clock())
            _lk = self._tem_link()

            def _on_document(title, texts, _l=_lk):
                if _l is not None:
                    _l.sequence("document", title, texts)
                try:
                    self._discovery().ingest(title, texts)           # lists in it (recipes ...) become what ASH can notice goes together (discovery.py)
                except Exception:
                    logger.debug("discovery ingest failed", exc_info=True)

            p.on_document = _on_document
        return p

    def _claims(self):
        """What the person has said, kept as claims by topic (claims.py): found by 'what did I tell you about X' and handed to the model in the briefing."""
        c = getattr(self, "_claims_obj", None)
        if c is None:
            from ..memory import claims as _claims_mod
            base = getattr(self.cfg, "life_dir", None)
            c = self._claims_obj = _claims_mod.Claims(os.path.join(base, "claims.json") if base else None, clock=lambda: self.clock())
        return c

    def _methods_obj(self):
        mo = getattr(self, "_methods", None)
        if mo is None:
            from ..learn import methods
            base = getattr(self.cfg, "life_dir", None)
            mo = self._methods = methods.Methods(os.path.join(base, "methods.json") if base else None, clock=lambda: self.clock())
        return mo

    def _yt_find(self, topic: str):
        """(url, title) of the first YouTube result for the topic, from the results page (net.py, on the record); (None, '') when there is none."""
        import urllib.parse
        r = net_mod.fetch("https://www.youtube.com/results?search_query=" + urllib.parse.quote_plus(topic + " tutorial"), "finding a video to learn from", 10.0,
                          headers={"Accept-Language": "en"}, limit=3_000_000)
        if not r.ok:
            return None, ""
        m = re.search(r'"videoId":"([A-Za-z0-9_-]{11})".{0,1500}?"title":\{"runs":\[\{"text":"(.*?)"\}', r.text or "", re.S)
        return ("https://www.youtube.com/watch?v=" + m.group(1), m.group(2)) if m else (None, "")

    def _yt_read(self, url: str) -> dict:
        from ..learn import youtube

        def fetch(u, why):
            r = net_mod.fetch(u, why, 10.0, headers={"Accept-Language": "en"}, limit=3_000_000)
            if not r.ok:
                raise OSError(r.status)
            return r.text
        return youtube.learnable(url, fetch)

    def _method_tools(self):
        """The tools a learned method can call (methods.TOOLS), each on the run's shared state; each returns what it did, or None (with state['why']) when it could not."""
        from ..learn import learnweb, skills as _skm
        from ..nlu import pipeline
        st = self._learn_store()
        find = getattr(self, "_yt_search", None) or self._yt_find
        read = getattr(self, "_yt_learnable", None) or self._yt_read

        def t_find(s):
            if s["source"] == "YouTube":
                url, title = find(s["topic"])
                if not url:
                    s["why"] = f"I couldn't find a YouTube video about {s['topic']}"
                    return None
                s["url"], s["title"] = url, re.sub(r"\s+", " ", title).strip()
                return f"I found “{s['title']}”."
            fetch = self._learn_fetch()
            if fetch is None:
                s["why"] = "I can't reach the web right now"
                return None
            s["text"] = fetch(s["topic"]) or ""
            s["title"] = s["topic"]
            if not s["text"]:
                s["why"] = "the search found nothing"
                return None
            return f"I found {s['source']}'s page on it."

        def t_read(s):
            if s.get("text"):
                return ""
            got = read(s["url"]) or {}
            s["text"] = str(got.get("text") or "")
            if len(s["text"].split()) < 30:
                s["why"] = "that video has no transcript I can read"
                return None
            return f"I read its {'captions' if got.get('source') == 'captions' else 'description'} ({len(s['text'].split())} words)."

        def t_summary(s):
            gist = pipeline.summarize(s["text"], 3) or s["text"][:300]
            st.items[s["topic"]] = {"summary": gist[:300], "source": f"{s['source']}: {s.get('title', '')}"[:120], "at": self.clock()}
            st.save()
            s["gist"] = gist
            return f"What I kept: {gist[:240]}"

        def t_notes(s):
            pts = pipeline.summarize(s["text"], 5) or s.get("gist", "")
            ok = False
            try:
                ok = bool(self._skill_hands().note(f"{s.get('title') or s['topic']}: {pts}"))
            except Exception:
                logger.debug("method note failed", exc_info=True)
            return "The key points are in a note." if ok else "I couldn't save the note."

        def t_practice(s):
            steps = learnweb.howto_steps(s["text"])
            if not steps:
                return ""
            try:
                self._skills_obj().teach({"phrase": s["topic"].lower(), "slots": [], "steps": steps}, source="learned")
            except Exception:
                return ""
            if s["topic"] in st.items:
                st.items[s["topic"]]["steps"] = len(steps)
                st.save()
            return (f"It has steps I can carry out: say “{s['topic'].lower()}” -- " + "; ".join(_skm.say_step(x) for x in steps) + ".")

        def t_quiz(s):
            it = st.items.get(s["topic"])
            if it is None:
                return ""
            it["quiz"] = dict(it.get("quiz") or {"right": 0, "wrong": 0}, at=self.clock())
            st.save()
            return "I'll quiz you on it."

        def t_review(s):
            return "It comes back for review a day from now, then further apart each time you get it right."
        return {"find": t_find, "read": t_read, "summary": t_summary, "notes": t_notes, "practice": t_practice, "quiz": t_quiz, "review": t_review}

    def _method_request(self, ev, now: float) -> bool:
        """"Learn how to learn from YouTube": a method learned from advice and turned into ASH's own tools (methods.py); then "learn how to tie a tie from YouTube" runs
        it -- find, read, keep, note, turn steps into a skill, quiz and review -- each step said. "How do you learn from YouTube?" reads the method back."""
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        from ..learn import methods
        text = str(getattr(ev, "text", "") or "").strip()
        mo = self._methods_obj()

        def say(line):
            self._wonder_say(ev, type("R", (), {"say": line, "outcome": "desktop"})())
            self._last_why = {"kind": "asked", "query": text[:80]}
            return True
        m = methods.LEARN_METHOD.match(text)
        if m:
            src = methods.source_of(m.group("src"))
            fetch = self._learn_fetch()
            advice, where = "", ""
            if fetch is not None:
                try:
                    advice = fetch(f"how to learn effectively from {src}") or ""
                    where = "what the web says about learning from " + src
                except Exception:
                    advice = ""
            return say(mo.learn(src, advice, where))
        a = methods.ASK.match(text)
        if a:
            src = a.group("src") or a.group("src2")
            return say(methods.describe(mo.get(src)) if src and mo.get(src) else mo.known())
        u = methods.USE.match(text)
        if not u or not mo.get(u.group("src")):
            return False                                  # no method for that source: the other learning rules take it as before
        topic = re.sub(r"^(?:about|how\s+to)\s+", "", u.group("topic").strip(), flags=re.I)
        src = u.group("src")

        def work():
            return mo.run(src, topic, self._method_tools())
        if not net_mod.online():
            return say(work())
        ack = self.jobs.start("learning " + topic[:40] + " from " + methods.source_of(src), work, lambda out: out,
                              ack=f"Following my method for {methods.source_of(src)} -- I'll tell you each step.")
        return say(ack) if ack else True

    def _langs(self):
        """The languages ASH has learned (langlearn.py): phrasebooks read by rule, then used to answer, quiz and greet."""
        lp = getattr(self, "_langpacks", None)
        if lp is None:
            from ..learn import langlearn, learnweb
            base = getattr(self.cfg, "life_dir", None)

            def fetch(url):
                code, body = learnweb._get(url, 10.0)
                return body if code == 200 else ""
            lp = self._langpacks = langlearn.Packs(os.path.join(base, "languages") if base else None, fetch=getattr(self, "_lang_fetch", None) or fetch, clock=lambda: self.clock())
        return lp

    def _language_request(self, ev, now: float) -> bool:
        """"Learn how to speak Japanese", then "how do you say thank you in Japanese", "quiz me on Japanese", "greet me in Japanese", "what do you know about Japanese grammar",
        "what languages do you know" -- a language learned so it can be USED, read from its phrasebook by rule (langlearn.py). A quiz answer is taken first while a quiz runs."""
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        from ..learn import langlearn as L
        text = str(getattr(ev, "text", "") or "").strip()
        lp = self._langs() if (getattr(self, "_langpacks", None) is not None or re.search(r"\b(?:" + "|".join(L.LANGUAGES) + r"|languages?|english)\b", text, re.I)) else None
        if lp is None:
            return False
        say = None
        if lp.quiz is not None and not any(rx.match(text) for rx in (L.QUIZ, L.LEARN, L.SAY_IN, L.GREET, L.GRAMMAR, L.KNOWN, L.MODE_ON, L.MODE_OFF)):
            say = lp.answer(text, now)
        if say is None:
            if not self._meant_for_ash(ev):
                return False
            m = L.LEARN.match(text) or L.SAY_IN.match(text) or L.QUIZ.match(text) or L.GREET.match(text) or L.GRAMMAR.match(text) or L.MODE_ON.match(text)
            if L.LEARN.match(text):
                say = lp.learn(m.group("lang"))
            elif L.SAY_IN.match(text):
                say = lp.say_in(m.group("lang"), m.group("what"))
            elif L.QUIZ.match(text):
                say = lp.ask(m.group("lang"), now)
            elif L.MODE_ON.match(text):
                mm = L.MODE_ON.match(text)
                say = lp.set_mode(mm.group("lang") or mm.group("lang2"))
            elif L.MODE_OFF.match(text):
                say = lp.set_mode(None)
            elif L.GREET.match(text):
                import datetime as _dt
                say = lp.greet(m.group("lang"), _dt.datetime.fromtimestamp(self.clock()).hour)
            elif L.GRAMMAR.match(text):
                say = lp.grammar(m.group("lang"))
            elif L.KNOWN.match(text):
                say = lp.known()
            else:
                return False
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        self._last_why = {"kind": "asked", "query": text[:80]}
        return True

    def _learn_store(self):
        st = getattr(self, "_learnweb", None)
        if st is None:
            from ..learn import learnweb
            base = getattr(self.cfg, "life_dir", None)
            st = self._learnweb = learnweb.Store(os.path.join(base, "learned.json") if base else None, clock=lambda: self.clock(),
                                                 vault_dir=os.path.join(base, "vault", "lessons") if base else None)
        now = time.monotonic()
        if st.vault is not None and now - getattr(self, "_vault_looked", float("-inf")) >= 2.0:
            self._vault_looked = now                      # a call from inside the sync does not start another
            try:
                try:
                    dropped = st.sync()
                finally:
                    self._vault_looked = time.monotonic()     # 31 Dec: counted from the start, a sync longer than 2 s was run again by every rule that asked in the same turn
                sk = self._skills_obj() if dropped else None
                for name in dropped:                  # the skill the lesson taught goes with it
                    if sk is not None and (sk.skills.get(name) or {}).get("source") == "learned":
                        sk.forget(name)
            except Exception:
                logging.getLogger("ash.vault").exception("could not sync the notes")
        return st

    def _learn_history(self, concept: str):
        """What the user's own record says about a concept: their notes and episodes that mention every word of it."""
        words = [w for w in re.findall(r"[a-z0-9+#]{3,}", concept.lower()) if w not in ("how", "the", "and", "make", "use")] or re.findall(r"[a-z0-9+#]+", concept.lower())
        if not words:
            return []
        out = []
        for n in (getattr(self.notes, "items", None) or []) if self.notes is not None else []:
            said = str(getattr(n, "said", ""))
            if all(w in said.lower() for w in words):
                out.append(said)
        store = getattr(getattr(self.ash, "episodic_memory", None), "store", None)
        try:
            for ep in (store.all() if store is not None else []):
                sm = str(getattr(ep, "summary", ""))
                # What the user DID (the activity records: "spent 40 minutes in ..."). Not what they typed to ASH, a request, a pasted CV, or ASH's own answers: 29 Nov, a lesson "Linux" held the user's CV.
                if ("spent" in sm and not sm.startswith(("ASH:", "Immortal:", "User:", "Khalid:")) and len(sm) <= 240 and all(w in sm.lower() for w in words)
                        and not re.match(r"^\W*(?:A\.?S\.?H|ASH)\b", sm, re.I) and " asked at " not in sm and not sm.rstrip().endswith("?")):      # never ASH's own question as something the person did (5 Dec 15:24)
                    out.append(sm)
        except Exception:
            pass
        return out[:3]

    def _learn_fetch(self):
        """The real search; tests replace this. None when the network is not wanted (privacy on)."""
        from ..learn import learnweb
        return None if self.privacy.paused else learnweb.web_fetch

    def _learn_undo_push(self, names) -> None:
        """What a lesson just kept can be undone ("undo that")."""
        from ..memory import kept
        try:
            st, sk = self._learn_store(), self._skills_obj()
            keep = [n for n in names if n in st.items]

            def undo():
                kept.forget([kept.Cand("lesson", n) for n in keep if n in st.items], st, sk)
            self.undo.push("learning " + ", ".join(keep[:3]), undo, self.clock())
        except Exception:
            logger.debug("could not note the lesson for undo", exc_info=True)
        try:
            from ..memory import mindlink
            mindlink.relink(self)                         # M7: what was just learned is joined to the other subjects it mentions (graph.db)
        except Exception:
            logger.debug("could not link the lesson", exc_info=True)

    def _save_last_answer(self, asked: str, now: float) -> str:
        """"Save that" with no lesson waiting: ASH's last answer is kept, under the question it answered."""
        answer = " ".join(str(getattr(self, "_last_out", "") or "").split())
        ctx = getattr(self, "context", None)
        earlier = [t for when, t in list(getattr(ctx, "user", ())) if t.strip() != asked and now - when <= 600.0]
        if len(answer.split()) < 4 or not earlier:
            return "There's nothing to save yet."
        name = " ".join(earlier[-1].lower().strip(" ?.!").split())[:80]
        st = self._learn_store()
        st.items[name] = {"summary": answer[:800], "source": "my answer, saved when you asked", "at": now}
        st.save()
        return f"Saved, under \u201c{name}\u201d."

    def _kept_request(self, ev, now: float) -> bool:
        """What ASH has learned, asked about or forgotten by MEANING (intents.py: the encoder says what the line is; the words only say what it is about).
        'forget linux pipes', 'nope forget that', 'delete the lesson about pipes' / 'how do pipes chain commands', 'what are pipes' -- from the lessons, never a Netflix advertisement."""
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")) or not self._meant_for_ash(ev):
            return False
        from ..nlu import intents, yesno
        from ..memory import kept
        from ..learn import learnweb
        text = str(getattr(ev, "text", "") or "").strip()
        if not text or self._taste_asked(text):
            return False                                          # "what's my favorite color": what they said about themselves, not a lesson of that name (26 Dec: the web's page on favourite colours)

        def say(line: str) -> bool:
            self._wonder_say(ev, type("R", (), {"say": line, "outcome": "desktop"})())
            return True
        st, sk = self._learn_store(), self._skills_obj()
        pend = getattr(self, "_forget_pending", None)
        if pend is not None and now - pend[1] > 60.0:
            self._forget_pending = pend = None                    # a "Forget them?" nobody answered is not a question four minutes later (2 Dec 13:30 -> 13:34)
        if pend is not None and (yesno.is_yes(text) or yesno.is_no(text) or yesno.is_keep(text)):
            self._forget_pending = None
            if yesno.is_no(text) or yesno.is_keep(text):
                return say("Okay, I'll leave them.")
            return say(self._forget_kept(pend[0], now))
        pl1 = getattr(self, "_learn_pending", None)
        if re.match(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:please\s+)?(?:save|keep)\s+(?:that|this|it)(?:\s+(?:answer|lesson))?(?:\s+please)?\W*$", text, re.I) \
                and not (pl1 and now - pl1[1] <= 180.0):
            return say(self._save_last_answer(text, now))
        if yesno.is_keep(text):                                   # KEEP is never FORGET: 'keep what you learned' mentions what was learned and was read as a request to forget it
            pl0 = getattr(self, "_learn_pending", None)
            if pl0 and now - pl0[1] <= 180.0:
                self._learn_pending = None
                return say("Good, I'll keep " + ", ".join(list(pl0[0])[:3]) + ".")
            return say("I keep what I've learned unless you tell me to forget it.")
        embed = getattr(self.cfg, "chooser_embed", None)
        ch = self.chooser("intents", intents.seeds(), accept=0.6, margin=0.04)
        v = ch.classify(text) if ch is not None else None
        if v is not None and v.label is None and intents.has_memory_verb(text):
            v2 = ch.classify(intents.frame(text))                # what is forgotten says nothing about whether it is a request to forget: read the frame alone
            if v2.label == "forget":
                v = v2
        if v is not None and v.label == "forget":
            sub = intents.subject(text)
            if sub:
                cands = kept.candidates(sub, st, sk)
                if not cands:
                    from ..memory.forget import wants_forget
                    if wants_forget(text) is None and intents.has_memory_verb(text) and not re.search(r"\b(?:voice|face|rule)\b", sub):
                        return say(self._forget_memory(sub, now))      # said in words the old forgetting rule does not read (a long subject, "scrap that ..."): the memory's turn, said honestly, not the model's
                    return False                              # not a lesson or a skill of that name: the other forgetting rules (people, notes, rules, faces) go on as before
                if len(cands) > 1:
                    self._forget_pending = (cands, now)
                    return say("I have " + str(len(cands)) + " about that: " + "; ".join(kept.describe(c) for c in cands[:4]) + ". Forget all of them?")
                return say(self._forget_kept(cands, now))
            last = getattr(self, "_last_lesson", None)
            pl = getattr(self, "_learn_pending", None)
            names = []
            if last and now - last[1] <= 180.0 and last[0] in st.items:
                names = [last[0]]
            if pl and now - pl[1] <= 180.0 and (not last or pl[1] >= last[1] or not names):
                names = [n for n in pl[0] if n in st.items] or names
            if names:
                return say(self._forget_kept([kept.Cand("lesson", n, str(st.items[n].get("source", ""))) for n in names], now))
            return False                                      # nothing to forget here ("forget that" with no lesson near it): the undo stack and the rest take it
        if v is not None and v.label == "tidy":
            if not st.items:
                return say("I haven't learned anything yet, so there's nothing to tidy.")
            bad = learnweb.audit(st, embed)
            if not bad:
                return say("Everything I've learned looks like what it says.")
            cands = [kept.Cand("lesson", n, str(st.items[n].get("source", ""))) for n in bad if n in st.items]
            self._forget_pending = (cands, now)
            return say("These don't look like what they say: " + "; ".join(kept.describe(c) for c in cands[:5]) + ". Forget them?")
        if v is not None and v.label in ("compare", "status"):
            return False                                      # a comparison with ASH's own features, or "what have you learned": learnweb's own rules answer those
        from ..memory import knowabout as _knowabout
        if st.items and embed is not None and intents.question_like(text) and not _knowabout.topic_of(text):
            hit = learnweb.find_semantic(self._sound_lessons(), text, embed, floor=0.55)
            if hit is not None:
                self._last_lesson = (hit[0], now)
                return say(self._lesson_say(hit, text, how=bool(re.match(r"^\W*(?:(?:so|and|ok(?:ay)?)[,\s]+)*(?:how|what\s+(?:are|were)\s+the\s+steps|walk\s+me)", text, re.I))))
        return False

    def _lesson_say(self, hit, text: str, how: bool = False) -> str:
        """A lesson, answered from its relevant part: when the whole text of what was read or watched is kept (passages), the one sentence that answers the question and where it was
        (8 Dec: "what did you learn from the video" gave the first 300 characters, whatever was asked)."""
        from ..learn import learnweb
        self._learn_store().used(hit[0])
        base = learnweb.answer_topic(*hit, how=how)
        try:
            from ..learn import passages as _ps
            found = self._passages().search(text, k=1)
            if found and found[0]["covers"] >= 0.5:
                want = {_ps._stem(w) for w in _ps.content_words(text)}
                sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", found[0]["text"]) if len(s.strip()) > 20]
                best = max(sents, key=lambda s: sum(1 for w in want if w in s.lower()), default="")
                if best and sum(1 for w in want if w in best.lower()) >= max(1, len(want) // 2):
                    where = f"minute {found[0]['page']}" if "video" in str(hit[1].get("source", "")).lower() or str(found[0]["doc"]).lower() == str(hit[0]).split(" @")[0].lower() else f"page {found[0]['page']}"
                    return f"{best[:300]} (from {found[0]['doc']}, {where})"
        except Exception:
            logger.debug("lesson passages failed", exc_info=True)
        return base

    def _sound_lessons(self):
        """The lessons that may be given as answers (learnweb.sound): what an old learner kept that is not about its name -- an advertisement, an album -- is never said."""
        from ..learn import learnweb
        st = self._learn_store()
        embed = getattr(self.cfg, "chooser_embed", None)
        cache = self.__dict__.setdefault("_sound_cache", {})
        ok = {}
        for k, v in st.items.items():
            key = (k, str(v.get("summary", "")), str(v.get("source", "")))
            if key not in cache:
                cache[key] = learnweb.sound(k, v, embed)
            if cache[key]:
                ok[k] = v
        return type("SoundLessons", (), {"items": ok, "queue": []})()

    def _forget_kept(self, cands, now: float) -> str:
        from ..memory import kept
        st, sk = self._learn_store(), self._skills_obj()
        docs = [str(st.items[c.name].get("doc")) for c in cands if c.name in st.items and st.items[c.name].get("doc")]
        gone, undo = kept.forget(cands, st, sk)
        if not gone:
            return "I don't have that any more."
        for d in docs:
            try:
                self._passages().forget(d)                         # the passages of a forgotten document go with it
            except Exception:
                logger.debug("could not forget the passages", exc_info=True)
        self.undo.push("forgetting " + ", ".join(c.name for c in cands[:2]), undo, now)
        pl = getattr(self, "_learn_pending", None)
        if pl and any(c.name in pl[0] for c in cands):
            self._learn_pending = None
        self._last_lesson = None
        return "Forgot " + ", ".join(gone) + ". Say “undo” to bring it back."

    def _learn_request(self, ev, now: float) -> bool:
        """'Learn how to make a thumbnail in Photoshop' (learnweb.py): the problem broken into concepts; each checked against what the user has done, else googled (or queued with no
        connection); each saved, with a skill; then 'is that right?' -- a no forgets what was just saved. 'What are you learning', 'how do you learn from google'."""
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        from ..learn import learnweb
        from ..nlu import yesno
        text = str(getattr(ev, "text", "") or "").strip()
        from ..agenda import delegate
        if delegate.wants_goal(text):
            return False                                         # "look into X and tell me tomorrow" is a goal handed over (jarvis.py), not a lesson now

        def say(line: str) -> bool:
            self._wonder_say(ev, type("R", (), {"say": line, "outcome": "desktop"})())
            return True
        st = self._learn_store()
        pend = getattr(self, "_learn_pending", None)
        from ..learn import lessons
        more = getattr(self, "_learn_more", None)
        if more is not None and now - more[1] <= 180.0 and lessons.asks_more(text) and self._meant_for_ash(ev):
            self._learn_more = None
            return say(more[0])
        teach = lessons.teach_topic(text)
        if teach and self._meant_for_ash(ev) and not getattr(ev, "meta", {}).get("taught"):
            self._teach_topic = (teach, now)
            from src.senses.base import SensorEvent
            self.submit(SensorEvent(source=ev.source, modality=ev.modality, text="learn about " + teach, addressed=True, salience=0.9, urgency=0.6, meta=dict(getattr(ev, "meta", None) or {}, taught=True)))
            return say(f"Okay, I'll learn {teach} and then teach it to you -- first question when it's a good moment.")
        if pend is not None and (yesno.is_yes(text) or yesno.is_no(text) or yesno.is_keep(text)):
            self._learn_pending = None
            if now - pend[1] <= 180.0:
                if yesno.is_no(text):
                    n = learnweb.forget(st, pend[0])
                    for c in pend[0]:
                        try:
                            self._skills_obj().forget(c)
                        except Exception:
                            pass
                    return say(f"Okay -- forgot {n} of them. Tell me what's wrong and I'll try again.")
                return say("Good, I'll keep them.")
        if not self._meant_for_ash(ev):
            return False
        if learnweb.asks_method(text):
            return say("Here's how I learn something new: " + "; ".join(f"{i}) {s}" for i, s in enumerate(learnweb.METHOD, 1)) + ".")
        ft = learnweb.forget_topic(text)
        if ft:
            names = learnweb.match_items(st, ft)
            if not names:
                return say(f"I haven't learned anything about {ft}" + (f" -- what I hold is: {', '.join(sorted(st.items)[:5])}." if st.items else "."))
            n = learnweb.forget(st, names)
            for c in names:
                try:
                    self._skills_obj().forget(c)
                except Exception:
                    pass
            return say(f"Forgot what I learned about {', '.join(names)}." if n else f"I couldn't drop {ft}.")
        if learnweb.asks_status(text, active=bool(st.items or st.queue)):
            if re.search(r"\b(?:today|this\s+(?:morning|afternoon)|so\s+far\s+today)\b", text, re.I):
                import datetime as _dtm
                return say(st.status(since=_dtm.datetime.fromtimestamp(now).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()))
            return say(st.status())
        topic = learnweb.topic_of(text)
        if topic:
            hit = learnweb.find_learned(self._sound_lessons(), topic)
            if hit is not None:
                self._last_lesson = (hit[0], now)
                st.used(hit[0])
                return say(learnweb.answer_topic(*hit))                # "how to use linux pipes" when linux pipes was learned: from what was kept, no model
        cmp_ = learnweb.parse_compare(text)
        if cmp_ is not None and st.items:
            from ..selfaware import capabilities
            from ..learn import compare
            what, with_ = cmp_
            hit = learnweb.find_learned(st, what) if what else None
            name = hit[0] if hit else list(st.items)[-1]
            summary = str((hit[1] if hit else st.items[name]).get("summary", ""))
            mine = capabilities.closest(with_) if with_ else None
            if mine is None:
                mine = capabilities.closest(name + " " + summary)
            if mine is None:
                return say(f"Nothing I do is close to {name} yet -- it's new to me. Tell me how you'd use it and I'll keep that.")
            return say(compare.compare(name, summary, mine.name, mine.says, getattr(self.cfg, "chooser_embed", None)))
        if learnweb.asks_test(text) and st.items:
            return say(learnweb.test_say(st))
        last = getattr(self, "_learn_last", None)
        if learnweb.asks_why(text) and last is not None and now - last[1] <= 180.0:
            why = learnweb.why_say(last[0])
            if why:
                return say(why)
        from ..learn import learnfolder
        spec = learnfolder.parse(text)
        if spec is not None:
            # "Learn from my documents folder": read, never changed; offline; one concept per file (learnfolder.py)
            path = learnfolder.resolve(spec, os.path.expanduser("~"))
            if not path:
                return say(f"I couldn't find a folder or file called {spec}.")
            from ..nlu import pipeline as _pl
            from ..devices.filesearch import _read_text

            from ..learn import bookreader

            def work_folder():
                # Files that are step-by-step algorithms become skills ASH can run (algorithms.py) -- each fully understood or reported by its line; the rest are read as documents.
                from ..learn import algorithms
                reader = getattr(self, "_folder_reader", _read_text)
                algos = algorithms.scan(path, reader)
                got_a = algorithms.learn(algos, lambda l: self._skills_obj().teach(l, source="learned from " + os.path.basename(path.rstrip("\\/")) ))
                files = {os.path.normcase(os.path.abspath(a["file"])) for a in algos}
                out = learnfolder.learn(path, st, (lambda p2, *a: "" if os.path.normcase(os.path.abspath(p2)) in files else reader(p2, *a)), _pl.summarize, passages=self._passages(),
                                         pager=(lambda p2, _pg=getattr(self, "_folder_pager", bookreader.read_pages): {"pieces": []} if os.path.normcase(os.path.abspath(p2)) in files else _pg(p2)))
                out["algorithms"] = got_a
                return out

            def done_folder(out):
                ga = out.get("algorithms") or {}
                if ga.get("learned") or ga.get("unclear") or ga.get("refused"):
                    from ..learn import algorithms
                    line = algorithms.say(ga, os.path.basename(path.rstrip("\\/")) or path)
                    if out["learned"]:
                        line += " " + learnfolder.say(out)
                        self._learn_pending = (list(out["learned"]), self.clock())
                        self._learn_undo_push(list(out["learned"]))
                    return line
                if out["learned"]:
                    self._learn_pending = (list(out["learned"]), self.clock())
                    self._learn_undo_push(list(out["learned"]))
                    try:
                        from ..memory import mindlink
                        mindlink.link_documents(self.graph, self._passages(), out.get("docs", []))      # the documents' own terms become concepts in the graph
                    except Exception:
                        logger.debug("could not link the documents", exc_info=True)
                return learnfolder.say(out)
            ack = self.jobs.start("reading " + spec[:30], work_folder, done_folder, ack="Reading it -- I'll tell you what I kept.")
            return say(ack) if ack else True
        problem = learnweb.parse(text)
        if problem is None:
            return False
        from ..learn import learnlink
        url = learnlink.url_in(text)
        if url:
            # A link handed over is READ (its title and description), not googled as a phrase (29 Nov: a YouTube link got "I couldn't find a thing to learn in that").
            if self._learn_fetch() is None:
                return say("Privacy is on, so I won't open pages right now.")
            getter = getattr(self, "_link_get", None) or learnweb._get

            def work_link():
                def _ocr(img):
                    from src.senses.screenread import ScreenReader
                    rd = self.__dict__.get("_video_reader") or self.__dict__.setdefault("_video_reader", ScreenReader())
                    return rd.read_text(img) or ""

                def _ok():
                    g = self.governor
                    return not (g is not None and g.squeezed) and float(self._memory_percent()) < 88.0
                _lk = self._tem_link()
                return learnlink.learn(url, st, getter, ocr=_ocr, resource_ok=_ok, sequence=_lk.sequence if _lk is not None else None,
                                       document=lambda _t, _u, _p: self._passages().add_document(_t, _u, _p, note="video"))

            def done_link(out):
                if out.get("learned"):
                    self._learn_pending = (list(out["learned"]), self.clock())
                    self._learn_undo_push(list(out["learned"]))
                return learnlink.say(out)
            ack = self.jobs.start("reading a page", work_link, done_link, ack="Reading it -- I'll tell you what I kept.")
            return say(ack) if ack else True
        problem, want_ideas = lessons.strip_ideas(problem)      # "learn how to use FPGAs and list me ideas for projects": learn, then a list
        problem, tell = learnweb.split_tell(problem)           # "learn about logic gates and tell me what you learned": learn it, then say it
        fetch = self._learn_fetch()

        def work():
            return learnweb.learn(problem, st, fetch, self._learn_history, teach=lambda l: self._skills_obj().teach(l, source="learned"), embed=getattr(self.cfg, "chooser_embed", None))

        def done(out):
            self._learn_last = (out, self.clock())              # "why?" afterwards is answered from this
            if out["saved"]:
                if not tell:
                    self._learn_pending = (list(out["saved"]), self.clock())
                self._learn_undo_push(list(out["saved"]))
            self.stats["learned_from_web"] = self.stats.get("learned_from_web", 0) + len(out["from_web"])
            said = learnweb.say(out, tell=tell)
            if out.get("shortcuts"):
                said += f" Each is now something I can do: say “copy”, “select all” or “take a screenshot” and I press the keys; “how do I undo?” tells you."
            for c in out["saved"]:                              # a how-to it can carry out became a skill: said, with the steps, so the person knows it can be used
                sk = (getattr(self._skills_obj(), "skills", {}) or {}).get(c)
                if (st.items.get(c) or {}).get("steps") and sk:
                    from ..learn import skills as _skm
                    said += (f" I can do it now -- say “{c}”. The steps: " + "; ".join(_skm.say_step(x) for x in sk["steps"])
                             + ". The first time, I'll read them back and wait for your yes.")
            gs = out.get("gists") or {}
            rests = [lessons.three(s)[1] for c, (s, src) in gs.items()]
            if any(rests) and not tell:
                self._learn_more = (" ".join(r for r in rests if r)[:900], self.clock())
            if want_ideas and gs:
                if getattr(self, "maker", None) is None:
                    from ..learn import maker as _mk
                    _b = getattr(self.cfg, "corpus_path", None)
                    self.maker = _mk.Maker(os.path.join(os.path.dirname(_b), "maker.json") if _b else None)
                said += " " + lessons.ideas(" ".join(s for c, (s, src) in gs.items()) + " " + problem, self.maker)
            tp = getattr(self, "_teach_topic", None)
            if tp is not None and out["saved"]:
                self._teach_topic = None
                self._teach_due = (list(out["saved"]), self.clock())
                for k in out["saved"]:
                    if k in st.items:
                        st.items[k]["quiz"] = dict(st.items[k].get("quiz") or {"right": 0, "wrong": 0}, at=self.clock())      # spaced review (study.due) counts from now
                st.save()
            return said
        # Offline or private (no fetch) is instant; going to the web takes seconds, so it runs beside the loop (28 Nov: ASH heard nothing while it looked).
        if fetch is None or not net_mod.online():
            return say(done(work()))
        ack = self.jobs.start("learning " + problem[:40], work, done, ack="Looking that up -- I'll tell you what I find.")
        return say(ack) if ack else True

    def _proposals_request(self, ev, now: float) -> bool:
        """'What have you not understood' -- the lines the model had to answer that are nearest a feature, offered one at a time (proposals.py); a yes teaches the wording, a no is kept. Nothing is run."""
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        from ..learn import proposals
        from ..nlu import yesno, meaning
        text = str(getattr(ev, "text", "") or "").strip()

        def say(line: str) -> bool:
            self._wonder_say(ev, type("R", (), {"say": line, "outcome": "desktop"})())
            return True
        pend = getattr(self, "_proposal_pending", None)
        if pend is not None and (yesno.is_yes(text) or yesno.is_no(text)):
            self._proposal_pending = None
            if now - pend[2] > 300.0:
                return False
            if yesno.is_no(text):
                self._declined().add(pend[0])
                return say("Okay, I won't ask about that one again.")
            self._teach_meaning(pend[0], pend[1])
            self.corpus.expect(pend[0], pend[1])
            self.stats["proposal_taught"] = self.stats.get("proposal_taught", 0) + 1
            return say(f"Learned: “{pend[0][:60]}” is now understood without the model.")
        if not self._meant_for_ash(ev) or not proposals.asks(text):
            return False
        cs = proposals.candidates(self.corpus.rows(), self._nearest_feature, self._declined())
        if not cs:
            return say("Nothing I had to ask the model lately looks like something I should already understand.")
        c = cs[0]
        phrase = meaning.BUILD[c["label"]](c["text"]) if c["label"] in meaning.BUILD else None
        phrase = phrase or c["label"].replace("_", " ")
        self._proposal_pending = (c["text"], c["label"], now)
        return say(proposals.question(c, phrase) + (f" ({len(cs) - 1} more after this.)" if len(cs) > 1 else ""))

    def _learned_request(self, ev, now: float) -> bool:
        """'Show me everything you've learned' -- the numbered list (learned.py); while it is on screen (10 minutes), 'forget number 2' and 'change number 1 to ...' act on it."""
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")) or not self._meant_for_ash(ev):
            return False
        from ..learn import learned
        from ..memory import kept
        text = str(getattr(ev, "text", "") or "").strip()

        def say(line: str) -> bool:
            self._wonder_say(ev, type("R", (), {"say": line, "outcome": "desktop"})())
            return True
        st, sk = self._learn_store(), self._skills_obj()
        cur = getattr(self, "_learned_shown", None)
        if cur is not None and now - cur[1] <= 600.0:
            what, rs, new = learned.pick(text, cur[0])
            if what == "miss":
                return say("There's no such number on the list. Say \u201cshow me what you've learned\u201d to see it again.")
            if what == "forget":
                r = rs[0]
                gone, undo = kept.forget([kept.Cand(r["kind"], r["name"], r["source"])], st, sk)
                if not gone:
                    return say("I don't have that any more.")
                self.undo.push("forgetting " + r["name"], undo, now)
                self._learned_shown = (learned.rows(st, sk, now), now)
                return say("Forgot " + gone[0] + ". Say \u201cundo\u201d to bring it back.")
            if what == "edit":
                r = rs[0]
                if r["kind"] != "lesson" or r["name"] not in st.items:
                    return say("I can only change what I learned, not a skill.")
                old = dict(st.items[r["name"]])
                st.items[r["name"]] = dict(old, summary=new, source="you", at=now)
                st.save()
                self.undo.push("changing " + r["name"], lambda: (st.items.__setitem__(r["name"], old), st.save()), now)
                self._learned_shown = (learned.rows(st, sk, now), now)
                return say(f"Changed {r['name']} to what you said, and marked you as the source.")
        if re.match(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:forget|reset|clear)\s+(?:how\s+(?:i|you)\s+(?:word|phrase)\s+things|the\s+way\s+you\s+word\s+things|your\s+phrasing)\W*$", text, re.I):
            n = self.phrasebook.forget()
            return say("Back to my plain wording." if n else "I hadn't learned any wording yet.")
        from ..learn import learnweb as _lw
        if _lw.asks_status(text):
            return False                                   # "what did you learn" is learnweb's own short answer
        from ..nlu import intents as _it
        _ch = self.chooser("intents", _it.seeds(), accept=0.6, margin=0.04)
        _v = _ch.classify(text) if _ch is not None else None
        if _v is not None and _v.label in ("tidy", "forget", "compare"):
            return False                                   # "clean up what you learned", "forget linux pipes": the kept-lessons handler's, not a request for the list
        if re.sub(r"^(?:(?:hey\s+)?ash[,\s]+)?(?:please\s+)?|[^\w ]+$", "", text.lower()).strip() in (getattr(sk, "skills", None) or {}):
            return False                                   # 8 Dec: "select all" (a learned shortcut) was taken for "list all you learned"
        route = self._meaning_route(text) if len(text.split()) <= 12 else None
        if not (route is not None and route.sure and route.label == "learned_list") and not learned.asks(text):
            return False
        rs = learned.rows(st, sk, now)
        self._learned_shown = (rs, now)
        ph = self.phrasebook.rows()
        extra = ""
        if ph:
            extra = "\nHow I've learned to word things: " + "; ".join(f"“{r['phrase']}” when you sound {r['tone']} (for “{r['situation']}”, {r['n']} times)" for r in ph) + ". Say “forget how I word things” to reset."
        return say(learned.listing(rs) + extra)

    _QUESTIONISH = re.compile(r"^\W*(?:what|who|when|where|why|how|which|open|close|play|set|remind|show|tell|list|search|find|is|are|do|does|can|could|will|would|give|explain|describe|compare|learn|teach|switch|click|press|go|stop|nevermind)\b|\?\s*$", re.I)

    def _study_request(self, ev, now: float) -> bool:
        """'Quiz me' -- one fill-in-the-blank from what ASH has learned at a time, judged by the blanked word or by meaning; 'show my glossary' -- every learned term with its one-line meaning (study.py).
        While a question is open (3 minutes) the next line is the answer, unless it is plainly something else."""
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")) or not self._meant_for_ash(ev):
            return False
        from ..learn import study
        text = str(getattr(ev, "text", "") or "").strip()
        if not text:
            return False

        def say(line: str) -> bool:
            self._wonder_say(ev, type("R", (), {"say": line, "outcome": "desktop"})())
            return True
        st = self._learn_store()
        pend = getattr(self, "_study_quiz", None)

        def ask(only_due: bool = False) -> bool:
            for _ in range(6):
                name = study.pick(st, now, only_due)
                q = study.make_question(name, str(st.items[name].get("summary", ""))) if name else None
                if q is not None:
                    self._study_quiz = {"q": q, "at": now}
                    return say(q["text"])
                if name:
                    st.items[name]["quiz"] = dict(st.items[name].get("quiz") or {"right": 0, "wrong": 0}, at=now)       # nothing to blank in it: not picked again right away
                else:
                    break
            self._study_quiz = None
            if only_due:
                return say("Nothing is due for review right now.")
            return say("I haven't learned enough yet to quiz you. Try “learn how a stack works” first.")
        if pend is not None and now - pend["at"] <= 180.0:
            if study.ends(text):
                self._study_quiz = None
                return say("Okay, that's the quiz. " + study.score(st).capitalize() + ".")
            verdict = study.judge(pend["q"], text, getattr(self.cfg, "chooser_embed", None))
            if verdict == "wrong" and self._QUESTIONISH.search(text):
                self._study_quiz = None                        # a question or an order, not an answer: the quiz is dropped and the line goes on
                return False
            study.record(st, pend["q"]["name"], verdict, now)
            self._last_why = {"kind": "asked", "query": "a quiz question"}
            if verdict == "right":
                self._study_quiz = None
                return say("Right: " + pend["q"]["answer"] + " Say “quiz me” for another.")
            self._study_quiz = None
            return say(("Here it is: " if verdict == "skip" else "Not quite -- ") + pend["q"]["answer"] + " Say “quiz me” for another.")
        route = self._meaning_route(text) if len(text.split()) <= 14 else None
        if (route is not None and route.sure and route.label == "review") or re.match(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:what(?:'s|\s+is)\s+due\s+for\s+review|review\s+(?:what(?:'s|\s+is)\s+due|my\s+lessons))\W*$", text, re.I):
            dues = study.due(st, now)
            if not dues:
                return say("Nothing is due for review right now. Each lesson comes back a day, three days, a week, two weeks and a month after you got it right.")
            if re.search(r"\b(?:what|which)\b", text, re.I) and not re.search(r"review\s+(?:what|my)", text, re.I):
                return say(f"{len(dues)} due for review: " + ", ".join(dues[:6]) + ". Say “review what's due” to go through them.")
            return ask(True)
        pt = study.prereq_topic(text)
        if pt is not None and ((route is not None and route.sure and route.label == "prereq") or re.match(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?what\s+should\s+i\s+learn\s+before\b", text, re.I)):
            from ..learn import learnweb as _lw2
            self._last_why = {"kind": "memory"}
            return say(study.reading_order(st, pt, _lw2.find_learned))
        dt = study.diff_terms(text)
        if dt is not None:
            from ..learn import learnweb
            if re.search(r"\b(?:your|you|my|me|our)\b", dt[0] + " " + dt[1], re.I):
                return False                               # "compare linux pipes with your pipes": a comparison with ASH's own features, learnweb's
            both = learnweb.find_learned(st, dt[0]) is not None and learnweb.find_learned(st, dt[1]) is not None
            if both or (route is not None and route.sure and route.label == "concept_diff"):
                self._last_why = {"kind": "memory"}
                return say(study.compare(st, dt[0], dt[1], learnweb.find_learned))
        if re.search(r"\b(?:on|about)\s+(?!(?:what|everything|all|things|stuff|the\s+(?:things|lessons|terms|stuff)|my\s+(?:lessons|studies|notes)|it|that)\b)\w", text, re.I) and (route is not None and route.label == "quiz" or re.match(r"^\W*quiz\s+me\b", text, re.I)):
            # 8 Dec: "learn about entropy", then "quiz me on entropy" answered "I couldn't find enough in your notes" -- a topic ASH learned is quizzed from the lesson
            _tm = re.search(r"\b(?:on|about)\s+(?P<t>.+?)\W*$", text, re.I)
            from ..learn import learnweb as _lwq
            _nm = _lwq.find_learned(st, _tm.group("t")) if _tm else None
            _nm = _nm[0] if isinstance(_nm, tuple) else _nm
            if _nm and _nm in st.items:
                q = study.make_question(_nm, str(st.items[_nm].get("summary", "")))
                if q is not None:
                    self._study_quiz = {"q": q, "at": now}
                    return say(q["text"])
            return False                                  # "quiz me on NoSQL": the notes quiz (pocket.py) has a topic; this one asks from everything learned
        if route is not None and route.sure and route.label == "quiz" or re.match(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?quiz\s+me\W*$", text, re.I):
            return ask()
        if route is not None and route.sure and route.label == "glossary" or re.match(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:show|open|read)\s+(?:me\s+)?(?:my|the)\s+glossary\W*$", text, re.I):
            return say(study.glossary(st))
        return False

    def _pipeline_ctx(self):
        """What a pipe's stages reach for real (tests replace this with a fake): the file index, the desktop opener, the notes, the clipboard."""
        from ..nlu import pipeline
        me = self

        class Real(pipeline.Ctx):
            def find_files(self, q):
                fs = me.filesearch
                return [h.entry.path for h in fs.search(q, me.clock())] if fs is not None else []

            def read_file(self, path):
                from ..devices.filesearch import _read_text
                return _read_text(path, 20000)

            def search_open(self, q):
                from urllib.parse import quote_plus
                ex = getattr(me.desktop, "ex", None) if me.desktop is not None else None
                return bool(ex is not None and ex.open("https://www.google.com/search?q=" + quote_plus(q)))

            def read_page(self):
                bt = me.periphery.sensors.get("browser_tabs") if getattr(me, "periphery", None) is not None else None
                lk = getattr(me, "_video_link", None)
                try:
                    if lk and me.clock() - float(lk[1]) < 60.0 and "youtu" not in lk[0]:
                        return pipeline.front_page_text({"url": lk[0]}, getattr(me, "_page_fetch", pipeline.fetch_page))      # the link given in the line
                    return pipeline.front_page_text({"url": getattr(bt, "front_url", "")} if bt is not None else None, getattr(me, "_page_fetch", pipeline.fetch_page))
                except Exception:
                    return ""

            def lesson(self, q):
                try:
                    from ..learn import learnweb, passages as _p
                    st = me._learn_store()
                    ws = [w for w in _p.content_words(q)]
                    parts = [f"{k}: {v.get('summary', '')}" for k, v in st.items.items() if learnweb.listable(k, v) and (not ws or any(w in (k + " " + str(v.get("summary", ""))).lower() for w in ws))]
                    parts += [r["text"] for r in me._passages().search(q, k=3) if r["covers"] >= 0.5]
                    return " ".join(parts)[:4000]
                except Exception:
                    return ""

            def memory(self, q):
                nt = me.notes
                return " ".join(n.said for n in (getattr(nt, "items", None) or []) if q.lower() in n.said.lower()) if nt is not None else ""

            maker = property(lambda s: me.maker)             # the maker profile for the "list ideas" stage

            def note(self, text):
                if me.notes is None:
                    return False
                me.notes.keep_note(text[:600])
                return True

            def remember(self, name, text):
                return self.note(f"{name}: {text}")

            def copy(self, text):
                cb = me.clipboard
                return bool(cb is not None and cb.copy(text))

            def _front_url(self):
                return me._front_url()                    # the tabs extension's address, else the address bar's (control.address_bar)

            def read_screen(self):
                """The text of the window in front, by the screen reader that already answers "what do you see" -- nothing from a private or blocked window."""
                sc = me.periphery.sensors.get("screenshot") if getattr(me, "periphery", None) is not None else None
                if sc is None or not hasattr(sc, "look_now"):
                    return ""
                try:
                    v = sc.look_now()
                except Exception:
                    return ""
                if not v.get("ok", True) or v.get("withheld") or not v.get("reader", True):
                    return ""
                return " ".join(str(v.get("text") or "").split())[:6000]

            def clipboard(self):
                cb = me.clipboard
                if cb is None:
                    return ""
                text, problem = cb.for_model()
                return "" if problem else text

            def read_video(self):
                """The words of the video in front -- its captions when YouTube gives them, else its title, description and tags (youtube.py) -- online only, through net.py."""
                from ..learn import youtube, videofetch
                url = self._front_url()
                lk = getattr(me, "_video_link", None)
                if lk and me.clock() - float(lk[1]) < 900.0 and youtube.is_video(lk[0]) and not (url and youtube.is_video(url) and lk[1] < me.clock() - 60.0):
                    url = lk[0]                                      # the link given in the line, or the last video link mentioned (7 Dec 21:52: ASH's own console was in front)
                elif not (url and youtube.is_video(url)) and lk and me.clock() - float(lk[1]) < 900.0:
                    url = lk[0]
                got = {}
                if url and youtube.is_video(url) and net_mod.online():
                    me._video_link = (url, me.clock())
                    def fetch(u, why):
                        r = net_mod.fetch(u, why, 10.0, headers={"Accept-Language": "en"}, limit=3_000_000)
                        if not r.ok:
                            raise OSError(r.status)
                        return r.text
                    got = youtube.learnable(url, fetch)
                    me._last_video = got
                    if got.get("source") != "captions":
                        # YouTube withholds captions from plain requests now (7 Dec: an empty file for every track). With yt-dlp installed the sound is fetched and
                        # transcribed here, by the same faster-whisper the microphone uses -- slow on a CPU, but the real words.
                        heard = me._transcribe_video(url)
                        if heard:
                            got = {"title": got.get("title", ""), "text": heard, "source": "transcript"}
                            me._last_video = got
                    if got.get("text"):
                        return got["text"]                           # rung 1: the video's captions or transcript, or its description when neither can be had
                # rung 2: what the screen reader sees of the window in front (a page, an article, a player with text on it) -- private and blocked windows give nothing; nothing leaves the machine
                try:
                    txt = " ".join((self.read_screen() or "").split())
                except Exception:
                    txt = ""
                title = re.sub(r"\s*[-|]\s*(?:YouTube|Opera|Chrome|Edge|Brave|Firefox).*$", "", (me._front_title() or "").strip())[:60]
                if len(txt.split()) >= 25 and title:
                    me._last_video = {"title": title, "text": txt[:3000], "source": "screen"}
                    return txt[:3000]
                me._last_video = {"title": title, "text": "", "source": "none"}   # rung 3 would be the title alone: not worth keeping as something learned, so nothing is
                return ""

            def learn(self, text):
                """Keep what was read as something learned (learnweb's store), say where it came from, and ask 'is that right?' -- a no forgets it."""
                from ..learn import learnweb
                vid = getattr(me, "_last_video", None) or {}
                title = re.sub(r"\s*[-|]\s*(?:YouTube|Opera|Chrome|Edge|Brave|Firefox).*$", "", (vid.get("title") or me._front_title() or "").strip())[:60]
                if not title or not (text or "").strip():
                    return ""
                from ..learn import videofetch as _vf
                _vh = _vf.available()
                _vm = "" if (_vh.get("download") and _vh.get("transcribe")) else " Installing yt-dlp (pip install yt-dlp) would let me transcribe the video's sound here instead"
                src = {"captions": "the video's captions", "transcript": "the video's sound, transcribed here",
                       "description": "only the video's title and description -- YouTube didn't give me its captions." + _vm,
                       "screen": "what was on the screen (the text the screen reader could see, not the sound)"}.get(vid.get("source", ""), "the page")
                st = me._learn_store()
                learnweb._save(st, title, " ".join(text.split())[:300], src, lambda l: me._skills_obj().teach(l, source="learned"))
                st.save()
                me._learn_pending = ([title], me.clock())
                return f"I learned “{title}” from {src}: {' '.join(text.split())[:150]}... Is that right?"

            def ask(self, text):
                """One of ASH's own read-only answers, as the words it would say -- the same rules as when it is asked alone, their reply kept instead of spoken."""
                from src.senses.base import Modality, SensorEvent
                sub = SensorEvent(source="console", modality=Modality.TEXT, text=text, addressed=True, salience=0.9, urgency=0.6)
                if re.match(r"^\W*(?:what(?:'s|\s+is)\s+the\s+time|what\s+time\s+is\s+it|(?:what(?:'s|\s+is)\s+)?the\s+time(?:\s+now)?)\W*$", text, re.I):
                    return time.strftime("It's %H:%M.", time.localtime(me.clock()))
                if re.match(r"^\W*what\s+can\s+you\s+do\W*$", text, re.I):
                    from ..voice import honest
                    return str(honest.capabilities(me) or "")
                me._capture = []
                try:
                    for name in me._PIPE_ASKS:
                        if getattr(me, name)(sub, me.clock()):
                            break
                    return " ".join(x for x in (me._capture or []) if x)
                finally:
                    me._capture = None

            def route(self, name, text):
                """One read-only route (routes.SPLITTABLE), run as when asked alone with its words kept instead of spoken."""
                from . import routes as _routes
                if name not in _routes.SPLITTABLE:
                    return ""
                from src.senses.base import Modality, SensorEvent
                sub = SensorEvent(source="console", modality=Modality.TEXT, text=text, addressed=True, salience=0.9, urgency=0.6)
                me._capture = []
                try:
                    getattr(me, name)(sub, me.clock())
                    return " ".join(x for x in (me._capture or []) if x)
                finally:
                    me._capture = None

            def act(self, text):
                """One command for the computer, through the same rules as when it is said alone (desktop, control, media) -- without the plan's automatic
                'yes': a command that asks first (Delete, close a window) stops the pipe with its question."""
                from src.senses.base import Modality, SensorEvent
                sub = SensorEvent(source="console", modality=Modality.TEXT, text=text, addressed=True, salience=0.9, urgency=0.6)
                me._capture = []
                try:
                    for name in ("_media_request", "_booth_request", "_control_request", "_desktop_request", "_reminder_request", "_weather_request"):
                        if getattr(me, name)(sub, me.clock()):
                            break
                    said = " ".join(x for x in (me._capture or []) if x)
                finally:
                    me._capture = None
                waiting = (getattr(getattr(me, "control", None), "waiting", False)
                           or getattr(getattr(me, "desktop", None), "_pending", None) is not None)
                if waiting:
                    raise pipeline.Pause(said)
                return said
        return Real()

    # ASH's own read-only answers a pipe stage can ask for: what it is running on, what it can do, the machine (memory, specs), what it learned, how clean its memory is
    _PIPE_ASKS = ("_selfknow_request", "_capability_request", "_machine_request", "_learn_request", "_hygiene_request", "_about_me_request")

    _PIPE_READONLY = {"memory", "slow", "internet", "yesterday", "update", "capabilities", "skills", "away"}      # meaning.py labels that only look or say

    def _pipe_askable(self, clause: str):
        """The words to ask ASH itself when a pipe clause is one of its own read-only questions -- found by the same readers as when it is asked alone (selfknow, capabilities, machine,
        learnweb, hygiene) and, for any other wording, by the sentence encoder (meaning.py) -- else None. A clause that changes something is never taken here."""
        c = re.sub(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:ok(?:ay)?|so|and|then|please)\s+)*(?:(?:can|could)\s+you\s+)?(?:please\s+)?", "", (clause or "").strip()).strip(" .,!?")
        if not c or len(c) > 90:
            return None
        try:
            from ..selfaware import selfknow, capabilities
            from ..devices import machine
            from ..learn import learnweb
            from ..memory import hygiene
            if re.match(r"^(?:what(?:'s|\s+is)\s+the\s+time|what\s+time\s+is\s+it|the\s+time)\b", c, re.I):
                return c
            # 28 Dec: "list your capabilities then tell me the time then tell me whats on my calendar" got the calendar only: the first two parts, said as orders, were no question to anyone
            if re.match(r"^(?:tell|show|give)\s+me\s+(?:the\s+time|what\s+time\s+it\s+is)$", c, re.I):
                return "what time is it"
            if re.match(r"^(?:(?:list|show|name)(?:\s+me)?|tell\s+me)\s+(?:all\s+)?(?:of\s+)?your\s+(?:capabilities|abilities|features)$", c, re.I):
                return "what can you do"
            if selfknow.asks(c) or capabilities.match(c) or machine.parse(c) is not None or learnweb.asks_status(c) or hygiene.asks(c) == "check":
                return c
            route = self._meaning_route(c)
            if route is not None and route.sure and route.label in self._PIPE_READONLY:
                return route.phrase
        except Exception:
            logger.debug("pipe askable failed", exc_info=True)
        return None

    def _pipe_hooks(self) -> None:
        from ..nlu import pipeline
        pipeline.ASK_HOOK = self._pipe_askable
        pipeline.MEANING_HOOK = self._pipe_meaning

    def _pipe_meaning(self, clause: str):
        """("stage", name) or ("route", name) when the sentence encoder is sure what one clause of a pipe means and nothing else fits -- the stages that need no argument (summarize, note,
        copy, say, read the screen or the clipboard) and the read-only routes (routes.SPLITTABLE) -- else None. The same bar as picking a route by meaning."""
        c = re.sub(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:ok(?:ay)?|so|and|then|please)\s+)*(?:(?:can|could)\s+you\s+)?(?:please\s+)?", "", (clause or "").strip()).strip(" .,!?")
        if not c or len(c.split()) > 12 or getattr(self.cfg, "chooser_embed", None) is None:
            return None
        try:
            from ..nlu import pipeline
            from ..nlu.chooser import NONE
            from ..nlu.meaning import NONE as ORDINARY
            from . import routes, route_tuner
            seeds = {f"stage:{k}": list(v) for k, v in pipeline.STAGE_SEEDS.items()}
            base = route_tuner.effective_seeds(self)
            for k in routes.SPLITTABLE:
                if base.get(k):
                    seeds[f"route:{k}"] = list(base[k])
            seeds[NONE] = list(ORDINARY)
            ch = self.chooser("pipe_stages", seeds, accept=self.cfg.route_accept, margin=0.0)
            if ch is None:
                return None
            fit = routes.decide(dict(ch.classify(c).scores), self.cfg.route_accept, self.cfg.route_band)
            if len(fit) != 1:
                return None
            kind, _, name = fit[0].partition(":")
            return (kind, name) if kind in ("stage", "route") and name else None
        except Exception:
            logger.debug("pipe meaning failed", exc_info=True)
            return None

    def _pipeline_request(self, ev, now: float) -> bool:
        """Things ASH can do, chained like a Unix pipe (pipeline.py): "find the lease, summarize it, and tell me what it says about pets"; "...in the background"; "what are you doing?"; "stop that".
        The plan is read back once, before the first stage that changes something; read-only pipes just run."""
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        from ..nlu import pipeline, yesno
        self._pipe_hooks()                                      # ASH's own read-only answers, and the clauses the encoder is sure of, are stages too
        text = str(getattr(ev, "text", "") or "").strip()
        runs = getattr(self, "_pipes", None)
        if runs is None:
            runs = self._pipes = pipeline.Runs()

        def say(line: str) -> bool:
            self._wonder_say(ev, type("R", (), {"say": line, "outcome": "desktop"})())
            return True
        pend = getattr(self, "_pipe_pending", None)
        if pend is not None and (yesno.is_yes(text) or yesno.is_no(text)):
            self._pipe_pending = None
            if now - pend[2] > 120.0 or yesno.is_no(text):
                return say("Okay, not doing that.")
            return self._pipeline_go(ev, pend[0], pend[1], pend[3], say)
        if not self._meant_for_ash(ev):
            return False
        if pipeline.asks_status(text) and runs.active():
            return say(runs.status())
        if pipeline.asks_stop(text) and runs.active():
            return say(runs.stop())
        if jobs_status(text) and self.jobs.active():
            return say(self.jobs.status())
        if jobs_stop(text) and self.jobs.active():
            return say(self.jobs.stop())
        if jobs_status(text) and not self.jobs.active():
            try:
                waiting = list(self._learn_store().queue)
            except Exception:
                waiting = []
            if waiting:
                return say("Nothing running right now. Waiting for a connection to learn: " + ", ".join(waiting[:6]) + ".")
        named = self._named_pipes()
        if pipeline.asks_list(text):
            return say(("Saved pipes: " + ", ".join(named.items) + ".") if named.items else "No saved pipes yet -- run one, then say “call that <name>”.")
        nm = pipeline.parse_save(text)
        if nm is not None:
            last = getattr(self, "_last_pipe_text", None)
            if not last:
                return False                                  # nothing was run: "remember that as ..." is somebody else's
            if getattr(self, "desktop", None) is not None and self.desktop._routine(nm) is not None:
                return say(f"{nm} is already one of your app routines -- pick another name.")
            k = named.add(nm, last)
            return say(f"Saved. Say “run {k}” and I'll do it again.") if k else False
        sched = self._pipe_schedule()
        if re.match(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:what|which)\s+(?:pipes\s+)?(?:is|are)\s+scheduled|^\W*(?:(?:hey\s+)?ash[,\s]+)?what\s+(?:do\s+you\s+)?run\s+(?:by\s+yourself|on\s+a\s+schedule)", text, re.I):
            return say(sched.listing())
        got = pipeline.parse_schedule(text, named)
        if got is not None:
            key, hh, mm, days = got
            ptxt = named.items[key]
            pp = pipeline.parse(ptxt)
            if pp is None or pipeline.needs_yes(pp["parallel"]) or any(st.name == "act" for g in pp["parallel"] for st in g):
                return say(f"{key} changes things or acts on the computer, so I'd have to ask you each time -- I only schedule pipes that just read and tell you.")
            sched.add(key, hh, mm, days)
            return say(f"Okay -- {key} will run {'on weekdays' if days == 'weekdays' else 'every day'} at {hh:02d}:{mm:02d}, and I'll tell you what it finds.")
        k2 = pipeline.parse_unschedule(text, sched)
        if k2 is not None:
            sched.drop(k2)
            return say(f"Okay, {k2} won't run by itself any more.")
        k = pipeline.parse_forget(text, named)
        if k is not None:
            named.drop(k)
            return say(f"Forgot {k}.")
        k = pipeline.parse_run(text, named)
        if k is not None:
            text = named.items[k]
        stands_for = pipeline.learn_this(text)
        if stands_for and self._meant_for_ash(ev):
            _lk = pipeline.link_in(text)
            if _lk:
                self._video_link = (_lk, self.clock())          # the link said with it is what to read, whatever window is in front
            text = stands_for                                  # "learn from this video" is a pipe: read it | summarize | learn
        p = pipeline.parse(text)
        if p is None:
            return False
        if all(st.name == "act" for g in p["parallel"] for st in g):
            # A run of the verbs the task planner knows (open, close, set a timer, remind ...) is a PLAN: it is read back and runs on a yes (tasks.py).
            # Commands for the computer it does not know (switch to X and make it full screen, press space, scroll) just run, as a pipe.
            try:
                from ..agenda import tasks as tasks_mod
                if getattr(self, "tasks", None) is not None and tasks_mod.split_steps(text):
                    return False
            except Exception:
                logger.debug("task plan check failed", exc_info=True)
        for g in p["parallel"]:
            bad = pipeline.check_types(g)
            if bad:
                return say("That doesn't join up: " + bad)
        if pipeline.needs_yes(p["parallel"]):
            self._pipe_pending = (text, p["parallel"], now, p["background"])
            return say("So: " + pipeline.plan_line(p["parallel"], p["background"]) + ". Go ahead?")
        return self._pipeline_go(ev, text, p["parallel"], p["background"], say)

    def _pipe_schedule(self):
        sc = getattr(self, "_pipe_sched", None)
        if sc is None:
            from ..nlu import pipeline
            base = getattr(self.cfg, "life_dir", None)
            sc = self._pipe_sched = pipeline.Schedule(os.path.join(base, "pipes_schedule.json") if base else None)
        return sc

    def _pipe_schedule_step(self, now: float) -> None:
        """Saved pipes whose time has come run by themselves, once a day, beside the loop; what they find is said as a quiet note (nothing is spoken over a game or a call: the same channel as the watches)."""
        sc = self._pipe_schedule()
        if not sc.items or self.privacy.paused:
            return
        lt = time.localtime(now)
        due = sc.due(lt.tm_hour, lt.tm_min, lt.tm_wday, time.strftime("%Y-%m-%d", lt))
        for key in due:
            sc.mark(key, time.strftime("%Y-%m-%d", lt))
            text = self._named_pipes().items.get(key)
            if not text:
                continue

            def go(key=key, text=text):
                from ..nlu import pipeline
                try:
                    self._pipe_hooks()
                    p = pipeline.parse(text)
                    if p is None or pipeline.needs_yes(p["parallel"]):
                        return
                    ctx = self._pipeline_ctx()
                    outs = []
                    for g in p["parallel"]:
                        r = pipeline.Run(0, text, g)
                        outs.append(pipeline.run_stages(ctx, r))
                    self.response_sink(f"{key}: " + " ".join(o for o in outs if o), {"addressed": False, "source": "watch", "attention": None, "pathway": "watch"})
                except Exception:
                    logger.exception("Scheduled pipe %r failed", key)
            threading.Thread(target=go, daemon=True, name="ash-sched-pipe").start()

    def _named_pipes(self):
        n = getattr(self, "_named", None)
        if n is None:
            from ..nlu import pipeline
            base = getattr(self.cfg, "life_dir", None)
            n = self._named = pipeline.Named(os.path.join(base, "pipes.json") if base else None)
        return n

    def _pipeline_go(self, ev, text, par, background, say) -> bool:
        from ..nlu import pipeline
        self._last_pipe_text = text
        ctx = self._pipeline_ctx()
        runs = self._pipes
        made = [runs.new(text, g) for g in par]
        self.stats["pipelines"] = self.stats.get("pipelines", 0) + len(made)

        def work(r):
            return pipeline.run_stages(ctx, r)
        if background:
            import threading as _th

            def bg():
                outs = [work(r) for r in made]
                self._wonder_say(ev, type("R", (), {"say": " ".join(outs), "outcome": "desktop"})())
            _th.Thread(target=bg, daemon=True).start()
            return say("On it -- I'll tell you when it's done.")
        if len(made) == 1:
            return say(work(made[0]))
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(5, len(made))) as pool:
            outs = list(pool.map(work, made))
        return say(" ".join(outs))

    def _run_route_pipe(self, ev, now: float, parts) -> bool:
        """A line with several requests in it ("what's the weather and open Spotify", "check my email and what time is it") is one pipe -- when EVERY clause is a request of its own: a read-only
        route picked by meaning, or something pipeline.py has a stage for (an action, a sum, one of ASH's own answers ...). One spoken answer, every part's result once, stoppable ("stop that"),
        savable ("call that <name>"). A clause nobody owns means it was one request after all ("remind me to call mom and buy milk"); a line of commands only is the task planner's (it reads
        the plan back first); a first part nothing answers: False, and the line goes on whole."""
        from ..nlu import pipeline
        from . import routes
        self._pipe_hooks()
        stages, desc = [], []
        tail = None                                          # a last clause nothing owns ("... and then tell me what we can do with those") goes to the model after the rest
        for i, p in enumerate(parts):
            names = routes.classify(self, p)
            if len(names) == 1 and names[0] in routes.SPLITTABLE:
                stages.append(pipeline.route_stage(names[0], p))
                desc.append({"text": p, "route": names[0]})
                continue
            st = pipeline.match_stage(p)
            if st is None:
                if i == len(parts) - 1 and stages:
                    tail = p
                    break
                return False
            stages.append(st)
            desc.append({"text": p, "stage": st.name})
        if all(st.name == "act" for st in stages):
            return False
        if any(pipeline.is_reminder(st.arg) for st in stages[:-1] if st.name == "act"):
            return False                                     # a reminder takes the rest of the sentence as its words
        if pipeline.check_types(stages):
            return False
        text = str(getattr(ev, "text", "") or "").strip()

        def say(line: str) -> None:
            self._wonder_say(ev, type("R", (), {"say": line, "outcome": "desktop"})())
        if pipeline.needs_yes([stages]):
            if tail:
                return False
            self._pipe_pending = (text, [stages], now, False)
            self.__dict__["_multi_parts"] = desc
            say("So: " + pipeline.plan_line([stages], False) + ". Go ahead?")
            return True
        if getattr(self, "_pipes", None) is None:
            self._pipes = pipeline.Runs()
        r = self._pipes.new(text, stages)
        out = pipeline.run_stages(self._pipeline_ctx(), r)
        if r.state == "failed" and r.at == 0:
            return False                                     # the first part is nothing that answers: the line goes on as it was said
        self._last_pipe_text = text
        self.stats["pipelines"] = self.stats.get("pipelines", 0) + 1
        if tail:
            desc.append({"text": tail, "stage": "model"})
        self.__dict__["_multi_parts"] = desc
        say(out)
        if tail:
            from src.senses.base import Modality, SensorEvent
            self.submit(SensorEvent(source="console", modality=Modality.TEXT, text=tail, addressed=True, salience=0.9, urgency=0.6, meta={"compound": True, "after_parts": True}))
        return True

    def _repeat_learn(self, ev, handled: bool, now: float):
        """A short line no rule took, then within half a minute the same line with one word changed that a rule DID take: the changed word is a mishearing, kept
        (misheard.py) without being told. 'Switch to Obra' (nothing) ... 'Switch to Opera' (done) teaches Obra -> Opera."""
        try:
            if not self._user_source(ev) or self._is_guest(ev) or not self._meant_for_ash(ev):
                return
            text = " ".join(str(getattr(ev, "text", "") or "").split())
            if not text or len(text.split()) > 8:
                return
            recent = getattr(self, "_unrouted_lines", None)
            if recent is None:
                recent = self._unrouted_lines = deque(maxlen=3)       # the last three: "Unbose my video" / "That's my video." / "Unpause my video" (30 Nov) lost the first to the second
            if handled:
                for at, line in reversed(list(recent)):
                    if now - at <= 45.0 and line != text:
                        got = self.misheard.from_repeat(line, text)
                        if got:
                            self.stats["misheard_learned"] = self.stats.get("misheard_learned", 0) + 1
                            logger.info("Learned a mishearing from the repeat: %r -> %r", got[0], got[1])
                            break
                recent.clear()
            else:
                recent.append((now, text))
        except Exception:
            logger.debug("repeat learning failed", exc_info=True)

    def _learn_alias(self, ev, now: float) -> bool:
        """"khalid (me)", "khalid is me", "my real name is Khalid": another name the person goes by, kept (daemon.json
        identity.previous_names) so "who is Khalid" is about them. A line that is only that statement is answered; a name
        in passing ("...a friend of khalid (me)...") is learned and the sentence goes on."""
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")) or not self._meant_for_ash(ev):
            return False
        from ..memory.identity import alias_in, same_person_in, sounds_like
        text = str(getattr(ev, "text", "") or "")
        ash = getattr(self, "ash", None)
        known = {str(getattr(self.brain, "user", "") or "").lower()} | {str(a).lower() for a in (getattr(ash, "user_aliases", None) or ())}
        known.discard("")
        got = alias_in(text)
        pair = same_person_in(text)
        if pair is not None:
            # Two names for one person: if one of them is the person ASH talks to, the other is theirs too.
            a, b = pair
            is_known = lambda n: any(sounds_like(n, k) for k in known)          # noqa: E731
            if is_known(a) and not is_known(b):
                got = (b, True)
            elif is_known(b) and not is_known(a):
                got = (a, True)
            elif is_known(a) and is_known(b):
                self._wonder_say(ev, type("R", (), {"say": f"Yes -- {a} and {b} are both you.", "outcome": "desktop"})())
                return True
        if got is None:
            return False
        name, whole = got
        if name.lower() in known:
            return False
        try:
            ash.user_aliases.add(name)
            b = getattr(self, "brain", None)
            if b is not None:
                b.user_aliases = set(ash.user_aliases)
            save = getattr(self, "save_aliases", None)
            if save is not None:
                save(sorted(ash.user_aliases))
        except Exception:
            logger.exception("Could not keep the alias")
            return False
        if not whole:
            return False
        self._wonder_say(ev, type("R", (), {"say": f"Got it -- {name} is you too.", "outcome": "desktop"})())
        return True

    def _wonder_learn(self, sentences):
        """What was learned also goes to the concept network, as a perception."""
        for sent in sentences or []:
            try:
                self.brain.observe(text=sent, source="wonder", salience=0.6)
            except Exception:
                logger.exception("brain.observe failed on a learned fact")
