"""AmbientRuntime: speech (moved from ambient.py)."""

from __future__ import annotations

import logging
from typing import Any
from typing import Dict
from typing import Optional
from src.senses import address
from ..companion.freemoment import mood_of
import os
import queue
from ..voice import quiet as quiet_mod
import re
import threading
import time
from ..voice import voicectl
from ..voice import voiceid as voiceid_mod
from ..voice.speech import wants_brief
from ..voice.speech import wants_cancel
from ..voice.speech import wants_short
from ..voice.speech import wants_shutup
from ..voice.speech import wants_stop
from .rt_common import _Cues
from .rt_common import is_failure_text

logger = logging.getLogger("ash.daemon.ambient")


class SpeechMixin:
    _BACKCHANNEL = re.compile(r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:bru+h+|ugh+|argh+|ar+gh|hm+|mm+|mhm+|uh+|um+|er+m*|huh|ha+h?|tsk|pfft+|sigh|wow|damn|ffs)[\s.,!?]*$", re.I)

    def _backchannel_request(self, ev, now: float) -> bool:
        """"Bruh." / "Ugh." / "Hmm." -- a sound, not a request. 25 Nov 14:53: "Bruh." was answered by a 15 s model turn ("Let me see." ... "How can I
        assist further?"). Repair mode has already counted it (_repair_hear); nothing more is said, and no model is asked."""
        if not self._user_source(ev) or self._is_guest(ev) or not self._BACKCHANNEL.match(str(getattr(ev, "text", "") or "")):
            return False
        self.stats["backchannel"] = self.stats.get("backchannel", 0) + 1
        return True

    def _repair_hear(self, ev, now: float):
        """Frustration in what the person says ("bruh", "never mind", "that's wrong", "you are really frustrating me") puts ASH in repair mode
        (repair.py): one apology, no thinking fillers, and the model told to be brief and not to guess."""
        r = getattr(self, "repair", None)
        if r is None or not self._user_source(ev) or self._is_guest(ev) or not self._meant_for_ash(ev):
            return
        text = str(getattr(ev, "text", "") or "")
        if not text:
            return
        try:
            started = float(getattr(self, "_think_started", 0.0) or 0.0)
            slow = (time.time() - started) if (started and self._thinking) else 0.0     # how long the answer being cancelled had been running
            apology = r.hear(text, now, slow_s=slow)
            self.brain.repair_note = r.note(now)
            self._repair_face(r.active(now))
            if apology:
                logger.info("Repair mode on: %r", text[:80])
                self._speech_say(apology, "repair")
        except Exception:
            logger.exception("Repair mode failed")

    _repair_shown = False

    def _repair_face(self, active: bool):
        """The face follows the person: a sorry look while repair mode is on, back to the usual when it ends (the feelings step puts its own back)."""
        if active == self._repair_shown:
            return
        self._repair_shown = active
        face = getattr(self, "face", None)
        if face is not None and hasattr(face, "on_feeling"):
            try:
                face.on_feeling("sad" if active else "")
            except Exception:
                logger.debug("face did not take the repair look", exc_info=True)

    # ---- the voice: softly at night, a chosen voice -----------------------------------------------------------------------------------------------
    _SOFT = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:please\s+)?(?:(?:speak|talk)\s+(?:softly|quietly|more\s+quietly|low)|whisper(?:\s+mode)?|use\s+(?:a\s+)?(?:soft|quiet)\s+voice|"
                       r"(?:night|quiet)\s+voice)\W*$", re.I)

    _LOUD = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:please\s+)?(?:(?:speak|talk)\s+(?:up|louder|normally|at\s+normal\s+volume)|normal\s+voice|stop\s+whispering|use\s+your\s+normal\s+voice)\W*$", re.I)

    _VOICES = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:what|which)\s+voices\s+(?:do\s+you\s+have|can\s+you\s+(?:use|do)|are\s+there)\W*$", re.I)

    _USE_VOICE = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:use|switch\s+to|change\s+(?:your\s+)?voice\s+to)\s+(?:the\s+)?(?:voice\s+)?(?P<v>[a-z]{2}_[a-z]+)\W*$", re.I)

    def _speaker(self):
        return (self.periphery.actuators.get("speak") if getattr(self, "periphery", None) is not None else None)

    def _set_gain(self, g: float) -> None:
        try:
            import tools.tts as _tts
            _tts.GAIN = float(g)
        except Exception:
            logger.debug("no gain", exc_info=True)

    def _apply_voice(self) -> None:
        d = self._notices()
        if d.get("voice_gain") is not None:
            self._set_gain(float(d["voice_gain"]))
        sp = self._speaker()
        if sp is not None and d.get("voice_name"):
            sp.default_voice = str(d["voice_name"])

    def _voice_request(self, ev, now: float) -> bool:
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")) or not self._meant_for_ash(ev):
            return False
        text = str(getattr(ev, "text", "") or "").strip()
        if not text or len(text) > 80:
            return False

        def say(line: str) -> bool:
            self._wonder_say(ev, type("R", (), {"say": line, "outcome": "desktop"})())
            return True
        sp = self._speaker()
        if self._SOFT.match(text):
            self._set_gain(0.35)
            self._notices(voice_gain=0.35)
            self.undo.push("speaking softly", lambda: (self._set_gain(1.0), self._notices(voice_gain=1.0)), now)
            return say("Okay -- speaking softly. Everything I say is also on the screen. Say “speak normally” to bring it back.")
        if self._LOUD.match(text):
            self._set_gain(1.0)
            self._notices(voice_gain=1.0)
            return say("Okay -- my normal voice.")
        if self._VOICES.match(text):
            names = []
            try:
                names = list(sp.tts.voices()) if sp is not None and getattr(sp, "tts", None) is not None else []
            except Exception:
                names = []
            cur = getattr(sp, "default_voice", None) if sp is not None else None
            if not names:
                return say("I can't list voices from here -- the speech engine isn't loaded.")
            return say(f"{len(names)} voices: " + ", ".join(names[:12]) + (" and more" if len(names) > 12 else "") + ". Say “use the voice bm_george”."
                       + (f" I'm using {cur}." if cur else ""))
        m = self._USE_VOICE.match(text)
        if m and sp is not None:
            v = m.group("v").lower()
            try:
                names = list(sp.tts.voices())
            except Exception:
                names = []
            if names and v not in names:
                return say(f"I don't have a voice called {v}.")
            prev = sp.default_voice
            sp.default_voice = v
            self._notices(voice_name=v)
            self.undo.push("my voice", lambda: (setattr(sp, "default_voice", prev), self._notices(voice_name=prev or "")), now)
            return say(f"Okay -- this is {v}.")
        return False

    # 24: "code me a small python game and run it" -- ASH does not write programs and run them; said plainly, with what it can do.
    _CODE_ME = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:can|could|would)\s+you\s+)?(?:please\s+)?(?:code|write|build|program|make|create)\s+(?:me\s+)?(?:a\s+|an\s+|some\s+)?"
                          r"(?:small\s+|simple\s+|quick\s+|little\s+|basic\s+)*(?:python\s+|javascript\s+|html\s+)?(?:game|program|script|app|bot|website|tool)(?:\s+(?:and|then)\s+run\s+it)?.*$", re.I)

    def _why_feeling(self) -> str:
        """"Why is that?" after the emotional telemetry: from the engine's own reasons for its last update -- not the model's story about it."""
        res = getattr(getattr(self.brain, "homeostasis", None), "last_emotion_result", None)
        why = [str(r) for r in (getattr(res, "reasons", None) or [])][:3]
        base = ("Slow or failed answers, being told off and a long unbroken session push frustration and boredom up; thanks and things going right push "
                "happiness and trust up; they all fade back over about ten minutes.")
        if why:
            return "Last update: " + "; ".join(why) + ". " + base
        return base

    def _save_lexicon(self) -> None:
        p = getattr(self, "pronounce_path", None)
        if not p:
            return
        try:
            from src.memory.atomic import write_json
            from src.senses import actuators as act
            write_json(p, dict(act.LEXICON))
        except Exception:
            logger.debug("could not save the pronunciations", exc_info=True)

    _INSULT = re.compile(r"^\W*(?:(?:you(?:'re|\s+are)?|u|ur)\s+)?(?:a\s+|an\s+|so\s+|such\s+a\s+)*(?:dumb\w*|stupid|idiot\w*|useless|trash|garbage|moron\w*|dipshit|bitch|retard\w*|worthless|pathetic|annoying|shit|crap)(?:\s+(?:bot|ai|thing|assistant|computer))?\W*$", re.I)

    def _insult_request(self, ev, now: float) -> bool:
        """A line that is only an insult ("dumbass") got no answer at all on 3 Dec. It is feedback that the last answer was wrong: take it plainly, no grovelling, no defence, and ask for what was missed."""
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        if not self._INSULT.match(str(getattr(ev, "text", "") or "").strip()):
            return False
        self.stats["insult_taken"] = self.stats.get("insult_taken", 0) + 1
        self._wonder_say(ev, type("R", (), {"say": "Fair -- that last one missed. Tell me what you actually wanted and I'll do that.", "outcome": "desktop"})())
        return True

    def _ask_ok(self, key: str) -> bool:
        """At most one question, never twice in a row (dialogue.Asker)."""
        a = getattr(self, "_asker_obj", None)
        if a is None:
            from ..nlu import dialogue
            a = self._asker_obj = dialogue.Asker(clock=lambda: self.clock())
        return a.ok(key)

    def _asked(self, key: str) -> None:
        self._ask_ok(key)
        self._asker_obj.asked(key)

    def _lexicon_request(self, ev, now: float) -> bool:
        """'Say Iqnaibi as ick-nay-bee' keeps a respelling that every spoken line uses from now on; 'which words have you learned to pronounce' lists them; 'forget how to pronounce X' drops one (lexicon.py)."""
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")) or not self._meant_for_ash(ev):
            return False
        from ..voice import lexicon
        text = str(getattr(ev, "text", "") or "").strip()
        if not text or len(text) > 140:
            return False
        if getattr(self, "lexicon", None) is None:
            base = getattr(self.cfg, "corpus_path", None)
            self.lexicon = lexicon.Lexicon(os.path.join(os.path.dirname(base), "lexicon.json") if base else None)

        def say(line: str) -> bool:
            self._wonder_say(ev, type("R", (), {"say": line, "outcome": "desktop"})())
            return True
        w = lexicon.forget_word(text)
        if w is not None:
            old = self.lexicon.words.get(w.lower())
            if old is None or not self.lexicon.remove(w):
                return say(f"I hadn't learned a special way to say {w}.")
            self.undo.push(f"how to say {w}", lambda w=w, old=old: self.lexicon.add(w, old), now)
            return say(f"Okay, I'll say {w} the plain way again. Say “undo” to bring it back.")
        _r = self._meaning_route(text) if len(text.split()) <= 12 else None
        if lexicon.asks_list(text) or (_r is not None and _r.sure and _r.label == "lexicon_list"):
            rows = self.lexicon.rows()
            return say("I say " + "; ".join(f"{a} as “{b}”" for a, b in rows) + "." if rows else "I haven't learned to pronounce any word differently yet. Say “say Iqnaibi as ick-nay-bee”.")
        p = lexicon.parse(text)
        if p is None or self._PRONOUNCE.match(text):
            return False  # the older rule (E3) owns plain teaching
        old = self.lexicon.words.get(p[0].lower())
        self.lexicon.add(*p)
        self.undo.push(f"how to say {p[0]}", (lambda p=p, old=old: self.lexicon.add(p[0], old) if old else self.lexicon.remove(p[0])), now)
        return say(f"Got it: I'll say {p[0]} as “{p[1]}”. Say “undo” to take it back.")

    def _ask_gemini_request(self, ev, now: float) -> bool:
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        text = str(getattr(ev, "text", "") or "")
        if self._GEMINI_BARE.match(text):
            q = str(getattr(self, "_think_query", "") or "") if self._thinking else ""
            if self._thinking:
                self.cancel_thinking(speak=False)              # handed over: the slow answer is not said on top of it
            if not q:
                pg = getattr(self, "_pending_gemini", None)
                if pg is not None and now - pg[1] <= 300.0:
                    q = pg[0]
            if not q:
                ctx = getattr(self, "context", None)
                q = (ctx._subject(now) if ctx is not None and hasattr(ctx, "_subject") else None) or ""
            if not q:
                self._wonder_say(ev, type("R", (), {"say": "Ask Gemini what? I don't have a question to pass on.", "outcome": "desktop"})())
                return True
            m = None
        else:
            m = self._ASK_GEMINI.match(text)
            if not m:
                return False
            q = m.group("q").strip()
        if re.fullmatch(r"(?:that|it|this|the\s+same)", q, re.I):
            ctx = getattr(self, "context", None)
            subj = ctx._subject(now) if ctx is not None and hasattr(ctx, "_subject") else None
            if not subj:
                self._wonder_say(ev, type("R", (), {"say": "Ask Gemini what? I don't have a question to pass on.", "outcome": "desktop"})())
                return True
            q = subj
        q = q[0].upper() + q[1:]
        if not q.endswith("?"):
            q += "?"
        copied = False
        clip = self.periphery.actuators.get("clipboard") if getattr(self, "periphery", None) is not None else None
        try:
            copied = bool(clip is not None and (clip.act(q) or {}).get("ok"))
        except Exception:
            logger.debug("could not copy the question", exc_info=True)
        where = ""
        bt = self.periphery.sensors.get("browser_tabs") if getattr(self, "periphery", None) is not None else None
        tab = bt.find_tab("gemini") if bt is not None and hasattr(bt, "find_tab") else None
        d = self.desktop
        try:
            if tab is not None:
                bt.request_activate(tab["id"])
                if d is not None:
                    for proc in ("opera.exe", "chrome.exe", "msedge.exe", "brave.exe", "vivaldi.exe"):
                        if d.ex.running(proc):
                            d.ex.focus(proc)
                            break
                where = "your Gemini tab"
            elif d is not None and d.ex.open("https://gemini.google.com/app"):
                where = "Gemini"
        except Exception:
            logger.debug("could not bring Gemini up", exc_info=True)
        if where and copied:
            say = f"Opening {where} -- the question is on your clipboard, paste it in."
        elif where:
            say = f"Opening {where}. Ask it: {q}"
        elif copied:
            say = "I couldn't open Gemini, but the question is on your clipboard."
        else:
            say = "I couldn't open Gemini or copy the question."
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        self._last_why = {"kind": "asked", "query": text[:80]}
        return True

    def _speech_pause(self, said: str, now: float) -> None:
        """V3: an answer is about to be spoken while something is playing: pause it for as long as the answer takes (about 2.6 words a second and a moment), then _speech_pause_step resumes it -- only when the person turned
        pause_on_speech on, only when the now-playing sensor says something is on, never when privacy is on, and only the one press back that this pressed."""
        if not getattr(self.cfg, "pause_on_speech", False) or self.privacy.paused or self.media is None:
            return
        hold = max(3.0, len(str(said).split()) / 2.6 + 1.5)
        cur = getattr(self, "_speech_paused", None)
        if cur is not None:
            cur["until"] = max(cur["until"], now + hold)         # a second answer while paused: the pause lasts through it
            return
        if not getattr(self, "_playing", None):
            return
        if self.media.ex.key("play_pause"):
            self._speech_paused = {"at": now, "until": now + hold}

    def _speech_pause_step(self, now: float) -> None:
        cur = getattr(self, "_speech_paused", None)
        if cur is None or now < cur["until"]:
            return
        self._speech_paused = None
        if getattr(self, "_playing", None) or not cur.get("stopped_seen"):
            self.stats["speech_pause_not_resumed"] = self.stats.get("speech_pause_not_resumed", 0) + (0 if getattr(self, "_playing", None) else 1)
            return                                               # resumed by the person already, or the sensor never confirmed the pause: a second press could pause what is playing
        self.media.ex.key("play_pause")

    def _voice_step(self, ev, now: float) -> bool:
        """Voice match: "learn my voice" / "forget my voice", learning from the
        next utterances, and marking a clearly different voice as a guest.
        True if the event was a request about it (and is spent)."""
        v = self.voice
        text = str(getattr(ev, "text", "") or "")
        meta = getattr(ev, "meta", None)
        vec = (meta or {}).get("voice")
        if self._user_source(ev):
            if vec and v.enrolled and not v.learning and voiceid_mod.is_request(text) and v.who(vec) == "guest":
                # Anyone could otherwise say "forget my voice" -- or "learn my voice" and
                # enrol themselves in its place. Only the enrolled voice changes the print.
                user = str(getattr(self.brain, "user", "") or "") or "the person I know"
                self._wonder_say(ev, type("R", (), {"say": f"Sorry, only {user} can change that.",
                                                    "outcome": "desktop"})())
                return True
            say = v.hear_request(text)
            if say:
                self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
                return True
        if not vec:
            return False
        if v.learning:
            done = v.learn(vec)
            if done:
                self._wonder_say(ev, type("R", (), {"say": done, "outcome": "desktop"})())
            return False
        if v.who(vec) == "guest":
            meta["guest"] = True
        return False

    def _courtesy_request(self, ev, now: float) -> bool:
        """"Later", "will do thanks", "good night", "kk": a short line by rule, never a 20-second thought (courtesy.py). The last
        rule: whatever was waiting for an answer has had the line first."""
        c = getattr(self, "courtesy", None)
        if c is None or not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        try:
            # Only after a question is a bare "no thanks" / "ok" its answer; with nothing asked (what ASH last said lately was no question) it is courtesy.
            last = str(getattr(self, "_last_out", "") or "").rstrip()
            lately = now - float(getattr(self, "_last_out_at", 0.0) or 0.0) < 300.0
            open_q = bool(last and lately and "?" in last[-160:])
            say = c.hear(str(getattr(ev, "text", "") or ""), now, open_q=open_q)
        except Exception:
            logger.exception("Courtesy failed")
            return False
        if not say:
            return False
        if getattr(c, "last_kind", "") == "complaint":
            # Owned with what ASH itself knows went wrong, not a stock line: a model answer that ran no tool said something it did not
            # check, and a slow turn was slow.
            turn = getattr(self, "_last_turn", None) or {}
            if turn.get("pathway") in ("slow", "escalated") and not turn.get("tool"):
                say = "Fair -- that last answer came from the language model with nothing checked behind it. " + say
            elif turn.get("took_s", 0) >= 30:
                say = f"Fair -- that last one took {turn['took_s']:.0f} s. " + say
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "moment"})())
        return True

    def _cheer_request(self, ev, now: float) -> bool:
        """"I'm nervous about the interview": a good moment brought back."""
        c = self.cheer
        if c is None or not self._user_source(ev):
            return False
        try:
            say = c.hear(str(getattr(ev, "text", "") or ""), now)
        except Exception:
            logger.exception("Good moments failed")
            return False
        if not say:
            return False
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "moment"})())
        return True

    def _role_say(self, ev, line: str) -> bool:
        self._wonder_say(ev, type("R", (), {"say": line, "outcome": "desktop"})())
        self._last_why = {"kind": "memory"}
        return True

    def _fun_request(self, ev, now: float) -> bool:
        """"Tell me a joke", "sing me a song about my cat", "what are our inside jokes?" -- by rule (fun.py)."""
        f = self.fun
        if f is None or not self._user_source(ev) or not self._meant_for_ash(ev):
            return False
        say = f.hear(str(getattr(ev, "text", "") or ""), last_was_joke=(now - self._joke_at) < 180.0)
        if not say:
            return False
        if not say.startswith(("Forgotten", "Ours", "We don't")):
            self._joke_at = now
            if getattr(self, "face", None) is not None:
                try:
                    self.face._play("very_happy")
                except Exception:
                    pass
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "moment"})())
        return True

    def _feel_or_status(self, text: str):
        """By meaning (chooser.py): "feelings" (asking how ASH is), "status" (asking for the machine's numbers) or None."""
        from ..companion.feelings import SEEDS as _FEEL_SEEDS
        c = self.chooser("feelings", _FEEL_SEEDS, accept=0.6, margin=0.1)
        if c is None or not text or len(text.split()) > 12:
            return None
        v = c.classify(text)
        return v.label if v.label in ("feelings", "status") else None

    def _asks_feelings(self, text: str) -> bool:
        f = self.feelings
        if f is None:
            return False
        if f.wants(text):
            c = self._choosers.get("feelings")
            if c is not None:
                c.learn(text, "feelings")                      # what the rule caught teaches the chooser
            return True
        return self._feel_or_status(text) == "feelings"

    def _user_mood_request(self, ev, now: float) -> bool:
        """"What's my emotional state?", "how am I feeling": the person's, as far as their words show (never ASH's own mood)."""
        from ..companion import feelings as _fe
        text = str(getattr(ev, "text", "") or "")
        if not self._user_source(ev) or not self._meant_for_ash(ev) or not _fe.wants_user_mood(text):
            return False
        mood = None
        try:
            mood = self.moments.mood(now) if self.moments is not None else None
            ls = getattr(self.brain, "last_sentiment", None)
            if mood is None and ls and now - float(ls.get("t", 0) or 0) <= 600:
                from ..companion.freemoment import mood_of
                mood = mood_of(ls)
        except Exception:
            logger.debug("no mood reading", exc_info=True)
        trend = None
        try:
            eps = getattr(getattr(getattr(self.ash, "episodic_memory", None), "store", None), "episodes", None) or {}
            trend = _fe.mood_trend(list(eps.values())[-2000:], time.time())
        except Exception:
            logger.debug("no mood trend", exc_info=True)
        self._wonder_say(ev, type("R", (), {"say": _fe.user_mood_say(mood, trend), "outcome": "moment"})())
        self._last_why = {"kind": "feelings"}
        return True

    def _feelings_request(self, ev, now: float) -> bool:
        """"How are you feeling?": from what actually happened today (feelings.py), not made up by the model."""
        f = self.feelings
        if f is not None and self._user_source(ev) and self._meant_for_ash(ev):
            from ..companion import feelings as _fe0
            _eq = _fe0.emotion_question(str(getattr(ev, "text", "") or ""))
            _res0 = getattr(getattr(self.brain, "homeostasis", None), "last_emotion_result", None)
            if _eq is not None:         # "why are you frustrated?" was an apology from a rule, then the model saying it felt nothing, after the engine had said frustration was strong (4 Dec)
                self._wonder_say(ev, type("R", (), {"say": _fe0.about_emotion(_res0, _eq[0], _eq[1]), "outcome": "moment"})())
                return True
        if f is None or not self._user_source(ev) or not self._meant_for_ash(ev) or not self._asks_feelings(str(getattr(ev, "text", "") or "")):
            return False
        from ..companion import feelings as _fe
        if _fe.wants_user_mood(str(getattr(ev, "text", "") or "")):
            return False                                   # that asks about the person, not about ASH
        said = f.say(now)
        try:
            # One state: the brain's emotion engine and drives (what the prompt, the face and the thinking budget already use), with the numbers on request.
            res = getattr(getattr(self.brain, "homeostasis", None), "last_emotion_result", None)
            if res is not None:
                said = _fe.from_engine(res, getattr(getattr(self.brain, "homeostasis", None), "drives", None),
                                       detail=_fe.wants_detail(str(getattr(ev, "text", "") or "")))
        except Exception:
            logger.debug("emotion engine not readable", exc_info=True)
        self._wonder_say(ev, type("R", (), {"say": said, "outcome": "moment"})())
        if self.moments is not None and getattr(self.moments, "_awaiting", None) is not None:
            self.moments._awaiting = None              # "I'm good, how are you?" answered the mood question; the next line is not its answer
        return True

    def _voice_follows_state(self):
        """How fast ASH talks follows its state (the emotion engine's energy): a little slower when low or while repair mode is on, a little brisker when
        keen. Within 0.9-1.1 -- noticeable, never silly."""
        try:
            sp = self.periphery.actuators.get("speak") if hasattr(self.periphery, "actuators") else None
            if sp is None or not hasattr(sp, "speed"):
                return
            res = getattr(getattr(self.brain, "homeostasis", None), "last_emotion_result", None)
            energy = float(getattr(getattr(res, "modulation", None), "energy", 0.5))
            speed = 0.9 + 0.2 * max(0.0, min(1.0, energy))
            if self.repair is not None and self.repair.active(self.clock()):
                speed = min(speed, 0.93)
            sp.speed = round(speed, 2)
        except Exception:
            logger.debug("voice speed not set", exc_info=True)

    def _feelings_step(self, now: float):
        """Once a minute: let the feelings drift; a feeling that has held for five minutes shows on the face."""
        f = self.feelings
        if f is None or now - self._feelings_at < 60.0:
            return
        self._feelings_at = now
        try:
            f.tick(now)
            self._voice_follows_state()
            anim = f.face(now)
            shown, since = self._feeling_shown
            if anim != shown:
                self._feeling_shown = (anim, now)
            elif now - since >= 300.0 and getattr(self, "face", None) is not None and hasattr(self.face, "on_feeling"):
                self.face.on_feeling(anim)
            if int(now) % 300 < 60:
                f.save()
        except Exception:
            logger.exception("Feelings step failed")

    def _ask_ctx(self, now: float, idle_s: Optional[float] = None) -> Dict[str, Any]:
        """The situation an ask is made in, for the ledger and the timing model."""
        from ..companion.asks import context_of
        flow = self.flow
        process = getattr(flow, "process", "") if flow is not None else ""
        subject = getattr(flow, "subject", "") if flow is not None else ""
        since = getattr(flow, "since", 0.0) if flow is not None else 0.0
        if self.dwell is not None and self.dwell.process:
            process, since = self.dwell.process, self.dwell.since
            subject = "" if self.dwell.private else self.dwell.subject
        mood = None
        try:
            mood = self.moments.mood(now) if self.moments is not None else None
        except Exception:
            mood = None
        return context_of(now, process, subject, idle_s if idle_s is not None else self._idle_now,
                          dwell_min=max(0.0, (now - since) / 60.0) if since else 0.0, mood=mood)

    def _ask_followthrough(self, ev, now: float) -> bool:
        """"Go ahead" / "what questions do you have?" after "I have a question for you when you have a minute": the
        question is asked then and there. "Not now" puts it off, "no" drops it."""
        r = self._ask_res
        if r is None or r.ask.expects != "permission":
            return False
        if r.outcome == "accepted":
            rep = self.wonder.hear("ask me your questions", now, addressed=True) if self.wonder is not None else None
            say = rep.say if (rep is not None and rep.consumed and rep.say) else "I've forgotten what it was -- I'll ask again when it comes back to me."
        elif r.outcome == "later":
            say = "Okay, I'll ask later."
        else:
            say = "Okay, I won't ask just now."
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "moment"})())
        return True

    _ASKS_Q = re.compile(r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:what|which)\s+(?:questions?\s+)?(?:have|did)\s+you\s+(?:asked|ask)(?:\s+me)?"
                         r"(?:\s+(?:lately|today|so\s+far))?\W*$|^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:when|what\s+time)\s+(?:do|should|would)\s+(?:i|you)\s+"
                         r"(?:like|want|mind)?\s*(?:to\s+be\s+asked|you\s+(?:to\s+)?ask\s+me|being\s+asked|ask\s+me)(?:\s+(?:things|questions|stuff))?\W*$|"
                         r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:when\s+is\s+a\s+good\s+time\s+to\s+ask\s+me(?:\s+things|\s+questions)?|"
                         r"how\s+(?:have\s+i|did\s+i)\s+(?:been\s+)?answer(?:ed|ing)?(?:\s+your\s+questions)?)\W*$", re.I)

    def _asks_request(self, ev, now: float) -> bool:
        """"What have you asked me?" / "when do I like to be asked things?": the ledger and the timing, in words."""
        a = self.asks
        if a is None or not self._user_source(ev) or not self._meant_for_ash(ev):
            return False
        text = str(getattr(ev, "text", "") or "")
        if len(text) > 100 or not self._ASKS_Q.match(text):
            return False
        say = a.report()
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        self._last_why = {"kind": "asked", "query": text[:80]}
        return True

    def _say_later(self):
        """What a worker thread finished (a call to the phone): said here, on the loop, in the order it was done."""
        while True:
            try:
                ev, say, text = self._said_later.get_nowait()
            except queue.Empty:
                return
            if say.startswith("Text to "):
                say = self._maybe_hold(say, self.clock())
            self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
            self._last_why = {"kind": "asked", "query": text[:80]}

    _BARE_LOOK = re.compile(r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:look|have\s+a\s+look|take\s+a\s+look)(?:\s+(?:now|here|once\s+more|please|again))*"
                            r"(?:[,\s]+ash)?\s*[.!?]*\s*$", re.I)

    _BARE_SEE = re.compile(r"^\s*(?:(?:hey\s+)?ash[,\s]+)?what\s+(?:can|do|could)\s+you\s+see(?:\s+(?:now|here|right\s+now))?(?:[,\s]+ash)?\s*[.!?]*\s*$", re.I)

    # "Read it to me" / "read this out loud" / "read the screen": the text of the window in front, read aloud -- from the screen reader that already
    # answers "what do you see" (the same refusals: blocked and private windows, chats, ASH's own output). Asking is the consent; nothing leaves the machine.
    _READ_ALOUD = re.compile(
        r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:can|could|would)\s+you\s+)?(?:please\s+)?(?:read\s+(?:it|this|that|the\s+(?:screen|page|text|article|window)|my\s+screen|what(?:'s|\s+is)\s+(?:on\s+(?:the|my)\s+screen|here))"
        r"(?:\s+(?:to\s+me|out\s+loud|aloud|for\s+me))*|what\s+does\s+(?:it|this|that|the\s+(?:screen|page))\s+say)(?:\s+(?:to\s+me|out\s+loud|aloud|for\s+me|please))*\s*[?.!]*\s*$", re.I)

    def _read_aloud_request(self, ev, now: float) -> bool:
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        text = str(getattr(ev, "text", "") or "")
        if len(text) > 80 or not self._READ_ALOUD.match(text):
            return False
        return self._look_at_screen(ev, text)

    _HUMOR_DOWN = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:please\s+)?(?:be\s+(?:more\s+)?serious|stop\s+(?:joking|being\s+(?:funny|silly|playful))|tone\s+it\s+down|be\s+less\s+(?:funny|playful|silly))(?:\s+please)?\W*$", re.I)

    _HUMOR_UP = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:please\s+)?(?:be\s+(?:more\s+)?(?:funny|funnier|playful|silly)|joke\s+more|lighten\s+up|be\s+less\s+serious)(?:\s+please)?\W*$", re.I)

    _HUMOR_Q = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:what(?:'s|\s+is)\s+your\s+(?:humou?r|joke)\s+(?:level|setting)|how\s+funny\s+are\s+you(?:\s+set)?(?:\s+right\s+now)?)\W*$", re.I)

    def _humor_request(self, ev, now: float) -> bool:
        """"Be more serious" / "no jokes" / "be funnier" / "what's your humour level": a dial the person sets (personality.py). It changes how often a mood remark
        is added and the tone the model is asked for, never what is said. Both went to the model (6 Dec)."""
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        from ..voice import personality as _pers
        text = str(getattr(ev, "text", "") or "")
        if getattr(self, "_remarker", None) is None:
            self._remarker = _pers.Persona()
        p = self._remarker
        if self._HUMOR_DOWN.match(text):
            lvl = p.set_humor(0 if re.search(r"stop\s+joking|serious", text, re.I) else p.humor - 1)        # "no more jokes" / "more jokes" are the joke dial's (dial.py)
        elif self._HUMOR_UP.match(text):
            lvl = p.set_humor(p.humor + 1 if p.humor < 3 else 3)
        elif self._HUMOR_Q.match(text):
            self._wonder_say(ev, type("R", (), {"say": f"My humour is set to {p.humor} of 3: {_pers.HUMOR_WORDS[p.humor]}.", "outcome": "desktop"})())
            return True
        else:
            return False
        self.brain.tone_note = _pers.HUMOR_NOTE[lvl]
        say = {0: "Okay, serious from now on -- no jokes.", 1: "Okay, mostly serious.", 2: "Okay, back to normal.", 3: "Okay, I'll be a bit more playful."}[lvl]
        self._wonder_say(ev, type("R", (), {"say": say + f" (Humour {lvl} of 3.)", "outcome": "desktop"})())
        return True

    _SAY_AGAIN = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:what|wha|huh|sorry)\s*[?!.]*\s*$", re.I)       # "say that again", "pardon", "come again" are the context's (context.py)

    def _say_again_request(self, ev, now: float) -> bool:
        """"What?" / "huh?" / "come again?" within a minute of ASH speaking: its last line, said again, by rule. 3 Dec 11:20, 11:22, 12:07: "what?" went to the model,
        which answered something new instead of repeating what it had said. Long after ASH spoke, it is left to the other rules."""
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        text = str(getattr(ev, "text", "") or "")
        if not self._SAY_AGAIN.match(text):
            return False
        last = str(getattr(self, "_last_out", "") or "").strip()
        if not last or now - float(getattr(self, "_last_out_at", 0.0) or 0.0) > 60.0:
            return False
        if re.match(r"^(?:Sorry\?|I only caught part)", last):
            return False                                     # a question back: not a line to repeat
        self._wonder_say(ev, type("R", (), {"say": last if last.startswith("I said: ") else "I said: " + last, "outcome": "desktop"})())
        return True

    # Said when the model is slow. Different each time and never the one just used; in character, not a status line.
    _CUES = ("On it.", "Give me a second.", "Hmm, let me chew on that.", "Beep boop, thinking.", "One sec.",
             "Let me see.", "Ooh. Okay, hold on.", "Working on it.")

    # The second line, at half a minute. It was 12 s, so every slow answer got two cue lines eight seconds apart (5 Dec 22:51: 'Beep boop, thinking.' then
    # 'Still working on it...' then the answer): one line is enough until it has really been a while.
    STILL_THINKING_S = 30.0

    def _thinking_cue(self, to_ash: bool):
        """A person asked something and the model is slow: say so after a few
        seconds instead of leaving a silent face. Returns the timer to cancel."""
        wait = float(getattr(self.cfg, "think_cue_s", 0) or 0)
        if not to_ash or wait <= 0:
            return None
        if getattr(self, "repair", None) is not None and self.repair.active(self.clock()):
            return None                          # a filler ("Let me see.") to someone who is frustrated with the waiting is one more thing to wait through
        import random as _random
        last = getattr(self, "_cue_last", "")
        line = _random.choice([c for c in self._CUES if c != last] or list(self._CUES))
        self._cue_last = line
        self._cue_fired = False

        cues = _Cues()

        def fire():
            if cues.cancelled:
                return
            self._cue_fired = True
            try:
                self.response_sink(line, {"addressed": True, "source": "cue", "outcome": "thinking_cue",
                                          "pathway": "cue", "attention": {}})
            except Exception:
                logger.debug("Thinking cue failed", exc_info=True)
            later = type(self).STILL_THINKING_S - wait
            if later > 0:
                cues.add(threading.Timer(later, still))

        def still():
            # 26 Nov: "Beep boop, thinking." and then five minutes of nothing. Once, at half a minute, it is said that it is still going, and why.
            if cues.cancelled:
                return
            try:
                why = self._why_no_model()
                # When the machine is why it is slow, say what else there is: 26 Nov "can my pc run gta 6" waited 300 s twice, then went to Gemini.
                self.response_sink("Still working on it." + why + (" Say \u201cask Gemini\u201d and I'll hand it over." if why else "") + (self._big_model_hint() if why else "") + " Say “stop” to drop it.",
                                   {"addressed": True, "source": "cue", "outcome": "thinking_cue", "pathway": "cue", "attention": {}})
            except Exception:
                logger.debug("Still-thinking cue failed", exc_info=True)

        cues.add(threading.Timer(wait, fire))
        return cues

    def _follow_mood(self, now: float):
        """The brain ran its sentiment model on what the user just asked: fold
        that into the mood the free moments and the wonderer go by. Only a
        reading from this turn counts (not one left over from an earlier one)."""
        ls = getattr(self.brain, "last_sentiment", None)
        if not isinstance(ls, dict) or self.moments is None:
            return
        if ls.get("t") == self._mood_seen:
            return
        self._mood_seen = ls.get("t")
        self.moments.note_mood(mood_of(ls), now)
        try:
            self._ustate().note_mood(mood_of(ls))
        except Exception:
            logger.debug("user mood failed", exc_info=True)

    def _voice_command(self, ev, now: float) -> bool:
        """What the console's buttons do, said out loud. True if spent."""
        if not self._user_source(ev):
            return False
        from src.senses.mic import MicrophoneSensor
        text = MicrophoneSensor.strip_address(str(getattr(ev, "text", "") or ""))
        if self._asks_feelings(text):
            return False                       # "what's your emotional status" is how ASH feels, not the CPU and battery
        pend = getattr(self, "_shutdown_asked", None)
        if pend is not None and now - pend > 90.0:
            # Too late to say yes. It was 30 s, shorter than the 45 s follow-up window around any other question: a 'ye' 42 seconds later
            # went to the model.
            self._shutdown_asked = pend = None
        elif pend is not None and not self._meant_for_ash(ev):
            pend = None            # a line from the room in between (a TV, a classmate) neither confirms nor cancels it
        if pend is not None:
            self._shutdown_asked = None
            confirmed = False
            if self._meant_for_ash(ev):
                from ..nlu import yesno
                cmd0 = voicectl.parse(text)
                # any ordinary yes, or saying "shut down" again
                confirmed = yesno.is_yes(text) or getattr(cmd0, "name", "") in ("shutdown", "restart")
                if not confirmed and yesno.is_no(text):
                    # 6 Dec live run: the "no" cleared the question and then went on to the model, which answered "I don't know that one."
                    return self._control_say(ev, "Okay, I'll stay on." if not getattr(self, "_restart_wanted", False) else "Okay, no restart.")
            if confirmed:
                restart = bool(getattr(self, "_restart_wanted", False))
                req = getattr(self, "request_restart", None) if restart else getattr(self, "request_shutdown", None)
                if restart and req is None:
                    return self._control_say(ev, "I can't restart myself from here -- use the console's stop and start me again.")
                if req is None:
                    return self._control_say(ev, "I can't switch myself off from here -- use the console's stop, or "
                                                 "Ctrl-C where I'm running.")
                self._control_say(ev, "Restarting. Back in a minute." if restart else "Shutting down. Bye.")
                if restart:
                    self._notices(restart_at=time.time())          # so the next start can say "I'm back."
                with self._cancel_lock:                  # an answer still being worked out is not said after "Bye."
                    if self._thinking:
                        self._cancelled = True
                try:
                    req()
                except Exception:
                    logger.exception("Shutdown request failed")
                return True
        timed = quiet_mod.parse(text, now)
        if timed is not None:
            until, phrase = timed
            self.gate.mute(True)
            self._quiet_until = until
            self._quiet_epoch = self.gate.mute_epoch
            return self._control_say(ev, f"Okay, quiet until {phrase}. I'll answer if you ask me something, "
                                         "and I'll be back on my own then.")
        cmd = voicectl.parse(text)
        if cmd is not None and cmd.name == "privacy_off" and not getattr(self.privacy, "paused", False) and re.match(
                r"^\s*(?:please\s+)?(?:resume|un-?pause)\b", text, re.I):
            # privacy was not on: "resume" / "unpause" is the music (media rules come later in the chain) -- but "resume listening" is the microphone's pair of "pause listening"
            # (live run, real model: it went to the model, "I'm ready to resume listening.", with nothing switched on)
            cmd = voicectl.parse("start listening") if re.search(r"\blistening\b", text, re.I) else None
        many = voicectl.parse_many(text)
        if many and (cmd is None or len(many) > 1):
            # several devices in one line, or a short wording the single rules do not know ("cam off")
            if any(c.name.endswith("_on") for c in many) and not self._meant_for_ash(ev):
                return False                 # overheard: only ever makes ASH more private
            dev = {"mic": ("microphone", "microphone"), "camera": ("camera", "camera")}
            parts = []
            for c in many:
                kind, direction = c.name.rsplit("_", 1)
                sensor, label = dev[kind]
                if self.periphery.sensors.get(sensor) is None:
                    parts.append(f"There's no {label} set up on this machine.")
                    continue
                ok, why = self.set_sensor(sensor, direction == "on")
                cap = label[0].upper() + label[1:]
                parts.append(f"{cap} {direction}." if ok else (f"Privacy mode is on -- turn it off first (\u201cprivacy off\u201d), then the {label}."
                                                              if why == "privacy mode is on" else f"I couldn't switch the {label} {direction}: {why}."))
            self.stats["voice_commands"] = self.stats.get("voice_commands", 0) + 1
            return self._control_say(ev, " ".join(parts))
        if cmd is None and getattr(self, "_last_face", None) and now - self._last_face[1] <= 120.0 and text.strip(" .!?").lower() in voicectl.FACES:
            cmd = voicectl.Command("face", voicectl.FACES[text.strip(" .!?").lower()])      # a bare "angry" right after a face is the next face
        if cmd is None and voicectl.AGAIN.match(text) and getattr(self, "_last_face", None) and now - self._last_face[1] <= 90.0:
            cmd = voicectl.Command("face", self._last_face[0])        # "Again." after a face: the same face
        if cmd is None and not self._owned_elsewhere(text) and __import__("src.daemon.devices.machine", fromlist=["parse"]).parse(text) is None and self._feel_or_status(text) == "status":   # "what takes the most memory" is the machine rule's, not the status line
            cmd = voicectl.Command("status")                     # worded unlike the rule ("is the battery low"), but by meaning it asks for the numbers
        elif cmd is not None and cmd.name == "status":
            c = self._choosers.get("feelings")
            if c is not None:
                c.learn(text, "status")
        if cmd is None:
            return False
        harmless = cmd.name in ("face", "faces", "status")
        if (cmd.turns_on and not self._meant_for_ash(ev)
                and not (harmless and address.conversation.openness(now) > 0.1)):
            return False                     # overheard: only ever makes ASH more private
        sensors = self.periphery.sensors
        name = cmd.name

        def toggle(sensor: str, on: bool, label: str) -> str:
            cap = label[0].upper() + label[1:]
            if sensors.get(sensor) is None:
                return f"There's no {label} set up on this machine."
            ok, why = self.set_sensor(sensor, on)
            if ok:
                return f"{cap} {'on' if on else 'off'}."
            if why == "privacy mode is on":
                return f"Privacy mode is on -- turn it off first (“privacy off”), then the {label}."
            return f"I couldn't switch the {label} {'on' if on else 'off'}: {why}."

        if name == "privacy_on":
            self.privacy.pause("voice")
            say = ("Privacy mode on -- the microphone, camera and screen are off. Type \u201cprivacy off\u201d in "
                   "the console, or press Resume, to turn them back on.")
        elif name == "privacy_off":
            self.privacy.resume()
            say = "Privacy mode off -- sensors are back on."
        elif name == "mic_off":
            say = toggle("microphone", False, "microphone")
            if say == "Microphone off.":
                say = "Microphone off. Use its button in the console, or type \u201cturn on the mic\u201d, to bring it back."
        elif name == "mic_on":
            say = toggle("microphone", True, "microphone")
        elif name in ("camera_on", "camera_off"):
            say = toggle("camera", name == "camera_on", "camera")
        elif name in ("screen_on", "screen_off"):
            say = toggle("screenshot", name == "screen_on", "screen capture")
        elif name in ("voice_off", "voice_on"):
            sp = self._speaker()                 # the same switch as the console's voice button (service.py)
            if sp is None or not hasattr(sp, "set_voice_off"):
                say = "There's no voice to turn off here -- my replies are text already."
            else:
                sp.set_voice_off(name == "voice_off")
                say = ("Voice off -- my replies show as text only. Say \u201cvoice on\u201d to bring it back." if name == "voice_off"
                       else "Voice on -- I'm speaking my replies again.")
        elif name == "sleep":
            already = bool(getattr(self.gate, "muted", False))          # done already: said, not done again (175 in ideas-2026-12-06-more.md)
            self.gate.mute(True)
            say = ("I'm already quiet. Say \u201cwake up\u201d when you want me back." if already
                   else "Going quiet -- I won't bring anything up. Say \u201cwake up\u201d when you want me back.")
        elif name == "wake":
            already = not bool(getattr(self.gate, "muted", False)) and getattr(self, "_quiet_until", None) is None
            self.gate.mute(False)
            self._quiet_until = None
            say = "I'm already here." if already else "I'm back."
        elif name == "shutdown":
            self._shutdown_asked = now
            self._shutdown_nudged = False
            self._restart_wanted = False
            say = "Shut ASH down completely? Say yes to confirm."
        elif name == "restart":
            self._shutdown_asked = now
            self._shutdown_nudged = False
            self._restart_wanted = True
            say = "Restart ASH? It takes about a minute to come back. Say yes to confirm."
        elif name == "face":
            face = getattr(self, "face", None)
            player = getattr(face, "player", None)
            if player is None or cmd.arg not in getattr(player, "library", {}):
                say = "My face isn't running right now."
            elif (not player.play(cmd.arg, force=True)
                  or getattr(getattr(player, "current", None), "name", cmd.arg) != cmd.arg):
                say = "I couldn't make that face just now."
            else:
                self._last_face = (cmd.arg, now)
                say = "Like this." if cmd.arg != "wink" else "\U0001F609"
        elif name == "face_mix":
            # 28 Nov: "try a mix of faces" got one face and "Like this." three times. Four different ones, one after another.
            import random as _random
            player = getattr(getattr(self, "face", None), "player", None)
            hidden = {"boot", "shutdown", "idle", "blink", "double_blink", "speaking", "listening", "processing", "error", "sleeping"}
            lib = [n for n in sorted(getattr(player, "library", {}) or {}) if n not in hidden]
            if player is None or not lib:
                say = "My face isn't running right now."
            else:
                picks = _random.sample(lib, min(4, len(lib)))

                def _run_mix():
                    for n in picks:
                        try:
                            player.play(n, force=True)
                        except Exception:
                            pass
                        time.sleep(1.8)
                threading.Thread(target=_run_mix, daemon=True, name="ash-face-mix").start()
                self._last_face = (picks[0], now)
                say = "Here goes: " + ", ".join(n.replace("_", " ") for n in picks) + "."
        elif name == "faces":
            player = getattr(getattr(self, "face", None), "player", None)
            lib = sorted(getattr(player, "library", {}) or {})
            hidden = {"boot", "shutdown", "idle", "blink", "double_blink", "speaking", "listening", "processing", "error",
                      "sleeping"}
            shown = [n.replace("_", " ") for n in lib if n not in hidden]
            say = ("I can look " + ", ".join(shown[:-1]) + " and " + shown[-1] + ". Say \u201clook surprised\u201d or "
                   "\u201csmile\u201d.") if shown else "My face isn't running right now."
        elif name == "status":
            active = [s.name for s in self.periphery.active_sensors()] if hasattr(self.periphery, "active_sensors") \
                else [n for n, s in sensors.items() if getattr(getattr(s, "state", None), "value", "") == "active"]
            say = voicectl.status_line(voicectl.read_stats(), active, bool(getattr(self.gate, "muted", False)),
                                       bool(self.privacy.paused))
        else:
            return False
        if cmd.seconds and not re.match(r"(?:There's no|I couldn't|Privacy mode is on)", say):
            self._timed_back = [x for x in getattr(self, "_timed_back", []) if x[1] != name] + [(now + cmd.seconds, name)]
            mins = cmd.seconds / 60.0
            span = f"{int(round(mins))} minute{'s' if round(mins) != 1 else ''}" if mins >= 1 else f"{int(cmd.seconds)} seconds"
            say = say.split(" Use its button")[0].split(" Type")[0].split(" Say \u201cvoice on")[0].rstrip(".") + f". I'll turn it back on in {span}."
        self.stats["voice_commands"] = self.stats.get("voice_commands", 0) + 1
        return self._control_say(ev, say)

    def _control_say(self, ev, say: str) -> bool:
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        return True

    def _speech_step(self, ev, now: float) -> bool:
        """"Stop", "the short version", "keep it short". True if spent."""
        if not self._user_source(ev):
            return False
        text = str(getattr(ev, "text", "") or "")
        sp = self.periphery.actuators.get("speak")
        talking = bool(sp is not None and (getattr(sp, "speaking", False)
                                           or time.time() - getattr(sp, "ended_at", 0.0) <= self.speech.stop_grace_s))
        if wants_shutup(text) and (getattr(ev, "addressed", False) or talking or self._thinking or self._meant_for_ash(ev)):
            if sp is not None and hasattr(sp, "stop"):
                sp.stop()
            if self._thinking:
                self.cancel_thinking(speak=False)
            self.speech.stats["stopped"] += 1
            self._last_why = {"kind": "stopped"}
            return True                      # said in any words, with or without the rest of the sentence: quiet, and nothing said back
        if wants_stop(text, talking):
            if sp is not None and hasattr(sp, "stop"):
                sp.stop()
            self.speech.stats["stopped"] += 1
            self._last_why = {"kind": "stopped"}
            return True                      # nothing said back: the point was quiet
        if self._thinking and (wants_cancel(text) or re.fullmatch(r"\W*(?:(?:hey\s+)?ash[,\s]+)?(?:please\s+)?(?:stop(?:\s+(?:it|that|thinking))?|that'?s\s+enough|enough)\W*", text.strip(), re.I)):
            self.cancel_thinking()            # "stop" while an answer is being worked out drops it (the "still working" line says so)
            return True
        if wants_short(text):
            if sp is not None and hasattr(sp, "stop"):
                sp.stop()
            say = self.speech.short_version(now)
            self._speech_say(say, "short", short_version=True)
            return True
        b = wants_brief(text)
        if b is not None:
            self.speech.set_brief(b)
            try:
                dial = self._ustate().set_dial(text, now)       # the same words set how much ASH volunteers (userstate.py)
            except Exception:
                dial = None
            self._speech_say(dial or ("Okay, I'll keep it short." if b else "Okay, full answers again."), "brief")
            return True
        return False

    def cancel_thinking(self, speak: bool = True) -> bool:
        """"Never mind" (said, or the button): the answer being worked out is abandoned NOW -- the request to the model is
        cut loose so the loop is free at once, nothing is said when it ends, and saying it twice says nothing twice."""
        with self._cancel_lock:
            if not self._thinking:
                return False
            if self._cancelled:
                return True                               # already dropped: no second "dropped it"
            self._cancelled = True
            try:
                from tools.LLM import cancel_inflight
                cancel_inflight()                         # inside the lock: the answer's own clean-up cannot run between
            except Exception:
                logger.debug("could not cut the model request loose", exc_info=True)
        sp = self.periphery.actuators.get("speak")
        if sp is not None and hasattr(sp, "stop"):
            try:
                sp.stop()
            except Exception:
                logger.debug("stopping speech failed", exc_info=True)
        if speak:                                         # the console's button is its own answer: nothing said aloud (a lecture)
            # 26 Nov "Okay -- dropped it." seven times, each a second or two after the question: a quick one gets a nod and "Okay.".
            started = float(getattr(self, "_think_started", 0.0) or 0.0)
            quick = started > 0.0 and 0.0 <= time.time() - started <= 8.0
            if quick:
                try:
                    if getattr(self, "face", None) is not None and hasattr(self.face, "_play"):
                        self.face._play("acknowledge", force=True)               # (the face has no "nod" animation: its small yes is "acknowledge")
                except Exception:
                    logger.debug("no nod", exc_info=True)
            self._speech_say("Okay." if quick else "Okay -- dropped it.", "cancel")
        return True

    def _speech_say(self, say: str, outcome: str, short_version: bool = False):
        self._last_why = {"kind": "answered"}
        meta = {"addressed": True, "source": "speech", "attention": None, "pathway": "speech",
                "outcome": outcome}
        if short_version:
            meta["short_version"] = True
        try:
            self.response_sink(say, meta)
            address.conversation.note_ash_spoke(self.clock())
            self.gate.note_user_turn()
        except Exception:
            logger.exception("Response sink failed")

    def _availability(self, now: float, idle_s: Optional[float]):
        """Can the user be spoken to right now? Kept as `self._avail`; `self._free_since` is when they last became free."""
        from ..companion.availability import judge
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

    def _free_to_talk(self, now: float) -> bool:
        """They are present, not in the middle of anything, and have been for a few seconds: a free moment, whether or not a
        stretch of typing came before it."""
        if self.cfg.free_after_s <= 0:
            return False
        a = self._avail
        return bool(a is not None and a.free and self._free_since is not None and now - self._free_since >= self.cfg.free_after_s)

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
        from ..companion.tail import Tails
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
        from .. import jarvis
        jarvis.pending_set(self, "look into " + topic, lambda t=topic: (r.ask(t, self.clock()) or f"Looking into {t}."), self.clock(), no="Okay.")
        return f"Want me to look into {topic} more and tell you what I find?"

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
