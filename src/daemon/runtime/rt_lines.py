"""AmbientRuntime: lines (moved from ambient.py)."""

from __future__ import annotations

import logging
from typing import Any
from typing import Dict
from src.senses.base import SensorEvent
from src.brain.corrections import default as _corrections
from ..memory import knowledge_base as _wm
from ..memory import knowing as knowing_mod
from ..agenda import net as net_mod
import os
import re
from src.brain.corrections import read_correction
from ..memory import remember as remembering
from ..voice import voicectl
from .rt_common import REPHRASED
from .rt_common import _similar
from src.senses import address
import time

logger = logging.getLogger("ash.daemon.ambient")


class LinesMixin:
    # A line that stops on a word nothing can end on ("What's the latest update on", "tell me about the"): the recogniser cut the end off, or the person
    # did. It went to the model, which answered a guess in 47 s. Asked what the rest was, once, by rule.
    # One-word lines that mean something on their own (a game, the music, a timer, the model may want them): never met with "Sorry?".
    _ONE_WORD_OK = frozenset("stop enough pause play next previous skip cancel continue resume again more help louder quieter mute unmute back "
                             "done wait hold quiet silence sorry huh pardon higher lower hint repeat start finish exit quit adios bye goodbye ciao cheers".split())

    _DANGLING = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:.+\s)?(?:on|of|about|for|to|the|a|an|with|in|at|and|or|but|from|by|my|into|onto|which|who|whom|whose|if|because|since|while|than|what|how|when|where|why|our|their)\s*[.,\-\u2026]*\s*$", re.I)

    _BARE_VERB = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:please|ok(?:ay)?|now)[,\s]+)?(?P<v>switch|open|close|play|search|look\s+up|remind\s+me|turn\s+on|turn\s+off|"
                            r"show\s+me|find|start)(?:\s+(?:to|it\s+to|for))?(?:[,\s]+(?:ash|please))?\s*[.!?\u2026]*\s*$", re.I)

    def _dangling_request(self, ev, now: float) -> bool:
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        text = str(getattr(ev, "text", "") or "").strip()
        bare = self._BARE_VERB.match(text)
        if bare:
            # "Ash, Switch." (26 Nov) -- a command with nothing after it: asked what for, once.
            verb = bare.group("v").lower()
            say = {"switch": "Switch to what?", "open": "Open what?", "close": "Close what?", "play": "Play what?", "search": "Search for what?",
                   "look up": "Look up what?", "remind me": "Remind you about what?", "turn on": "Turn on what?", "turn off": "Turn off what?",
                   "show me": "Show you what?", "find": "Find what?", "start": "Start what?"}.get(re.sub(r"\s+", " ", verb), "What should I do?")
            if getattr(self, "_told_dangling", None) == text.lower():
                return False
            self._told_dangling = text.lower()
            self._wonder_say(ev, type("R", (), {"say": say, "outcome": "moment"})())
            self._last_why = {"kind": "asked", "query": text[:80]}
            return True
        words = text.split()
        mic = str(getattr(ev, "source", "") or "").lower() == "microphone"
        conf = (getattr(ev, "meta", None) or {}).get("asr_conf")
        try:
            doubtful = conf is not None and float(conf) < -0.35
        except (TypeError, ValueError):
            doubtful = False
        if (mic and doubtful and len(words) == 1 and re.fullmatch(r"[A-Za-z][A-Za-z'\-]{2,}[.!]?", text)
                and re.sub(r"[.!]+$", "", text).lower() not in type(self)._ONE_WORD_OK):
            # One word heard, the recogniser unsure of it, and taken by nothing ("Luxibrize." went to the model, 26 Nov): asked again once; said
            # again, it goes on. A real word said alone with a sure hearing ("Later.") goes on as before.
            if getattr(self, "_told_dangling", None) == text.lower():
                return False
            self._told_dangling = text.lower()
            self._wonder_say(ev, type("R", (), {"say": "Sorry?", "outcome": "moment"})())
            self._last_why = {"kind": "asked", "query": text[:80]}
            return True
        # A short line the recogniser was unsure of, that no rule took: 5 Dec 22:51 "Ash, he careful." (most likely "be careful") went to the model, which answered
        # "He careful? That's one way to put it" 47 s later. Said back what was heard and asked again, once; said again, it goes on.
        from src.senses.mic import MicrophoneSensor
        body = MicrophoneSensor.strip_address(text) or text
        try:
            unsure = conf is not None and float(conf) < -0.55
        except (TypeError, ValueError):
            unsure = False
        if mic and unsure and 2 <= len(body.split()) <= 4 and not body.rstrip().endswith("?"):
            if getattr(self, "_told_dangling", None) == text.lower():
                return False
            self._told_dangling = text.lower()
            self._wonder_say(ev, type("R", (), {"say": f"I'm not sure I heard that right -- I got \u201c{body.strip(' .!')}\u201d. Can you say it again?", "outcome": "moment"})())
            self._last_why = {"kind": "asked", "query": text[:80]}
            return True
        # Whisper's own "..." at the end: it stopped mid-sentence ("What are the biomarkers that tend to...", "can I be here on..." -- both went to the
        # model). That is a cut whatever the words before it.
        cut = mic and text.endswith(("...", "\u2026")) and len(words) <= 14
        if not cut and re.search(r"\b(?:i'?m|i\s+am|i'?ve\s+got|i\s+have\s+got|we'?re|it'?s|that'?s|you'?re|i\s+got)\s+(?:on|in|at|with)\s*[.,]?\s*$", text, re.I):
            return False                    # "close the tab I'm on", "what's this clip I've got on": a whole line that ends on a preposition
        bare_how = bool(re.match(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:and\s+|so\s+)?how\s+(?:to|do\s+i|do\s+you|can\s+i)\W*$", text, re.I))     # 6 Dec live run: a bare "how to" went to the model
        if not bare_how and (not (3 <= len(words) <= (14 if cut else 10)) or text.endswith(("?", "!")) or not (cut or self._DANGLING.match(text))):
            return False
        low = [re.sub(r"[^\w']+", "", w).lower() for w in words]
        if not cut and not bare_how and low[-1] not in ("the", "a", "an", "and", "or", "but", "my", "of", "into", "onto", "if", "what", "how", "when", "where", "why", "which", "who", "because", "since", "while", "than", "our", "their") and (set(low) & {"i", "you", "we", "it", "they", "he", "she", "am", "are", "is", "was", "do", "does", "did"}):
            return False                    # "what port am I on" / "who are you talking to": a whole question that happens to end on a preposition
        if getattr(self, "_told_dangling", None) == text.lower():
            return False                                    # said the same cut-off line again: let it through
        self._told_dangling = text.lower()
        self._dangling_at = self.clock()
        self._dangling_text = text
        last = re.sub(r"[^\w']+$", "", words[-1]).lower()
        say = {"on": "On what? I lost the end of that.", "about": "About what? I lost the end of that.", "of": "Of what? I lost the end of that.",
               "for": "For what? I lost the end of that.", "to": "To what? I lost the end of that.", "with": "With what? I lost the end of that.",
               "from": "From what? I lost the end of that."}.get(last, "I only caught part of that -- say the rest?")
        if bare_how or (last == "to" and len(words) >= 2 and re.sub(r"[^\w']+", "", words[-2]).lower() == "how"):
            say = "How to do what? I lost the end of that."
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "moment"})())
        self._last_why = {"kind": "asked", "query": text[:80]}
        return True

    # How unsure (average log-probability, 0 = certain) a heard line may be and still be kept as something the person told ASH.
    UNSURE_LOGPROB = -0.6

    def _heard_unsure(self, ev) -> bool:
        conf = (getattr(ev, "meta", None) or {}).get("asr_conf")
        try:
            return conf is not None and float(conf) < type(self).UNSURE_LOGPROB
        except (TypeError, ValueError):
            return False

    def _project_statement(self, ev, text: str, now: float) -> bool:
        """'I'm working on this diagram for my relational database' -> the project 'relational database' with a note 'working on the diagram'; and right after,
        'It's for non relational database class actually' -> that project renamed. Said back, so what was kept is never a surprise."""
        from ..memory import projects
        from src.senses.mic import MicrophoneSensor
        body = MicrophoneSensor.strip_address(text) or text
        w = projects.working_on(body)
        fix = None if w else projects.corrected_for(body)
        last = getattr(self, "_project_said", None)
        if w is None and (fix is None or last is None or now - last[1] > 900.0):
            return False
        if getattr(self, "projects", None) is None:
            base = getattr(self.cfg, "corpus_path", None)
            self.projects = projects.Projects(os.path.join(os.path.dirname(base), "projects.json") if base else None, clock=lambda: self.clock())
        pj = self.projects
        if w is not None:
            name = w["project"]
            if pj.find(name) is None:
                pj.create(name)
            pj.add(name, "note", f"working on the {w['item']}")
            self._project_said = (name, now)
            say = f"Got it: the {w['item']} is for {name}. I've kept it under that project."
        else:
            new = pj.rename(last[0], fix) or last[0]
            self._project_said = (fix, now)
            say = f"Got it: it's for {fix}, not {last[0]}. I've changed the project's name."
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        self._last_why = {"kind": "asked", "query": text[:80]}
        return True

    def _statement_request(self, ev, now: float) -> bool:
        """The user says what they are doing ("I'm just building my custom hardware chip"): acknowledged in a line, and kept as what they
        said -- by rule, with no model (statements.py). The last rule but one, so everything with a use for the line has had it first."""
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        text = str(getattr(ev, "text", "") or "")
        if self._heard_unsure(ev):
            return False                          # not kept as what they said: the recogniser was not sure that is what they said
        if self._project_statement(ev, text, now):
            return True
        st = getattr(self, "_statements", None)
        if st is None:
            from ..companion.statements import SEEDS, Statements
            st = self._statements = Statements(chooser=self.chooser("statement", SEEDS, accept=0.72, margin=0.12), clock=lambda: self.clock())
        try:
            from src.senses.mic import MicrophoneSensor
            say = st.hear(MicrophoneSensor.strip_address(text) or text)
        except Exception:
            logger.exception("Statements failed")
            return False
        if not say:
            return False
        try:
            # Kept as what was said: the model path wrote the turn to memory, and a rule that answers must not make it vanish.
            self.brain.memory.commit_turn(text, say, str(getattr(self.brain, "user", "") or "user"), str(getattr(self.brain, "name", "") or "ASH"),
                                          importance=0.45)
            self._kept_turn = text.strip()
        except Exception:
            logger.debug("statement not written to memory", exc_info=True)
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "moment"})())
        self._last_why = {"kind": "asked", "query": text[:80]}
        return True

    # Speech recognition turns "sister" into "assistant" (8 Dec: "Linda is my sister" was heard as "Linda is my assistant"); a person
    # introduced as someone's assistant is asked about once rather than kept as heard.
    _ROLE_HEARD = {"assistant": "sister", "assistance": "sister", "resistant": "sister"}

    _BARE_ROLE = re.compile(r"^\W*(?i:(?:hey\s+)?ash[,\s]+)?(?i:remember\s+(?:that\s+)?)?(?P<n>[A-Z][a-z'\-]{1,19})\s+is\s+my\s+(?P<r>[a-z]{3,14})\s*[.!]*\s*$")

    _NOT_NAMES = {"This", "That", "He", "She", "It", "There", "Here", "Who", "What", "Ash", "Everything", "Nothing", "Something"}

    def _role_statement(self, ev, now: float) -> bool:
        """"Linda is my sister", said plainly (without "remember"), is kept; "Linda is my assistant" is offered back as "Did you mean sister?",
        and a yes keeps the sister. Nothing is kept as the wrong word."""
        w = self.wonder
        if w is None or not self._user_source(ev) or self._is_guest(ev):
            return False
        text = str(getattr(ev, "text", "") or "").strip()
        pend = getattr(self, "_role_offer", None)
        if pend and now - pend["at"] <= 120:
            from ..nlu import yesno
            if yesno.is_yes(text) or yesno.is_no(text):
                self._role_offer = None
                if not yesno.is_yes(text):
                    return self._role_say(ev, "Okay, I won't keep that.")
                done = remembering.remember(w.kb, f"remember {pend['n']} is my {pend['r']}", str(getattr(self.brain, "user", "") or ""))
                if done is None:
                    return False
                say, undo = done
                if undo is not None:
                    self.undo.push(say.replace("Got it -- ", "").rstrip("."), undo, now)
                return self._role_say(ev, say)
        m = self._BARE_ROLE.match(text)
        if not m or m.group("n") in self._NOT_NAMES or not self._meant_for_ash(ev):
            return False
        n, r = m.group("n"), m.group("r").lower()
        if r in self._ROLE_HEARD:
            self._role_offer = {"n": n, "r": self._ROLE_HEARD[r], "at": now}
            return self._role_say(ev, f"Did you mean {n} is your {self._ROLE_HEARD[r]}? I heard \u201c{r}\u201d.")
        from ..memory.wondering import ROLE_CANON
        if r not in ROLE_CANON:
            return False
        if self._heard_doubtful(ev):                                   # the encoding gate: a fact heard unsurely is confirmed before it is kept
            self._role_offer = {"n": n, "r": r, "at": now}
            return self._role_say(ev, f"Did I hear that right -- {n} is your {r}?")
        done = remembering.remember(w.kb, f"remember {n} is my {r}", str(getattr(self.brain, "user", "") or ""))
        if done is None:
            return False
        say, undo = done
        if undo is not None:
            self.undo.push(say.replace("Got it -- ", "").rstrip("."), undo, now)
        return self._role_say(ev, say)

    _COMMAND_VERBS = frozenset("switch open close shut turn play pause stop search mute unmute go show start launch restart lock skip next resume quit exit remind set cancel forget remember learn find read look take call send delete undo".split())

    def _plain_question(self, ev) -> None:
        """A question in a polite wrapper is asked plainly before any rule sees it (commands.plain_question; 152 in ideas-2026-12-06-more.md): "can you tell me what
        time it is", "do you know what the date is", "I was wondering what day it is" all went to the model, or were read as a question about what ASH can do. The
        words as said are kept in meta["heard_as"]."""
        if not self._user_source(ev) or self._is_guest(ev):
            return
        try:
            from ..nlu.commands import plain_question
            text = str(getattr(ev, "text", "") or "")
            q = plain_question(text)
        except Exception:
            return
        if q:
            ev.meta = {**dict(getattr(ev, "meta", None) or {}), "heard_as": (getattr(ev, "meta", None) or {}).get("heard_as") or text, "plain": q}
            ev.text = q

    def _expected_phrase(self, ev) -> None:
        """ASH's last line told the person exactly what to say ('Say \u201copen Claude\u201d'); within 40 s a spoken line that sounds like it is taken as it, and as said to
        ASH. 5 Dec 23:45: 'Claude isn't open. Want me to open it? Say "open Claude".' -- 'Organ, Claude.' was heard, scored as not for ASH, and the person had to say it again."""
        if str(getattr(ev, "source", "") or "").lower() != "microphone" or not self._user_source(ev) or self._is_guest(ev):
            return
        meta = dict(getattr(ev, "meta", None) or {})
        try:
            close = float((meta.get("address") or {}).get("confidence", 0.0)) >= 0.3
        except (TypeError, ValueError, AttributeError):
            close = False
        # Overheard speech never becomes a command because it happens to match ("send it", "look around" from a video): only a line the address score
        # already found close to being for ASH (the 5 Dec 'Organ, Claude.' was 0.48) is taken as said to it.
        last = str(getattr(self, "_last_out", "") or "")
        if not last or self.clock() - float(getattr(self, "_last_out_at", 0.0) or 0.0) > 40.0:
            return
        phrases = re.findall(r"[Ss]ay\s+[\u201c\"]([^\u201d\"]{2,40})[\u201d\"]", last)
        if not phrases:
            return
        import difflib
        text = str(getattr(ev, "text", "") or "")
        norm = lambda x: re.sub(r"[^a-z0-9 ]", "", x.lower()).strip()                       # noqa: E731
        heard = norm(re.sub(r"^\W*(?:hey\s+)?ash[,\s]+", "", text, flags=re.I))
        best = max(phrases, key=lambda p: difflib.SequenceMatcher(None, heard, norm(p)).ratio())
        score = difflib.SequenceMatcher(None, heard, norm(best)).ratio()
        if heard and heard != norm(best) and score >= 0.72 and abs(len(heard.split()) - len(norm(best).split())) <= 1:
            ev.meta = {**meta, "heard_as": text, "expected": best}
            ev.text = best
            if close:
                ev.addressed = True
        elif heard == norm(best) and close:
            ev.addressed = True                                  # said exactly as asked, and already close to being for ASH

    def _carry_and(self, ev) -> None:
        """"What time is it?" -> "and in Tokyo?": the last line, with the new place or time, read as the whole question (followup.carry; 156). Within 90 s only."""
        if not self._user_source(ev):
            return
        prev = getattr(self, "_prev_line_before", None)
        if not prev or self.clock() - float(prev[1]) > 90.0:
            return
        from ..nlu import followup
        out = followup.carry(str(prev[0]), str(getattr(ev, "text", "") or ""))
        if out:
            ev.meta = {**dict(getattr(ev, "meta", None) or {}), "carried": str(getattr(ev, "text", ""))}
            ev.text = out
            ev.addressed = True

    def _join_cut_line(self, ev) -> None:
        """The rest of a line ASH asked about ("Ash, learn from Google how to..." -> "How to do what?" -> "fix laptops") is joined to the cut part and read as one request. Before this
        the cut line was dropped and the answer was read alone (5 Dec 23:12-23:13). Only within 25 s, a short reply, and not when the reply starts the same request again."""
        cut = getattr(self, "_dangling_text", None)
        if not cut:
            return
        self._dangling_text = None
        if not self._user_source(ev) or self.clock() - float(getattr(self, "_dangling_at", 0.0) or 0.0) > 25.0:
            return
        text = str(getattr(ev, "text", "") or "").strip()
        head = re.sub(r"[.\u2026\s]+$", "", cut).strip()
        words = text.split()
        if not (1 <= len(words) <= 8) or "?" in text or not head:
            return
        first = lambda t, n: [re.sub(r"[^a-z']", "", w.lower()) for w in t.split()[:n]]                  # noqa: E731
        if first(text, 3) == first(head, 3) or first(text, 2) == first(re.sub(r"^(?:hey\s+)?ash[,\s]+", "", head, flags=re.I), 2):
            return                                              # said the whole request again: it stands alone
        lead = first(re.sub(r"^\W*(?:hey\s+)?ash[,\s]+", "", text, flags=re.I), 1)
        if re.match(r"^\W*(?:hey\s+)?ash\b", text, re.I) or (lead and lead[0] in self._COMMAND_VERBS) or voicectl.parse(text) is not None:
            return                                              # a new command ("Ash, switch to Claude, then shut down"), not the end of the cut one
        ev.text = head + " " + text[:1].lower() + text[1:]
        ev.meta = {**dict(getattr(ev, "meta", None) or {}), "joined_cut": cut}

    _CORR_Q = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:why\s+(?:do|did|are)\s+you\s+(?:keep\s+)?correct(?:ing)?\s+(?:yourself|your\s+(?:answers?|replies|lines?))"
                         r"|what\s+did\s+you\s+(?:just\s+)?(?:correct|change|fix)(?:\s+in\s+your\s+(?:answer|reply))?|how\s+(?:often|many\s+times)\s+(?:do|did)\s+you\s+correct\s+yourself"
                         r"|why\s+(?:do|did)\s+you\s+(?:keep\s+)?(?:changing|change)\s+your\s+(?:answers?|replies))\b[^?]*\??\s*$", re.I)

    def _corrections_request(self, ev, now: float) -> bool:
        """"Why do you keep correcting yourself?" / "what did you correct?": from the record of what was changed and why, never the model. 4 Dec 20:25 "Why do you keep
        correcting yourself in voice but not in chat?" went to the model, which said "the face shows what I'm thinking" -- made up."""
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        if not self._CORR_Q.match(str(getattr(ev, "text", "") or "")):
            return False
        rows = [r for r in (getattr(self, "_corrections", None) or []) if now - float(r.get("t", 0)) < 86400.0]
        if not rows:
            say = "I haven't corrected any of my answers today."
        else:
            from collections import Counter
            why = Counter(w for r in rows for w in r["steps"]).most_common(2)
            last = rows[-1]
            say = (f"I check every answer before it is shown and said; when the language model's draft says something I can't back, I change it. "
                   f"Today that was {len(rows)} answer{'s' if len(rows) != 1 else ''}, most often because it {why[0][0]}"
                   + (f", then because it {why[1][0]}" if len(why) > 1 else "") + ". "
                   f"The last one: the model wrote \u201c{last['raw'][:120]}\u201d and I showed and said \u201c{last['final'][:120]}\u201d. "
                   "The screen and the voice get the same corrected line.")
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        self._last_why = {"kind": "self", "about": "corrections"}
        return True

    _THEN = re.compile(r"\s*,?\s*(?:and\s+)?\bthen\b[,\s]+|\s+and\s+then\s+", re.I)

    def _compound_request(self, ev, now: float) -> bool:
        """"Switch to Claude, then shut down.": each part is run by the rule that owns it, in order, and the second only after the first is done. Before this the whole
        line went to the model (80 s), which promised both, did neither, and leaked its prompt (5 Dec 23:43). If the first part is not understood the line goes on as it was;
        if it asked something back, or the second is not understood, ASH says which part is still not done."""
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")) or (getattr(ev, "meta", None) or {}).get("compound"):
            return False
        text = str(getattr(ev, "text", "") or "").strip()
        wt = self._WRITE_IN.match(text)
        if wt:
            # 2 Dec 21:39: 'switch to claude write "pull the latest, then tell me what youd change"' went to the model (no 'then', and the quote has one in it):
            # switch to the app, then type the words -- the quote is typed as it is, never split.
            app, words = wt.group("app").strip(" ,."), wt.group("w").strip().strip('"\u201c\u201d')
            return self._run_parts(ev, now, [f"switch to {app}", f"type {words}"])
        if not (4 <= len(text.split()) <= 22) or "?" in text or re.search(r"\b(?:until|untill|keep|repeat|times|click|press|type|key|arrow|enter)\b", text, re.I):
            return False                                    # key and click sequences have their own step runner (ctlbridge), which knows "until you see"
        from src.senses.mic import MicrophoneSensor
        body = MicrophoneSensor.strip_address(text)
        parts = [p.strip(" .,;!") for p in self._THEN.split(body) if p and p.strip(" .,;!")]
        if len(parts) < 2 or len(parts) > 3 or any(len(p.split()) < 2 and p.lower() not in ("shut down", "stop", "pause") for p in parts):
            return False
        verbs = {"switch", "open", "close", "shut", "turn", "play", "pause", "stop", "search", "mute", "unmute", "go", "show", "start", "launch", "minimi", "maximi", "restart", "lock", "sleep",
                 "skip", "next", "resume", "quit", "exit", "mic", "listen", "look", "volume", "scroll", "press", "click", "type", "read", "take", "bring", "put", "set", "raise", "lower"}
        first = lambda p: re.sub(r"[^a-z]", "", p.split()[0].lower())                      # noqa: E731
        if not all(first(p) in verbs or first(p).startswith(("minimi", "maximi")) for p in parts):
            return False                                    # only a run of commands: 'I parked on level 3 and then went home' is a statement, not two steps
        return self._run_parts(ev, now, parts)

    _WRITE_IN = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:please\s+)?(?:switch\s+to|go\s+to|open)\s+(?:the\s+app\s+)?(?P<app>[\w .+-]{2,30}?)[,\s]+(?:and\s+(?:then\s+)?)?(?:write|type)\s+(?P<w>[\"\u201c].{1,300}[\"\u201d]|.{1,300})\W*$", re.I)

    def _run_parts(self, ev, now: float, parts) -> bool:
        """Each part run by the rule that owns it, in order (see _compound_request)."""
        import dataclasses

        def part(t):
            return dataclasses.replace(ev, text=t, meta={**dict(getattr(ev, "meta", None) or {}), "compound": True})
        before = str(getattr(self, "_last_out", "") or "")
        if not self._rules(part(parts[0]), now):
            return False                                    # the first part is nothing a rule owns: the line goes on as it was said
        said = str(getattr(self, "_last_out", "") or "")
        _failed = re.compile(r"\b(?:can'?t|cannot|couldn'?t|switched\s+off|isn'?t\s+set\s+up|not\s+allowed|isn'?t\s+open|no\s+\w+\s+set\s+up)\b", re.I)
        if said != before and _failed.search(said) and len(parts) > 1 and re.match(r"^\s*(?:type|write|click|press|paste|scroll|hit)\b", parts[1], re.I):
            # the first step could not be done and the next one acts in its window: not tried on top of it (typing into the wrong window), nothing said as done
            self._wonder_say(ev, type("R", (), {"say": f"So I haven't done the rest: \u201c{', then '.join(parts[1:])}\u201d.", "outcome": "desktop"})())
            return True
        if said != before and said.rstrip().endswith("?"):
            rest = ", then ".join(parts[1:])
            self._wonder_say(ev, type("R", (), {"say": f"I haven't done “{rest}” yet -- answer that first, then say it again.", "outcome": "desktop"})())
            return True
        for i, nxt in enumerate(parts[1:], 1):
            if not self._rules(part(nxt), now):
                self._wonder_say(ev, type("R", (), {"say": f"I did \u201c{', then '.join(parts[:i])}\u201d, but I didn't understand \u201c{nxt}\u201d.", "outcome": "desktop"})())
                return True
            said2 = str(getattr(self, "_last_out", "") or "")
            if i < len(parts) - 1 and said2.rstrip().endswith("?"):
                self._wonder_say(ev, type("R", (), {"say": f"I haven't done “{', then '.join(parts[i + 1:])}” yet -- answer that first.", "outcome": "desktop"})())
                return True
        return True

    DOUBT_LOGPROB = -0.35                                    # the recogniser's average log-probability below which a heard line is not taken as certain

    def _heard_doubtful(self, ev) -> bool:
        """Spoken, and the recogniser was unsure of it (asr_conf is whisper's average log-probability; 0 is certain). Typed lines are never doubtful."""
        meta = getattr(ev, "meta", None) or {}
        src = str(getattr(ev, "source", "") or "").lower().removeprefix("sim:")
        if src not in ("microphone", "mic", "voice"):
            return False
        try:
            bar = self.DOUBT_LOGPROB
            us = getattr(self, "_userstate", None)
            if us is not None and us.modulators().get("patience", 1.0) < 0.5:
                bar = -0.2                                    # after misses in a row, more lines are checked before they are acted on
            return meta.get("asr_conf") is not None and float(meta["asr_conf"]) < bar
        except (TypeError, ValueError):
            return False

    def _ustate_heard(self, ev, now: float) -> bool:
        """Every line the person says goes into the record once; "talk more" / "talk less" sets the dial and is answered here."""
        text = str(getattr(ev, "text", "") or "")
        key = (text, int(now))
        if getattr(self, "_ustate_last", None) == key:
            return False
        self._ustate_last = key
        us = self._ustate()
        if self._DID_IT_MYSELF.match(text):                      # the person did it themselves: the last answer failed them (brain-50-changes.md #39)
            r = getattr(self, "_route_now", None)
            if r and r.get("text") != text:
                self._handler_reward(r["text"], r["handler"], True)
        try:
            from ..companion.userstate import TAIL_WINDOW_S, _FLAT
            tl = getattr(self, "_tails", None)
            if tl is not None and us._tail_at is not None and now - us._tail_at <= TAIL_WINDOW_S and not _FLAT.match(text.strip()):
                tl.taken()                                        # they took up what was offered: that kind is offered more
        except Exception:
            logger.debug("tail preference failed", exc_info=True)
        try:
            line = us.set_dial(text, now)
            if line is None:
                us.heard(text, now)
                return False
        except Exception:
            logger.debug("user state failed", exc_info=True)
            return False
        self._wonder_say(ev, type("R", (), {"say": line, "outcome": "answered"})())
        self._last_why = {"kind": "dial"}
        return True

    def _resolve_step(self, ev, now: float) -> bool:
        """What is left of the old inline block: \"it\" and \"that\" are resolved against working memory and the line rewritten. (The six handlers that were in it
        before this are routes of their own now: routes.py.)"""
        guest = bool((getattr(ev, "meta", None) or {}).get("guest"))
        loose = bool((getattr(ev, "meta", None) or {}).get("read_as"))
        if not guest and not loose and self._user_source(ev):
            try:
                from ..nlu.turnstate import resolve
                _r = resolve(str(getattr(ev, "text", "") or ""), self._wmem(), now)
                if _r:
                    ev.meta = dict(getattr(ev, "meta", None) or {})
                    ev.meta.setdefault("heard_as", ev.text)
                    logger.info("Resolved %r -> %r (working memory)", ev.text, _r)
                    ev.text = _r
                if self.moment is not None:                  # working memory may have just rewritten the line: the turn layer is read again
                    self.moment = self.moment.refresh_turn(self, ev, now)
            except Exception:
                logger.debug("moment turn refresh failed", exc_info=True)
            try:
                from ..nlu import dialogue as _dlg
                _dlg.newest_only(self, str(getattr(ev, "text", "") or ""), now)
            except Exception:
                logger.debug("pending offers failed", exc_info=True)
        return False

    def _dictation_step(self, ev, now: float) -> bool:
        ctl = getattr(self, "control", None)
        if ctl is not None and ctl.dictation.on and self._control_request(ev, now, dictating=True):
            return True
        return False

    def _wonder_reply_step(self, ev, now: float) -> bool:
        guest = bool((getattr(ev, "meta", None) or {}).get("guest"))
        loose = bool((getattr(ev, "meta", None) or {}).get("read_as"))
        if self.wonder is not None and not guest and not loose:
            rep = self._wonder_hear(ev, now)
            if rep is not None and rep.consumed:
                self.stats["wonders_answered"] = self.stats.get("wonders_answered", 0) + 1
                if rep.say:
                    self._wonder_say(ev, rep)
                return True
        return False

    def _guest_action_step(self, ev, now: float) -> bool:
        return self._guest_action(ev)

    def _care_step(self, ev, now: float) -> bool:
        loose = bool((getattr(ev, "meta", None) or {}).get("read_as"))
        if not loose and self.care is not None and self._user_source(ev):
            said = self.care.hear(str(getattr(ev, "text", "") or ""), now)
            if said:
                self._wonder_say(ev, type("R", (), {"say": said, "outcome": "moment"})())
                return True
        return False

    def _moment_reply_step(self, ev, now: float) -> bool:
        loose = bool((getattr(ev, "meta", None) or {}).get("read_as"))
        if not loose and self.moments is not None and self._user_source(ev):
            try:
                said = self.moments.hear(getattr(ev, "text", "") or "", now)
            except Exception:
                said = None
            if said:
                self._wonder_say(ev, type("R", (), {"say": said, "outcome": "moment"})())
                return True
        return False

    # -- saying a command loosely ----------------------------------------------------------------------------------
    DYM_SECONDS = 30.0

    def _as_said(self, ev, text: str, how: str):
        """The same event, with the line as it is to be read now; what was really heard stays in meta."""
        import copy as _copy
        e = _copy.copy(ev)
        e.text = text
        e.meta = dict(getattr(ev, "meta", None) or {})
        e.meta.setdefault("heard_as", str(getattr(ev, "text", "") or ""))
        e.meta["read_as"] = how
        return e

    def _noun_phrases(self, text: str):
        """The noun chunks of a sentence by the parser the memory already loads (spaCy), or None (the knowing gate then uses the question's frame)."""
        try:
            nlp = None
            for path in (("ash", "memory_router", "ner", "nlp"), ("ash", "router", "ner", "nlp"), ("ash", "entity_memory", "ner", "nlp"), ("brain", "memory", "router", "ner", "nlp")):
                o = self
                for a in path:
                    o = getattr(o, a, None)
                    if o is None:
                        break
                if o is not None:
                    nlp = o
                    break
            if nlp is None:
                return None
            return [c.text for c in nlp(text).noun_chunks]
        except Exception:
            return None

    def _knows_concept(self, c: str) -> bool:
        """Is `c` held anywhere: what was learned, the notes, the people and terms it was told, the concept graph, the offline knowledge pack, the documents it read?"""
        w = set(re.findall(r"[a-z0-9+#]+", c.lower()))
        if not w:
            return True
        try:
            ps = self._passages()
            if ps.count() and ps.confident(c):
                return True                                  # a subject the person's own documents cover is not looked up on the web
        except Exception:
            pass
        try:
            for k in list(self._learn_store().items):
                kw = set(re.findall(r"[a-z0-9+#]+", k.lower()))
                if kw and (w <= kw or kw <= w):
                    return True
            from ..learn import learnweb
            if learnweb.pack_lookup(c):
                return True
            if self.notes is not None and self.notes.find(c):
                return True
            kb = getattr(self.wonder, "kb", None)
            if kb is not None and (kb.term_known(c) or kb.person_known(c)):
                return True
            net = getattr(getattr(getattr(self.brain, "concepts", None), "net", None), "by_label", None)
            if net is not None and net(c) is not None:
                return True
        except Exception:
            logger.debug("knowing check failed", exc_info=True)
        return False

    def _knowing_gate(self, ev, now: float) -> bool:
        """Before a line no rule took goes to the language model: if it is about a concept ASH does not hold and can learn, learn it first (online, within a small budget), say what was learned, and ask
        the question again with it (knowing.py). The 28-30 Nov case: 'what's the difference between it and the pushdown automata' -- WiFi on, the learn tool there, 'I don't know'."""
        meta = getattr(ev, "meta", None) or {}
        if not getattr(self.cfg, "knowing", False):
            return False
        if meta.get("knowing_done") or meta.get("offer") or not self._user_source(ev) or self._is_guest(ev) or not self._meant_for_ash(ev):
            return False
        text = str(getattr(ev, "text", "") or "").strip()
        if not text or len(text.split()) > 30 or text.endswith("...") or self.privacy.paused:
            return False
        if self._taste_asked(text) or self._kin_asked(text):
            return False   # 26 Dec 16:27: "What is my favorite color?" was looked up on the web; what is theirs is never research
        if "?" not in text and not re.search(r"\b(?:what|who|whom|whose|why|how|when|where|which|can|could|do|does|did|is|are|was|were|tell|explain|define|describe|compare|learn|teach|show|give|list|about|difference|meaning|mean)\b", text, re.I):
            return False   # a bare statement ("Good luck.", "Not in class, so.") asks for nothing: nothing to look up
        if re.search(r"\b(?:click|press|tap|hit|type|scroll|switch\s+to|open|close|launch|until|untill|then\s+(?:click|press|hit))\b", text, re.I) and not text.rstrip().endswith("?"):
            return False   # 3 Dec 11:27: a key sequence ('click up arrow untill ... is iwr, click enter') had 'arrow untill' and 'iwr' looked up and kept as lessons: a command is never research
        try:                                          # a sum is the calculator's, never something to look up ('whats 15 percent of 80' was 'I don't know 15 percent of 80 yet')
            from tools import lesstools as _lt
            if _lt.looks_like_arithmetic(text):
                return False
        except Exception:
            pass
        if re.search(r"\b(?:how\s+(?:can|do|could|would)\s+i|can\s+i|could\s+i|should\s+i|what\s+(?:can|should)\s+i|do\s+you\s+think\s+i)\s+(?:\w+\s+){0,2}?(?:use|make|build|reuse|turn|repurpose|do\s+with|sell|fix)\b|\b(?:my|our)\s+(?:project|idea|plan)\b", text, re.I):
            return False   # 4 Dec 13:05: 'how can I use broken phones, motherboard?' was a question about the person's own plan, and 'broken phones' was looked up and kept as a song. Advice is not a lookup.
        from ..nlu import comprehend, typo
        reading = self._last_reading = comprehend.read(text, addressed=True, stack=getattr(self, "_topic_stack", ()))
        if reading.act in ("hypothesis", "statement", "feeling", "correction", "chatter", "answer"):
            return False   # M1: a belief, a remark or a feeling asks for nothing -- looking up its phrases ("really the idea", "most inefficient way") was the 14:54 mistake
        gate = getattr(self, "_knowing", None)
        if gate is None:
            try:
                from ..nlu.commands import english_words
                words = english_words()
            except Exception:
                words = set()
            gate = self._knowing = knowing_mod.Gate(self._knows_concept, everyday=lambda w: w.lower() in words or (getattr(getattr(self, "_last_reading", None), "act", "") == "command" and typo.near_word(w, words)), clock=lambda: self.clock())
        kb = getattr(self.wonder, "kb", None)
        def people(c):                                # a name the person gave in a sentence ('my brother omar has a dog') is known, not something to look up on the web
            try:
                if kb is not None and kb.person_known(c):
                    return True
                from ..memory import knowledge_base as _wm
                return any(src.startswith(("what you told me", "what you said", "your notes", "people I was told about")) for src, _t in _wm.KnowledgeBase(self).about(str(c)))
            except Exception:
                return False
        cs = gate.unknown(text, noun_chunks=self._noun_phrases, private=False, online=net_mod.online(), people=people)
        if not cs:
            return False
        fetch = self._learn_fetch()
        if fetch is None:
            return False
        from ..learn import learnweb
        st = self._learn_store()

        def work():
            merged = {"concepts": [], "saved": [], "from_web": [], "from_history": [], "queued": [], "empty": [], "rejected": [], "from_pack": [], "gists": {}}
            for c in cs:
                one = learnweb.learn(c, st, fetch, self._learn_history, teach=lambda l: self._skills_obj().teach(l, source="learned"), embed=getattr(self.cfg, "chooser_embed", None))
                for k, v in one.items():
                    if isinstance(v, list):
                        merged[k] = merged.get(k, []) + v
                    elif isinstance(v, dict):
                        merged[k] = {**merged.get(k, {}), **v}
            return merged

        def done(out):
            self._learn_last = (out, self.clock())
            if out["saved"]:
                self._learn_pending = (list(out["saved"]), self.clock())
                self._learn_undo_push(list(out["saved"]))
            self.stats["learned_while_answering"] = self.stats.get("learned_while_answering", 0) + len(out["saved"])
            return learnweb.say(out)

        def after(out):
            from src.senses.base import SensorEvent
            if not any(out.get(k) for k in ("saved", "from_web", "from_history", "from_pack", "gists")):
                return                                 # nothing was found: the model would only be asked what ASH has just said it couldn't find
            self.brain.learned_note = knowing_mod.note_for(out)
            again = SensorEvent(source=ev.source, modality=ev.modality, text=ev.text, addressed=getattr(ev, "addressed", False), salience=getattr(ev, "salience", 0.9),
                                urgency=getattr(ev, "urgency", 0.6), meta=dict(meta, knowing_done=True))
            self.submit(again)
        ack = self.jobs.start("learning " + ", ".join(cs), work, done, ack=f"I don't know {' or '.join(cs)} yet -- looking it up first.", after=after)
        self._wonder_say(ev, type("R", (), {"say": ack, "outcome": "desktop"})()) if ack else None
        self._last_why = {"kind": "asked", "query": text[:80]}
        return True

    def _loose_ok(self, ev) -> bool:
        """Only a line said TO ASH (by name, in a conversation with it, or typed), from the user, not a guest.
        "Probably for ASH" is not enough here: overheard speech is never stretched into a command."""
        text = str(getattr(ev, "text", "") or "")
        src = str(getattr(ev, "source", "") or "").lower().removeprefix("sim:")
        said_to_ash = src == "console" or bool(getattr(ev, "addressed", False))
        return bool(self._commands is not None and text and len(text) <= 160 and self._user_source(ev)
                    and said_to_ash and not (getattr(ev, "meta", None) or {}).get("guest") and src != "flow")

    def _carry_over(self, ev, now: float) -> None:
        """"Give me an example", "tell me more", "say it simpler": read by meaning AFTER every rule has declined the line (so a complete request or another feature's line is never taken),
        and put in terms of the last question and answer before it goes on to the model (followup.py)."""
        from ..nlu import followup
        prev = getattr(self, "_prev_line", None)
        before = getattr(self, "_prev_line_before", None)
        out_ = str(getattr(self, "_last_out", "") or "")
        text = str(getattr(ev, "text", "") or "")
        if not prev or not out_ or (getattr(ev, "meta", None) or {}).get("read_as") or len(text.split()) > 9:
            return
        last = (before[0], before[1]) if before and prev[0] == text.strip() else (prev[0], prev[1])
        if now - last[1] > 300.0:
            return
        ch = self.chooser("carry", followup.carry_seeds(), accept=0.5, margin=0.04)
        v = ch.classify(text) if ch is not None else None
        if v is not None and v.label in ("example", "more", "simpler", "shorter"):
            self.stats["followup_carry"] = self.stats.get("followup_carry", 0) + 1
            ev.meta = dict(getattr(ev, "meta", None) or {}, heard_as=text, read_as="carry")
            ev.text = followup.carry_line(v.label, last[0], out_)

    def _loose_command(self, ev, now: float) -> bool:
        """No rule took the line as said. Cleaned ("Ash, can you pause the music for me" -> "pause the music"), then
        spelled right ("pasue the musci"), then the nearest known command ("pause the music that's playing"): run when
        sure, asked about when close ("Did you mean ...?"). A line for the brain is passed on spelled right, so a typo
        in "what time is it" is still a fast answer, not a model call."""
        if not self._loose_ok(ev):
            return False
        _rd = getattr(self, "_last_reading", None)
        if _rd is not None and _rd.act in ("opinion", "hypothesis") and _rd.text == str(getattr(ev, "text", "") or "").strip():
            return False                     # a view asked for, or a belief stated, is never a command to be repaired into one: it was read back as a memory lookup (live run, 2 Dec)
        cm = self._commands
        text = str(ev.text)
        try:
            variants = cm.variants(text)
            for alt, how in variants:
                if self._rules(self._as_said(ev, alt, how), now):
                    self.stats["loose_" + how] = self.stats.get("loose_" + how, 0) + 1
                    return True
            # What was HEARD wrong, by sound (ctlhear.py): "Brush up" is "press up", "Boss song" is "pause song". Only a proposal: it must be taken by an ordinary rule.
            from ..devices import ctlhear
            fx = ctlhear.repair(text)
            if fx is not None:
                if fx.alts and self._ask_ok("dym:" + fx.phrase):
                    self._asked("dym:" + fx.phrase)
                    self._dym = (fx.phrase, now)
                    self._wonder_say(ev, type("R", (), {"say": f"Did you mean “{fx.phrase}” or “{fx.alts[0]}”?", "outcome": "desktop"})())
                    return True
                if self._rules(self._as_said(ev, fx.phrase, "heard"), now):
                    self.stats["loose_heard"] = self.stats.get("loose_heard", 0) + 1
                    return True
            # What was MEANT (meaning.py): the sentence encoder picks the feature, a builder fills its slots, and the feature's own rule runs on the canonical phrase.
            # Before the nearest-command stage, which only counts shared words.
            route = self._meaning_route(text)
            if route is not None:
                if route.sure:
                    if self._rules(self._as_said(ev, route.phrase, "meaning"), now):
                        self.stats["loose_meaning"] = self.stats.get("loose_meaning", 0) + 1
                        self.stats["meaning_" + route.label] = self.stats.get("meaning_" + route.label, 0) + 1
                        return True
                elif self._ask_ok("dym:" + route.phrase):
                    self._asked("dym:" + route.phrase)
                    self._dym = (route.phrase, now, text, route.label)      # what was said and the feature it nearly was: a yes or a no teaches the wording
                    self.stats["loose_asked"] = self.stats.get("loose_asked", 0) + 1
                    q = f"Did you mean “{route.phrase}”" + (f" or “{route.runner_phrase}”?" if route.runner_phrase and route.runner_up else "?")
                    self._wonder_say(ev, type("R", (), {"say": q, "outcome": "desktop"})())
                    return True
            if route is None and self._ask_detail(ev, text, now):
                return True
            near = cm.nearest(text)
        except Exception:
            logger.exception("Loose command matching failed")
            return False
        fixed = cm.spelled(text)
        fixed = fixed if fixed != text else None
        if near is not None and near.phrase in ("look at me", "can you see me") and (not re.search(r"\b(?:me|myself|i|i'm)\b", text, re.I) or len(text.split()) > 5):
            near = None            # (30 Nov: "look up the history of the printing press for me" was offered as "look at me": a long line is not the two-word camera command)           # "what can you see" is not "can you see me": a question about the room is not a check for the person
        if near is not None and near.kind == "rule":
            if near.sure:
                if self._rules(self._as_said(ev, near.phrase, "nearest"), now):
                    self.stats["loose_nearest"] = self.stats.get("loose_nearest", 0) + 1
                    return True
            else:
                self._dym = (near.phrase, now)
                self.stats["loose_asked"] = self.stats.get("loose_asked", 0) + 1
                self._wonder_say(ev, type("R", (), {"say": f"Did you mean “{near.phrase}”?",
                                                    "outcome": "desktop"})())
                return True
        self._carry_over(ev, now)                       # last: nothing else wanted the line, and the later stages must not read the question it is put in terms of
        if fixed is not None:
            # For the brain: the words that were not words, put right. Only non-words are ever changed.
            ev.meta = dict(getattr(ev, "meta", None) or {})
            ev.meta.setdefault("heard_as", text)
            ev.meta["read_as"] = "corrected"
            ev.text = fixed
            self.stats["loose_spelled"] = self.stats.get("loose_spelled", 0) + 1
        return False

    def _nearest_feature(self, text: str) -> Dict[str, Any]:
        """Which feature a line was closest to, by the sentence encoder -- written beside the lines that reached the model, so the next wording to teach is on record."""
        try:
            from ..nlu import meaning
            ch = self.chooser("meaning", meaning.make_seeds(), accept=0.5, margin=0.04)
            if ch is None or not getattr(ch, "ready", False):
                return {}
            v = ch.classify(text)
            ranked = sorted(((k, sc) for k, sc in v.scores.items() if k != "none"), key=lambda kv: -kv[1])
            return {"near": ranked[0][0], "near_score": ranked[0][1]} if ranked else {}
        except Exception:
            return {}

    _SHOULD = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:that|this|it|what\s+i\s+(?:said|asked))\s+should\s+have\s+(?:been|meant|gone\s+to|triggered)\s+(?:the\s+)?[“\"']?(?P<x>.{3,80}?)[”\"']?\W*$", re.I)

    def _should_have_been_request(self, ev, now: float) -> bool:
        """'That should have been what's using my memory': the line ASH last sent to the language model is taught as that feature (the meaning chooser keeps it), and
        the feature runs now. The next time the same kind of wording is a rule, not a model call."""
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")) or not self._meant_for_ash(ev):
            return False
        m = self._SHOULD.match(str(getattr(ev, "text", "") or "").strip())
        if not m:
            return False

        def say(line: str) -> bool:
            self._wonder_say(ev, type("R", (), {"say": line, "outcome": "desktop"})())
            return True
        last = getattr(self, "_last_model_prompt", None)
        if not last or now - last[1] > 600.0:
            return say("I haven't sent anything to the language model just now, so there's nothing to correct.")
        route = self._meaning_route(m.group("x"))
        if route is None:
            return say("I can't tell which of my features that is. Say it the way I'd know it, like “what's using my memory”, and I'll learn the wording.")
        self._teach_meaning(last[0], route.label)
        self.corpus.expect(last[0], route.label)
        self.stats["should_have_taught"] = self.stats.get("should_have_taught", 0) + 1
        if self._rules(self._as_said(ev, route.phrase, "taught"), now):
            return True
        return say(f"Got it -- “{last[0][:50]}” is {route.phrase} from now on.")

    def _meaning_route(self, text: str):
        """The feature `text` means, by the sentence encoder (meaning.py); None with no encoder, or when it is not clear."""
        try:
            from ..nlu import meaning
            ch = self.chooser("meaning", meaning.make_seeds(), accept=0.5, margin=0.04)
            return meaning.classify(ch, text) if ch is not None else None
        except Exception:
            logger.debug("meaning route failed", exc_info=True)
            return None

    def _unclaimed_instruction(self, ev):
        """An instruction said without ASH's name ("turn left at the next light", "play that again") is only "probably"
        for ASH -- and by the time it gets here every rule has already had its chance and none took it. Something ASH
        cannot do, said without its name, was almost always said to someone else: it is taken in, not answered. A
        question in the same band ("what time does the store close?") is still answered, as before."""
        meta = getattr(ev, "meta", None) or {}
        addr = meta.get("address") or {}
        if getattr(ev, "addressed", False) or not addr.get("likely") or meta.get("offer"):
            return
        reasons = set(addr.get("reasons") or ())
        if "an instruction" in reasons and "a question" not in reasons:
            ev.meta = dict(meta)
            ev.meta["address"] = dict(addr, likely=False, reasons=list(addr.get("reasons") or ()) + ["no rule took it"])
            self.stats["instructions_overheard"] = self.stats.get("instructions_overheard", 0) + 1

    def _ask_detail(self, ev, text: str, now: float) -> bool:
        """The meaning is clear and a detail is missing: ask for it instead of declining. Only for a line meant for ASH."""
        from ..nlu import meaning
        if not self._meant_for_ash(ev):
            return False
        ch = self.chooser("meaning", meaning.make_seeds(), accept=0.5, margin=0.04)
        label = meaning.missing_detail(ch, text)
        if label is None or not self._ask_ok("detail:" + label):
            return False
        self._asked("detail:" + label)
        self._detail = (label, text, now)
        self.stats["detail_asked"] = self.stats.get("detail_asked", 0) + 1
        self._wonder_say(ev, type("R", (), {"say": meaning.ASK_DETAIL[label][0], "outcome": "followup"})())
        return True

    def _detail_answer(self, ev, now: float) -> bool:
        """The answer to that question. Anything that is a request of its own, or does not fill the gap, is left to be read as a new line."""
        pending = getattr(self, "_detail", None)
        if pending is None or not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        label, said, at = pending
        self._detail = None
        from ..nlu import meaning
        from ..nlu.commands import Commands, clean
        answer = clean(str(getattr(ev, "text", "") or ""))
        if now - at > self.DYM_SECONDS or not answer or len(answer.split()) > 8:
            return False
        if Commands.NO.match(answer) or re.match(r"^\W*(?:never\s*mind|cancel|forget\s+it)\W*$", answer, re.I):
            self._wonder_say(ev, type("R", (), {"say": "Okay, never mind.", "outcome": "desktop"})())
            return True
        if self._meaning_route(answer) is not None:
            return False
        phrase = meaning.build_with(label, said, answer)
        if not phrase:
            return False
        if label in meaning.ALWAYS_ASK:
            self._dym = (phrase, now, said, label)
            self._wonder_say(ev, type("R", (), {"say": f"Did you mean “{phrase}”?", "outcome": "followup"})())
            return True
        if not self._rules(self._as_said(ev, phrase, "detail"), now):
            return False
        self._teach_meaning(said, label)
        return True

    def _did_you_mean_step(self, ev, now: float) -> bool:
        """The answer to "Did you mean ...?": yes runs it, no drops it; anything else is a new line."""
        if self._detail_answer(ev, now):
            return True
        pending = getattr(self, "_dym", None)
        if pending is None or not self._user_source(ev):
            return False
        phrase, at = pending[0], pending[1]
        said_before, label = (pending[2], pending[3]) if len(pending) >= 4 else ("", "")
        self._dym = None
        if now - at > self.DYM_SECONDS:
            return False
        from ..nlu.commands import Commands, clean
        said = clean(str(getattr(ev, "text", "") or ""))
        if Commands.YES.match(said):
            self._teach_meaning(said_before, label)
            if self._rules(self._as_said(ev, phrase, "confirmed"), now):
                self.stats["loose_confirmed"] = self.stats.get("loose_confirmed", 0) + 1
                return True
            self._wonder_say(ev, type("R", (), {"say": "I couldn't do that one after all.", "outcome": "desktop"})())
            return True
        if Commands.NO.match(said):
            self._teach_meaning(said_before, "none")
            self._wonder_say(ev, type("R", (), {"say": "Okay, never mind.", "outcome": "desktop"})())
            return True
        return False

    def _teach_meaning(self, text: str, label: str) -> None:
        """A yes to "Did you mean ...?" means that wording IS that feature; a no means it is not any feature. Kept by the meaning chooser, so next time it is sure
        (or leaves it alone) without asking -- the wording coverage grows from use, with no pattern to edit."""
        if not text or not label:
            return
        try:
            ch = self._choosers.get("meaning") if hasattr(self, "_choosers") else None
            if ch is not None and ch.learn(text, label):
                self.stats["meaning_learned"] = self.stats.get("meaning_learned", 0) + 1
        except Exception:
            logger.debug("teaching the meaning failed", exc_info=True)

    def _correction_step(self, ev, now: float) -> bool:
        """Read a correction. True if the event is spent (ASH asked what was
        meant); False lets it go on, possibly rewritten to what was meant."""
        if not self._user_source(ev):
            return False
        text = str(getattr(ev, "text", "") or "")
        aw = self._awaiting_meaning
        if aw is not None:
            self._awaiting_meaning = None
            if now - aw["t"] <= self.cfg.correction_window_s and text.strip():
                # This is what they meant: answer it, then learn its reading.
                self._pending_correction = aw
                ev.addressed = True
                return False
        lt = self._last_turn
        if lt is None:
            return False
        if not lt.get("intent") or lt["intent"] == "conversation":
            return False
        meant = read_correction(text)
        if meant is None:
            return False
        # "Not what I had in mind" can only be about the last answer, so it
        # counts for longer than a bare "no".
        late_ok = re.search(r"\bnot\s+(?:quite\s+|really\s+|exactly\s+)?what\s+i\b|n't\s+what\s+i\b", text, re.I)
        if now - lt["t"] > (self.cfg.correction_late_s if late_ok else self.cfg.correction_window_s):
            return False
        self._last_turn = None
        self.stats["corrections"] += 1
        try:
            if hasattr(self.brain, "note_misroute"):
                self.brain.note_misroute(lt["intent"])
        except Exception:
            logger.exception("note_misroute failed")
        rec = {"query": lt["query"], "wrong": lt["intent"], "t": now}
        if meant:
            self._pending_correction = rec
            ev.text = meant
            ev.addressed = True
            return False
        try:
            c = _corrections().record(lt["query"], lt["intent"], "", now)
            if c is not None:
                self.undo.push("the correction", lambda c=c: self._drop_correction(c), now)
        except Exception:
            logger.exception("Recording a correction failed")
        self._awaiting_meaning = rec
        self._wonder_say(ev, type("R", (), {"say": "Sorry -- what did you want?", "outcome": "followup"})())
        return True

    def _drop_correction(self, c):
        mem = _corrections()
        with mem._lock:
            if c in mem.items:
                mem.items.remove(c)
            mem.save()

    def _followup_request(self, ev, now: float) -> bool:
        """"What about now?" asks the last question again; "what does that mean?" looks up the terms in the last answer in what ASH learned and its knowledge pack (followup.py)."""
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")) or not self._meant_for_ash(ev):
            return False
        from ..nlu import followup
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
        from ..learn import learnweb
        st = self._learn_store()
        for term in followup.terms(last[1]):
            hit = learnweb.find_learned(st, term)
            if hit:
                st.used(hit[0])
                return say(f"{term}: " + learnweb.answer_topic(*hit))
            pk = learnweb.pack_lookup(term)
            if pk:
                return say(f"{term}: {pk[:260]}")
        return say("Which part do you mean? Say the word and I'll look it up -- “what is <word>” -- or I'll learn it if you say “learn how to <word>”.")

    def _ctlmore_request(self, ev, now: float) -> bool:
        """What is said about or after a control action: why / that was wrong / a third "never mind" / a frustration remark / a bare number after a volume line / keep pressing a key until X is on the
        screen / read me that list / a mood face (ctlbridge.py). Reached by meaning (meaning_ctl.py labels) and by the plain wording."""
        try:
            from ..devices import ctlbridge
            return bool(ctlbridge.handle(self, ev, now))
        except Exception:
            logger.exception("ctlmore failed")
            return False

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
            from ..voice.wordtools import WordTools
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
            from ..memory import hygiene
            from ..selfaware import selftest, capabilities
            from ..learn import learnweb
            from ..companion import digest as _digest
            fixed = self._commands.spelled(text) if self._commands is not None else text            # "claen up my memory" is owned too
            for t in dict.fromkeys((text, fixed)):
                if (hygiene.asks(t) or hygiene.asks_undo(t) or selftest.asks(t) or capabilities.match(t) or learnweb.topic_of(t)
                        or _digest.asks_digest(t) or learnweb.asks_status(t, active=True)):
                    return True
            # ...and by meaning: the sentence encoder knows these features by example (meaning.py), so a wording no rule has still counts as theirs.
            from ..nlu import meaning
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
