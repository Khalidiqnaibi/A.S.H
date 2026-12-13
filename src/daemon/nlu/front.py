"""
src/daemon/nlu/front.py

The front of the router: what the Reading (comprehend.py) lets ASH do BEFORE any handler is tried. Yesterday's mind work computed a Reading and then nothing decided by it; this is the first place that does
(2 Dec 13:14-13:39: "how to use them" went to the model, "I meant CPU" became a CPU status, "Ash, shut down, this is awful" was answered with a feeling, "what did I tell you about my ARM chips" said nothing).

    resolve(text, focus)        "how to use them" + focus "fpgas" -> "how to use fpgas": a pointing-back word at the end of a LEARN or EXPLAIN line is the thing being talked about (never "turn it off")
    correction(prev, said)      "I meant CPU" + previous "I have a CBU on ..." -> the previous line with CBU replaced by CPU (the word that sounds most like it), else None
    command_tail(text)          "Ash, shut down, this is awful." -> "Ash, shut down." (the feeling after a command is not part of the command)
    told_about(text)            "what did I tell you about my ARM chips and CPU" -> ["arm chips", "cpu"]
    Front(rt).handle(ev, now)   the above, in the runtime: True when it answered or resubmitted the line
"""

from __future__ import annotations

import os
import re
from difflib import SequenceMatcher
from typing import List, Optional

_LEAD = r"^\W*(?:(?:ok(?:ay)?|so|and|well|but|then)[,\s]+)*(?:ash[,\s]+)?(?:(?:ok(?:ay)?|so|and)[,\s]+)*"
_POINT = r"(?:them|it|those|these)"          # never "that" / "this one": 'what is that' after a look is the camera's, 'double that' is the arithmetic's
_LEARN_OR_EXPLAIN = re.compile(_LEAD + r"(?:from\s+(?:google|the\s+web|youtube)[,\s]+)?(?:learn\s+)?(?:how\s+(?:to|do\s+(?:i|you|we)|can\s+(?:i|we))\b|what\s+(?:is|are|were|was)\b|"
                               r"tell\s+me\s+(?:more\s+)?about\b|explain\b|teach\s+me\b|learn\s+about\b|what\s+does\b)", re.I)
_END_POINT = re.compile(r"\b(" + _POINT + r")(\s*[?.!]*\s*)$", re.I)


def resolve(text: str, focus: str) -> Optional[str]:
    """The line with its closing pointing-back word replaced by `focus`, for a line that learns or explains; None when nothing is to be replaced."""
    t = (text or "").strip()
    f = (focus or "").strip()
    if not t or not f or len(t.split()) > 14 or not _LEARN_OR_EXPLAIN.match(t):
        return None
    if len(_END_POINT.findall(t)) != 1 or re.search(r"\b" + _POINT + r"\b", _END_POINT.sub("", t), re.I):
        return None                                           # one pointing word, at the end: nothing else the line could be about
    m = _END_POINT.search(t)
    if re.match(_LEAD + r"(?:what\s+(?:is|are|was|were|does)\b)", t, re.I) and (m.group(1).lower() == "it" or len(t.split()) > 5):
        return None                                           # "what is it" is the camera's or the last answer's; only a short "what are they / them" points back to the topic
    if re.search(r"\b(?:mean|means|say|said)\s+" + _POINT + r"\s*[?.!]*$", t, re.I):
        return None                                           # "what does it mean" is the previous answer, not a topic
    return t[:m.start()] + f + m.group(2)


_CORR = re.compile(r"^\W*(?:(?:no|nope|nah)[,.!]?\s+)?(?:ash[,\s]+)?(?:i\s+(?:said|meant)|it\s+was|i\s+meant\s+to\s+say|not\s+\w+[,\s]+(?:but\s+)?)\s*(?P<new>[A-Za-z0-9'+#-]+(?:\s+[A-Za-z0-9'+#-]+)?)\W*$", re.I)
_SKIP = {"the", "a", "an", "and", "or", "on", "for", "to", "of", "in", "is", "it", "my", "i", "have", "that", "this", "with", "how", "can", "use", "as", "extend"}


def _like(a: str, b: str) -> float:
    a, b = a.lower(), b.lower()
    r = SequenceMatcher(None, a, b).ratio()
    try:
        from . import phonetic
        if phonetic.sounds_like(a, b):
            r = max(r, 0.8)
    except Exception:
        pass
    return r


_TIMEISH = re.compile(r"^(?:\d{1,2}(?::\d{2})?\s*(?:am|pm)?|noon|midnight|tonight|tomorrow|today)$", re.I)


def _kind(w: str, kind_of=None) -> str:
    """What sort of thing a word is, for swapping like for like: a time, or what `kind_of` says (an app name, from the apps ASH can open)."""
    if _TIMEISH.match(w.strip()):
        return "time"
    try:
        return (kind_of(w) or "") if kind_of is not None else ""
    except Exception:
        return ""


def correction(prev: str, said: str, kind_of=None) -> Optional[str]:
    """`prev` with the word that sounds most like what was meant replaced by it ("I meant CPU": CBU -> CPU); None when the line is not a correction or nothing in `prev` is close.
    First like for like: "no, I meant chrome" after "when I open drawio remind me about the deadline" replaces the app, not the word that sounds nearest
    (6 Dec: it gave "remind chrome about the deadline"). `kind_of(word)` names a word's kind ("app") when ASH knows it."""
    m = _CORR.match(said or "")
    if not m or not (prev or "").strip():
        return None
    new = m.group("new").strip()
    if len(new.split()) > 2 or re.search(r"\b(?:you|your|me|did|do|was|were)\b", new, re.I):
        return None                                           # "I meant you did well" is praise, not a substitution
    toks = re.findall(r"[A-Za-z0-9'+#:-]+", prev)
    k = _kind(new, kind_of)
    if k:
        same = [w for w in toks if w.lower() != new.lower() and _kind(w, kind_of) == k]
        if len(same) == 1:
            return re.sub(r"\b" + re.escape(same[0]) + r"(?![\w:])", new, prev, count=1)
    best, score = None, 0.0
    for w in toks:
        if w.lower() in _SKIP or w.lower() == new.lower():
            continue
        s = _like(w, new)
        if s > score:
            best, score = w, s
    if best is None or score < 0.5:
        return None
    return re.sub(r"\b" + re.escape(best) + r"\b", new, prev, count=1)


_TAIL = re.compile(r"^(?P<cmd>.+?)[,.;!]?\s+(?:this|it|that|you|everything)(?:'s|'re|\s+is|\s+are)?\s+(?:so\s+|really\s+|just\s+|totally\s+|such\s+a\s+)?"
                   r"(?:awful|terrible|useless|stupid|dumb|horrible|garbage|trash|a\s+mess|bad|broken|annoying|pathetic|a\s+joke|hopeless)\W*$", re.I)
_CMDHEAD = re.compile(_LEAD + r"(?:shut\s*(?:it\s+)?down|shutdown|stop|pause|mute|quit|exit|close|open|play|resume|turn\s+off|go\s+to\s+sleep|be\s+quiet|cancel|undo)\b", re.I)


def command_tail(text: str) -> Optional[str]:
    """The command without a feeling said after it; None when there is no such tail."""
    m = _TAIL.match((text or "").strip())
    if not m:
        return None
    cmd = m.group("cmd").strip(" ,.;!")
    return (cmd + ".") if _CMDHEAD.match(cmd) and len(cmd.split()) >= 1 else None


_TOLD = re.compile(r"^\W*(?:ash[,\s]+)?what\s+(?:did|have)\s+i\s+(?:tell|told|say|said)\s+(?:you|ash)\s+(?:about|on|of)\s+(?P<t>.+?)\W*$", re.I)


_NOT_TOLD = re.compile(r"^(?:ash\b|hey\b|please\b|(?:recommend|show|tell|find|search|play|open|click|press|switch|give|make|write|explain|teach|learn|remind|what|who|how|why|when|where|which|can|could|would|should|do|does|did|is|are|was|about my|you told me|i said|i told you)\b)", re.I)


def is_telling(s: str) -> bool:
    """Was this line something the user TOLD ASH (a statement), rather than a request, a question or ASH's own words quoted back? 8 Dec 15:00: 'Recommend me videos about my conspiracy theory' came back as 'You told me: ...'."""
    return not _NOT_TOLD.match((s or "").strip())


def told_about(text: str) -> List[str]:
    m = _TOLD.match(text or "")
    if not m:
        return []
    out = []
    for part in re.split(r"\s*(?:,|\band\b|\bor\b|&)\s*", m.group("t")):
        p = re.sub(r"^(?:my|the|our|your)\s+", "", part.strip(), flags=re.I).strip(" .")
        if p and p.lower() not in ("it", "that", "this", "them"):
            out.append(p.lower())
    return out


_SOUND_ALIKE = [
    (re.compile(r"^\W*(?:ash[,\s]+)?boss\W*$", re.I), "pause"),                       # "Boss." = pause (13:27); the old rule needed "boss the video"
    (re.compile(r"^(\W*(?:ash[,\s]+)?)blay\b", re.I), "play"),                         # "Blay my video." = play my video (13:17)
]
_BACK_TO = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:anyway|anyways|ok(?:ay)?|so|right|alright)[,\s]+)*(?:let'?s\s+(?:get|go)\s+)?back\s+to\s+(?:the\s+|my\s+|our\s+)?(?P<t>[\w' -]{2,40}?)"
                      r"(?:\s+(?:then|now|again|thing|question|topic))?\W*$", re.I)
_CARD_Q = re.compile(r"^\W*(?:(?:and|so|ok(?:ay)?)[,\s]+)*(?:ash[,\s]+)?(?:what(?:'s|\s+is)\s+(?:waiting|pending)(?:\s+for\s+me)?|what\s+are\s+we\s+(?:talking|on)\s+about|what\s+were\s+we\s+(?:on|talking\s+about)|what\s+(?:have|had)\s+we\s+been\s+(?:talking|chatting)\s+about|where\s+were\s+we|what\s+was\s+i\s+(?:saying|talking\s+about)|what\s+did\s+you\s+(?:just\s+)?ask\s+me|what\s+question\s+(?:is|are)\s+(?:open|waiting)|are\s+you\s+waiting\s+for\s+(?:me|an\s+answer))\W*$", re.I)
_KNOW_IT = re.compile(r"^\W*(?:(?:ash|yes|yeah|yep|ok(?:ay)?|i\s+know|so|and)[,\s]+)*(?:i\s+(?:already\s+)?know\s+(?:these|those|that|this|them|it|about\s+(?:it|them|that))|i(?:'ve|\s+have)\s+(?:already\s+)?(?:used|seen|tried)\s+(?:it|them|these|those|that)|i\s+use\s+(?:it|them|these|those)(?:\s+(?:all\s+the\s+time|often|a\s+lot|every\s+day))?|already\s+know(?:\s+(?:that|these|it))?|know\s+(?:these|that|it))\b.*$", re.I)
_NAME_FIX = re.compile(r"^\W*(?:(?:ash|so|and|no|well|ok(?:ay)?)[,\s]+)*(?:it'?s|its|it\s+is|that'?s|the\s+name\s+is|that\s+is)\s+(?P<right>[A-Za-z0-9 ]{3,30}?)\s+(?:and\s+)?not\s+(?P<wrong>[A-Za-z0-9 ]{2,30}?)\W*$", re.I)
_NOTHING = re.compile(r"^\W*(?:(?:ash|oh|no|nah|well)[,\s]+)*(?:nothing|never\s*mind|nvm|forget\s+it|skip\s+it|it'?s\s+nothing|no\s+worries)\W*$", re.I)
_LIKE_WHAT = re.compile(r"^\W*(?:(?:ash|and|so|oh)[,\s]+)*(?:(?:like|such\s+as)\s+)?(?:what|which(?:\s+(?:ones|things))?|for\s+example|e\.?g\.?|what\s+things|what\s+are\s+they)\W*$", re.I)
_MIND = re.compile(r"^\W*(?:(?:and|so|ok(?:ay)?)[,\s]+)*(?:ash[,\s]+)?(?:how\s+(?:do|does|can)\s+(?:you|your)\s+(?:use\s+)?(?:your\s+)?(?:mind|concepts?|concept\s+(?:graph|model|mind)|brain)(?:\s+work)?|"
                   r"how\s+does\s+your\s+(?:mind|concept\s+\w+)\s+(?:work|help)|what\s+(?:is|does)\s+your\s+(?:mind|concept\s+(?:graph|mind|model))(?:\s+(?:do|for))?)\W*$", re.I)
_CODE = re.compile(r"^\W*(?:(?:and|so|ok(?:ay)?)[,\s]+)*(?:ash[,\s]+)?(?:what\s+(?:do|can)\s+you\s+(?:know|tell\s+me)\s+about|tell\s+me\s+about|describe|explain)\s+(?:your|ur)\s+(?:own\s+)?(?:code|source(?:\s+code)?|codebase|repo(?:sitory)?|core\s+dash|implementation)(?:,?\s+ash)?\W*$", re.I)


def self_page(text: str, root: str, concepts: int = 0) -> Optional[str]:
    """What ASH says about its own mind and its own code (asked on 30 Nov, 1 Dec and 2 Dec and never answered), from the files themselves: counts are read, not written down."""
    import os
    if _MIND.match(text or ""):
        n = f"{concepts} named concepts" if concepts else "a network of concepts"
        return (f"My mind is {n} and how they connect. Every line you say is read first: is it a question, a command, praise, a feeling, or something you believe, and what is it about. "
                "I keep the last ten minutes' subjects, so 'them', 'it' and 'give me an example' mean what we were just on. When you think aloud I give the model what I hold on the subject "
                "and what I don't, and it does the wording. Ask 'what do you know about X' to see what I hold, and 'what did you learn' for the lessons.")
    if _CODE.match(text or ""):
        try:
            daemon = sum(f.endswith(".py") for _dp, _d, fs in os.walk(os.path.join(root, "src", "daemon")) for f in fs)
            tests = len([f for f in os.listdir(os.path.join(root, "tests")) if f.startswith("tst_") and f.endswith(".py")])
        except OSError:
            return None
        return (f"I'm written in Python. src/daemon is the always-on loop and its {daemon} parts (what I hear, the rules, the actions, the memory), src/brain is the thinking (quick rules first, "
                f"the language model last), src/concepts is the mind, src/senses and src/vision are what I perceive, and tests holds {tests} test files. documentation/ASH-reference.md "
                "is the map; ask 'which command is for X' or 'list your features' for what I can do.")
    return None


class Front:
    def __init__(self, rt):
        self.rt = rt

    def _say(self, ev, line: str, outcome: str = "desktop") -> bool:
        self.rt._wonder_say(ev, type("R", (), {"say": line, "outcome": outcome})())
        return True

    def _back_to(self, topic: str, now: float) -> str:
        """Where a subject was left, from what ASH holds of this conversation: the belief put forward on it, else the person's last line about it. The subject goes back to
        the top of the stack so "it" and "that" mean it again. "" when nothing said today is about it (then it is an ordinary line)."""
        rt = self.rt
        t = " ".join((topic or "").lower().split())
        words = [w for w in re.findall(r"[a-z0-9']{3,}", t) if w not in ("the", "and", "our", "that", "this", "thing", "topic")]
        if not words:
            return ""
        st = getattr(rt, "_tstack", None)
        claim = ""
        if st is not None:
            for it in list(getattr(st, "items", []) or []):
                if any(w in str(it.get("topic", "")) for w in words) and it.get("claim"):
                    claim = str(it["claim"])
                    break
        own = [x for x in list(getattr(rt, "_recent_user", []) or []) if any(w in x.lower() for w in words) and not _BACK_TO.match(x)]
        if not claim and not own:
            return ""
        if st is not None:
            st.push(t)
            rt._topic_stack = st.topics()
        left = f"you said \u201c{(claim or own[-1])[:140]}\u201d" if not claim else f"your view was \u201c{claim[:140]}\u201d"
        return f"Back to {t}. Where we left it: {left}."

    def _resubmit(self, ev, text: str, **meta) -> None:
        from src.senses.base import SensorEvent
        m = dict(getattr(ev, "meta", None) or {}, **meta)
        self.rt.submit(SensorEvent(source=ev.source, modality=ev.modality, text=text, addressed=True, salience=getattr(ev, "salience", 0.9), urgency=getattr(ev, "urgency", 0.6), meta=m))

    def _brainstorm(self, ev, text: str, now: float, said_to_ash: bool) -> bool:
        from ..companion import brainstorm as bs
        rt = self.rt
        ses = getattr(rt, "_brain_session", None)
        if ses is None:
            m = bs.START.match(text)
            if not m or not said_to_ash:
                return False
            topic = (m.groupdict().get("topic") or m.groupdict().get("topic2") or "").strip()

            def against_memory(line: str) -> str:
                from ..memory import claims
                try:
                    for c in list(rt._claims().items.values()):
                        if c.get("status") != "dropped" and claims.contradicts(str(c.get("text", "")), line):
                            return f"That goes against something you told me earlier: “{str(c.get('text', ''))[:90]}”."
                except Exception:
                    pass
                return ""
            rt._brain_session = bs.Session(topic=topic, clock=lambda: rt.clock(), contradict=against_memory)
            return self._say(ev, "Listening. Think out loud; I'll write it down and only jump in if something contradicts what you said or what I hold, or if you ask me. Say “quiet” to stop my comments, “that's it” to finish.", "followup")
        if bs.END.match(text) or bs.MAKE_PLAN.match(text):
            rt._brain_session = None
            steps = ses.steps()
            if steps:
                rt._plan_pending = (ses.topic or "brainstorm", steps, now)
            try:
                rt._notes_keep(ses.note_text()) if hasattr(rt, "_notes_keep") else None
            except Exception:
                pass
            return self._say(ev, ses.summary(), "followup")
        if bs.QUIET.match(text):
            ses.quiet = True
            return self._say(ev, "Okay, I'll just write it down.", "followup")
        if bs.TALK.match(text) and ses.quiet:
            ses.quiet = False
            return self._say(ev, "Okay, I'll jump in when I have something.", "followup")
        rd = getattr(rt, "_last_reading", None)
        act = getattr(rd, "act", "") if rd is not None and getattr(rd, "text", "") == text else ""
        if act == "command" and not bs.ASKED.search(text):
            return False                                            # "open the calculator" is still a command
        if re.match(r"^\W*ash\b", text, re.I) and act == "question" and not bs.ASKED.search(text):
            return False                                            # a question put to ASH by name is answered
        r = ses.hear(text, act, now)
        rt.gate.note_user_turn()
        if r:
            return self._say(ev, r, "followup")
        return True

    def handle(self, ev, now: float) -> bool:
        rt = self.rt
        meta = getattr(ev, "meta", None) or {}
        text = str(getattr(ev, "text", "") or "").strip()
        if not text or meta.get("fronted") or not rt._user_source(ev) or rt._is_guest(ev) or rt.privacy.paused:
            return False
        said_to_ash = rt._meant_for_ash(ev) or (now - float(getattr(rt, "_last_out_at", 0.0) or 0.0) <= 90.0)      # ASH spoke a moment ago: the line is part of that conversation even when the microphone doubted it
        # 0. thinking out loud (brainstorm.py): a session started on request listens to everything the person says, answering only for a reason
        try:
            if self._brainstorm(ev, text, now, said_to_ash):
                return True
        except Exception:
            import logging
            logging.getLogger("ash.daemon.nlu.front").exception("Brainstorm step failed")
        # 1. a command with a feeling after it is the command ("Ash, shut down, this is awful.")
        cmd = command_tail(text)
        if cmd and (said_to_ash or re.match(r"^\W*ash\b", text, re.I)):
            self._resubmit(ev, cmd, fronted="tail", heard_as=text)
            return True
        if not said_to_ash:
            return False
        # 1b. praise and bare insults never reach the model: praise gets a thank-you, an insult gets quiet (the repair mode already counted it)
        rd = getattr(rt, "_last_reading", None)
        if rd is not None and getattr(rd, "text", "") == text:
            if rd.act == "praise" and not meta.get("question"):
                return self._say(ev, "Thanks.", "answer")
            if rd.act == "feeling" and len(text.split()) <= 3:
                try:
                    from ..devices import ctlbridge
                    recent_action = ctlbridge._last(rt, now, 600.0) is not None
                except Exception:
                    recent_action = False
                if not recent_action:                          # right after a control action the control layer answers ('bruh' offers the undo); otherwise one plain line (3 Dec: silence read as being ignored)
                    rt.gate.note_user_turn()
                    if not re.search(r"\b(?:dumb\w*|stupid|idiot\w*|useless|moron\w*|trash|garbage)\b", text, re.I):
                        return True                          # a backchannel sound ('bruh', 'ugh') stays quiet
                    return self._say(ev, "Fair -- that last one missed. Tell me what you actually wanted and I'll do that.", "answer")
        # 1c. words heard by sound that are commands ("Boss." = pause, "Blay my video" = play)
        for rx, word in _SOUND_ALIKE:
            m = rx.match(text)
            if m:
                fixed = (word + text[m.end():]) if m.groups() else word
                self._resubmit(ev, fixed, fronted="sound", heard_as=text)
                return True
        # 1c0. "yes" to an offer to look up a subject ASH holds nothing on (the conversation card shows it): learn it
        go = getattr(rt, "_gap_offer", None)
        if go and now - float(go[1]) <= 180.0:
            from . import yesno
            if yesno.is_yes(text):
                rt._gap_offer = None
                self._resubmit(ev, "learn about " + str(go[0]), fronted="gap", heard_as=text)
                return self._say(ev, f"Okay, looking up {go[0]}.", "followup")
            if yesno.is_no(text):
                rt._gap_offer = None
                return self._say(ev, "Okay, I'll leave it.", "followup")
        # 1c1. "Omar's birthday is March 3": kept as an occasion (occasions.py)
        try:
            from .. import jarvis
            from ..agenda import occasions as _oc
            bd = _oc.parse_birthday(text)
            if bd:
                jarvis.occasions(rt).add(bd[0], bd[1][0], bd[1][1])
                months = ["", "January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
                return self._say(ev, f"Got it -- {bd[0]}'s birthday is {months[bd[1][0]]} {bd[1][1]}.", "answer")
        except Exception:
            pass
        # 1c2. a reaction to a tip ("i know these and have used them often"): that feature is known, and the tip does not come back
        ts = getattr(rt, "_tip_shown", None)
        if ts and now - float(ts[0]) <= 180.0 and _KNOW_IT.match(text):
            rt._tip_shown = None
            rt.__dict__.setdefault("_used_features", {})[ts[1]] = True
            return self._say(ev, f"Okay -- no more tips about {ts[2]}.", "answer")
        # 1c3. "it's Samsung Flow, not Flux": the name of an app in the notifications is corrected once and kept (toasts.py)
        mn = _NAME_FIX.match(text)
        if mn and getattr(rt, "toasts", None) is not None:
            from .. import toasts as _tz
            wrong = re.sub(r"[^a-z0-9]", "", mn.group("wrong").lower())
            right = " ".join(mn.group("right").split())
            seen = {re.sub(r"[^a-z0-9]", "", a.lower()) for _w, a, _f in list(rt.toasts.recent)}
            hit = [a for _w, a, _f in list(rt.toasts.recent) for _k in [re.sub(r"[^a-z0-9]", "", a.lower())] if wrong and wrong in _k and right.lower().replace(" ", "") != _k]
            if hit:
                for a in dict.fromkeys(hit):
                    _tz.learn_alias(a, right.title() if right.islower() else right)
                    rt.toasts.recent = type(rt.toasts.recent)([(w, (right.title() if right.islower() else right) if a2 == a else a2, f) for w, a2, f in rt.toasts.recent], maxlen=rt.toasts.recent.maxlen)
                try:
                    base = getattr(rt.cfg, "life_dir", None)
                    if base:
                        _tz.save_aliases(os.path.join(base, "app_aliases.json"))
                except Exception:
                    pass
                return self._say(ev, f"Okay -- I'll call it {right.title() if right.islower() else right}.", "answer")
        # 1c4. "Nothing." / "never mind" right after ASH asked something ("I only caught part of that -- say the rest?"): that is the answer, not a line for the wish list (5 Dec 15:24)
        if _NOTHING.match(text) and str(getattr(rt, "_last_out", "") or "").rstrip().endswith("?") and now - float(getattr(rt, "_last_out_at", 0.0) or 0.0) <= 30.0:
            return self._say(ev, "Okay.", "answer")
        # 1c5. "Like what?" after ASH said how many things it saved / noticed ("I saved 2 more for a good moment and noticed 32 things...", 5 Dec 10:41 -> the model: "You like what?")
        last = str(getattr(rt, "_last_out", "") or "")
        if _LIKE_WHAT.match(text) and now - float(getattr(rt, "_last_out_at", 0.0) or 0.0) <= 120.0 and re.search(r"\b(?:saved\s+\d+|noticed\s+\d+)\b", last):
            bits = []
            try:
                held = rt.wonder.pending() if getattr(rt, "wonder", None) is not None else []
            except Exception:
                held = []
            if held and "saved" in last:
                bits.append("The questions I saved: " + "; ".join(str(h.get("question") or h.get("subject") or "") for h in held[:4] if (h.get("question") or h.get("subject"))) + ". Say “ask me” and I'll ask.")
            if "noticed" in last:
                bits.append("The things I noticed are what you did on the computer -- the windows and apps you used; “what am I working on” and “what do you know about <an app>” show what I kept.")
            if bits:
                return self._say(ev, " ".join(bits), "answer")
        # 1c9. "Anyway, back to the schema": the subject picked up again, with where it was left (200 in ideas-2026-12-06-more.md). A bare return only; "back to the
        # schema, how do I index it" is a question and goes on as one, with the subject promoted so it is read against it.
        m = _BACK_TO.match(text)
        if m:
            said = self._back_to(m.group("t"), now)
            if said:
                return self._say(ev, said, "answer")
        # 1d0. "what are we talking about" / "what's waiting": the conversation card, spoken
        if _CARD_Q.match(text):
            from . import dialogue
            c = dialogue.card(rt, now)
            bits = []
            bits.append("We're on " + ", ".join(c["topics"][:3]) + "." if c["topics"] else "We're not on anything in particular.")
            if c["claim"]:
                bits.append(f"You put forward an idea about {c['claim'].get('topic')}: “{str(c['claim'].get('claim'))[:120]}”.")
            if c["pending"]:
                p0 = c["pending"][0]
                bits.append(f"I'm waiting for your answer to: {p0['ask']} ({p0['left_s']} s left).")
            else:
                bits.append("Nothing is waiting for an answer.")
            return self._say(ev, " ".join(bits), "answer")
        # 1d. ASH's own mind and code
        try:
            root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
            n = 0
            try:
                n = len(rt.brain.concepts.net.concepts)
            except Exception:
                pass
            page = self_page(text, root, n)
        except Exception:
            page = None
        if page:
            return self._say(ev, page, "answer")
        # 2. "I meant CPU": the last line, corrected, run again
        prev = getattr(rt, "_prev_line_before", None)
        if prev and now - prev[1] <= 240.0:
            _apps = set(getattr(getattr(rt, "desktop", None), "apps", {}) or {})
            fixed = correction(prev[0], text, kind_of=lambda w: "app" if w.lower() in _apps else "")
            playing = bool(getattr(getattr(rt, "play", None), "playing", False))
            if fixed and (playing or len(fixed.split()) < 3):
                fixed = None                              # inside a game the line is its answer; and a two-word result ("to bro") is not a line to run (5 Dec 15:24: "I said to bro" rewrote "Tool." and went to the model)
            if fixed:
                try:
                    from ..memory.claims import sentences
                    for o, n in zip(sentences(prev[0]), sentences(fixed)):
                        if o != n:
                            rt._claims().replace(o, n)           # the claim kept from the misheard line is the corrected one
                except Exception:
                    pass
                self._say(ev, f"Taking that as: {fixed}", "followup")
                self._resubmit(ev, fixed, fronted="correction", heard_as=text)
                return True
        # 3. "how to use them": the thing being talked about
        stack = list(getattr(rt, "_topic_stack", ()) or ())
        if stack:
            line = resolve(text, stack[0])
            if line:
                self._resubmit(ev, line, fronted="pronoun", heard_as=text)
                return True
        # 4. "what did I tell you about X and Y": what the user said, by topic
        topics = told_about(text)
        if topics:
            from ..memory import knowabout
            sentences = []
            try:
                sentences = list(rt._user_sentences())
            except Exception:
                pass
            hits, seen = [], set()
            try:
                from ..memory.claims import Claims
                for tp in topics:
                    for c in rt._claims().for_topic(tp, 2):
                        d = Claims.describe(c)
                        if d not in seen:
                            hits.append(d)
                            seen.add(d)
            except Exception:
                pass
            if hits:
                return self._say(ev, " / ".join(h[:200] for h in hits[:3]), "answer")
            pieces = [p.strip() for line in sentences for p in re.split(r"(?<=[.!?])\s+", str(line)) if p.strip() and not p.strip().endswith("?") and is_telling(p.strip())]     # what was SAID, not the questions or requests, and not what I said back
            for tp in topics:
                ws = [knowabout._stem(w) for w in knowabout._words(tp)]
                for s in reversed(pieces):
                    if s in seen or s.lower().startswith(("what did i", "what do you")):
                        continue
                    if ws and all(w in s.lower() for w in ws):
                        hits.append(s)
                        seen.add(s)
                        break
            if hits:
                return self._say(ev, "You told me: " + " / ".join(f"“{h[:160]}”" for h in hits[:3]), "answer")
            return self._say(ev, "You haven't told me anything about " + " or ".join(topics) + ".", "answer")
        return False
