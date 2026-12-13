"""
src/daemon/selfaware/explain.py

"Why did you say that?"

Every time ASH says something, the ambient loop notes why, as a small record
(what kind of remark it was, and the facts behind it). Asked "why did you say
that?", "why are you asking?" or "why did you do that?", ASH answers from
that record in plain words, by rule:

    an answer      what was asked, what ASH read it as, which tool it used,
                   and whether it came from a quick reflex or the model
    a question     what it did not know and how it noticed (mentioned three
                   times, two answers that clash, a routine seen on five days)
    a remark       what made the moment seem right (a pause after forty
                   minutes of work, the first time at the computer today)
    an action      that the user asked for it

The full decision trace (`ashctl.py why`) stays for debugging; this is the
answer a person would give.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional

_ASKED = re.compile(
    r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:but\s+|so\s+)?(?:why|how come)\s+(?:(?:did|do|are|would|were)\s+)?you\s+"
    r"(?:say(?:ing)?|said|ask(?:ing|ed)?|do(?:ing)?|did|tell(?:ing)? me|told me|bring(?:ing)? (?:that|it) up|"
    r"brought (?:that|it) up|mention(?:ing|ed)?|suggest(?:ing|ed)?|open(?:ing|ed)?|want(?:ed)? to know)\b"
    r"(?:\s+(?:that|this|it|me that|so))?\s*\??\s*$"
    r"|^\s*(?:why|how come|how so|why so|why is that|how is that)\s*\??\s*$"                    # 3 Dec 11:56: "how so" went to the model
    r"|^\s*what made you (?:say|ask|do) (?:that|this)\s*\??\s*$"
    # 4 Dec 19:39-19:40: "What are you talking about?" after an odd line went to the model, which made up a second explanation on top of the first
    r"|^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:wait|sorry|um+|uh+)[,\s]+)?(?:what\s+are\s+you\s+(?:talking|going)\s+(?:about|on\s+about)|where\s+did\s+(?:that|this)\s+come\s+from"
    r"|what\s+was\s+that\s+(?:about|supposed\s+to\s+mean)|why\s+would\s+you\s+say\s+(?:that|this)|what\s+does\s+that\s+have\s+to\s+do\s+with\s+anything)\s*[?!.]*\s*$", re.I)


# "Why did you say the one before it?" -- the answer before the last, not the last (25 Nov: it explained the last line only).
_BEFORE = re.compile(
    r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:but\s+|so\s+)?(?:why|how\s+come)\s+(?:(?:did|do|were|would)\s+)?you\s+(?:say|said|answer(?:ed)?|tell\s+me|told\s+me)\s+"
    r"(?:the\s+one|what\s+you\s+said|that\s+answer|the\s+answer)\s+before(?:\s+(?:that|it|this))?\s*\??\s*$", re.I)


def asks_before(text: str) -> bool:
    t = (text or "").strip()
    return bool(t) and bool(_BEFORE.match(t))


# "Why are you saying something and writing something else?" (28 Nov) -- the spoken line and the one on the screen differ when brief mode says the short
# version, and always in what is left out of speech (links, code, symbols). Answered from that, not from the camera.
_MISMATCH = re.compile(
    r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:so|but|and|wait|ok(?:ay)?)[,\s]+)*(?:why\s+(?:are|do|did)\s+you\s+(?:saying|say|said|reading|read)\s+(?:something|one\s+thing|a\s+different\s+thing|different\s+things?)\s+(?:and|but|while|than)\s+(?:writing|write|wrote|showing|show|typing|type|displaying)\s+(?:something\s+else|another\s+thing|a\s+different\s+thing|something\s+different)"
    r"|(?:why\s+)?(?:is|are)\s+(?:what\s+you\s+(?:say|said)|your\s+(?:voice|speech))\s+(?:different\s+(?:from|than|to)|not\s+(?:the\s+same\s+as|what\s+(?:is|'s)))\s+(?:what\s+you\s+(?:write|wrote|show)|(?:the\s+)?(?:text|screen|writing))"
    r"|(?:the\s+)?(?:text|screen|writing)\s+(?:is\s+)?(?:different|doesn'?t\s+match)\s+(?:from\s+|than\s+|to\s+|with\s+)?(?:what\s+you\s+(?:say|said)|(?:the\s+)?(?:voice|speech)))\s*\??\s*$", re.I)


_SPEAK = re.compile(r"\b(?:say|says|said|saying|speak|speaks|spoke|spoken|voice|out\s+loud|aloud)\b", re.I)
_WRITE = re.compile(r"\b(?:write|writes|wrote|written|writing|screen|text|typed|display\w*|show\w*|on\s+screen)\b", re.I)
_DIFFER = re.compile(r"\b(?:different|differ\w*|not\s+the\s+same|doesn'?t\s+match|don'?t\s+match|mismatch\w*|something\s+else|something\s+(?:that\s+)?(?:you\s+)?didn'?t|not\s+what|completely\s+different|"
                     r"didn'?t\s+(?:write|show|type)|not\s+on\s+the\s+screen|isn'?t\s+on\s+the\s+screen|"
                     # 4 Dec 16:42 / 19:07: "saying something other than what you are writing", "saying things that are not written on your screen"
                     r"other\s+than|(?:are|is)n'?t\s+(?:written|shown)|(?:are|is)\s+not\s+(?:written|shown)|not\s+written)\b", re.I)


def asks_mismatch(text: str) -> bool:
    """'Why do you write something different than you say', 'you keep saying stuff that is not on the screen' (2 Dec 13:36-13:38, never answered): a speaking word, a writing word and a difference."""
    t = (text or "").strip()
    if not t or len(t) > 240:
        return False
    if len(t) <= 110 and _MISMATCH.match(t):
        return True
    return bool(_SPEAK.search(t) and _WRITE.search(t) and _DIFFER.search(t) and re.search(r"\byou\b", t, re.I))


def mismatch_reply(brief: bool, shortened: int = 0) -> str:
    s = ("Two things make my voice differ from the screen. When I'm in brief mode I say the short version of a long answer and the screen keeps the whole one"
         + (f" -- I've done that {shortened} time{'s' if shortened != 1 else ''} today" if brief and shortened else "")
         + ". And I leave links, code and symbols out when I speak. ")
    s += ("Brief mode is on now: say “full answers” and I'll read it all." if brief else
          "Brief mode is off right now, so any difference is only the links, code and symbols -- if the words differ, that's a bug, and I've kept the line.")
    return s


_DID_IT = re.compile(
    r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:so|and|but|wait|ok(?:ay)?)[,\s]+)?(?:did\s+you\s+(?:actually\s+|really\s+|just\s+)?"
    r"(?:do|make|finish|manage|get)\s+(?:it|that|this)|did\s+(?:it|that|this)\s+(?:work|happen|go\s+through)|is\s+(?:it|that)\s+done|"
    r"(?:was|has)\s+(?:that|it)\s+(?:done|made|saved|sent)|did\s+you\s+(?:actually\s+)?(?:send|save|open|write|create|set|add)\s+(?:it|that|this))"
    r"(?:\s+(?:though|then|yet|now|ash))*\s*[?.!]*\s*$", re.I)
_SLOW = re.compile(
    r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:so|and|but|wait|ok(?:ay)?)[,\s]+)?(?:why\s+so\s+(?:slow|long)|why\s+(?:did|does|was|is)\s+(?:that|it|this|everything)?\s*(?:take|took|so)?\s*"
    r"(?:so\s+|that\s+|this\s+)?(?:long|slow|forever)|why\s+(?:are\s+you|were\s+you|you'?re)\s+(?:so\s+)?slow|"
    r"what\s+(?:took|takes)\s+so\s+long|how\s+come\s+(?:that|it)\s+(?:took|takes)\s+so\s+long|why\s+did\s+you\s+take\s+(?:so|that|this)\s+long)"
    r"(?:\s+(?:to\s+[\w\s'.-]{1,40}?|for\s+[\w\s'.-]{1,40}?|just\s+now|today))?\s*[?.!]*\s*$", re.I)


def asks_did_it(text: str) -> bool:
    """"Did you do it?", "did that work", "is it done"."""
    t = (text or "").strip()
    return bool(t) and len(t) <= 60 and bool(_DID_IT.match(t))


def asks_slow(text: str) -> bool:
    """"Why did you take that long (to read the clock)?", "why so slow"."""
    t = (text or "").strip()
    return bool(t) and len(t) <= 90 and bool(_SLOW.match(t))


def did_reply(why: Optional[Dict[str, Any]], turn: Optional[Dict[str, Any]] = None) -> str:
    """Whether ASH did the last thing: from its own record of it, never a guess. A model answer that ran no tool did nothing -- it only
    said something, and the user is told so."""
    turn = turn or {}
    if why and why.get("kind") == "answer":
        q = str(why.get("query", "")).strip()
        tool = str(why.get("tool") or turn.get("tool") or "")
        if tool:
            return f"Yes -- the {tool.replace('_', ' ')} tool ran for \"{q}\"; what I said is its result."
        if str(why.get("pathway", "")) in ("slow", "escalated") or turn.get("pathway") in ("slow", "escalated"):
            return ("No -- I only answered in words. Nothing was done: that reply came from the language model, which says what "
                    "sounds right, not what happened. If you wanted something done, say it as a command and I'll do it for real.")
    if why and why.get("kind") in ("asked", "notes", "watch", "correction", "feelings", "facts", "file_created", "file_where"):
        q = str(why.get("query", "")).strip()
        return (f"By my own rules, yes: " + (f"you asked \"{q}\" and I did it." if q else "I did what you asked.") +
                " If it didn't show up, tell me and I'll try again.")
    if not why:
        return "I haven't done anything yet that I can check."
    return "I'm not sure what you mean I did -- ask me again with what it was, and I'll say whether I did it."


def slow_reply(turn: Optional[Dict[str, Any]], mem_percent: Optional[float] = None) -> str:
    """Why the last answer took the time it did, from the brain's own timings."""
    if not turn:
        return "I haven't answered anything slowly that I can remember."
    took = float(turn.get("took_s") or 0.0)
    path = str(turn.get("pathway") or "")
    t = turn.get("timings") or {}
    ms = lambda k: float(t.get(k, 0.0) or 0.0) / 1000.0  # noqa: E731
    if path in ("fast", "reflex") and took < 5.0:
        return f"That one took {took:.1f} s on my side -- no language model, just the tool. If it felt slow, it was something else on the machine."
    parts = []
    for k, label in (("narrate", "phrasing it"), ("deliberate", "deciding what to do"), ("retrieve", "looking through memory"), ("predict", "predicting")):
        if ms(k) >= 1.0:
            parts.append(f"{ms(k):.0f} s {label}")
    where = ", ".join(parts)
    s = f"That one took about {took:.0f} s: it went to the language model" + (f" ({where})" if where else "") + "."
    if mem_percent is not None and mem_percent >= 85:
        s += f" Memory is at {mem_percent:.0f}%, which slows the model down a lot."
    s += " Questions a rule or a tool can answer don't wait for it."
    return s


def asked_why(text: str) -> bool:
    t = (text or "").strip()
    return bool(t) and bool(_ASKED.match(t))


_PATHWAY = {"fast": "a quick reflex, without the language model",
            "reflex": "a quick reflex, without the language model",
            "slow": "thinking it through with the language model",
            "escalated": "thinking it through with the language model, after a quick answer looked wrong",
            "offer": "my own rules, without the language model"}

_WONDER_WHY = {
    "person": "you'd mentioned {subject}{times} and I didn't know who that is",
    "role": "you mentioned {subject} and I don't know their name",
    "between": "you mentioned {subject} together{times} and I didn't know how they know each other",
    "term": "you used \"{subject}\"{times} and I didn't know what it means",
    "fact": "you mentioned {subject} and I don't have it",
    "ambiguous": "I know more than one {subject} and wasn't sure which you meant",
    "intent": "I couldn't tell what you meant earlier",
    "activity": "you keep coming back to {subject} and I don't know what it's for",
    "conflict": "two things you told me about {subject} don't match",
    "stale": "it's been a long while since you told me about {subject}",
    "routine": "you've opened those apps in that order on several different days",
}

_MOMENT_WHY = {
    "joke": "you'd just finished a stretch of work and things seemed to be going fine, "
            "so it seemed a good moment for something light",
    "mood_check": "I hadn't checked in on how you were doing today",
    "system_assessment": "something had gone wrong inside me since I last mentioned it",
    "follow_up": "you'd told me about it before it happened, and it's over now",
    "research": "you'd asked me to look into it, and I'd finished",
}


_SOURCE = re.compile(
    r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:but|so|and|ok(?:ay)?)\s+)?"
    r"(?:where\s+(?:did|do|does)\s+(?:you|u)\s+(?:get|got|find|learn|know)\s+(?:that|this|it|those|these|the)?(?:\s*(?:info(?:rmation)?|answer|stuff|from))?"
    r"|how\s+(?:do|did)\s+(?:you|u)\s+know\s+(?:that|this|it)"
    r"|what(?:'s|\s+is|\s+was)\s+(?:your|the)\s+(?:source|sources)(?:\s+for\s+(?:that|this|it))?"
    r"|(?:where|what)\s+(?:is|was)\s+(?:that|this|it)\s+from"
    r"|who\s+told\s+you\s+(?:that|this)"
    r"|(?:are|is)\s+(?:you|that|this|it)\s+sure(?:\s+about\s+that)?"
    r"|how\s+(?:sure|certain|confident)\s+are\s+you(?:\s+(?:about|of)\s+(?:that|this|it))?|is\s+(?:that|this|it)\s+(?:true|right|correct|accurate|a\s+fact)|can\s+i\s+trust\s+(?:that|this|it))"
    r"(?:\s+(?:from|info(?:rmation)?|that|this|it))*\s*\??\s*$", re.I)


def asks_source(text: str) -> bool:
    """"Where did you get that?": asked about the last answer's source."""
    t = (text or "").strip()
    return bool(t) and bool(_SOURCE.match(t))


def source_reply(why: Optional[Dict[str, Any]]) -> str:
    """Where the last thing said really came from -- the tool, the model's own
    knowledge, or ASH's own rules -- and never the window that was in front."""
    if not why:
        return "I haven't said anything yet that I could trace."
    kind = why.get("kind", "")
    if kind == "answer":
        tool = str(why.get("tool") or "").replace("_", " ")
        how = str(why.get("pathway", ""))
        if tool:
            return (f"From the {tool} tool, which ran when you asked. "
                    + ("It's a quick reflex, not the language model." if how in ("fast", "reflex") else
                       "The language model then put it into words."))
        if how == "reflex":
            return "That was a repeat of what I'd just said, not a new look-up."
        return ("That was my language model answering from what it was trained on -- I didn't look it up or take "
                "it from your files or memory. It can be out of date or wrong, so check it if it matters.")
    if kind == "self":
        return "That came from my own live state -- the model I loaded, this machine, what I hold in memory -- not from the language model."
    if kind == "answered":
        return "That came from what you'd just told me, not from the language model."
    if kind in ("asked", "watch", "stopped", "correction"):
        return "That was my own rules acting on what you asked -- the language model wasn't involved."
    if kind == "facts":
        return "That was the first paragraph of Wikipedia's page on it, fetched when you asked."
    if kind == "notes":
        return "That came from what you asked me to remember, kept on this computer -- not from the language model."
    return "That was something I noticed myself, from your activity on the computer -- not from the language model."


def explain(why: Optional[Dict[str, Any]]) -> str:
    """One or two sentences saying why ASH said or did its last thing, and what the answer stood on."""
    base = _explain(why)
    if not why or not (why.get("kind") == "answer" or why.get("concepts") or why.get("read")):
        return base
    extra = []
    if why.get("read"):
        extra.append("I understood it as: " + str(why["read"]) + (" (it needs " + str(why["frame"]).split("needs ", 1)[1].split(";")[0] + ")" if "needs " in str(why.get("frame", "")) and "needs nothing" not in str(why.get("frame", "")) else "") + ".")
    if why.get("sources"):
        extra.append("What I said on that came " + str(why["sources"]) + ".")
    g = str(why.get("ground") or "")
    if "left out" in g:
        extra.append("I also took out part of the model's answer that nothing I hold backed.")
    if why.get("concepts"):
        extra.append(str(why["concepts"]))
    if why.get("evoked"):
        extra.append("Your line brought to mind " + ", ".join(why["evoked"][:3]) + ".")
    return (base + " " + " ".join(extra)).strip()


def _explain(why: Optional[Dict[str, Any]]) -> str:
    """One or two sentences saying why ASH said or did its last thing."""
    if not why:
        return "I haven't said anything yet that I can explain."
    kind = why.get("kind", "")
    if kind == "answer":
        q = str(why.get("query", "")).strip()
        intent = str(why.get("intent") or "")
        tool = str(why.get("tool") or "")
        how = _PATHWAY.get(str(why.get("pathway", "")), "")
        mode, calls = str(why.get("narration", "")), why.get("model_calls")
        no_model = mode in ("verbatim", "rule") or (calls == 0 and mode != "")
        if intent and intent != "conversation":
            s = f"You asked \"{q}\", and I read it as {intent.replace('_', ' ')}"
            s += f", so I used the {tool.replace('_', ' ')} tool." if tool else "."
        elif not tool and len(q.split()) >= 4 and str(why.get("pathway", "")) in ("slow", "escalated"):
            # 28 Nov: asked "why did you say that" about a mis-routed request it said "I took it as conversation" -- true, and no help. Say what is true:
            # no rule or tool took it, the model guessed, and the line is kept so a rule can be written.
            return (f"You said \"{q}\". I had no rule or tool for that, so the language model answered -- a guess, not something I checked. "
                    "I keep lines like that in my list of things to write a rule for.")
        else:
            s = f"You said \"{q}\", and I took it as conversation, so I just replied."
        if tool and no_model:
            return s + " The words are the tool's own -- the language model wasn't used."          # (it said "thinking it through" on a tool-only turn)
        if tool and mode == "llm":
            return s + " The language model then put the tool's result into words."
        return s + (f" The reply came from {how}." if how else "")
    if kind == "structure":
        b = str(why.get("because") or "").strip()
        return ("I said that because " + b + "." if b else "That came from the map I keep of how things follow each other.") + " It's worked out by rule from what I've seen, not by the language model."
    if kind == "self":
        return "You asked about me, so I answered from my own live state -- the model I loaded, this machine and what I hold in memory -- not from the language model."
    if kind == "wonder":
        w = why.get("wonder") or {}
        n = int(w.get("mentions", 1) or 1)
        times = f" {n} times" if n > 2 else (" twice" if n == 2 else "")
        reason = _WONDER_WHY.get(w.get("kind", ""), "there was something I didn't know").format(
            subject=w.get("subject", "it"), times=times)
        when = (" You'd paused, so it seemed a good moment to ask." if why.get("free")
                else " It seemed important enough to ask at a pause.")
        return f"I asked because {reason}.{when}"
    if kind == "moment":
        r = _MOMENT_WHY.get(str(why.get("moment", "")), "you'd paused and it seemed a good moment")
        return f"I said that because {r}."
    if kind == "check_in":
        m = why.get("minutes")
        return (f"You'd been working for about {int(m)} minutes without a break, so I said something."
                if m else "You'd been working for a while without a break, so I said something.")
    if kind == "briefing":
        b = why.get("briefing", "")
        return ("It's the first time you've been at the computer this morning, so I gave you the morning "
                "briefing." if b == "morning" else
                "It's the evening and you'd paused, so I gave you a summary of the day." if b == "evening"
                else "You asked me for a briefing.")
    if kind == "watch":
        return f"You asked me to tell you when {why.get('what', 'that happened')}."
    if kind == "notes":
        return "You asked me to remember that, or asked about something you'd told me to remember."
    if kind == "memory":
        return "You asked what I hold, so I read back what I keep (what you told me, with where each part came from) from my own memory, not from the language model."
    if kind == "asked":
        q = str(why.get("query", ""))
        if q.strip(" .!?,").lower() in ("yes", "yeah", "yep", "yup", "sure", "ok", "okay", "go ahead", "do it", "no", "nope", "nevermind", "never mind"):
            return "You answered my question with a " + ("no" if q.strip(" .!?,").lower().startswith(("no", "never")) else "yes") + ", so I went by it."   # never describe the user's own answer as what they asked for
        return f"You asked me to: \"{q}\"."
    if kind == "answered":
        return "You'd just answered my question, so I said what I'd taken from it."
    if kind == "correction":
        return "You told me my last answer was for the wrong thing, so I asked what you meant."
    if kind == "observation":
        reasons = [r for r in (why.get("reasons") or []) if r]
        s = f"I noticed {why.get('noticed', 'something')} and it seemed worth mentioning"
        return s + (f" ({'; '.join(reasons[:3])})." if reasons else ".")
    return "I'm not sure I can explain that one."


def route_label(meta: Dict[str, Any], text: str = "", tool: str = "") -> Dict[str, str]:
    """How a line reached the screen, for the console's "why" card: the
    route (rules / tool / model / noticed / wikipedia) and one plain sentence.

    From what the reply's own record already says -- no new signal."""
    pathway = str(meta.get("pathway") or "")
    outcome = str(meta.get("outcome") or "")
    att = meta.get("attention") or {}
    kind = str(att.get("kind") or "") if isinstance(att, dict) else ""
    t = (text or "").rstrip()
    tool = str(tool or "").replace("_", " ")
    if meta.get("degraded"):
        return {"route": "notice", "detail": "The language model wasn't available, so this is a fixed line."}
    if t.endswith("(Wikipedia)"):
        return {"route": "wikipedia", "detail": "The first lines of Wikipedia's page, fetched when you asked. Only the topic was sent."}
    if not meta.get("addressed"):
        return {"route": "noticed", "detail": "ASH said this on its own, from what it saw you doing -- you didn't ask."}
    if pathway == "slow" and tool:
        return {"route": "tool", "detail": f"The {tool} tool ran, and the language model put it into words."}
    if pathway == "slow":
        return {"route": "model", "detail": "The language model answered from what it was trained on. It didn't look this up, so check it if it matters."}
    if pathway in ("fast", "reflex"):
        return {"route": "reflex", "detail": f"A quick habit{' using the ' + tool + ' tool' if tool else ''}, no language model."}
    if outcome or pathway in ("offer", "rules", ""):
        return {"route": "rules", "detail": "ASH's own rules acted on what you said -- the language model wasn't involved."}
    return {"route": "rules", "detail": "ASH's own rules."}
