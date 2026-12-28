"""
src/daemon/selfaware/capabilities.py

What ASH can do, in one place -- so a question about ASH ("can you learn new things?", "how do I teach you a concept?", "can you chain commands?") is answered from this
list, by meaning, and the language model is not asked (and cannot tell the user "you can't teach me" when you can).

    match(text)      -> Capability | None   a question about ASH's own abilities; found by the words that carry the idea, in any order or wording -- no fixed sentence
    denies(reply)    -> Capability | None   a model answer that says ASH can't do something it can

Offline, no model, no encoder needed. Adding a feature here is one line: its head words, its other words, what ASH says.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional


@dataclass(frozen=True)
class Capability:
    name: str
    heads: FrozenSet[str]          # at least one of these must be in the sentence: the idea itself
    extras: FrozenSet[str]         # words that help
    says: str


def _c(name: str, heads: str, extras: str, says: str) -> Capability:
    return Capability(name, frozenset(heads.split()), frozenset(extras.split()), says)


CAPS: List[Capability] = [
    _c("teach", "teach learn learning study train concept concepts skill skills", "new thing things google web internet read",
       "Yes. Say “from Google, learn how to <something>” and I break it into concepts, check your own notes and history first, read what the web says about each, and keep every concept as a skill. "
       "Say “learn from my documents folder” (or a path) and I read the files in it and keep what each says. Or just tell me (“remember ...”). “What did you learn?” lists what I kept. Offline, I queue the lookup and do it when the internet is back."),
    _c("video", "transcribe transcript transcribing transcripts transcripe captions subtitles video videos youtube", "learn read understand watch content contents",
       "Yes. Give me a video link (“learn from this” and the address) and I read its captions, or transcribe it myself when it has no captions, look at the screen at the moments the speaker points at something, "
       "and keep one lesson per section. It can take a while; I say so first. The deep version needs yt-dlp installed on this machine; without it I read the captions only and say what I could not do."),
    _c("watch", "watch watching demonstrate demonstration observe imitate copy doing mouse", "show shows learn teach skill me do how pc computer sequence moving remembering remember",
       "Yes -- say “watch me”, open the programs and pages you use for the job, then say “that's how you <name>”. I keep the programs and addresses that opened, what you typed and pressed, and what you clicked (by its name on the screen, not just where) as a skill, and "
       "read it back before I run it the first times. You can also write one: “to search google for X means: go to google.com, type X, press enter”."),
    _c("pipes", "chain chains pipe pipes pipeline pipelines combine compose sequence sequentially", "commands tools steps stages multiple several together then",
       "Yes. Each step's output becomes the next step's input, the way a Unix pipe passes one process's output as input to the next. Join steps with “then” or “|”: “find the lease, summarize it, then save it as a note”. Say “… in the background” to keep working meanwhile, “… at the same time as …” for two at once, “call that <name>” keeps a pipe and “run <name>” runs it again; “run <name> every morning at 9” schedules one that only reads. A pipe can start from your clipboard or the screen and go on “only if it mentions X”."),
    _c("faces", "face faces expression expressions wink smile", "make show mix several different",
       "Yes -- say “wink”, “smile”, “look surprised”, or “look sad”. My face also reacts on its own to how things are going."),
    _c("apps", "open launch close switch minimize maximize start app apps program programs", "windows window desktop control computer pc",
       "Yes -- “open chrome”, “switch to discord”, “close that”, “minimize it”. I check that it actually started and tell you if I don't see it."),
    _c("music", "music song songs play pause volume mute skip", "media spotify youtube playing",
       "Yes -- “play”, “pause”, “next song”, “volume up”, “mute”, and “what's playing?” (I read it from the window title)."),
    _c("files", "files file documents document folder folders pdf", "find search read summarize open",
       "Yes -- “find my lease”, “read it”, “summarize it”; I can also search inside documents and PDFs and keep what I find as a note."),
    _c("reminders", "remind reminder reminders timer timers alarm alarms", "set schedule later tomorrow",
       "Yes -- “remind me in ten minutes to ...”, “set a timer for five minutes”, “wake me at seven”."),
    _c("privacy", "privacy private", "mute muted pause paused listening watching camera microphone mic screen off on",
       "Yes -- “privacy on” stops me looking and listening, “mute” turns the microphone off, and “what can you see right now?” tells you the truth about what is on."),
]
_ACTION = {"apps", "music", "files", "reminders"}          # things ASH does on an order: with an object or a "please" the line is for the command rules
_BY_NAME: Dict[str, Capability] = {c.name: c for c in CAPS}

_RECALL = re.compile(r"(?:what|which)\s+(?:did|have|do|has)\s+(?:you|your|u)\s+(?:learn(?:ed|t)?|know|find|found)|(?:what|which)\s+(?:\w+\s+)?(?:do|did|have)\s+(?:you|your|u)\s+(?:know|have|hold|keep|understand)\b|(?:what|which)\s+(?:did|have|do|has)\s+(?:you|your|u)\s+\w{3,8}\s+(?:about|on|of)|show\s+me\s+(?:your|the)\s+\w+\s+(?:tree|graph|map|list)", re.I)
_WORDS = re.compile(r"[a-z']+")
_ME = re.compile(r"\b(?:you|your|yours|ash|yourself|u)\b", re.I)
_ASKING = re.compile(r"\b(?:can|could|will|would|do|does|did|how|what|which|able|possible|should|is\s+it|are\s+you|ways?)\b", re.I)


_CAN_FORM = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:so|and|ok(?:ay)?|but)[,\s]+)*(?:can|could|will|would|do|does|are|is|am|may|should)\b", re.I)


def opening(text: str, says: str) -> str:
    """A leading "Yes." answers a yes/no question; a how/what question ("how do I teach you a concept?") is not one, so its answer starts at the content."""
    if _CAN_FORM.match((text or "").strip()):
        return says
    return re.sub(r"^Yes[.,]?\s*(?:--\s*)?", "", says, count=1)


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


def _tokens(text: str):
    return {_stem(w) for w in _WORDS.findall((text or "").lower())}


_HEADS = {c.name: frozenset(_stem(h) for h in c.heads) for c in CAPS}
_EXTRAS = {c.name: frozenset(_stem(e) for e in c.extras) for c in CAPS}


def match(text: str) -> Optional[Capability]:
    """A question about what ASH can do, found by meaning-bearing words (any wording, any order). None for anything else -- including a command ("open chrome") or a plain statement."""
    t = (text or "").strip()
    if not t or len(t) > 140 or not _ME.search(t) or not _ASKING.search(t):
        return None
    if not re.match(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:so|and|ok(?:ay)?|but)[,\s]+)*(?:can|could|do|does|did|how|what|is|are|will|would|which|am|may|should|ways)\b", t, re.I):
        return None                    # a question about ASH starts as one; "remember that when I tell you ... watching ..." is a statement, and is somebody else's
    if re.match(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:please\s+)?(?:open|close|play|pause|switch|remind|set|find|search|learn|remember|forget|call|run)\b", t, re.I) and not re.search(r"\b(?:can|could|how|what|do|does)\b", t, re.I):
        return None
    if _RECALL.search(t):
        return None                    # "what did you learn about X" asks for the content, not for whether it can
    if re.search(r"\b(?:teach|train|coach)\s+(?:me|us|him|her|them|my|our)\b", t, re.I) and not re.search(r"\b(?:teach|train|coach)\s+you\b|\byou\s+(?:to\s+)?(?:learn|know)\b", t, re.I):
        return None                    # "can you teach me guitar" asks ASH to teach, not how ASH is taught
    toks = _tokens(t)
    command_like = bool(re.search(r"\b(?:the|a|an|my|this|that|it|them|for\s+me|please)\b", t, re.I))      # "can you pause the music for me" is an order, not a question about ability
    best, best_score = None, 0
    for c in CAPS:
        h = toks & _HEADS[c.name]
        if not h or (c.name in _ACTION and command_like):
            continue
        score = 2 * len(h) + len(toks & _EXTRAS[c.name])
        if score > best_score:
            best, best_score = c, score
    return best if best is not None and best_score >= 2 else None


def closest(text: str) -> Optional[Capability]:
    """The thing ASH can do that a piece of text is nearest to, by the words that carry each idea (heads count double); None when nothing is near."""
    toks = _tokens(text)
    best, best_score = None, 0
    for c in CAPS:
        score = 2 * len(toks & _HEADS[c.name]) + len(toks & _EXTRAS[c.name])
        if score > best_score:
            best, best_score = c, score
    return best if best_score >= 2 else None


# ASH saying that ASH can't. Not any "don't" anywhere in the reply: 26 Dec good answers (a list of new abilities, two about the calendar) were thrown away because they had a
# negative word in one place and a word like "learn" or "remind" in another. "I can't find / see / tell ..." is about this one thing, not about what ASH is able to do.
_I_CANT = re.compile(r"\b(?:i\s+(?:\w+ly\s+)?(?:can'?t|cannot|can\s+not)(?!\s+(?:\w+ly\s+)?(?:find|see|tell|say|think|be|remember|recall|confirm|verify|help\s+but)\b)"
                     r"|i(?:\s+am|'?m)\s+(?:unable|not\s+able)\b"
                     r"|i\s+(?:\w+ly\s+)?(?:don'?t|do\s+not)\s+(?:\w+ly\s+)?(?:learn|support|know\s+how|have\s+(?:the\s+|a\s+|an\s+|any\s+)?(?:\w+\s+)?(?:ability|way|access|capability|capabilities|feature|means))\b"
                     r"|you\s+(?:can'?t|cannot|can\s+not)\s+\w+\s+me\b"
                     r"|(?:isn'?t|not)\s+possible\s+for\s+me\b)", re.I)
_CLAUSE_END = re.compile(r"[,;:.!?\n]|\s--\s|\s[\u2013\u2014]\s|\b(?:but|until|unless|because|while)\b", re.I)


def denies(reply: str) -> Optional[Capability]:
    """A model answer that says ASH can't (or doesn't) do what it does: "You can't teach me new concepts; I don't learn". The capability it denied, else None.
    The thing denied has to be in the same clause as the "can't"."""
    r = (reply or "").replace("\u2019", "'")
    for m in _I_CANT.finditer(r):
        end = _CLAUSE_END.search(r, m.end())
        toks = _tokens(r[m.start():end.start() if end else len(r)])
        for c in CAPS:
            if c.name != "privacy" and toks & _HEADS[c.name]:
                return c
    return None
