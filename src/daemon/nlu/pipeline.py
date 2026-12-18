"""
src/daemon/nlu/pipeline.py

Things ASH can already do, chained like a Unix pipe: what one stage produces feeds the next.

    "Find the lease, summarize it, and tell me what it says about pets."          find files | read | summarize | pick out "pets" | say
    "Search Google for pygame sprites, read the first result and save it as a note."  search | read page | note
    research NPU | summarize | note                                               the same, with a pipe, for whoever wants to type it

No syntax to learn: stages are found by what they do ("find ...", "summarize it", "save it as a note"), joined by commas, "then", "and then", "and", or a "|". Each stage declares what it
takes and what it gives -- text, files, page, none -- so a stage that gives files can feed one that wants text (the first file is read: an adapter), and a pipe that cannot be
joined is said so by stage, before anything runs.

    sequential     the default: each stage's output is the next stage's input
    parallel       "... at the same time as ...", "... meanwhile ...": independent pipelines run together and answer in one line
    background     "... in the background": started at once, spoken when done, listed by "what are you doing?", stopped by "stop that"
    confirmed once the plan is read back before the FIRST stage that changes something (a note, a copy, a remembered term); read-only pipes just run

    route          one of ASH's read-only routes (weather, calendar, email, timetable, PC doctor, weekly review) is a stage, found by meaning when the wording is not a pattern ("any new mail")
    each           "find the lease files, read each of them, summarize each, tell me": a stage run once per item (up to EACH_MAX files); a stage that wants one text gets the items joined
    one engine     a line asking for several different read-only things runs as one pipe of route stages (rt_learning._run_route_pipe): one answer, stoppable, savable ("call that ..."), schedulable

Every real thing a stage reaches is behind `Ctx`, so tests use a fake one and nothing is opened, searched, copied or written.
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------------------------------------------------------- stages
TEXT, FILES, PAGE, NONE = "text", "files", "page", "none"
LIST = "list"                              # several texts (the files found, read one by one): what "each" stages take and give; joined into one text for any stage that wants text


@dataclass
class Stage:
    name: str
    takes: str
    gives: str
    effect: bool = False                 # changes something: a note, a copy, a term
    arg: str = ""                        # the stage's own argument ("pygame sprites", "pets")
    say: str = ""                        # how it is read back
    each: bool = False                   # runs once per item of a LIST (or per file found): "summarize each of them"
    route: str = ""                      # for a "route" stage: the read-only route (routes.SPLITTABLE) that answers it


# (name, takes, gives, effect, regex with a named group `a` for its argument)
_DEFS: List[Tuple[str, str, str, bool, str]] = [
    ("find_files", NONE, FILES, False, r"(?:find|locate|look\s+for|dig\s+up|pull\s+up|get)\s+(?:me\s+)?(?:the\s+|my\s+|that\s+)?(?P<a>[\w .'-]{2,40}?)(?:\s+(?:file|document|doc|pdf))?"),
    ("search_web", NONE, PAGE, False, r"(?:search|google|look\s+up|research)(?:\s+google)?(?:\s+for)?\s+(?P<a>[\w .'+#-]{2,60}?)"),
    ("memory", NONE, TEXT, False, r"(?:search|check|look\s+through)\s+(?:my\s+|your\s+)?memory\s+(?:for|about)\s+(?P<a>[\w .'-]{2,40}?)"),
    ("read_file", FILES, TEXT, False, r"(?:read|open|load)\s+(?:it|that|them|the\s+file|the\s+first(?:\s+one)?)"),
    ("read_page", PAGE, TEXT, False, r"(?:read|get|grab)\s+(?:the\s+)?(?:first\s+result|page|article|result|text|it|that)(?:\s+(?:from|of)\s+the\s+page)?"),
    ("summarize", TEXT, TEXT, False, r"(?:summari[sz]e|sum\s+up|give\s+me\s+the\s+gist\s+of|shorten|boil\s+down)(?:\s+(?:it|that|them|this))?"),
    ("about", TEXT, TEXT, False, r"(?:tell\s+me|what\s+does\s+(?:it|that|the\s+\w+)\s+say|show\s+me|pick\s+out|find)\s+(?:what\s+it\s+says\s+)?(?:about|on)\s+(?P<a>[\w .'-]{2,40}?)"),
    ("learned", NONE, TEXT, False, r"(?:read|get|take|use|pull\s+up|bring\s+up)\s+(?:what\s+(?:you(?:'ve)?|i)\s+(?:learned|learnt|have\s+learned)|(?:the\s+|your\s+)?lessons?)\s+(?:from|about|on)\s+(?P<a>[\w .'-]{2,40}?)"),
    ("read_video", NONE, TEXT, False, r"(?:read|watch|get)\s+(?:the\s+|this\s+|that\s+)?(?:video|transcript|captions)(?:\s+in\s+front\s+of\s+me)?"),
    ("learn", TEXT, NONE, False, r"(?:learn|study)\s+(?:from\s+)?(?:it|that|this|them)"),
    ("read_screen", NONE, TEXT, False, r"(?:read|get|grab|take)\s+(?:the\s+|my\s+)?(?:screen|window|what(?:'s|\s+is)\s+on\s+(?:the\s+|my\s+)?screen)(?:\s+text)?"),
    ("read_clipboard", NONE, TEXT, False, r"(?:read|get|grab|take|use)\s+(?:the\s+|my\s+|what(?:'s|\s+is)\s+(?:on|in)\s+(?:the\s+|my\s+))?clipboard(?:\s+text)?"),
    ("when", TEXT, TEXT, False, r"(?:only\s+)?(?:if|when)\s+(?:it|that|they)\s+(?:says?|mentions?|contains?|has|includes?)\s+(?P<a>[\w .'-]{2,40}?)"),
    ("note", TEXT, NONE, True, r"(?:save|keep|put|write|store)\s+(?:it|that|this|them)\s+(?:as|in|into|to)\s+(?:a\s+|my\s+)?note|(?:make\s+a\s+)?note\s+(?:of\s+)?(?:it|that)|note\s+(?:it|that)\s+down"),
    ("remember_as", TEXT, NONE, True, r"(?:remember|keep|learn)\s+(?:it|that)\s+as\s+(?:what\s+)?(?:the\s+)?(?P<a>[\w .'-]{2,40}?)"),
    ("copy", TEXT, NONE, True, r"copy\s+(?:it|that|this)(?:\s+to\s+(?:the\s+)?clipboard)?"),
    ("list_ideas", TEXT, TEXT, False, r"(?:list|give|suggest|generate)\s+(?:me\s+)?(?:some\s+)?(?:project\s+)?ideas(?:\s+(?:for|from)\s+(?:it|that|this|projects))?"),
    ("say", TEXT, NONE, False, r"(?:tell|say|read)\s+(?:it|that|them)(?:\s+(?:out|to\s+me|back))?|tell\s+me|let\s+me\s+know|(?:and\s+)?show\s+me\s+(?:it|that)"),
]
_RX = [(n, t, g, e, re.compile(r"^\s*(?:(?:and|then|and\s+then|next|finally|also)\s+)*(?:" + p + r")\s*[.,;!?]*\s*$", re.I)) for n, t, g, e, p in _DEFS]
_BY_DEF = {n: (t, g, e) for n, t, g, e, _p in _DEFS}
_SPLIT = re.compile(r"\s*(?:\|+|;|,\s*(?:and\s+)?(?:then\s+)?|\s+and\s+then\s+|\s+then\s+|\s+and\s+)\s*", re.I)
_PARALLEL = re.compile(r"\s*(?:,\s*)?(?:meanwhile|at\s+the\s+same\s+time(?:\s+as\s+that)?|while\s+you(?:'re|\s+are)\s+at\s+it|and\s+also\s+in\s+parallel|in\s+parallel(?:\s+with)?)\s*,?\s*", re.I)
_BACKGROUND = re.compile(r"\s*(?:,\s*)?(?:in\s+the\s+background|in\s+background|and\s+tell\s+me\s+when\s+(?:it's|it\s+is|you're|you\s+are)\s+(?:done|finished|ready))\s*[.!?]*\s*$", re.I)
_LEAD = re.compile(r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:ok(?:ay)?|so|and|please|um+)[,\s]+)*(?:(?:can|could|would)\s+you\s+)?(?:please\s+)?", re.I)


_LEARN_THIS = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:ok(?:ay)?|so|and|please)[,\s]+)*(?:learn|study)\s+(?:from|about|on)\s+(?:(?:this|the|that)\s+(?P<k>video|page|article|site|website|tutorial|lecture|talk|presentation|document|paper|lesson|course|window|tab|screen|slides?)|(?P<k2>what(?:'s|\s+is)\s+(?:on|in\s+front\s+of)\s+(?:my|the)\s+(?:screen|display|monitor)|what\s+i(?:'m|\s+am)\s+(?:looking\s+at|watching|reading)))(?:\s+(?:everything|all|whatever|anything|what)(?:\s+(?:it\s+has(?:\s+to\s+offer)?|you\s+can|there\s+is|i\s+should\s+know|it\s+teaches))?)?\W*$", re.I)

_BARE_THIS = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:ok(?:ay)?|so|and|please)[,\s]+)*(?:learn|study)\s+(?:from\s+)?(?:this|that)(?:\s+(?:one|thing|stuff))?\W*$", re.I)

_URL = re.compile(r"\s*[:,-]?\s*(?P<u>https?://\S+|(?:www\.)?(?:youtube\.com|youtu\.be)/\S+)\s*$", re.I)
_LEARN_URL = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:ok(?:ay)?|so|and|please)[,\s]+)*(?:learn|study)\s+(?:from|about|on)\s+(?:this\s+|the\s+|that\s+)?(?:(?:video|page|link)\s*[:,-]?\s*)?$", re.I)


def link_in(text: str) -> str:
    """The address at the end of 'learn from this video : https://...' ('' when there is none)."""
    m = _URL.search(text or "")
    if not m:
        return ""
    u = m.group("u").rstrip(".,)")
    return u if u.lower().startswith("http") else "https://" + u


def learn_this(text: str) -> Optional[str]:
    """'learn from this video' -> the pipe it stands for ('read the video, summarize it, learn from it'); 'learn from this page' -> the same on the page; None otherwise.
    A link at the end ('learn from this video : https://youtube.com/watch?v=...') is the thing to read (7 Dec 21:49: the typed link went to the model, 59 s)."""
    u = link_in(text)
    if u:
        head = (text or "")[:len(text or "") - len(_URL.search(text).group(0))]
        if _LEARN_THIS.match(head.strip()):            # 'learn from <link>' alone is learnlink's (it reads the page or the video's title)
            return "read the page, summarize it, learn from it" if not re.search(r"youtu", u, re.I) else "read the video, summarize it, learn from it"
    if _BARE_THIS.match((text or "").strip()):                 # 8 Dec: 'learn this' was googled as the topic 'this'; it is whatever is in front
        return "read the video, summarize it, learn from it"
    m = _LEARN_THIS.match((text or "").strip())
    if not m:
        return None
    k = (m.group("k") or "").lower()
    # a video, or anything shown on the screen that is not a plain web page: the ladder (the video's captions, else the text the screen reader sees; ambient.read_video)
    return "read the page, summarize it, learn from it" if k in ("page", "article", "site", "website") else "read the video, summarize it, learn from it"


def is_action(clause: str) -> bool:
    """A clause that is one of ASH's own commands for the computer -- switch to / open / close an app, a key, a click, scrolling, full screen, a shortcut, the media keys.
    28 Nov: "Switch to Opera and make it full screen" went to the model (42 s): two commands are a pipe of two action stages."""
    c = _LEAD.sub("", (clause or "").strip())
    if not c or len(c) > 90:
        return False
    try:
        from ..devices import control
        a = control.parse(c)
        if a is not None and a.kind not in ("devices", "refuse") and not (a.kind == "type" and re.match(r"^(?:in|into|on)\b", str(a.arg), re.I)):
            return True
    except Exception:
        pass
    try:
        from ..devices import desktop
        if desktop._OPEN.match(c) or desktop._SWITCH.match(c) or desktop._CLOSE.match(c):
            return True
    except Exception:
        pass
    try:
        from ..devices import media
        if any(rx.match(c) for rx, _k, _s in media._MUSIC) or media._PHOTO.match(c):
            return True
    except Exception:
        pass
    try:
        from ..agenda import reminders
        if any(rx.match(c) for rx in (reminders._REMIND, reminders._TIMER, reminders._TIMER_N, reminders._ALARM)):
            return True
    except Exception:
        pass
    try:
        from ..agenda import weather
        if weather._ASK.search(c) and len(c) <= 60:
            return True
    except Exception:
        pass
    return False


def is_reminder(clause: str) -> bool:
    """A reminder says what to remind about in the rest of the sentence, so it can only end a pipe: 'open chrome and remind me to call mom', never 'remind me to open chrome and
    close word' (that is one reminder)."""
    c = _LEAD.sub("", (clause or "").strip())
    try:
        from ..agenda import reminders
        return bool(reminders._REMIND.match(c))
    except Exception:
        return False


# ---------------------------------------------------------------------------------------------------------------------------- one stage per item, and stages found by meaning
EACH_MAX = 8
EACH_TYPES = {"read_file": (FILES, LIST), "summarize": (LIST, LIST), "about": (LIST, LIST), "note": (LIST, NONE), "say": (LIST, NONE)}     # name -> (takes, gives) when run once per item
_EACH_SUFFIX = re.compile(r"^(?P<head>.+?)\s+(?:each|every\s+one|one\s+by\s+one|each\s+of\s+(?:them|these|those))\s*[.,;!?]*\s*$", re.I)
_EACH_ONLY = re.compile(r"^\W*(?:(?:and|then)\s+)*for\s+(?:each|every)(?:\s+(?:of\s+(?:them|these|those)|one|file|result|document))?\W*$", re.I)
_BARE = [(re.compile(r"^\W*(?:(?:and|then)\s+)*(?:read|open|load)\W*$", re.I), "read_file"), (re.compile(r"^\W*(?:(?:and|then)\s+)*(?:note|save|keep)\W*$", re.I), "note"),
         (re.compile(r"^\W*(?:(?:and|then)\s+)*(?:tell\s+me|say)\W*$", re.I), "say")]


def as_each(st: Stage) -> Optional[Stage]:
    """The same stage run once per item, or None when it makes no sense one by one."""
    t = EACH_TYPES.get(st.name)
    if t is None:
        return None
    return Stage(st.name, t[0], t[1], st.effect, st.arg, st.say + " for each one", each=True)


def route_stage(route: str, clause: str) -> Stage:
    """One of ASH's read-only routes (routes.SPLITTABLE) as a stage: it takes nothing and gives the words it would say."""
    return Stage("route", NONE, TEXT, False, clause, clause, route=route)


# Example phrasings for the stages that need no argument, so "boil it down" is the summarize stage without being worded like its pattern (the sentence encoder, via MEANING_HOOK).
STAGE_SEEDS: Dict[str, List[str]] = {
    "summarize": ["boil it down", "give me the short version", "tl;dr that", "shorten it", "just the gist", "make that shorter"],
    "note": ["write that down", "keep that for later", "jot it down", "save that for me", "put that in my notes"],
    "copy": ["put that on my clipboard", "copy that for me", "i want that on my clipboard"],
    "say": ["let me hear it", "read that out to me", "say it out loud"],
    "read_screen": ["read what's on my screen", "what does the page say", "grab the text on the screen"],
    "read_clipboard": ["read my clipboard", "what's on my clipboard", "use what i copied"],
}
MEANING_HOOK: Optional[Callable[[str], Optional[Tuple[str, str]]]] = None      # set by the runtime: ("stage", name) or ("route", name) when the encoder is sure what one clause means, else None


def match_stage(clause: str) -> Optional[Stage]:
    c = (clause or "").strip()
    m = _EACH_SUFFIX.match(c)
    if m:                                                     # "summarize each of them", "read each", "note each"
        head = m.group("head")
        inner = match_stage(head)
        if inner is None:
            for rx, nm in _BARE:
                if rx.match(head):
                    d = _BY_DEF[nm]
                    inner = Stage(nm, d[0], d[1], d[2], "", _say(nm, ""))
                    break
        if inner is not None:
            e = as_each(inner)
            if e is not None:
                return e
    for name, takes, gives, effect, rx in _RX:
        m = rx.match(c)
        if m:
            arg = (m.groupdict().get("a") or "").strip(" .,'")
            if name in ("find_files", "search_web", "memory", "about", "remember_as", "when") and not arg:
                continue
            if name == "find_files" and re.fullmatch(r"(?:it|that|this|them|something|anything|me)", arg, re.I):
                continue
            return Stage(name, takes, gives, effect, arg, _say(name, arg))
    if is_action(c):
        arg = _LEAD.sub("", c).strip(" .,!?")
        return Stage("act", NONE, NONE, False, arg, arg)
    sum_ = _calc_of(c)
    if sum_ is not None:
        expr, on_prev = sum_
        return Stage("calc", TEXT if on_prev else NONE, TEXT, False, expr, "work it out" if on_prev else f"work out {_LEAD.sub('', c).strip(' .,!?')}")
    asked = ASK_HOOK(c) if ASK_HOOK is not None else None
    if asked:
        return Stage("ask", NONE, TEXT, False, asked, f"ask myself: {_LEAD.sub('', c).strip(' .,!?')}")
    meant = MEANING_HOOK(c) if MEANING_HOOK is not None else None
    if meant:
        kind, name = meant
        if kind == "route":
            return route_stage(name, _LEAD.sub("", c).strip(" .,!?"))
        d = _BY_DEF.get(name)
        if d is not None:
            return Stage(name, d[0], d[1], d[2], "", _say(name, ""))
    return None


# ---------------------------------------------------------------------------------------------------------------------------- tools ASH already has, as stages
ASK_HOOK: Optional[Callable[[str], Optional[str]]] = None       # set by the runtime: the clause (or the plain phrase it means) when one of ASH's own read-only answers takes it -- status, model, hardware, specs, memory, what it can do
_PREV = "987654321"                                             # stands for "that" (the number the stage before gave) while the sentence is turned into a sum
_ON_PREV = re.compile(r"\b(?:that|it|the\s+(?:result|answer|number|total))\b", re.I)
_SHORT = [(re.compile(r"^\W*(?:and\s+|then\s+)?(?:double|twice)\s+(?:that|it)\W*$", re.I), f"{_PREV} * 2"), (re.compile(r"^\W*(?:and\s+|then\s+)?triple\s+(?:that|it)\W*$", re.I), f"{_PREV} * 3"),
          (re.compile(r"^\W*(?:and\s+|then\s+)?(?:halve|half)\s+(?:that|it)\W*$", re.I), f"{_PREV} / 2"), (re.compile(r"^\W*(?:and\s+|then\s+)?(?:square)\s+(?:that|it)\W*$", re.I), f"{_PREV} ** 2")]


def _calc_of(clause: str) -> Optional[Tuple[str, bool]]:
    """A sum, with ASH's own calculator (tools/lesstools.py): "what is 12 times 7" -> (expression, False); "multiply that by 3", "double it", "that plus 5" -> a sum on what the stage before gave -> (expression, True)."""
    c = _LEAD.sub("", (clause or "").strip()).strip(" .,!?")
    if not c or len(c) > 80:
        return None
    try:
        from tools import lesstools
    except Exception:
        return None
    for rx, expr in _SHORT:
        if rx.match(clause or ""):
            return expr, True
    try:
        if _ON_PREV.search(c):
            expr = lesstools.to_expression(_ON_PREV.sub(_PREV, re.sub(r"^(?:and\s+|then\s+)?(?:calculate|work\s+out|compute)\s+", "", c, flags=re.I)))
            return (expr, True) if _PREV in expr else None
        if lesstools.looks_like_arithmetic(c):
            return lesstools.to_expression(c), False
    except Exception:
        return None
    return None


def run_calc(expr: str, prev: Any) -> str:
    """The sum worked out by the calculator; "that" is the first number in what the stage before gave. "" when it cannot be."""
    from tools import lesstools
    if _PREV in expr:
        nums = re.findall(r"-?\d+(?:\.\d+)?", str(prev or ""))
        if not nums:
            return ""
        expr = expr.replace(_PREV, nums[0])
    try:
        return str(lesstools.safe_calc(expr))
    except Exception:
        return ""


def _say(name: str, arg: str) -> str:
    return {"find_files": f"find {arg}", "search_web": f"search for {arg}", "memory": f"search my memory for {arg}", "read_file": "read it", "read_page": "read the page",
            "summarize": "summarize it", "about": f"pick out what it says about {arg}", "note": "keep it as a note", "remember_as": f"remember it as {arg}", "copy": "copy it",
            "say": "tell you", "read_screen": "read the screen", "read_clipboard": "read the clipboard", "when": f"only go on if it mentions {arg}", "act": arg, "learned": f"take what I learned about {arg}", "read_video": "read the video", "learn": "learn from it"}.get(name, name)


def parse(text: str) -> Optional[Dict[str, Any]]:
    """{"parallel": [[Stage...], ...], "background": bool} for a sentence that is a pipe of two or more known stages; None otherwise (a single request is not a pipe)."""
    t = _LEAD.sub("", (text or "").strip())
    if not t or len(t) > 400:
        return None
    background = bool(_BACKGROUND.search(t))
    t = _BACKGROUND.sub("", t)
    groups = [g for g in _PARALLEL.split(t) if g and g.strip()]
    out: List[List[Stage]] = []
    for g in groups:
        pieces = [p for p in _SPLIT.split(g) if p and p.strip()]
        stages: List[Stage] = []
        each_next = False
        for p in pieces:
            if _EACH_ONLY.match(p):                      # "for each of them, summarize it": the next stage runs once per item
                each_next = True
                continue
            st = match_stage(p)
            if st is not None and each_next:
                st = as_each(st)
                if st is None:
                    return None
            each_next = False
            if st is not None:
                stages.append(st)
            elif stages and stages[-1].arg and stages[-1].name not in ("act", "calc", "ask", "route"):
                # a fragment that is not a stage: part of the previous argument ("pygame and sprites" split at "and")
                stages[-1].arg = (stages[-1].arg + " " + p).strip()
                stages[-1].say = _say(stages[-1].name, stages[-1].arg)
            else:
                return None
        if stages:
            out.append(stages)
    if any(is_reminder(s.arg) for g in out for s in g[:-1] if s.name == "act"):
        return None                                  # a reminder takes the rest of the sentence as its words: not a stage in the middle
    total = sum(len(g) for g in out)
    if total < 2 and not (len(out) >= 2):
        return None
    return {"parallel": out, "background": background}


def check_types(stages: List[Stage]) -> Optional[str]:
    """Why these stages cannot be joined, by stage -- before anything runs. Adapters: files -> text (the first file is read), page -> text (the page is read)."""
    have = NONE
    for i, st in enumerate(stages, 1):
        if st.takes != NONE and have == NONE and i == 1:
            return f"{st.say} needs something to work on -- start with a find, a search or your memory."
        if st.takes != NONE and have != st.takes:
            if have == FILES and st.takes == TEXT:
                pass
            elif have == PAGE and st.takes == TEXT:
                pass
            elif have == LIST and st.takes == TEXT:
                pass                                          # the items are joined
            elif have == FILES and st.takes == LIST:
                pass                                          # each file is read
            elif have == NONE:
                return f"stage {i} ({st.say}) has nothing to work on: the stage before it gives nothing."
            else:
                return f"stage {i} ({st.say}) wants {st.takes}, but the stage before it gives {have}."
        have = st.gives if st.gives != NONE else have if st.name in ("say",) else st.gives
    return None


def plan_line(par: List[List[Stage]], background: bool) -> str:
    parts = [" → ".join(s.say for s in g) for g in par]
    return ("; at the same time ".join(parts)) + (" (in the background)" if background else "")


def needs_yes(par: List[List[Stage]]) -> bool:
    return any(s.effect for g in par for s in g)


# ---------------------------------------------------------------------------------------------------------------------------- extractive summary
_STOP = set("the a an and or but of to in on at for with from by is are was were be been it its this that these those as at not no so if then than which who whom what when where why how "
            "i you he she we they me him her them my your our their his can could will would should may might do does did have has had also very just about into over under again".split())


def sentences(text: str) -> List[str]:
    t = re.sub(r"\s+", " ", text or "").strip()
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9“\"'(])", t) if len(s.strip()) >= 20]


def summarize(text: str, n: int = 3) -> str:
    """The n sentences that carry the most of the text's own words, kept in their order. No model, no network."""
    ss = sentences(text)
    if len(ss) <= n:
        return " ".join(ss) if ss else (text or "").strip()[:300]
    freq: Dict[str, int] = {}
    for s in ss:
        for w in set(re.findall(r"[a-z]{3,}", s.lower())):
            if w not in _STOP:
                freq[w] = freq.get(w, 0) + 1
    def score(s: str) -> float:
        ws = [w for w in re.findall(r"[a-z]{3,}", s.lower()) if w not in _STOP]
        return sum(freq.get(w, 0) for w in set(ws)) / (len(ws) ** 0.5 + 1)
    top = sorted(range(len(ss)), key=lambda i: -score(ss[i]))[:n]
    return " ".join(ss[i] for i in sorted(top))


def about(text: str, topic: str, n: int = 2) -> str:
    words = [w for w in re.findall(r"[a-z]{3,}", topic.lower()) if w not in _STOP] or re.findall(r"[a-z]+", topic.lower())
    hits = [s for s in sentences(text) if any(w in s.lower() for w in words)]
    return " ".join(hits[:n]) if hits else ""


# ---------------------------------------------------------------------------------------------------------------------------- running
class Ctx:
    """What a stage reaches. A fake in tests; built by the runtime for real."""

    def find_files(self, q: str) -> List[str]: ...
    def read_file(self, path: str) -> str: ...
    def search_open(self, q: str) -> bool: ...
    def read_page(self) -> str: ...
    def memory(self, q: str) -> str: ...
    def note(self, text: str) -> bool: ...
    def remember(self, name: str, text: str) -> bool: ...
    def copy(self, text: str) -> bool: ...
    def lesson(self, q: str) -> str: ...            # what was learned about a subject (the lesson and the parts of what was read that answer it)
    def read_video(self) -> str: ...                # the words (or the description) of the video in front
    def learn(self, text: str) -> str: ...          # keeps it as something learned; what to say
    def read_screen(self) -> str: ...               # the text of the window in front, by the screen reader (blocked and private windows give nothing)
    def clipboard(self) -> str: ...                 # the clipboard's text (nothing that looks like a password)
    def ask(self, text: str) -> str: ...            # one of ASH's own read-only answers (its model, its hardware, its memory, what it can do), as the words it would say
    def act(self, text: str) -> str: ...          # one command for the computer, by the same rules as when said alone; may raise Pause (it asked first)
    def route(self, name: str, text: str) -> str: ...   # one read-only route (routes.SPLITTABLE: weather, calendar, email, timetable, PC doctor, weekly review), as the words it would say


class Pause(Exception):
    """An action stage asked a question first (Delete, close a window): the pipe stops there and says it."""


@dataclass
class Run:
    id: int
    text: str
    stages: List[Stage]
    state: str = "running"                  # running | done | failed | cancelled
    at: int = 0                             # index of the stage in progress
    result: str = ""
    started: float = field(default_factory=time.time)
    cancel: threading.Event = field(default_factory=threading.Event)
    value: Any = None


def _each(ctx: "Ctx", st: Stage, val: Any, kind: str):
    """A stage run once per item (the files found, or what an earlier 'each' stage gave): (value, kind, what to say), or the reason it could not be done as a string."""
    if kind == FILES:
        paths = list(val or [])[:EACH_MAX]
        if not paths:
            return "no file was found"
        items = [t for t in ((ctx.read_file(p) or "").strip() for p in paths) if t]
        if not items:
            return "I couldn't read any of them"
        if st.name == "read_file":
            return items, LIST, ""
    elif kind == LIST:
        items = [str(x) for x in (val or []) if str(x).strip()]
    else:
        return "there is nothing to go through one by one"
    if not items:
        return "there is nothing to go through one by one"
    n = st.name
    if n == "summarize":
        return [summarize(t) for t in items], LIST, ""
    if n == "about":
        got = [g for g in (about(t, st.arg) for t in items) if g]
        return (got, LIST, "") if got else f"nothing in any of them about {st.arg}"
    if n == "note":
        kept = sum(1 for t in items if ctx.note(t[:600]))
        return (None, NONE, f"Kept {kept} note{'s' if kept != 1 else ''}.") if kept else "no note was kept"
    if n == "say":
        return None, NONE, " | ".join(t[:160] for t in items)[:600]
    return f"I can't do {st.say} one by one"


def run_stages(ctx: Ctx, run: Run, pause: Callable[[float], None] = time.sleep) -> str:
    """Runs one pipe; returns what to say. A stage that fails ends it with the stage named."""
    val: Any = None
    kind = NONE
    last_say = ""
    acts: List[str] = []
    asked: List[str] = []
    outs: List[str] = []                        # what the ask, route and act stages said, in the order they said it
    for i, st in enumerate(run.stages):
        if run.cancel.is_set():
            run.state = "cancelled"
            return "Stopped."
        run.at = i
        try:
            # adapters
            if st.takes == TEXT and kind == FILES:
                paths = list(val or [])
                if not paths:
                    return _fail(run, i, st, "no file was found")
                val, kind = ctx.read_file(paths[0]) or "", TEXT
                if not val:
                    return _fail(run, i, st, f"I couldn't read {paths[0]}")
            if st.takes == TEXT and kind == PAGE:
                pause(1.5)
                val, kind = ctx.read_page() or "", TEXT
                if not val:
                    return _fail(run, i, st, "I couldn't read the page")
            if st.takes == TEXT and kind == LIST:
                val, kind = "\n\n".join(str(x) for x in (val or [])), TEXT
            if st.each:
                got = _each(ctx, st, val, kind)
                if isinstance(got, str):
                    return _fail(run, i, st, got)
                val, kind, said = got
                if said:
                    last_say = said
                continue
            n = st.name
            if n == "find_files":
                val, kind = ctx.find_files(st.arg), FILES
                if not val:
                    return _fail(run, i, st, f"I couldn't find {st.arg}")
            elif n == "search_web":
                if not ctx.search_open(st.arg):
                    return _fail(run, i, st, "I couldn't open the search")
                val, kind = True, PAGE
            elif n == "memory":
                val, kind = ctx.memory(st.arg) or "", TEXT
            elif n == "read_file":
                if kind != FILES:
                    pass                                   # already text
            elif n == "read_page":
                pause(1.5)
                val, kind = ctx.read_page() or "", TEXT
                if not val:
                    return _fail(run, i, st, "I couldn't read the page")
            elif n == "learned":
                val, kind = ctx.lesson(st.arg) or "", TEXT
                if not val:
                    return _fail(run, i, st, f"I haven't learned anything about {st.arg}")
            elif n == "read_video":
                val, kind = ctx.read_video() or "", TEXT
                if not val:
                    return _fail(run, i, st, "I couldn't read that video (is a video in front, and am I online?)")
            elif n == "learn":
                last_say = ctx.learn(str(val)) or ""
                if not last_say:
                    return _fail(run, i, st, "nothing was kept")
                kind = NONE
            elif n == "list_ideas":
                from ..learn import lessons
                val = lessons.ideas(str(val), getattr(ctx, "maker", None))
            elif n == "summarize":
                val = summarize(str(val))
            elif n == "about":
                got = about(str(val), st.arg)
                if not got:
                    return _fail(run, i, st, f"nothing in it about {st.arg}")
                val = got
            elif n == "note":
                if not ctx.note(str(val)):
                    return _fail(run, i, st, "the note wasn't kept")
                kind, last_say = NONE, "Kept as a note."
            elif n == "remember_as":
                if not ctx.remember(st.arg, str(val)):
                    return _fail(run, i, st, "I couldn't remember it")
                kind, last_say = NONE, f"Remembered as {st.arg}."
            elif n == "copy":
                if not ctx.copy(str(val)):
                    return _fail(run, i, st, "the clipboard wasn't reachable")
                kind, last_say = NONE, "Copied."
            elif n == "say":
                last_say = str(val)[:320]
            elif n == "read_screen":
                val, kind = ctx.read_screen() or "", TEXT
                if not val:
                    return _fail(run, i, st, "I couldn't read the screen (is screen reading on, and is the window private?)")
            elif n == "read_clipboard":
                val, kind = ctx.clipboard() or "", TEXT
                if not val:
                    return _fail(run, i, st, "the clipboard is empty, or not something I'd read")
            elif n == "when":
                if st.arg.lower() not in str(val).lower():
                    run.state = "done"
                    return f"It doesn't mention {st.arg}, so I stopped there."
            elif n == "calc":
                got = run_calc(st.arg, val)
                if not got:
                    return _fail(run, i, st, "I couldn't work that out")
                val, kind = got, TEXT
            elif n == "ask":
                got = ctx.ask(st.arg)
                if not got:
                    return _fail(run, i, st, "I had no answer for that")
                val, kind = got, TEXT
                asked.append(got)
                outs.append(got)
            elif n == "route":
                got = ctx.route(st.route, st.arg)
                if not got:
                    return " ".join(asked + [_fail(run, i, st, "I had no answer for that")])      # what the earlier stages found is still said
                val, kind = got, TEXT
                asked.append(got)
                outs.append(got)
            elif n == "act":
                said = ctx.act(st.arg)
                if not said:
                    return " ".join(outs + [_fail(run, i, st, "nothing answered it")])      # what the stages before it did is still said
                acts.append(said)
                outs.append(said)
                if i + 1 < len(run.stages):
                    pause(0.5)                                 # the window has to arrive before the next command is aimed at it
        except Pause as q:
            run.state = "failed"
            return " ".join(acts + [str(q)])
        except Exception as e:                                # a stage that raises ends the pipe, named
            return _fail(run, i, st, f"{type(e).__name__}")
    if isinstance(val, list):
        val = " | ".join(str(x)[:140] for x in val)[:600]
    run.state = "done"
    run.value = val
    if len(outs) > 1 and not last_say and all(s.name in ("ask", "route", "act") for s in run.stages):
        return _dedupe(outs)[:600]                      # several things asked or done in one line: every answer once, in the order given
    if len(asked) > 1 and run.stages[-1].name in ("ask", "route"):
        return " ".join(asked)[:600]                   # several questions to itself, nothing consuming them: every answer
    if acts and not last_say and not (isinstance(val, str) and val):
        return " ".join(acts)
    if last_say:
        return last_say if len(run.stages) == 1 or run.stages[-1].name == "say" else (last_say + (" " + str(val)[:200] if isinstance(val, str) and run.stages[-1].name in ("note", "remember_as", "copy") and False else ""))
    return (str(val)[:320] if isinstance(val, str) and val else "Done.")


def _dedupe(parts: List[str]) -> str:
    """The answers of several stages as one text, each sentence once."""
    seen, out = set(), []
    for part in parts:
        for s in re.split(r"(?<=[.!?])\s+", str(part).strip()):
            k = re.sub(r"\W+", " ", s.lower()).strip()
            if s and k not in seen:
                seen.add(k)
                out.append(s)
    return " ".join(out)


def _fail(run: Run, i: int, st: Stage, why: str) -> str:
    run.state = "failed"
    return f"Stopped at stage {i + 1} ({st.say}): {why}."


class Runs:
    """The pipes in flight: listed by "what are you doing?", stopped by "stop that"."""

    def __init__(self):
        self.items: List[Run] = []
        self._n = 0
        self._lock = threading.Lock()

    def new(self, text: str, stages: List[Stage]) -> Run:
        with self._lock:
            self._n += 1
            r = Run(self._n, text, stages)
            self.items.append(r)
            self.items = self.items[-20:]
            return r

    def active(self) -> List[Run]:
        return [r for r in self.items if r.state == "running"]

    def status(self) -> str:
        a = self.active()
        if not a:
            return "Nothing running right now."
        return "; ".join(f"{' → '.join(s.say for s in r.stages)} (stage {r.at + 1} of {len(r.stages)}, {int(time.time() - r.started)} s)" for r in a) + "."

    def stop(self) -> str:
        a = self.active()
        if not a:
            return ""
        a[-1].cancel.set()
        return "Stopping " + " → ".join(s.say for s in a[-1].stages) + "."


_STATUS = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:what\s+are\s+you\s+(?:doing|working\s+on|running)(?:\s+right\s+now)?|what'?s\s+(?:running|in\s+the\s+background)|how'?s\s+(?:the\s+|that\s+)?(?:research|search|pipeline|job)\s*(?:going)?)\W*$", re.I)
_STOP_THAT = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:stop|cancel|abort|kill)\s+(?:that|it|the\s+(?:research|search|pipeline|job))(?:\s+one)?\W*$", re.I)


def asks_status(t: str) -> bool:
    return bool(_STATUS.match((t or "").strip()))


def asks_stop(t: str) -> bool:
    return bool(_STOP_THAT.match((t or "").strip()))


# ---------------------------------------------------------------------------------------------------------------------------- the page in front
def html_to_text(html: str, limit: int = 20000) -> str:
    """The readable text of a page: scripts, styles and tags gone, entities mended, white space squeezed."""
    import html as _h
    t = re.sub(r"(?is)<(script|style|noscript|svg|head)\b.*?</\1>", " ", html or "")
    t = re.sub(r"(?is)<!--.*?-->", " ", t)
    t = re.sub(r"(?i)</?(?:p|div|br|li|h[1-6]|tr|section|article)\b[^>]*>", "\n", t)
    t = _h.unescape(re.sub(r"<[^>]+>", " ", t))
    t = re.sub(r"[ \t\r\f\v]+", " ", t)
    t = re.sub(r"\n\s*\n+", "\n", t).strip()
    return t[:limit]


def fetch_page(url: str, timeout: float = 6.0) -> str:
    """The page at `url` as text; raises with no connection (the stage then says it couldn't read it)."""
    from ..agenda import net
    r = net.fetch(url, "reading a page you asked for", timeout, headers={"User-Agent": "Mozilla/5.0"}, limit=1_500_000)
    if not r.ok:
        raise OSError(r.words("that page") or r.status)
    return html_to_text(r.text)


def front_page_text(current: Optional[Dict[str, Any]], fetch: Callable[[str], str] = fetch_page) -> str:
    """The text of the tab in front (the browser-tabs sensor's current tab), "" when there is none or it can't be fetched."""
    url = (current or {}).get("url") or ""
    if not url:
        return ""
    try:
        return fetch(url) or ""
    except Exception:
        return ""


# ---------------------------------------------------------------------------------------------------------------------------- named pipes
_NAME_LEAD = r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:ok(?:ay)?|so|and|please)[,\s]+)*"
_SAVE = re.compile(_NAME_LEAD + r"(?:(?:call|name)\s+(?:that|this|it)(?:\s+(?:pipe(?:line)?|routine|chain))?\s+(?:as\s+)?|(?:save|remember|keep)\s+(?:that|this|it)(?:\s+pipe(?:line)?|\s+routine)?\s+as\s+)(?P<n>.{2,60}?)\W*$", re.I)
_RUN = re.compile(_NAME_LEAD + r"(?:(?:please\s+)?(?:run|do|start|kick\s+off|go\s+through)\s+)(?P<n>.{2,60}?)\W*$", re.I)
_FORGET = re.compile(_NAME_LEAD + r"(?:forget|delete|remove|drop)\s+(?P<n>.{2,60}?)(?:\s+(?:pipe(?:line)?|routine))?\W*$", re.I)
_LIST = re.compile(_NAME_LEAD + r"(?:what|which)\s+(?:pipes|pipelines|chains)\s+(?:have\s+you\s+(?:got|saved)|do\s+you\s+(?:know|have))|list\s+(?:my|your|the)\s+(?:saved\s+)?(?:pipes|pipelines|chains)\W*$", re.I)


def _norm_name(n: str) -> str:
    n = re.sub(r"[^\w\s']", " ", (n or "").lower())
    n = re.sub(r"\b(?:my|the|a|an|that|pipe|pipeline|routine|chain)\b", " ", n)
    return re.sub(r"\s+", " ", n).strip()


class Named:
    """Pipes the user has named, kept as the words they were said in (so a saved pipe is re-read, and re-checked, each time it runs)."""

    def __init__(self, path: Optional[str] = None):
        self.path, self.items = path, {}
        if path:
            try:
                import json
                import os
                if os.path.exists(path):
                    self.items = dict(json.load(open(path, encoding="utf-8")))
            except Exception:
                self.items = {}

    def save(self) -> None:
        if not self.path:
            return
        try:
            import json
            import os
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            json.dump(self.items, open(self.path + ".tmp", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
            os.replace(self.path + ".tmp", self.path)
        except Exception:
            pass

    def add(self, name: str, text: str) -> str:
        k = _norm_name(name)
        if not k:
            return ""
        self.items[k] = text
        self.save()
        return k

    def find(self, name: str) -> Optional[str]:
        return _norm_name(name) if _norm_name(name) in self.items else None

    def drop(self, name: str) -> bool:
        k = self.find(name)
        if k is None:
            return False
        del self.items[k]
        self.save()
        return True


def parse_save(text: str) -> Optional[str]:
    m = _SAVE.match((text or "").strip())
    return m.group("n").strip() if m else None


def parse_run(text: str, named: "Named") -> Optional[str]:
    """The saved pipe's name, only when the line names one that exists (so 'run chrome' stays an app)."""
    m = _RUN.match((text or "").strip())
    return named.find(m.group("n")) if m else None


def parse_forget(text: str, named: "Named") -> Optional[str]:
    m = _FORGET.match((text or "").strip())
    return named.find(m.group("n")) if m else None


def asks_list(text: str) -> bool:
    return bool(_LIST.match((text or "").strip()))


# ---------------------------------------------------------------------------------------------------------------------------- a saved pipe, on a schedule
_WHEN = r"(?P<w>day|morning|afternoon|evening|night|weekday|weekdays)"
_AT = r"(?:\s+at\s+(?P<t>\d{1,2}(?::\d{2})?\s*(?:am|pm|a\.m\.|p\.m\.)?))?"
_SCHED_A = re.compile(_NAME_LEAD + r"(?:(?:please\s+)?(?:run|do)\s+)(?P<n>.{2,60}?)\s+(?:every|each)\s+" + _WHEN + _AT + r"\W*$", re.I)
_SCHED_B = re.compile(_NAME_LEAD + r"(?:every|each)\s+" + _WHEN + _AT + r"[,\s]+(?:please\s+)?(?:run|do)\s+(?P<n>.{2,60}?)\W*$", re.I)
_UNSCHED = re.compile(_NAME_LEAD + r"(?:stop|cancel|unschedule|don'?t)\s+(?:running\s+)?(?P<n>.{2,60}?)\s+(?:every|each|daily|any\s*more|on\s+a\s+schedule)\b.*$", re.I)
_DEFAULT_AT = {"morning": (8, 0), "afternoon": (14, 0), "evening": (18, 0), "night": (22, 0), "day": (9, 0), "weekday": (9, 0), "weekdays": (9, 0)}


def _clock(t: Optional[str], word: str):
    if not t:
        return _DEFAULT_AT.get(word.lower(), (9, 0))
    m = re.match(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)?", t.strip().lower())
    h, mi, ap = int(m.group(1)), int(m.group(2) or 0), (m.group(3) or "").replace(".", "")
    if ap == "pm" and h < 12:
        h += 12
    if ap == "am" and h == 12:
        h = 0
    if not ap and word.lower() in ("evening", "night", "afternoon") and h < 12:
        h += 12
    return (h, mi) if 0 <= h < 24 and 0 <= mi < 60 else (9, 0)


def parse_schedule(text: str, named: "Named"):
    """(saved pipe, hour, minute, days) from "run pet check every morning at 9" / "every evening at 6 run lease check"; only for a pipe that has been named ('run' stays an app otherwise)."""
    t = (text or "").strip()
    m = _SCHED_A.match(t) or _SCHED_B.match(t)
    if not m:
        return None
    k = named.find(m.group("n"))
    if k is None:
        return None
    h, mi = _clock(m.group("t"), m.group("w"))
    return k, h, mi, ("weekdays" if m.group("w").lower().startswith("weekday") else "daily")


def parse_unschedule(text: str, sched: "Schedule") -> Optional[str]:
    m = _UNSCHED.match((text or "").strip())
    if not m:
        return None
    k = _norm_name(m.group("n"))
    return k if k in sched.items else None


class Schedule:
    """Saved pipes that run by themselves at a time of day, once a day (state: pipes_schedule.json). Only pipes that change nothing are ever scheduled."""

    def __init__(self, path: Optional[str] = None):
        self.path, self.items = path, {}
        if path:
            try:
                import json
                import os
                if os.path.exists(path):
                    self.items = dict(json.load(open(path, encoding="utf-8")))
            except Exception:
                self.items = {}

    def save(self) -> None:
        if not self.path:
            return
        try:
            import json
            import os
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            json.dump(self.items, open(self.path + ".tmp", "w", encoding="utf-8"), indent=1)
            os.replace(self.path + ".tmp", self.path)
        except Exception:
            pass

    def add(self, key: str, h: int, m: int, days: str = "daily") -> None:
        self.items[key] = {"h": h, "m": m, "days": days, "last": ""}
        self.save()

    def drop(self, key: str) -> bool:
        if key in self.items:
            del self.items[key]
            self.save()
            return True
        return False

    def due(self, hour: int, minute: int, weekday: int, today: str, window_min: int = 180) -> List[str]:
        """The pipes whose time has come and not yet run today -- up to `window_min` minutes late (a machine that was off at nine still runs it at ten, not at midnight)."""
        out = []
        for k, v in self.items.items():
            if v.get("last") == today or (v.get("days") == "weekdays" and weekday >= 5):
                continue
            late = (hour * 60 + minute) - (int(v["h"]) * 60 + int(v["m"]))
            if 0 <= late <= window_min:
                out.append(k)
        return out

    def mark(self, key: str, today: str) -> None:
        if key in self.items:
            self.items[key]["last"] = today
            self.save()

    def listing(self) -> str:
        if not self.items:
            return "Nothing is scheduled."
        return "; ".join(f"{k} {'on weekdays' if v.get('days') == 'weekdays' else 'every day'} at {int(v['h']):02d}:{int(v['m']):02d}" for k, v in self.items.items()) + "."
