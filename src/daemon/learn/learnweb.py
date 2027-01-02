"""
src/daemon/learn/learnweb.py

Learning something ASH has never seen, the way the user taught it to:

    1. break the problem into concepts            "learn how to make a thumbnail in photoshop" -> make a thumbnail, photoshop
    2. for each concept, check the user's own history first    what they have written, done or been asked about it -- if they have done it, that is the source
    3. otherwise google how it is usually used     one short snippet, kept with where it came from
    4. save each concept                           what was learned (learned.json) and a skill that goes to the same search, so "do <concept>" works
    5. ask "is that right?" -- a no forgets what was just saved

Offline is normal: with no connection a concept is QUEUED, said so, and done the next time the network is there ("what are you learning?" lists the queue). Nothing here needs a model.
The network, the history and the skills are injected, so tests use fakes and nothing is searched or saved for real.

    "learn how to X from google" / "go and learn X" / "teach yourself X"        learn
    "what have you learned from google" / "what are you learning"              the store and the queue
    "how do you learn from google"                                              the method, in its steps
"""

from __future__ import annotations

import difflib
import json
import logging
import os
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from ...memory import atomic
from . import vault

MAX_CONCEPTS = 5

METHOD = ["break the problem into concepts", "check what you have done yourself about each one", "google how each is usually used (when I'm online; otherwise I queue it)",
          "save each concept, and a skill that goes to the same search", "ask you if it's right -- a no forgets it"]

_LEAD = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:please|ok(?:ay)?|so|and)[,\s]+)*(?:(?:can|could)\s+you\s+)?(?:please\s+)?"
                   # 28 Nov: "From Google, learn how to open Discord" (said three times) went to the model: only "learn how to X from google" was read.
                   r"(?:(?:from|on|using|through|with)\s+(?:google|the\s+(?:web|internet)|online)[,\s]+)?"
                   r"(?:(?:go\s+(?:and\s+)?)?learn(?:\s+from\s+(?:google|the\s+(?:web|internet)|online))?(?:\s+(?:about|how\s+to|to))?|teach\s+yourself(?:\s+(?:about|how\s+to|to))?|figure\s+out\s+how\s+to|find\s+out\s+how\s+to|"
                   r"google\s+how\s+to|research\s+how\s+to|research(?=\s+how\b)|study(?:\s+up\s+on)?|read\s+up\s+(?:on|about)|look\s+into\s+how)\s+(?P<p>.{3,160}?)(?:\s+(?:from|on|using|through|with)\s+(?:google|the\s+(?:web|internet)|online)|\s+by\s+(?:googling|searching)(?:\s+it)?)?\W*$", re.I)
_SPLIT = re.compile(r"\s*(?:,|;|\band\s+then\b|\bthen\b|\band\b|\bwith\b|\busing\b|\bin\b|\bon\b|\bfor\b)\s+", re.I)
_STATUS = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:what\s+(?:have\s+you|did\s+you)\s+learn(?:ed|t)?(?:\s+from\s+(?:google|the\s+web|online))?(?:\s+(?:today|this\s+morning|this\s+afternoon|so\s+far(?:\s+today)?))?|what\s+are\s+you\s+learning|what'?s\s+(?:in\s+)?(?:your|the)\s+learning\s+queue)\W*$", re.I)
_METHOD = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:how\s+do\s+you\s+learn(?:\s+(?:things|stuff|something\s+new))?(?:\s+from\s+(?:google|the\s+web|online))?|how\s+(?:do|would)\s+you\s+learn\s+something\s+(?:new|you\s+don'?t\s+know))\W*$", re.I)
_STOP = {"it", "this", "that", "the", "a", "an", "my", "your", "to", "how", "do", "some", "something", "things", "stuff"}


def parse(text: str) -> Optional[str]:
    m = _LEAD.match((text or "").strip())
    if m and re.match(r"^(?:from|on|about)\s+(?:(?:this|that|the)\s+(?:video|page|article|site|website|tutorial|lecture|talk|presentation|document|paper|lesson|course|window|tab|screen|slides?)|what(?:'s|\s+is)\s+(?:on|in\s+front\s+of)\s+(?:my|the)\s+(?:screen|display|monitor)|what\s+i(?:'m|\s+am)\s+(?:looking\s+at|watching|reading))\b", m.group("p").strip(), re.I):
        return None                    # 'learn from this video everything it has to offer' is the video in front, not a topic to search (pipeline.learn_this)
    if m and (m.group("p").strip(" .!?").lower() in ("this", "that", "it", "this one", "that one")
              or re.match(r"(?:for|with|at|tonight|today|tomorrow|later|now)\b", m.group("p").strip(), re.I)):   # "study for my exam" is not a topic
        return None                    # "learn this": whatever is in front (pipeline.learn_this), not a topic called "this"
    return m.group("p").strip() if m else None


_ASKING_AFTER = re.compile(r"\b(?:what|which|anything|tell\s+me)\b", re.I)
_RESULT_WORD = re.compile(r"\b(?:learn(?:ed|t|ing)?|found|find|discover(?:ed)?|got|picked\s+up|came\s+up\s+with|know\s+now)\b", re.I)


def asks_status(text: str, active: bool = False) -> bool:
    """'What have you learned' in the fixed wordings -- and, once ASH has learned or queued anything (`active`), any wording that asks what it found out
    ('what did you find?', 'what concepts did you learn?', 'anything new you picked up?'): 28 Nov, four such lines went to the model, which made up 'I'm just looking into Linux concepts'."""
    t = (text or "").strip()
    if _STATUS.match(t):
        return True
    return bool(active and 3 <= len(t.split()) <= 9 and re.search(r"\byou\b", t, re.I) and _ASKING_AFTER.search(t) and _RESULT_WORD.search(t)
                and not re.search(r"\b(?:how|why|where|file|files|document|documents)\b", t, re.I))


def asks_method(text: str) -> bool:
    return bool(_METHOD.match((text or "").strip()))


# -- using what was learned: "what did you learn about linux pipes", "how to use linux pipes", "what is X", "test them", "why" (29 Nov: all four went to the model, or to a canned answer) --
_Q = r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:so|and|ok(?:ay)?|but)[,\s]+)*"
_TOPIC = [re.compile(_Q + r"(?:what|which)\s+(?:did|have|do|has)\s+(?:you|your|u)\s+(?:learn(?:ed|t)?|find(?:\s+out)?|found)\s+(?:about|on|of)\s+(?P<t>.{2,60}?)\W*$", re.I),
          re.compile(_Q + r"(?:how\s+(?:do\s+(?:i|you|we)\s+use|to\s+use|does|do(?!\s+(?:i|you|we)\b))|what\s+(?:is|are)|tell\s+me\s+about|explain)\s+(?P<t>.{2,60}?)(?:\s+work)?\W*$", re.I),
          # 29 Nov: "how do you make a coverage check" -- a concept from the user's own KB -- was answered by another feature. Any "how do/would/can I|you|we <do> X".
          re.compile(_Q + r"(?:how\s+(?:do|would|can|could|should|did)\s+(?:i|you|we)|how\s+to)\s+(?:make|build|create|run|write|do|set\s*up|check|perform|handle|prepare|apply|follow|choose|pick|find|discover|select)\s+(?:a\s+|an\s+|the\s+|my\s+|your\s+)?(?P<t>.{2,60}?)\W*$", re.I)]
_TEST = re.compile(_Q + r"(?:test|try|check|run|verify)\s+(?:them|those|it|these|what\s+you\s+(?:learned|learnt|know)|(?:the|your|all\s+(?:the|your))\s+(?:new\s+)?(?:skills?|concepts?|lessons?))\W*$", re.I)
_WHY = re.compile(_Q + r"(?:why(?:\s+(?:is\s+that|was\s+that|not|did\s+that\s+happen))?|what\s+happened|how\s+come|what\s+went\s+wrong)\W*$", re.I)
_PRON = {"it", "this", "that", "they", "them", "these", "those", "something", "anything", "everything", "you", "me", "i", "we"}


def topic_of(text: str) -> str:
    """The thing asked about in "what did you learn about X" / "how to use X" / "what is X" ("" when it is not that kind of question, or X is only a pronoun)."""
    t = (text or "").strip()
    for rx in _TOPIC:
        m = rx.match(t)
        if m:
            topic = m.group("t").strip(" .?!")
            if topic.lower() not in _PRON and len(topic) >= 3:
                return topic
    return ""


def asks_test(text: str) -> bool:
    return bool(_TEST.match((text or "").strip()))


def asks_why(text: str) -> bool:
    return bool(_WHY.match((text or "").strip()))


_RELATE = re.compile(_Q + r"(?:how|what)\s+(?:does|do|is|are|did)\s+(?:that|it|this|they|those|these)\s+(?:map|relate|compare|connect|fit|match|line\s+up|similar|differ)\w*"
                     r"(?:\s+(?:to|with|and|from))?\s+(?:what\s+you\s+(?:have|do|know)|your\s+[\w/ ]{2,30}|you|me|my\s+[\w ]{2,20})\W*$", re.I)


_Y = r"(?P<y>what\s+you\s+(?:have|do|know)|your\s+[\w/ ]{2,30}?|you|me|my\s+[\w ]{2,20}?)"
_CMP = [re.compile(_Q + r"(?:how|what)\s+(?:does|do|is|are|did)\s+(?P<x>that|it|this|they|those|these|[\w ]{3,40}?)\s+(?:map|relate|compare|connect|fit|match|line\s+up|similar|differ)\w*"
                   r"(?:\s+(?:to|with|and|from))?\s+" + _Y + r"\W*$", re.I),
        re.compile(_Q + r"(?:what\s+(?:is|are)\s+the\s+(?:similarit\w+|differences?|commonalit\w+)\s+(?:between|of)\s+(?P<x>[\w ]{2,40}?)\s+and\s+" + _Y + r")\W*$", re.I),
        re.compile(_Q + r"compare\s+(?P<x>[\w ]{2,40}?)\s+(?:to|with|and)\s+" + _Y + r"\W*$", re.I)]


def parse_compare(text: str):
    """(what, with) for a request to set something learned beside ASH's own feature -- ("", "") for 'how does that map to what you have', ("", "pipe tool") for 'what are the similarity between
    them and your pipe tool', ("linux pipes", "pipes") for 'how are linux pipes similar to your pipes'; None for anything else. 29 Nov: three attempts at this."""
    t = (text or "").strip()
    for rx in _CMP:
        m = rx.match(t)
        if m:
            x = m.group("x").strip() if m.groupdict().get("x") else ""
            y = re.sub(r"^(?:your|my)\s+", "", m.group("y").strip(), flags=re.I)
            if re.match(r"^(?:what\s+you|you$|me$)", y, re.I):
                y = ""
            return ("" if x.lower() in _PRON else x), y
    return None


def asks_relate(text: str) -> bool:
    """'How does that map to what you have?' / 'how is it similar to your pipes?' / 'what are the similarities between them and your pipe tool' after a lesson (28-29 Nov: they went to the model, which made up a story)."""
    return parse_compare(text) is not None


def _words(t: str) -> List[str]:
    return [w for w in re.findall(r"[a-z0-9+#]{3,}", (t or "").lower()) if w not in _STOP and w not in ("how", "use", "using", "work", "works", "what", "about", "the")]


_TRUST = (("your file", 5), ("your folder", 5), ("your notes", 4), ("wikipedia", 3), ("my offline", 2), ("google", 1), ("your own history", 0))


def trust(item: Dict[str, Any]) -> int:
    """How far to believe a lesson, by where it came from: what you wrote yourself first, the encyclopedia next, a search snippet last (29 Nov: a Netflix advertisement outranked your own file)."""
    src = str((item or {}).get("source", "")).lower()
    for key, n in _TRUST:
        if key in src:
            return n
    return 1


def find_learned(store: "Store", topic: str):
    """(concept, item) for what was learned about `topic` -- every word of it in the concept's name, else in what it says; the best-sourced one when several match; None when nothing matches."""
    ws = _words(topic)
    if not ws:
        return None
    named, said = [], []
    for k, v in store.items.items():
        name, hay = k.lower(), (k + " " + str(v.get("summary", ""))).lower()
        if all(w in name for w in ws):
            named.append((k, v))
        elif all(w in hay for w in ws):
            said.append((k, v))
    pool = named or said
    return max(pool, key=lambda kv: (trust(kv[1]), float(kv[1].get("at", 0) or 0))) if pool else None


_GENERIC = frozenset("how what why use using make work works about with from that this have has the and for are you your".split())


def content_words(text: str) -> List[str]:
    return [w for w in re.findall(r"[a-z0-9+#]{3,}", (text or "").lower()) if w not in _GENERIC and w not in _STOP]


_SOURCE_WORDS = frozenset(("wikipedia", "wiki", "google", "youtube"))


def topic_words(topic: str) -> List[str]:
    """The topic's words without where to look: "asimov wikipedia" is about asimov. A topic that is only a source ("google") keeps it."""
    ws = content_words(topic)
    return [w for w in ws if w not in _SOURCE_WORDS] or ws


def _same_word(word: str, other: str) -> bool:
    """The same word, an ending added ("pipe", "pipes"), or spelled nearly alike ("asimov", "asimow")."""
    if word == other or other.startswith(word):
        return True
    return len(word) >= 4 and difflib.SequenceMatcher(None, word, other).ratio() >= 0.8


def overlap(topic: str, text: str) -> float:
    """The share of the topic's own words that the text uses, allowing for spelling."""
    ws = topic_words(topic)
    if not ws:
        return 1.0
    have = set(re.findall(r"[a-z0-9+#]{3,}", (text or "").lower()))
    return sum(1 for w in ws if any(_same_word(w, t) for t in have)) / len(ws)


_PROCEDURAL = re.compile(r"^(?:make|build|create|install|fix|repair|set\s*up|configure|write|open|edit|add|remove|delete|connect|pair|back\s*up|clean|replace|upgrade|reset|change|cook|draw|take|turn\s+(?:on|off)|enable|disable|switch|record|share|copy|paste|rename|move|print|zip|unzip|lock|split|merge|convert|close|restart|update|empty|clear|find|check|snap|pin|mute|"
                         # 8 Dec: "learn how to keep a notepad note" / "play chess" were taken for topics, so a web how-to became a google-search skill
                         r"keep|play|tie|use|get|save|search|start|stop|plan|organi[sz]e|speak|grow|plant|wash|iron|fold|bake|boil|fry|brew|knit|sew|paint|solve|calculate|"
                         r"budget|swim|ride|drive|park|meditate|memori[sz]e|type|send|reply|schedule|sort|filter|download|upload|sign\s+(?:in|up|out)|log\s+(?:in|out)|"
                         r"join|block|unblock|invite|post)\b", re.I)
_STEPS = re.compile(r"\b(?:steps?|first|then|next|finally|press|click|open|remov|replac|unplug|restart|reinstall|install|check|make\s+sure|try|tighten|disconnect|updat|add|export|select|choos|drag|type|download|run|plug|hold|turn)\w*", re.I)


def procedural(concept: str) -> bool:
    """A concept that is something to DO ("fix laptops", "install python"), not something to know about."""
    return bool(_PROCEDURAL.match((concept or "").strip()))


def procedural_q(q: str) -> bool:
    return procedural(q)


_IMPERATIVE = re.compile(r"^(?:press|hit|click|right-click|double-click|tap|open|go\s+to|type|enter|search|select|choose|pick|drag|hold|wait|navigate|find|scroll|use|turn|toggle|"
                         r"switch|check|uncheck|launch|start|close|save|copy|paste|name|rename|move|plug|unplug|restart|sign|log|follow|confirm|set|enable|disable)\b", re.I)
_LEADIN = re.compile(r"^(?:step\s*\d+\s*[:.)-]?|\d+\s*[.)]|to\s+do\s+(?:this|that|so)\s*,|you\s+(?:can|could|should|need\s+to|have\s+to|will\s+need\s+to)|simply|just|"
                     r"first(?:ly)?\s*,?|then\s*,?|next\s*,?|after\s+that\s*,?|finally\s*,?|now\s*,?|alternatively\s*,?|or\s*,?)\s+", re.I)
_PURPOSE = re.compile(r"^to\s+[^,]{3,60},\s*", re.I)


def howto_steps(text: str, limit: int = 8) -> List[Dict[str, Any]]:
    """A learned how-to, turned into steps ASH can run (skills.py): what it can do itself becomes an action (press, open, type, click, search, wait), and an
    instruction only the person can carry out ("select the area to capture") becomes a "tell" step, said at that point of the run. Empty when nothing in it is
    an action ASH can take -- then it is knowledge, not a skill. Steps that send, buy, delete, install or type secrets are refused as in any lesson."""
    from . import skills
    sents = [x.strip(" .") for x in re.split(r"(?<=[.!?;])\s+|\s+\d+\.\s+|\s*\n+\s*", text or "") if x and x.strip(" .")]
    steps: List[Dict[str, Any]] = []
    for sent in sents:
        c = _PURPOSE.sub("", sent)
        for _ in range(3):
            c = _LEADIN.sub("", c).strip(" ,")
        if not _IMPERATIVE.match(c):
            continue
        for clause in re.split(r",\s*(?:and\s+)?then\s+|\s+and\s+then\s+|,?\s+and\s+(?=(?:press|click|type|open|select|choose|go)\b)", c, flags=re.I):
            clause = clause.strip(" ,")
            core = re.sub(r"\s+(?:on\s+your\s+keyboard|at\s+the\s+same\s+time|together|simultaneously)\b.*$", "", clause, flags=re.I)
            st = None
            if re.match(r"^(?:press|hit|push|hold(?:\s+down)?)\s", core, re.I):
                k = re.sub(r"^hold(?:\s+down)?\s", "press ", core, flags=re.I)
                k = re.split(r"\s+(?:to|which|then|or)\s+", k, maxsplit=1)[0]
                st = skills.parse_step(k, [])
            elif not re.search(r"\b(?:you|your)\b.*\b(?:want|like|need)\b", core, re.I):
                st = skills.parse_step(re.split(r"\s+(?:to|so\s+that|in\s+order\s+to)\s+", core, maxsplit=1)[0], [])
            if st is not None and st["do"] == "click_text" and len(str(st.get("text", "")).split()) > 4:
                st = None                       # "click the area of the screen you want to capture" is not a label to find on screen
            steps.append(st if st is not None else {"do": "tell", "text": clause[:1].upper() + clause[1:] + "."})
            if len(steps) >= limit:
                break
        if len(steps) >= limit:
            break
    if not any(st["do"] != "tell" for st in steps):
        return []
    try:
        skills.check_allowed(steps)
    except Exception:
        return []
    return steps


_JUNK = re.compile(r"\b(?:look\s+up\s+\w[\w ]{0,30}\s+in\s+wiktionary|wiktionary|the\s+free\s+dictionary|merriam[- ]webster|dictionary\.com|thesaurus|"
                   r"what\s+it\s+is:|up\s+\w+\s+in\s+wiktionary|definition\s+of\s+\w+|(?:noun|verb|adjective)\s*[:(]|pronunciation|"
                   r"you(?:'ve|\s+have)?\s+mentioned\s+learning|(?:learn|learning)\s+how\s+to\s+learn)\b", re.I)


def is_junk(text: str) -> bool:
    """Dictionary and search-page boilerplate is not a lesson. 7 Dec 'learn how to copy and paste' kept 'Copy: Look up copy in Wiktionary, the free dictionary' (it passed because it contains the verb)."""
    return bool(_JUNK.search(text or ""))


def reads_like_steps(concept: str, text: str) -> bool:
    """Does `text` tell how to do `concept`? It uses the action's own verb (fix, fixing) or reads like instructions. 5 Dec 23:13 'learn how to fix laptops' kept
    'Dell Inspiron laptops are a discontinued consumer-oriented line of laptop computers' -- a definition, sharing only the word 'laptops'."""
    verb = (concept or "").strip().split()[0].lower() if (concept or "").strip() else ""
    low = (text or "").lower()
    return bool((verb and re.search(r"\b" + re.escape(verb[:4]), low)) or len(_STEPS.findall(low)) >= 2)


def relevant(topic: str, text: str, embed=None) -> bool:
    """Is `text` about `topic`? Measured on 29 Nov's real lessons: a Netflix advertisement for 'use linux pipes', a McCartney album for 'pipes', and Google's own blurb for 'search a youtube video' were
    all kept. A snippet is kept when the encoder puts it close to the topic (>= 0.5), or reasonably close (>= 0.35) AND it uses most of the topic's words. No encoder (offline, a bare runtime): the words alone."""
    if not (text or "").strip():
        return False
    ov = overlap(topic, text)
    if embed is None:
        return ov >= 0.6
    try:
        import numpy as np
        v = np.asarray(embed([" ".join(topic_words(topic)) or topic, (text or "")[:300]]), dtype=float)
        v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
        sim = float(v[0] @ v[1])
    except Exception:
        return ov >= 0.6
    if len(topic_words(topic)) <= 1:
        return sim >= 0.5                      # one ambiguous word ("pipes", "python", "java"): only a text the encoder puts close to it, not one that merely contains it
    return sim >= 0.5 or (sim >= 0.35 and ov >= 0.6)


def find_semantic(store: "Store", question: str, embed, floor: float = 0.55):
    """(concept, item) whose name and summary the encoder puts closest to a QUESTION, whatever its wording ("how do pipes chain commands" -> "linux pipes"); None under `floor`."""
    if embed is None or not store.items:
        return None
    try:
        import numpy as np
        names = list(store.items)
        docs = [(k + ". " + " ".join(str(store.items[k].get("summary", "")).split())[:240]) for k in names]
        v = np.asarray(embed([question] + docs), dtype=float)
        v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
        sims = v[1:] @ v[0]
    except Exception:
        return None
    order = sorted(range(len(names)), key=lambda i: (-float(sims[i]), -trust(store.items[names[i]])))
    top = order[0]
    if float(sims[top]) < floor:
        return None
    close = [i for i in order if float(sims[i]) >= float(sims[top]) - 0.04]
    best = max(close, key=lambda i: (trust(store.items[names[i]]), float(sims[i])))
    return names[best], store.items[names[best]]


_BAD_NAME = re.compile(r"^(?:\(\d+\)\s*)?(?:[\d.,:]+\s*[kmb]?|[\w-]+\.(?:py|js|json|txt|md|exe|html|css|pdf|docx?))$", re.I)


def bad_name(name: str) -> bool:
    """A lesson is never named after a number on the screen ('3.6K', '12:30') or a file ('youtube.py'): 8 Dec's list led with both."""
    return bool(_BAD_NAME.match((name or "").strip()))


def clean_title(title: str, fallback: str = "") -> str:
    """A tab or page title as a lesson name: no '(2)' notification count in front, no ' - YouTube' behind, and never a bare number or file name."""
    t = re.sub(r"^\s*\(\d+\)\s*", "", str(title or ""))
    t = re.sub(r"\s*[-|\u2013\u2014]\s*(?:YouTube|Wikipedia|Google Search|Vimeo|Dailymotion)\s*$", "", t, flags=re.I)
    t = re.sub(r"\s+", " ", t).strip()
    return fallback if (not t or bad_name(t)) else t


def gist(text: str, n: int = 90) -> str:
    """The start of `text`, ended at a sentence or a word, never in the middle of one."""
    s = " ".join(str(text or "").split())
    if len(s) <= n:
        return s
    cut = s[:n]
    end = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
    if end >= 20:
        return cut[:end + 1]
    return cut[:cut.rfind(" ")].rstrip(",;:") + "..." if " " in cut else cut + "..."


CODE_FILES = (".py", ".json", ".log", ".csv")        # code and data: read when the person points at one, never studied unasked


def listable(name: str, item: Dict[str, Any]) -> bool:
    """Fit to be named in 'what did you learn': not junk, not named after a number or a file, not made from your own chat. (Whether it answers a question is `sound`'s job.)"""
    if item.get("status") == "unconfirmed" and str(item.get("source", "")).lower().endswith(CODE_FILES):
        return False                                  # 31 Dec: the background study had filled the list with the person's own source files
    return not (is_junk(str(item.get("summary", ""))) or bad_name(name) or str(item.get("source", "")).lower().startswith("your own history"))


def sound(name: str, item: Dict[str, Any], embed=None) -> bool:
    """May this lesson be given as an answer? Your own files and folders always; anything else only if what it says is about its name, and never what was made from your own chat history."""
    if is_junk(str(item.get("summary", ""))) or bad_name(name):
        return False
    if trust(item) >= 4:
        return True
    if str(item.get("source", "")).lower().startswith("your own history"):
        return False
    return relevant(name, str(item.get("summary", "")), embed)


def audit(store: "Store", embed=None) -> List[str]:
    """Lessons whose summary is not about their name (what the old learner kept: advertisements, albums, a person's CV). Your own files and folders are never doubted."""
    bad = []
    for k, v in store.items.items():
        if trust(v) >= 4:
            continue
        s = str(v.get("summary", ""))
        if is_junk(s) or bad_name(k) or not relevant(k, s, embed) or str(v.get("source", "")).lower().startswith("your own history"):
            bad.append(k)
    return bad


def answer_topic(k: str, v: Dict[str, Any], how: bool = False) -> str:
    st = [str(x) for x in (v.get("steps") or [])]
    if how and st:
        return f"{k}: " + " ".join(f"{i}) {x}." for i, x in enumerate(st[:6], 1)) + (f" ({len(st) - 6} more in {v.get('source', 'the file')}.)" if len(st) > 6 else f" (from {v.get('source', 'what I learned')})")
    s = " ".join(str(v.get("summary", "")).split())
    return f"{k}: {s[:280]}{'...' if len(s) > 280 else ''} (from {v.get('source', 'what I learned')})" if s else f"I learned {k} but kept nothing about it."


def test_say(store: "Store") -> str:
    """'Test them': what each learned concept's skill would do. A skill goes to a browser, so it is not run unasked -- said plainly."""
    names = list(store.items)[-5:]
    if not names:
        return "I haven't learned anything to test yet."
    return ("I can't run them for real without opening a browser, and I won't do that unasked. Each one would search Google for its name, open the first result and read its title: "
            + ", ".join(names) + ". Say a name (for example “" + names[-1] + "”) and I'll run that one.")


def why_say(out: Dict[str, Any]) -> str:
    """Why the last lesson came out as it did, from what was recorded."""
    if out.get("empty"):
        return ("I searched DuckDuckGo, Bing and Wikipedia for " + ", ".join(out["empty"]) + " and none gave me anything readable -- a bot check, or a phrase that is too odd to search. "
                "Try a plainer phrase, like just the topic (“linux”), and I'll try again.")
    if out.get("queued"):
        return "There was no connection when I tried, so " + ", ".join(out["queued"]) + (" is" if len(out["queued"]) == 1 else " are") + " queued -- I'll do it when the internet is back."
    if out.get("from_pack"):
        return "The web gave nothing, so I used my offline knowledge pack for " + ", ".join(out["from_pack"]) + "."
    if out.get("from_history"):
        return "I found it in your own notes, so I didn't search the web for " + ", ".join(out["from_history"]) + "."
    return ""


def concepts(problem: str) -> List[str]:
    """The parts of a problem, in order, each a short phrase; 'make a thumbnail in photoshop' -> ['make a thumbnail', 'photoshop']."""
    p = re.sub(r"^(?:how\s+to|to)\s+", "", (problem or "").strip(" .?!"), flags=re.I)
    out: List[str] = []
    for piece in _SPLIT.split(p):
        piece = re.sub(r"^(?:the|a|an|my|some)\s+", "", piece.strip(" .,'\""), flags=re.I)
        if re.search(r"https?://|www\.|[A-Za-z]:[\\/]", piece, re.I) or re.match(r"^(?:from\s+)?(?:this|that)\s*(?:video|page|link|article|folder|file)?\s*:?\s*$", piece, re.I) \
                or re.match(r"^(?:from\s+)?(?:this|that)\s+(?:video|page|link|article|folder|file)\b", piece, re.I):
            continue                                   # a link or a path is read, not googled as a phrase
        if re.search(r"\b(?:your|you|ash)\b", piece, re.I) or re.match(r"^(?:look|see|find\s+out|check)\b", piece, re.I) \
                or re.search(r"\b(?:similar|similarity|similarities|alike|compare[ds]?|comparison|relate[ds]?|related|different|differs?|difference)\b", piece, re.I):
            continue                                   # a clause about ASH itself ("your pipe feature") or a comparison ("what the similarity is between it") is not something to look up
        piece = re.sub(r"\s+(?:as|ad|like)\s+an?\s+[\w -]+$", "", piece, flags=re.I).strip()     # "linux pipes as an ai agent" is about linux pipes
        if len(piece) >= 3 and piece.lower() not in _STOP and piece.lower() not in [o.lower() for o in out]:
            out.append(piece)
    return out[:MAX_CONCEPTS]


class Store:
    def __init__(self, path: Optional[str] = None, clock: Callable[[], float] = time.time, vault_dir: Optional[str] = None):
        self.path, self.clock = path, clock
        self.last_saved: Dict[str, Any] = {}          # what the last lesson kept: {concept: (summary, source)}
        self.items: Dict[str, Dict[str, Any]] = {}
        self.queue: List[str] = []
        self.seen: Dict[str, Dict[str, Any]] = {}     # which lessons have a markdown note, and what it said (vault.py)
        self.vault = vault.Vault(vault_dir) if vault_dir else None
        self._lock = threading.RLock()                # lessons are saved from a worker thread too
        if path and os.path.exists(path):
            try:
                d = json.load(open(path, encoding="utf-8"))
                self.items, self.queue, self.seen = d.get("items", {}), d.get("queue", []), d.get("vault", {})
            except Exception:
                pass                                  # unreadable: `seen` stays empty, so no note counts as deleted

    def sync(self) -> List[str]:
        """Take in what was done to the notes and write what is missing. Returns the lessons the person deleted."""
        if self.vault is None:
            return []
        with self._lock:
            edited, dropped = self.vault.pull(self.items, self.seen)
            self._write()
            return dropped

    def used(self, name: str) -> None:
        with self._lock:
            item = self.items.get(name)
            if item is not None:
                item["uses"], item["last_used"] = int(item.get("uses", 0) or 0) + 1, self.clock()
                self.save()

    def save(self) -> None:
        if not self.path:
            return
        with self._lock:
            if self.vault is not None:
                try:
                    self.vault.pull(self.items, self.seen)    # an edit made since the last look is not written over
                except Exception:
                    logging.getLogger("ash.vault").exception("could not read the notes")
            self._write()

    def _write(self) -> None:
        if self.vault is not None:
            try:
                self.vault.push(self.items, self.seen)
            except Exception:
                logging.getLogger("ash.vault").exception("could not write the notes")
        if not self.path:
            return
        try:
            atomic.write_json(self.path, {"items": {k: dict(v) for k, v in list(self.items.items())}, "queue": list(self.queue), "vault": self.seen}, indent=1, ensure_ascii=False)
        except Exception:
            logging.getLogger("ash.vault").exception("could not save the lessons")

    def status(self, since: Optional[float] = None) -> str:
        """What was learned (newest first), with sources; with `since`, only what was learned after it ("what did you learn today", 189 in ideas-2026-12-06-more.md)."""
        if since is not None:
            fresh = [k for k in self.items if float(self.items[k].get("at", 0) or 0) >= since]
            if not fresh:
                return ("Nothing new today." + (f" I hold {len(self.items)} lesson{'s' if len(self.items) != 1 else ''} from before -- say “what did you learn” for {'them' if len(self.items) != 1 else 'it'}."
                                                if self.items else " Say “learn how to ...” and I'll look it up and keep it."))
            with self._lock:                  # `items` is swapped for a moment: a sync then would take the rest for forgotten
                keep, self.items = self.items, {k: self.items[k] for k in fresh}
                try:
                    return self.status().replace("I've learned ", "Today I learned ", 1)
                finally:
                    self.items = keep
        bits = []
        if self.items:
            def line(k: str) -> str:
                v = self.items[k]
                s = " ".join(str(v.get("summary", "")).split())
                return f"{k} ({v.get('source', 'the web')})" + (f": {gist(s)}" if s else "")
            ok = [k for k in self.items if listable(k, self.items[k])]    # junk is not listed (8 Dec: 'I've learned youtube.py')
            if ok:
                bits.append("I've learned " + "; ".join(line(k) for k in sorted(ok, key=lambda k: -float(self.items[k].get('at', 0) or 0))[:4]) + (f" (and {len(ok) - 4} more)" if len(ok) > 4 else ""))
        if self.queue:
            bits.append("waiting for a connection: " + ", ".join(self.queue[:6]))
        return ("; ".join(bits).rstrip(".") + ".") if bits else "Nothing learned from the web yet -- say “learn how to ...”."


def snippet_from_html(html: str, n: int = 2) -> str:
    """The first n result snippets of a DuckDuckGo html page, as plain text."""
    out = []
    for m in re.finditer(r'class="result__snippet"[^>]*>(.*?)</a>', html or "", re.S | re.I):
        t = re.sub(r"<[^>]+>", "", m.group(1))
        t = re.sub(r"\s+", " ", t.replace("&amp;", "&").replace("&#x27;", "'").replace("&quot;", '"')).strip()
        if t:
            out.append(t)
        if len(out) >= n:
            break
    return " ".join(out)


class NoConnection(Exception):
    """The network itself is not there (as against a search that came back empty or was refused)."""


_UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36", "Accept-Language": "en"}


def _plain(t: str) -> str:
    import html as _h
    t = re.sub(r"<[^>]+>", "", t or "")
    return re.sub(r"\s+", " ", _h.unescape(t)).strip()


def snippet_from_bing(page: str, n: int = 2) -> str:
    """The first n result snippets of a Bing results page, as plain text (the leading 'May 13, 2015 ·' date is dropped)."""
    out = []
    for li in re.findall(r'<li class="b_algo".*?</li>', page or "", re.S):
        m = re.search(r'<p class="b_lineclamp\d*[^"]*"[^>]*>(.*?)</p>', li, re.S)
        t = re.sub(r"^[A-Z][a-z]{2} \d{1,2}, \d{4}\W+", "", _plain(m.group(1))) if m else ""
        if len(t) > 30:
            out.append(t)
        if len(out) >= n:
            break
    return " ".join(out)


def snippet_from_wikipedia(js: str, n: int = 2) -> str:
    out = []
    try:
        for r in (json.loads(js).get("query", {}).get("search") or [])[:n]:
            out.append(_plain(str(r.get("title", "")) + ": " + str(r.get("snippet", ""))))
    except ValueError:
        return ""
    return " ".join(out)


def _get(url: str, timeout: float) -> Tuple[int, str]:
    """(status code, body) through net.fetch -- NoConnection only when the network is really down; a refusal (a 4xx, a bot check) is a code and no body."""
    from ..agenda import net
    ua = _UA["User-Agent"]
    if "wikipedia.org" in url or "wikivoyage.org" in url:
        ua = "ASH/1.0 (a local personal assistant; reads a Wikipedia summary when asked to learn a topic)"       # Wikimedia asks for an honest client name; a browser's is rate-limited (429, 29 Nov)
    r = net.fetch(url, "learning how something is done", timeout, headers={k: v for k, v in _UA.items() if k != "User-Agent"} | {"User-Agent": ua})
    if r.status == "down":
        raise NoConnection(r.host)
    return (r.code or 200) if r.status in ("ok", "empty") else (r.code or 403), r.text


def is_online(timeout: float = 2.0) -> bool:
    from ..agenda import net
    return net.online()


_AD = re.compile(r"\b(?:download(?:\s+now)?|get\s+the\s+(?:faster|better|app)|free\s+trial|sign\s+up|subscribe\s+now|install\s+now|buy\s+now|best\s+price|limited\s+offer|coupon)\b", re.I)


def clean_snippets(text: str) -> str:
    """Sentences that are an advertisement or a download pitch dropped (28 Nov: the first Bing snippet for 'chunk tasks' was an Opera ad)."""
    parts = re.split(r"(?<=[.!?])\s+", text or "")
    keep = [p for p in parts if p and not _AD.search(p)]
    return " ".join(keep).strip()


_WH_SMALL = {"a", "an", "the", "on", "in", "to", "and", "of", "for", "with", "or", "at", "by", "from", "into", "as"}


def _wh_title(s: str) -> str:
    w = s.split()
    return " ".join(x if (i and x.lower() in _WH_SMALL) else x[:1].upper() + x[1:] for i, x in enumerate(w))


def wikihow_titles(core: str) -> List[str]:
    """The wikiHow page names a how-to is likely filed under ("make a new folder" -> "Make a New Folder", "Create a New Folder", ... "on Windows"): its
    search is closed to programs, but a page asked for by name is open, and its titles follow one style."""
    c = re.sub(r"\bmy\b", "your", re.sub(r"^(?:how\s+to|to)\s+", "", (core or "").strip(" .?!"), flags=re.I).lower())
    bases = [c] + ([re.sub(r"^make\b", "create", c)] if c.startswith("make ") else []) + ([re.sub(r"^create\b", "make", c)] if c.startswith("create ") else [])
    out: List[str] = []
    for b in bases:
        out.append(_wh_title(b))
    if re.search(r"\b(?:folder|file|screenshot|screen|wallpaper|desktop|window|taskbar|keyboard|mouse|wifi|wi-fi|bluetooth|printer|app|program|computer|pc|laptop|"
                 r"settings|password|drive|usb|zip|copy|paste|font|volume|brightness|update)\b", c):
        out += [_wh_title(b) + " on Windows" for b in bases]
    return out[:4]


def steps_from_wikitext(wt: str, limit: int = 8) -> List[str]:
    """The numbered steps of a wikiHow page's first method, each its first sentence (the action), markup dropped."""
    sp = re.split(r"^==\s*Steps\s*==\s*$", wt, maxsplit=1, flags=re.M)       # "== Steps ==" or "==Steps==" (8 Dec: "Play Chess" is written the second way)
    body = sp[1] if len(sp) > 1 else wt
    parts = re.split(r"^===[^=\n]+===\s*$", body, flags=re.M)
    withsteps = [p for p in parts if re.search(r"^#[^*:#]", p, re.M)]
    # the first method when it has several steps; when each section holds one ("Object of the Game", "Setting Up", ...), the sections in order
    first = next((p for p in withsteps if len(re.findall(r"^#[^*:#]", p, re.M)) >= 2), "\n".join(withsteps))
    out: List[str] = []
    for line in re.findall(r"^#([^*:#].*)$", first, re.M):
        t = re.sub(r"<ref[^>]*?/>|<ref[^>]*>.*?</ref>", "", line)
        t = re.sub(r"\[\[(?:Image|File):[^\]]*\]\]", "", t, flags=re.I)
        t = re.sub(r"\[\[[^\]|]*\|([^\]]*)\]\]", lambda m: m.group(1), t)
        t = re.sub(r"\[\[([^\]]*)\]\]", lambda m: m.group(1), t)
        # "Click {{button|Personalize}}" keeps the button's name (8 Dec: it read "Click ."); a key template ("{{keypress|Ctrl|C}}") keeps the keys
        t = re.sub(r"\{\{\s*\w*(?:button|keypress|kbd|key|menu|path)\w*\s*\|([^}]*)\}\}", lambda m: "+".join(x.strip() for x in m.group(1).split("|") if x.strip()), t, flags=re.I)
        t = re.sub(r"\{\{[^}]*\}\}|<[^>]+>|'''?|__\w+__", "", t)
        t = re.sub(r"\{(?:end)?bold\}", ". ", t)        # wikiHow's bold marker ends the step's headline
        t = re.sub(r"\s+", " ", t).strip()
        s = re.split(r"(?<=[.!?])\s+", t, maxsplit=1)[0].strip()
        if len(s) > 3:
            out.append(s if s[-1] in ".!?" else s + ".")
        if len(out) >= limit:
            break
    return out


def wikihow(core: str, timeout: float = 6.0) -> str:
    """'How to X (wikiHow): 1. ... 2. ...' from the first wikiHow page that exists under a likely name; '' when none does. 8 Dec: with the search engines
    answering programs with a bot check, 'learn how to make a new folder' kept a Wikipedia line about the Mac Finder -- a definition, not how to do it."""
    import urllib.parse
    for t in wikihow_titles(core):
        try:
            st, body = _get("https://www.wikihow.com/api.php?action=parse&format=json&prop=wikitext&redirects=1&page=" + urllib.parse.quote(t.replace(" ", "-")), timeout)
        except NoConnection:
            raise
        except Exception:
            continue
        if st != 200 or not body:
            continue
        try:
            js = json.loads(body)
        except ValueError:
            continue
        wt = ((js.get("parse") or {}).get("wikitext") or {}).get("*", "")
        steps = steps_from_wikitext(wt)
        if len(steps) >= 2:
            title = (js.get("parse") or {}).get("title") or t
            return f"How to {title[:1].lower() + title[1:]} (wikiHow): " + " ".join(f"{i}. {s}" for i, s in enumerate(steps, 1))
    return ""


def web_fetch(q: str, timeout: float = 6.0) -> str:
    """One search, once a day per question (net.cached); see _web_fetch."""
    from ..agenda import net
    return net.cached("learn2:" + q.lower().strip(), 86400.0, lambda: clean_snippets(_web_fetch(q, timeout))) or ""


def _web_fetch(q: str, timeout: float = 6.0) -> str:
    """One search, snippets only, from the first of three places that gives any: DuckDuckGo, Bing, Wikipedia. Raises NoConnection only when the network is
    not there. 28 Nov: DuckDuckGo answered 202 'anomaly' (a bot check) to every search, no snippets came back, and ASH said 'no connection' while online."""
    import urllib.parse
    core = re.sub(r"^(?:use|using|make|do|get|learn|how\s+to)\s+", "", q.strip(), flags=re.I).strip() or q
    qq = urllib.parse.quote_plus(q + " how to")
    procedural = procedural_q(q)
    if not procedural:
        # A topic ("linux pipes", "dns") is better said by the encyclopedia than by a search snippet: on the real web the first snippet for "linux pipes" was about Linux distributions.
        enc = _wiki_summary(core, timeout)
        if enc:
            return enc
    if procedural:
        got = wikihow(core if core.lower() != q.lower() else q, timeout)
        if got:
            return got
    status, page = _get("https://html.duckduckgo.com/html/?q=" + qq, timeout)
    got = snippet_from_html(page) if status == 200 else ""
    if not got:
        status, page = _get("https://www.bing.com/search?setlang=en-US&cc=US&mkt=en-US&ensearch=1&q=" + qq, timeout)
        got = snippet_from_bing(page) if status == 200 else ""
    if not got and core.lower() != q.lower():
        # 29 Nov: "use linux" came back empty twice -- "use linux how to" is an odd search. The topic alone, as a question, is an ordinary one.
        status, page = _get("https://www.bing.com/search?setlang=en-US&cc=US&mkt=en-US&ensearch=1&q=" + urllib.parse.quote_plus("what is " + core), timeout)
        got = snippet_from_bing(page) if status == 200 else ""
    if not got and not procedural:     # 8 Dec: for "make a new folder" this kept a line about the Mac Finder -- a definition is not how to do it
        status, page = _get("https://en.wikipedia.org/w/api.php?action=query&list=search&format=json&srlimit=2&srsearch=" + urllib.parse.quote_plus(core), timeout)
        got = snippet_from_wikipedia(page) if status == 200 else ""
    return got                                 # no encyclopedia fallback for something to do: a definition is not how to do it


def _wiki_best_title(core: str, timeout: float) -> str:
    """The title Wikipedia's own search ranks first for the topic ("linux pipes" -> "Pipeline (Unix)"); '' when it has none."""
    import urllib.parse
    status, body = _get("https://en.wikipedia.org/w/api.php?action=query&list=search&format=json&srlimit=1&srsearch=" + urllib.parse.quote_plus(core), timeout)
    if status != 200:
        return ""
    try:
        rows = json.loads(body).get("query", {}).get("search") or []
    except ValueError:
        return ""
    return str(rows[0].get("title", "")) if rows else ""


def _wiki_summary(core: str, timeout: float) -> str:
    """Wikipedia's own summary of the topic -- the page its search ranks first, then the first one or two words as a title: a plain, steady source, and a better one than a search
    snippet (29 Nov, on the real web: 'linux pipes' gave a snippet about Linux distributions; Wikipedia's page for it is 'Pipeline (Unix)')."""
    import urllib.parse
    words = [w for w in re.findall(r"[A-Za-z0-9+#.-]+", core) if w.lower() not in _STOP]
    try:
        best = _wiki_best_title(core, timeout)
    except NoConnection:
        return ""                                  # the search pages decide whether the network is really down; this is only a nicer source
    for title in dict.fromkeys([best, " ".join(words[:2]), words[0] if words else ""]):
        if not title:
            continue
        try:
            status, body = _get("https://en.wikipedia.org/api/rest_v1/page/summary/" + urllib.parse.quote(title.replace(" ", "_")), timeout)
        except NoConnection:
            return ""
        if status == 200:
            try:
                ex = str(json.loads(body).get("extract") or "").strip()
            except ValueError:
                ex = ""
            if len(ex) > 40:
                return " ".join(ex.split())[:300]
    return ""


_PACK: Dict[str, List[Dict[str, Any]]] = {}


def pack_dirs() -> List[str]:
    """Where knowledge packs live: knowledge/ beside the code, and ASH_KNOWLEDGE_DIR if set (a folder of .json files: [{"title", "aliases", "text"}])."""
    here = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "knowledge")
    extra = os.environ.get("ASH_KNOWLEDGE_DIR", "").strip()
    return [d for d in (here, extra) if d and os.path.isdir(d)]


def _pack_entries(dirs: List[str]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for d in dirs:
        if d not in _PACK:
            rows: List[Dict[str, Any]] = []
            try:
                for f in sorted(os.listdir(d)):
                    if f.lower().endswith(".json"):
                        try:
                            data = json.load(open(os.path.join(d, f), encoding="utf-8"))
                            rows += [r for r in data if isinstance(r, dict) and r.get("text") and (r.get("title") or r.get("aliases"))]
                        except Exception:
                            continue
            except OSError:
                pass
            _PACK[d] = rows
        out += _PACK[d]
    return out


def pack_lookup(concept: str, dirs: Optional[List[str]] = None) -> str:
    """What the offline knowledge pack says about a concept ("" when it holds nothing): its title or one of its aliases appears in the concept as whole words; the longest such name wins.
    No network, no model -- what 'learn' falls back on with no connection, or when a search comes back empty."""
    c = " " + re.sub(r"[^a-z0-9+#. ]+", " ", (concept or "").lower()).strip() + " "
    best, best_len = "", 0
    for e in _pack_entries(pack_dirs() if dirs is None else dirs):
        for name in [e.get("title", "")] + list(e.get("aliases") or []):
            n = str(name).lower().strip()
            if len(n) >= 3 and f" {n} " in c and len(n) > best_len:
                best, best_len = str(e["text"]), len(n)
    return best


def learn(problem: str, store: Store, fetch: Optional[Callable[[str], str]], history: Callable[[str], List[str]], teach: Optional[Callable[[Dict[str, Any]], Any]] = None, embed=None) -> Dict[str, Any]:
    """Run the method. Returns {"concepts": [...], "from_history": [...], "from_web": [...], "queued": [...], "saved": [...]} -- what was done with each."""
    from . import shortcuts as _sc
    one = _sc.asked_for(problem)
    cs = [one] if one else concepts(problem)
    whole = re.sub(r"^(?:how\s+to|to)\s+", "", (problem or "").strip(" .?!"), flags=re.I)
    if len(cs) > 1 and fetch is not None and procedural(whole):
        # 8 Dec: "change my desktop background in windows" was split at "in" and kept Wikipedia's "Windows is an operating system"; a how-to found for the
        # whole sentence (wikiHow names its pages that way) is the one thing to learn
        try:
            got_whole = fetch(whole) or ""
        except Exception:
            got_whole = ""
        if got_whole.startswith("How to "):
            cs = [whole]
    out: Dict[str, Any] = {"concepts": cs, "from_history": [], "from_web": [], "queued": [], "saved": [], "empty": [], "from_pack": [], "rejected": [], "gists": {}}
    store.last_saved = {}
    if _sc.wants_all(problem):
        # "learn keyboard shortcuts": each shortcut ASH has is taught as its own skill it can run ("copy", "take a screenshot"), not a dictionary blurb about shortcuts
        n = 0
        for act, (chord, _al) in _sc.TABLE.items():
            if _sc.teach_atom(act, chord, teach):
                n += 1
        names = list(_sc.TABLE)
        _save(store, "keyboard shortcuts", f"{n} shortcuts, each one I can run by name: " + ", ".join(f"{a} ({_sc.TABLE[a][0]})" for a in names[:8]) + ", and more.",
              "my offline knowledge pack", None)
        store.items["keyboard shortcuts"]["steps"] = n
        out.update({"concepts": ["keyboard shortcuts"], "saved": ["keyboard shortcuts"], "from_pack": ["keyboard shortcuts"], "shortcuts": n})
        out["gists"] = {"keyboard shortcuts": store.last_saved["keyboard shortcuts"]}
        store.save()
        return out
    for c in cs:
        mine = history(c) or []
        if mine:
            _save(store, c, mine[0][:240], "your own history", teach)
            out["from_history"].append(c)
            out["saved"].append(c)
            continue
        from . import shortcuts
        chord = shortcuts.known(c)
        if chord:                              # a shortcut ASH already knows: kept as its own atomic skill, no web needed
            nm = shortcuts._name(c)
            _save(store, c, "To %s, press %s." % (c if len(c) > len(nm) else nm, shortcuts.say_chord(chord)), "my offline knowledge pack", None)
            shortcuts.teach_atom(nm, chord, teach)
            if c.lower() != nm.lower() and not c.lower().startswith("the "):
                shortcuts.teach_atom(c.lower(), chord, teach)       # 8 Dec: "make a new folder" learned as "new folder" only, so saying it went to the model
            store.items[c]["steps"] = 1
            out["from_pack"].append(c)
            out["saved"].append(c)
            continue
        got = ""
        offline = fetch is None
        if fetch is not None:
            try:
                got = (fetch(c) or "").strip()
            except NoConnection:
                offline = True
            except Exception:
                offline = not is_online() if fetch is web_fetch else True
        if got and len(shortcuts.atoms(got)) >= 2:       # a page of shortcuts: one atomic skill per line, not the page as one lesson
            for act, ch in shortcuts.atoms(got):
                shortcuts.teach_atom(act, ch, teach)
        if got and is_junk(got):
            out["rejected"].append(c)
            got = ""
        if got and procedural(c) and not reads_like_steps(c, got):
            out["rejected"].append(c)          # something to do, answered with something to know (a product line for 'fix laptops'): not a lesson
            got = ""
        if got and not relevant(c, got, embed):
            out["rejected"].append(c)          # a result that is not about it (an advertisement, an album) is not kept
            got = ""
        if got:
            _save(store, c, got[:300], "google", teach)
            out["from_web"].append(c)
            out["saved"].append(c)
        elif pack_lookup(c):
            # offline, or the search had nothing: what the knowledge pack that ships with ASH says. Offline it is also queued, so the web can add to it when it is back.
            _save(store, c, pack_lookup(c)[:300], "my offline knowledge pack", teach)
            out["from_pack"].append(c)
            out["saved"].append(c)
            if offline and c not in store.queue:
                store.queue.append(c)
        elif offline:
            if c not in store.queue:
                store.queue.append(c)
            out["queued"].append(c)
        elif c not in out["rejected"]:
            out["empty"].append(c)             # the network answered and the search had nothing usable: not 'offline', and not worth queueing
    if teach is not None and len(cs) >= 2 and all(c in out["saved"] and (store.items.get(c) or {}).get("steps") for c in cs):
        try:                                   # "copy and paste": a skill made of the skills just learned, each run by name
            teach({"phrase": " and ".join(cs), "slots": [], "steps": [{"do": "run_skill", "text": shortcuts_name(c)} for c in cs]})
            out["combined"] = " and ".join(cs)
        except Exception:
            pass
    out["gists"] = {c: store.last_saved[c] for c in out["saved"] if c in store.last_saved}      # what was kept and from where: so what is asked about is what is shown
    store.save()
    return out


def shortcuts_name(c: str) -> str:
    from . import shortcuts
    return shortcuts._name(c) if shortcuts.known(c) else c


def _save(store: Store, concept: str, summary: str, source: str, teach) -> None:
    store.last_saved[concept] = (summary, source)
    store.items[concept] = {"summary": summary, "source": source, "at": store.clock()}
    if concept in store.queue:
        store.queue.remove(concept)
    if teach is not None:
        try:
            # Web text never becomes a command: the skill is a fixed search for the words the person used, not steps taken from the page.
            teach({"phrase": concept, "slots": [], "steps": [{"do": "search", "engine": "google", "q": concept}, {"do": "click_first_result"}, {"do": "read_title"}]})
        except Exception:
            pass


def drain(store: Store, fetch: Callable[[str], str], teach=None, embed=None) -> List[str]:
    """When the network is back: the queued concepts, done."""
    done = []
    for c in list(store.queue):
        try:
            got = (fetch(c) or "").strip()
        except NoConnection:
            break
        except Exception:
            continue
        if got and not is_junk(got) and relevant(c, got, embed):
            _save(store, c, got[:300], "google", teach)
            done.append(c)
    store.save()
    return done


_FORGET_LESSON = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:please\s+)?(?:forget|drop|delete|unlearn|remove)\s+(?:what\s+you\s+(?:learned|learnt|know|found\s+out)\s+(?:about|on)|the\s+lesson\s+(?:about|on))\s+"
                            r"(?P<t>.{2,60}?)\W*$", re.I)


def forget_topic(text: str) -> Optional[str]:
    """"Forget what you learned about sourdough" -> "sourdough": a lesson dropped by name (189). It repeated the learning status before."""
    m = _FORGET_LESSON.match((text or "").strip())
    return m.group("t").strip().lower() if m else None


def match_items(store: Store, topic: str) -> List[str]:
    """The lessons a spoken topic names: exact, else every lesson whose name holds all its words."""
    t = " ".join((topic or "").lower().split())
    if t in store.items:
        return [t]
    ws = [w for w in t.split() if w not in _STOP]
    return [k for k in store.items if ws and all(w in k.lower() for w in ws)]


def forget(store: Store, names: List[str]) -> int:
    n = 0
    for c in names:
        if store.items.pop(c, None) is not None:
            n += 1
        if c in store.queue:
            store.queue.remove(c)
    store.save()
    return n


_SRC_WORDS = {"google": "the web", "your own history": "what you did yourself", "my offline knowledge pack": "my offline pack"}
_TELL_TAIL = re.compile(r"\s*(?:,\s*)?(?:and\s+)?(?:then\s+)?(?:tell|show|explain|read|give|say)\s+(?:it\s+)?(?:to\s+)?me(?:\s+(?:what\s+(?:you|it)\s+(?:learn(?:ed|t)|found|got|know|has)|about\s+(?:it|that|them)|the\s+(?:answer|result|gist)|everything))?\s*[.!?]*\s*$|"
                        r"\s*(?:,\s*)?(?:and\s+)?(?:then\s+)?(?:what\s+(?:did\s+you|have\s+you)\s+(?:learn|find)(?:ed|t)?)\s*[.!?]*\s*$", re.I)


def split_tell(problem: str):
    """('logic gates', True) for 'logic gates and tell me what you learned': the request to be told is part of the same sentence, not a thing to learn (30 Nov: the answer was never said)."""
    p = problem or ""
    m = _TELL_TAIL.search(p)
    return (p[:m.start()].strip(" ,"), True) if m and m.start() > 2 else (p, False)


def gist_line(concept: str, summary: str, source: str, full: bool = False) -> str:
    """One kept item as it is shown: what it is, in its first sentence or two, and where it came from -- so a 'yes' is a judgement of something you read."""
    s = re.sub(r"\s+", " ", summary or "").strip()
    if not full:
        from . import lessons
        lines, rest = lessons.three(s)           # a long lesson is said as three useful things (what it is, an example, a prerequisite); the rest waits for "more"
        if lines:
            return f"{concept} -- " + "; ".join(lines) + f" ({_SRC_WORDS.get(source, source)}). Say “more” for the rest"
    first = re.split(r"(?<=[.!?])\s", s, 1)[0]
    cut = s if full else (first if len(s) > 120 and len(first) >= 30 else s)[:220]
    if len(cut) < len(s) and not full and not cut.endswith((".", "!", "?")):
        cut = cut.rstrip(" ,;") + "..."
    return f"{concept} -- {cut} ({_SRC_WORDS.get(source, source)})"


def confident(concept: str, summary: str, source: str) -> bool:
    """Is this lesson something to keep and say once, or something to flag? High: your own history, the offline pack, or a web snippet that is long enough and says the concept's own words near its start.
    Low: a short snippet, or one that does not name the concept up front (a generic search result). The flag changes the words, not the keeping: a 'no' drops either."""
    if source in ("your own history", "my offline knowledge pack"):
        return True
    words = [w for w in re.findall(r"[a-z0-9]{3,}", (concept or "").lower())]
    head = (summary or "").lower()[:140]
    return len(summary or "") >= 70 and bool(words) and sum(1 for w in words if w in head) >= max(1, len(words) // 2 + len(words) % 2)


def say(out: Dict[str, Any], tell: bool = False) -> str:
    """What was learned, SHOWN (each item's gist and source), then asked about. `tell`: the person asked to be told what was learned in the same breath -- the whole of it, and no question."""
    if not out["concepts"]:
        return "I couldn't find a thing to learn in that."
    gists = out.get("gists") or {}
    if gists:
        shown = "; ".join(gist_line(c, s, src, full=tell) for c, (s, src) in gists.items())
        rest = []
        if out["queued"]:
            rest.append("no connection for " + ", ".join(out["queued"]) + " -- queued for when I'm online")
        if out.get("empty"):
            rest.append("nothing usable on the web for " + ", ".join(out["empty"]))
        if out.get("rejected"):
            rest.append("what the web gave for " + ", ".join(out["rejected"]) + " was not about it, so I didn't keep it")
        tail = (" " + "; ".join(rest).capitalize() + ".") if rest else ""
        unsure = [c for c, (sm, src) in gists.items() if not confident(c, sm, src)]
        if tell:
            return "Here's what I learned: " + shown + "." + tail + (f" (I'm not sure about {', '.join(unsure)} -- it was a short or loose match.)" if unsure else "")
        if unsure:
            return "I learned: " + shown + "." + tail + f" I'm not sure about {', '.join(unsure)} -- it was a short or loose match. Is that right? Say “no” to drop it."
        return "Kept: " + shown + "." + tail + " Say “no” to drop it."
    bits = []
    if out["from_history"]:
        bits.append("from what you've done yourself: " + ", ".join(out["from_history"]))
    if out["from_web"]:
        bits.append("from the web: " + ", ".join(out["from_web"]))
    if out.get("from_pack"):
        bits.append("from my offline knowledge pack: " + ", ".join(out["from_pack"]))
    if out["queued"]:
        bits.append("no connection for " + ", ".join(out["queued"]) + " -- queued for when I'm online")
    if out.get("empty"):
        bits.append("I reached the web but the search had nothing usable for " + ", ".join(out["empty"]))
    if out.get("rejected"):
        bits.append("what the web gave for " + ", ".join(out["rejected"]) + " was not about it, so I didn't keep it")
    head = "I broke it into " + ", ".join(out["concepts"]) + ". "
    if not out["saved"]:
        return head + bits[0][0].upper() + bits[0][1:] + "."
    return head + "Learned " + "; ".join(bits) + ". Is that right?"
