"""
src/daemon/nlu/intents.py

What a line MEANS, decided by the sentence encoder -- for the requests about what ASH has kept. The words of the sentence are only used afterwards, to find WHAT it is about.

29 Nov: "nope forget that" went to the language model, "forget linux pipes" deleted a skill called "Linux", and "what are pipes" was answered with a Netflix advertisement. Each was a
regex that someone had to widen for the next wording. Here the Chooser (chooser.py: example sentences, a "none" class, learns from corrections) says "this is a request to forget
something", and `subject()` takes out the words that only carry that request, leaving what it is about. An empty subject means "the thing we were just talking about".

    seeds()          the examples for chooser.py: "forget" and the ordinary sentences that must not be read as it
    subject(text)    "that lesson about linux pipes is wrong, delete it" -> "linux pipes";  "nope forget that" -> ""
    question_like    a line that asks for something (a question, "explain X", "tell me about X"), spoken or typed, with or without the question mark
"""

from __future__ import annotations

import re
from typing import Dict, List

FORGET: List[str] = [
    "forget about linux pipes", "delete what you learned about pipes", "remove the lesson about coverage checks", "get rid of what you know about linux",
    "drop that lesson", "that's wrong, forget it", "nope forget that", "no that is not right, remove it", "erase everything you learned about pipes",
    "unlearn linux pipes", "I don't want you to remember that", "throw away that last lesson", "never mind that, delete it", "that answer is junk, delete it",
    "stop remembering that", "please forget what I just taught you", "scrap that, it's wrong", "wipe that out of your memory", "take that out of what you know",
    "that is the wrong thing, get rid of it", "undo that lesson", "I changed my mind, forget the pipes lesson", "forget the last thing you learned",
    "unlearn that", "scrap that one", "drop it, that's not correct", "get that out of your head", "don't keep that", "remove it from what you know", "that's incorrect, take it out",
    "stop keeping that lesson", "delete that one", "throw it away", "clear what you learned about photoshop", "I don't trust that lesson, delete it", "toss that answer, it's bad",
    "make yourself forget that", "please don't keep that answer", "I don't want you storing that", "you shouldn't have learned that", "make yourself forget it",
    "please erase the pipes thing from your head", "can you stop knowing about that", "I never asked you to learn that", "remove what you know about the pipes lesson",
    "drop everything you know about linux", "can you drop what you learned about that", "get rid of that stuff you picked up", "I don't want that saved", "delete it from your memory",
]
NONE: List[str] = [
    "stop", "stop it", "stop that", "stop right there",
    "don't forget to call mom tomorrow", "I forgot my keys again", "remind me to buy milk", "delete the file report.txt", "remove the background from this picture",
    "what is a black hole", "how do I learn python quickly", "I like jazz music a lot", "my brother is coming over tomorrow", "tell me a joke", "what time is it",
    "open the browser", "play some music", "what's the weather like", "that movie was too long", "learn how to make a thumbnail", "learn from my documents folder",
    "what did you learn about linux pipes", "how do you make a coverage check", "can you explain recursion to me", "remember that I parked on level 3", "set a timer for ten minutes",
    "what do you know about me", "show me my notes", "what are pipes", "what do you know about linux", "what did you learn", "how do you use what you learned", "how to use linux pipes",
    "from google learn about Linux", "explain how pipes work", "tell me about the coverage check", "what is a coverage check", "thats wrong", "that's not what I asked", "no I meant something else",
    "what do you know", "what do you have in your knowledge", "show me everything you know", "what's stored in your head", "what knowledge do you have", "tell me what you know",
    "how does that work", "why did you say that", "what have you learned so far", "show me what you know", "forget my voice", "that was great, thanks", "no I meant the other one", "yes that's right", "turn the volume down",
]

# Words that only carry the request ("forget", "that lesson", "what you learned about", "nope"), never what it is about.
_VOCAB = frozenset("""forget forgot forgetting delete deleted remove removed erase erased drop dropped unlearn discard scrap scratch wipe wiped clear throw thrown away out get rid of take taken
stop remembering remember keep knowing know learned learnt learning lesson lessons concept concepts what you your i me my we us ash hey please nope no nah ok okay yes yeah well so and then just
about on regarding the a an that this it those these thing things stuff everything anything all last latest previous recent said told taught teach just now is was are not right wrong junk bad
incorrect false rubbish nonsense dont don't do did want to from memory changed mind never mind actually kind of sort""".split())

_VOCAB = _VOCAB | frozenset(w for v in ["ditch", "bin", "toss", "kill", "lose", "purge", "scrub", "cancel", "undo", "discard", "unlearn", "scrap", "wipe", "clear", "erase"] for w in v.split())
_Q_START = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:so|and|ok(?:ay)?|but|well|then)[,\s]+)*(?:what|which|who|how|why|when|where|explain|tell\s+me|describe|define|show\s+me|walk\s+me|remind\s+me|"
                      r"can\s+you\s+(?:explain|tell|describe)|could\s+you\s+(?:explain|tell|describe))\b", re.I)


_VERBS = ["forget", "delete", "remove", "erase", "drop", "unlearn", "discard", "scrap", "ditch", "bin", "toss", "wipe", "clear", "cancel", "get rid of", "throw away", "take out", "lose",
          "stop keeping", "stop remembering", "don't keep", "don't save", "undo", "scratch"]
_OBJECTS = ["that", "it", "that lesson", "the last thing you learned", "what you just learned", "what you learned about linux pipes", "the pipes lesson", "what you picked up from google",
            "what you know about dns", "that answer", "the thing you learned from that link", "the last two lessons", "everything about photoshop"]
_WRAP = ["{}", "please {}", "I want you to {}", "can you {}", "no, {}", "that's wrong, {}", "I changed my mind, {}", "ok {}", "you should {}"]


def generated() -> List[str]:
    """Coverage by construction, not by the lines that happened to be missed: every way of asking, with a different politeness each time."""
    out = []
    for i, v in enumerate(_VERBS):
        for j, o in enumerate(_OBJECTS):
            w = _WRAP[(i + j) % len(_WRAP)]
            out.append(w.format(f"{v} {o}"))
    return out


# Other requests about what was learned, which a question about a lesson must never swallow: they have their own rules (learnweb.py), and the classifier says so.
COMPARE: List[str] = ["how are linux pipes similar to your pipe tool", "what are the similarities between them and your pipes", "compare that with what you already do", "how does that map to what you have",
                      "is it like any of your features", "what is the difference between this and your pipeline feature", "how is it different from what you can do", "does that relate to anything you have"]
STATUS: List[str] = ["what have you learned so far", "what are you learning", "did you learn anything new", "what concepts did you pick up", "show me everything you've learned", "test the things you learned",
                     "try out those lessons", "how do you learn new things", "how do I teach you something"]


TIDY: List[str] = ["clean up what you learned", "remove the junk lessons", "check your lessons for rubbish", "get rid of the bad things you learned", "audit what you've learned",
                   "which of your lessons look wrong", "are any of the things you learned off", "go through your lessons and drop the bad ones", "tidy up the lessons"]


_TIDY_VERBS = ["clean up", "tidy up", "audit", "check", "go through", "review", "purge", "sweep", "look over", "sort out", "throw out the bad ones from", "get rid of any rubbish in", "find the junk in"]
_TIDY_OBJECTS = ["what you learned", "your lessons", "the things you picked up", "what you know from the web", "what you've saved", "everything you've learned so far", "the stuff you learned from google"]
_TIDY_WRAP = ["{}", "please {}", "can you {}", "I want you to {}", "go and {}", "now {}"]


def tidy_generated() -> List[str]:
    return [_TIDY_WRAP[(i + j) % len(_TIDY_WRAP)].format(f"{v} {o}") for i, v in enumerate(_TIDY_VERBS) for j, o in enumerate(_TIDY_OBJECTS)]


def seeds() -> Dict[str, List[str]]:
    return {"forget": list(FORGET) + generated(), "compare": list(COMPARE), "status": list(STATUS), "tidy": list(TIDY) + tidy_generated(), "none": list(NONE) + MEMORY_CHORES}


# Tidying other things (their own rules): not the lessons.
MEMORY_CHORES: List[str] = ["clean up my memory", "check my memory", "tidy my downloads", "clean up the desktop", "clear my browser history", "delete my old screenshots", "sort my files"]


def subject(text: str) -> str:
    """The words left once everything that only says "forget it" is taken out; '' when nothing is left ("nope forget that")."""
    t = re.sub(r"[^\w\s'/+#.-]", " ", (text or "").lower().replace("’", "'"))
    keep = [w for w in t.split() if w.strip(".-'") and w.strip(".-'") not in _VOCAB]
    return " ".join(keep).strip()


_MEMORY_VERB = re.compile(r"\b(?:forget|forgot|unlearn)\b", re.I)


def has_memory_verb(text: str) -> bool:
    """'forget' / 'unlearn': the verbs that are only about memory (a 'delete' or 'remove' may be about a file, and is somebody else's unless the classifier says otherwise)."""
    # "don't let me forget to call mom" / "so I don't forget" / "I keep forgetting": the speaker's own forgetting is a reminder, not a request to ASH to forget something
    if re.search(r"\b(?:don'?t|do\s+not|never|not)\s+(?:let\s+me\s+)?forget\b|\bso\s+(?:that\s+)?i\s+(?:don'?t\s+)?forget\b|\b(?:i|she|he|they|we)\s+(?:keep|kept|always|often)\s+forget(?:ting)?\b|\bforgetting\b|\bremind\b", text or "", re.I):
        return False
    return bool(_MEMORY_VERB.search(text or ""))


def frame(text: str) -> str:
    """The sentence with what it is ABOUT taken out ("forget use linux pipes ad an ai agent" -> "forget it"): what is forgotten says nothing about whether this is a request to forget, and a long topic
    pulls the sentence towards ordinary talk about that topic (29 Nov: 0.611 for forget against 0.572 for ordinary, under the margin)."""
    out, gap = [], False
    for w in re.sub(r"[^\w\s'/+#.-]", " ", (text or "").lower().replace("’", "'")).split():
        if w.strip(".-'") in _VOCAB:
            out.append(w)
            gap = False
        elif not gap:
            out.append("it")
            gap = True
    return " ".join(out)


def question_like(text: str) -> bool:
    t = (text or "").strip()
    return bool(t.endswith("?") or _Q_START.match(t))
