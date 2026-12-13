"""
src/daemon/nlu/followup.py

The short lines that only make sense after the last answer -- 28-29 Nov, real ones that reached the language model (which made up a story about them):

    "what about now" / "and now?" / "how is it now"      the last question again, asked now
    "what does that mean" / "what does that eman"       the terms in the last answer, looked up in what ASH learned and its knowledge pack

    kind(text)                       "again" | "meaning" | None
    terms(reply)                     the words in a reply worth looking up, rarest first
"""

from __future__ import annotations

import re
from typing import List, Optional

_Q = r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:so|and|ok(?:ay)?|but)[,\s]+)*"
_AGAIN = re.compile(_Q + r"(?:(?:what|how)(?:'s|\s+is|\s+about|\s+are)?\s+(?:it\s+|that\s+|things\s+|they\s+)?(?:about\s+)?now|now\s+then|and\s+now|now)\W*$", re.I)
_MEANING = re.compile(_Q + r"(?:what\s+(?:does|do)\s+(?:that|it|this|they)\s+(?:mean|eman|meen|men)|what\s+do\s+you\s+mean(?:\s+by\s+(?:that|it))?|(?:explain|clarify)\s+(?:that|it|this)(?:\s+(?:to\s+me|please))?|what\s+does\s+that\s+word\s+mean)\W*$", re.I)
_COMMON = set("""about after again against because before between could during every first from having into other should there these those through under until where which while would your their theirs
something someone anything everything nothing really actually already always never might maybe""".split())


_CARRY = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:and|what\s+about|how\s+about|and\s+what\s+about)\s+(?P<f>(?:(?P<p>in|at|for|until|till|to|on|from)\s+[\w .'-]{2,40}?)|"
                    r"(?P<w>tomorrow|today|tonight|yesterday|this\s+weekend|next\s+week))\s*\W*$", re.I)
_WHEN = re.compile(r"\b(?:tomorrow|today|tonight|yesterday|this\s+weekend|next\s+week)\b", re.I)


def carry(prev: str, text: str) -> Optional[str]:
    """"What time is it?" then "and in Tokyo?": the last question asked again with the new place, time or target (156 in ideas-2026-12-06-more.md). The part after the
    same preposition is replaced ("until Christmas" -> "until new year"), or the new part is added; a time word replaces a time word. None when it is not that shape."""
    m = _CARRY.match((text or "").strip())
    p = (prev or "").strip()
    if not m or not p or len(p.split()) < 2 or _CARRY.match(p):
        return None
    body = p.rstrip(" ?.!")
    f = m.group("f").strip()
    if m.group("w"):
        out = _WHEN.sub(f, body, count=1) if _WHEN.search(body) else f"{body} {f}"
    else:
        prep = m.group("p").lower()
        hits = list(re.finditer(r"\b" + prep + r"\b", body, re.I))
        out = body[:hits[-1].start()] + f if hits else f"{body} {f}"
    return out + ("?" if p.rstrip().endswith("?") or re.match(r"^\W*(?:what|how|when|where|who|which|is|are|do|does|will|can)\b", p, re.I) else "")


def kind(text: str) -> Optional[str]:
    t = (text or "").strip()
    if not t or len(t) > 60:
        return None
    if _MEANING.match(t):
        return "meaning"
    if _AGAIN.match(t):
        return "again"
    return None


def terms(reply: str, limit: int = 6) -> List[str]:
    """Words in a reply that could be looked up: five letters or more, not everyday, longest first."""
    seen, out = set(), []
    for w in re.findall(r"[A-Za-z][A-Za-z+#-]{4,}", reply or ""):
        k = w.lower()
        if k in _COMMON or k in seen:
            continue
        seen.add(k)
        out.append(w)
    return sorted(out, key=lambda x: -len(x))[:limit]


# ---- carrying the last topic (30 Nov, F1): "give me an example", "tell me more", "say it simpler" only mean something after the last answer. The sentence encoder says which
# of these a line is (so no wording has to be listed); what they are about is the last question and its answer, put into the line before it goes on.
CARRY = {
    "example": ["give me an example", "can you show me an example of that", "like what, for instance", "got an example", "show me one in practice", "what would that look like in real life",
                "can you illustrate that", "any sample you could show", "how would somebody apply that", "walk me through a case of it", "an example please", "how would I use that", "make that concrete for me"],
    "more": ["tell me more", "go on", "keep going", "carry on with that", "and then what", "say more about that", "can you go deeper", "expand on that", "what else is there to it", "and beyond that", "what else should I know about it", "please continue with that", "more detail please",
             "continue", "I want to hear more of this", "elaborate a bit"],
    "simpler": ["say it simpler", "explain that like I'm five", "that was too complicated, make it easier", "in plain words please", "can you put that more simply",
                "I didn't follow, break it down", "simplify that", "dumb it down for me", "use easier words", "ELI5", "that went over my head", "use words a child would get", "not so technical please", "I'm lost, go slower", "less jargon"],
    "shorter": ["make it shorter", "just the short version", "give me the gist", "sum that up in one line", "too long, cut it down", "in a sentence please", "tl;dr", "boil it down", "just the headline", "fewer details", "less detail please", "too wordy, trim it", "that was too much, keep it brief"],
    "none": ["what is a pushdown automaton", "what did you learn about it", "what did you learn about my resume", "stop", "stop it", "stop that", "stop right there", "tell me about the history of rome", "give me an example of a haiku", "show me an example of a good resume", "explain how a stack works",
             "go to sleep", "keep going straight and turn left", "I want more coffee", "continue the music", "tell me a joke", "what's the weather", "open notepad",
             "that was a great explanation", "what about now", "what do you know", "what do you know ash", "forget that", "explain the code to me", "no that was good", "what does that mean", "that sounds interesting", "what's for dinner", "play me something relaxing", "wow okay", "really", "I see", "thanks that helps", "make it louder", "remind me to call mom", "I had a long day", "tell me more about my day tomorrow in my calendar",
             "give me an example sentence using the word serendipity", "can you make a shorter path to the file"],
}
_ASK = {"example": "Give me one concrete example of that.", "more": "Say more about that, going further than before.", "simpler": "Explain that again in plain, simple words.",
        "shorter": "Say that again in one short sentence."}


_FRAMES = {
    "example": (["give me", "show me", "can you give me", "I'd like", "do you have", "what's"], ["an example of {o}", "a real example of {o}", "an instance of {o}", "a real-world case of {o}", "a concrete case of {o}", "how {o} works in practice", "how {o} plays out", "{o} in action"]),
    "more": (["tell me", "say", "go into", "I want to hear", "can you give me"], ["more about {o}", "more on {o}", "a bit more of {o}", "further detail on {o}", "what comes after {o}", "the next part of {o}", "{o} in more depth", "the rest of {o}"]),
    "simpler": (["explain", "say", "put", "break down", "make"], ["{o} simpler", "{o} in plain words", "{o} so a beginner follows", "{o} easier to follow", "{o} less technical", "{o} like I'm new to this", "{o} with easier words", "{o} step by step"]),
    "shorter": (["make", "give me", "say", "put", "cut"], ["{o} shorter", "{o} briefer", "{o} in one line", "a quick summary of {o}", "just the gist of {o}", "{o} down to the point", "{o} in a few words", "the short version of {o}"]),
}


def carry_seeds() -> dict:
    out = {k: list(v) for k, v in CARRY.items()}
    for k, (starts, ends) in _FRAMES.items():
        out[k] += [f"{a} {b.format(o=o)}" for a in starts for b in ends for o in ("that", "it")][::2]       # generated by construction, half of them (they would drown the none class)
    return out


def carry_line(label: str, question: str, answer: str) -> str:
    """The self-contained request a carry-over line stands for: the instruction, the question it follows and the answer it follows (cut short)."""
    a = re.sub(r"\s+", " ", answer or "").strip()[:240]
    return f"{_ASK[label]} (This follows my question “{(question or '').strip()[:120]}” and your answer “{a}”.)"
