"""
src/daemon/devices/dictation.py

"Start dictating": everything said is typed into the window in front, until "stop dictating".

    start / stop     "start dictating", "dictation mode", "take dictation"  /  "stop dictating", "end dictation", "that's it"
    punctuation      "comma", "period" / "full stop", "question mark", "exclamation mark", "colon", "semicolon", "dash", "open bracket" / "close bracket", "quote" / "unquote"
    layout           "new line", "new paragraph"; the next word after a full stop, question mark or new line gets a capital
    taking back      "scratch that" removes the last phrase (as many backspaces as it typed -- never a blanket Ctrl+Z), "read that back" says what the last phrase was

Typing goes through the same executor as the keyboard commands (control.py), so the same limits hold: never into a window on the privacy blocklist, never while privacy is paused, a rate
limit, and the mode ends by itself after ten minutes of silence or the moment a blocked window comes to the front. Nothing is kept: the text goes to the window, not to memory.
"""

from __future__ import annotations

import re
from typing import Callable, Dict, List, Optional, Tuple

START = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:please|can\s+you|could\s+you)\s+)*(?:start|begin|turn\s+on|go\s+into|enter)\s+(?:dictating|dictation(?:\s+mode)?)|"
                   r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:dictation\s+mode|take\s+(?:a\s+)?dictation|let'?s\s+dictate|i\s+want\s+to\s+dictate)\W*$", re.I)
STOP = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:please)\s+)?(?:stop|end|finish|exit|leave|turn\s+off)\s+(?:dictating|dictation(?:\s+mode)?)\W*$|"
                  r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:i'?m\s+done\s+dictating|done\s+dictating)\W*$", re.I)
_SCRATCH = re.compile(r"^\W*(?:scratch\s+that|delete\s+that|undo\s+that|take\s+that\s+back|erase\s+that)\W*$", re.I)
_READBACK = re.compile(r"^\W*(?:read\s+(?:that|it)\s+back|what\s+did\s+i\s+(?:just\s+)?(?:say|dictate)|read\s+(?:that|it)\s+to\s+me)\W*$", re.I)
_NEWLINE = re.compile(r"\b(?:new\s+paragraph|new\s+line|next\s+line)\b", re.I)

# spoken words -> what they are, longest first: ("attach", text) sticks to the word before; ("open", text) has a space before and none after; ("close", text) sticks to the word
# before; ("newline", n); ("dash",). Matched on the lowercase words of the phrase.
_SPOKEN: List[Tuple[Tuple[str, ...], Tuple]] = sorted([
    (("question", "mark"), ("attach", "?", True)), (("exclamation", "mark"), ("attach", "!", True)), (("exclamation", "point"), ("attach", "!", True)),
    (("full", "stop"), ("attach", ".", True)), (("period",), ("attach", ".", True)), (("comma",), ("attach", ",", False)), (("semicolon",), ("attach", ";", False)),
    (("semi-colon",), ("attach", ";", False)), (("colon",), ("attach", ":", False)), (("ellipsis",), ("attach", "...", True)),
    (("dash",), ("dash",)), (("hyphen",), ("dash",)),
    (("open", "bracket"), ("open", "(")), (("open", "parenthesis"), ("open", "(")), (("close", "bracket"), ("close", ")")), (("close", "parenthesis"), ("close", ")")),
    (("open", "quote"), ("open", '"')), (("close", "quote"), ("close", '"')), (("end", "quote"), ("close", '"')), (("unquote",), ("close", '"')), (("quote",), ("quote",)),
    (("new", "paragraph"), ("newline", 2)), (("new", "line"), ("newline", 1)), (("next", "line"), ("newline", 1)),
], key=lambda kv: -len(kv[0]))
MAX_PHRASE = 400
IDLE_END_S = 600.0


def asks_start(text: str) -> bool:
    return bool(START.match((text or "").strip()))


def asks_stop(text: str) -> bool:
    return bool(STOP.match((text or "").strip()))


def format_phrase(text: str, capital: bool) -> Tuple[str, bool]:
    """The spoken phrase as it should be typed, and whether the next word starts a sentence. Marks stick to the word before them, brackets and quotes open with a space and close
    without one, layout words become line breaks, and the first word after a full stop, question mark, exclamation mark or line break gets a capital."""
    words = (text or "").split()
    out = ""
    in_quote = False
    no_space = True                                              # nothing before the first word
    i = 0
    while i < len(words):
        hit = None
        for key, kind in _SPOKEN:
            n = len(key)
            if tuple(w.lower().strip(".,!?") for w in words[i:i + n]) == key:
                hit = (n, kind)
                break
        if hit is None:
            w = words[i]
            if capital:
                w = w[:1].upper() + w[1:]
                capital = False
            out += ("" if no_space else " ") + w
            no_space = False
            i += 1
            continue
        n, kind = hit
        k = kind[0]
        if k == "attach":
            out = out.rstrip(" ") + kind[1]
            capital = capital or bool(kind[2])
            no_space = False
        elif k == "dash":
            out = out.rstrip(" ") + " -"
            no_space = False
        elif k == "open" or (k == "quote" and not in_quote):
            out += ("" if no_space else " ") + (kind[1] if k == "open" else chr(34))
            in_quote = in_quote or k == "quote" or kind[1] == chr(34)
            no_space = True
        elif k in ("close", "quote"):
            out = out.rstrip(" ") + (kind[1] if k == "close" else chr(34))
            in_quote = False
            no_space = False
        elif k == "newline":
            out = out.rstrip(" ") + chr(10) * kind[1]
            capital, no_space = True, True
        i += n
    return out, capital


class Dictation:
    def __init__(self, type_text: Callable[[str], bool], backspace: Callable[[int], bool], clock: Callable[[], float]):
        self.type_text = type_text
        self.backspace = backspace
        self.clock = clock
        self.on = False
        self.capital = True
        self.last_at = 0.0
        self.phrases: List[str] = []                          # what was typed, newest last (for "scratch that" and "read that back")

    def start(self) -> str:
        self.on, self.capital, self.last_at, self.phrases = True, True, self.clock(), []
        return "Dictating. Say \u201cstop dictating\u201d when you're done."

    def stop(self, why: str = "") -> str:
        self.on = False
        return why or "Stopped dictating."

    def expired(self, now: float) -> bool:
        return self.on and now - self.last_at > IDLE_END_S

    def hear(self, text: str, now: float) -> Optional[str]:
        """While dictating: what to say back ("" = nothing, the typing was the answer), or None when not dictating."""
        if not self.on:
            return None
        t = (text or "").strip()
        self.last_at = now
        if _SCRATCH.match(t):
            if not self.phrases:
                return "There's nothing to scratch."
            last = self.phrases.pop()
            self.backspace(len(last))
            self.capital = True if not self.phrases else bool(re.search(r"[.!?]\s*$|\n\s*$", self.phrases[-1]))
            return "Scratched."
        if _READBACK.match(t):
            return ("You said: " + self.phrases[-1].strip()) if self.phrases else "You haven't dictated anything yet."
        out, nxt = format_phrase(t[:MAX_PHRASE], self.capital)
        if not out:
            return ""
        chunk = out + ("" if out.endswith("\n") else " ")
        if not self.type_text(chunk):
            return "I couldn't type that."
        self.phrases.append(chunk)
        self.phrases = self.phrases[-20:]
        self.capital = nxt
        return ""
