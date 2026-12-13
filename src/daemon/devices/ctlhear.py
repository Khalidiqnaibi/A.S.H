"""
src/daemon/devices/ctlhear.py

The control verbs, keys and page words by SOUND -- so a command the microphone got wrong still reaches the rule that was meant (ideas 2026-12-01b item 32).

30 Nov - 1 Dec, said to ASH and answered by the language model because the words were not words: "Obend CMD" (open cmd), "Brush up" (press up), "Boss song" (pause song), "Click, lift, arrow" (click left
arrow), "Unbose my video" (unpause), "Refresh the beige / the base" (the page), "Click on you" (click YouTube), "switch to cloud" (Claude), "Hot Murray" (hold on).

`repair(line)` looks only at the slots where a command has a known word -- the verb at the start, the key after press/click, the noun after refresh/close, the name after switch to/open/click on -- and offers
the words that sound like what was heard (phonetic.candidates). One candidate in a slot: it is the repair. Two that tie: the caller asks "did you mean ...?". The repaired line is only a PROPOSAL: the
caller runs it through the ordinary rules, and when none of them takes it the line goes on as it was, so an ordinary sentence ("brush your teeth") is never turned into a key press.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, List, Optional

from ..nlu import phonetic

VERBS = ["open", "press", "pause", "unpause", "resume", "play", "click", "refresh", "reload", "scroll", "switch", "close", "hit", "stop", "mute", "unmute"]
KEYS = ["space", "enter", "escape", "tab", "backspace", "delete", "up", "down", "left", "right", "home", "end"]
NOUNS = ["page", "tab", "video", "music", "song", "screen", "window"]
NAMES = ["youtube", "claude", "chrome", "opera", "spotify", "discord", "notepad", "netflix", "gemini", "chatgpt", "firefox", "edge", "word", "excel", "cmd"]
# Words the ear turns into something else that no skeleton gets right (a word each).
ALIAS = {"obend": "open", "obin": "open", "hobin": "open", "base": "page", "bage": "page", "pace": "page", "you": "youtube", "yutube": "youtube", "claud": "claude", "clod": "claude"}
_FILLER = {"ok", "okay", "ash", "please", "so", "now", "just", "can", "you", "could", "hey"}
_SKIP = {"the", "on", "to", "my", "this", "that", "a", "arrow", "key"}
_KEY_VERBS = {"press", "click", "hit", "tap"}


@dataclass
class Fix:
    phrase: str
    alts: List[str] = field(default_factory=list)           # other phrases that tie with it
    why: str = ""


def _words(text: str) -> List[str]:
    return re.findall(r"[a-z']+", (text or "").lower())


def _slot(word: str, vocab: List[str]) -> List[str]:
    if word in vocab:
        return []
    if word in ALIAS and ALIAS[word] in vocab:
        return [ALIAS[word]]
    return phonetic.candidates(word, vocab)


def repair(text: str) -> Optional[Fix]:
    """The line with its mis-heard command words put right, or None when nothing in a command slot sounds like a known word."""
    ws = _words(text)
    if not ws or len(ws) > 7:
        return None
    if re.match(r"^\W*hot\s+murray\W*$", text or "", re.I):
        return Fix("hold on", [], "hot murray = hold on")
    i = 0
    while i < len(ws) - 1 and ws[i] in _FILLER:
        i += 1
    options: List[List[str]] = [[w] for w in ws]
    changed = False
    vc = _slot(ws[i], VERBS)
    if ws[i] in ALIAS and ALIAS[ws[i]] not in VERBS:
        vc = []
    if vc:
        options[i], changed = vc, True
    verb_now = options[i][0]
    if verb_now not in VERBS:
        return None
    for j in range(i + 1, len(ws)):
        w = ws[j]
        if w in _SKIP:
            continue
        if verb_now in _KEY_VERBS:
            after_on = j > 0 and ws[j - 1] == "on"
            cands = _slot(w, NAMES) if after_on else _slot(w, KEYS + NAMES)
        elif verb_now in ("switch", "open"):
            cands = _slot(w, NAMES)
        else:
            cands = _slot(w, NOUNS)
        if cands:
            options[j], changed = cands, True
    if not changed:
        return None
    if verb_now in _KEY_VERBS and not any(o[0] in KEYS or o[0] in NAMES for o in options[i + 1:]):
        return None                                          # "brush your teeth" is not "press your teeth": a press/click needs a key or a name that is really one
    phrases: List[str] = [""]
    for opt in options:
        phrases = [(p + " " + o).strip() for p in phrases for o in opt][:6]
    return Fix(phrases[0], phrases[1:], "by sound")
