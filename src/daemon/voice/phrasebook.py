"""
src/daemon/voice/phrasebook.py

P1 of documentation/plan-2026-11-30-remaining.md: acknowledgements that come to sound like the user, learned, not random.

A situation is the kind of acknowledgement (its opening: "Okay, ", "Opening ", "Closing " ... the same openings phrasing.Fresh rotates). The tone is read from the user's line by the sentence encoder
(calm / hurried / frustrated / playful). The user's NEXT line is the signal: thanks or praise is +1, "no, stop, that's not what I said" is -1 (also read by the encoder). An opening replaces the default
only after 3 or more trials in the same (situation, tone) with a clearly positive mean and a better mean than the default; never when the tone is frustrated; the plain default whenever unsure
(no tone read, no encoder, too few trials). Trials are spread over the alternatives only when the tone is calm or playful. Kept in a JSON file, shown in the Learned pane, forgettable.

    PhraseBook(path, clock).apply(line, now, tone)          the line with its opening chosen
    PhraseBook.feedback(sign, now)                          +1 / -1 from the next user line (0 = nothing to learn)
    PhraseBook.rows() / forget(situation, tone)             for the pane
    tone_seeds() / feedback_seeds()                         what the chooser learns tone and feedback from
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

from .phrasing import _ALTS

MIN_TRIALS = 3
MIN_MEAN = 0.5
NO_LEARNING = ("frustrated", "sarcastic")
EXPLORE_IN = ("calm", "playful")

_OPTIONS: Dict[str, Tuple[str, ...]] = {head: (head,) + alts for head, alts in _ALTS}


def tone_seeds() -> Dict[str, List[str]]:
    return {
        "calm": ["open the browser", "could you set a timer for ten minutes", "what's on my calendar today", "please remind me to stretch at three", "switch to the editor when you can"],
        "hurried": ["quick, open chrome", "hurry up and close that", "I'm late, open the maps now", "I'm running out of time, close it", "we have to go, quickly shut that", "fast, set a five minute timer", "right now please, switch to the terminal", "asap open my notes"],
        "frustrated": ["why is this still not working", "I told you to close it already", "ugh, how many times do I have to say it", "this is so annoying just open the thing", "for god's sake close that window", "stop getting it wrong"],
        "playful": ["alright maestro, open spotify for me", "hey buddy, let's get that timer going", "okay boss man, switch to chrome", "go on then, show me what you've got", "ha, open notepad you legend"],
        "none": [],
    }


def feedback_seeds() -> Dict[str, List[str]]:
    return {
        "praise": ["thanks", "thank you", "perfect", "nice one", "great, that's what I wanted", "good job", "awesome thanks", "that works, cheers", "exactly right", "thanks that was fast", "thanks a lot", "brilliant", "lovely, thank you", "well done", "that's great, cheers", "you're a star", "amazing, thanks"],
        "complaint": ["stop, wrong app", "no, stop", "no that's not what I said", "that's wrong", "not that one", "I didn't ask for that", "stop doing that", "no no no", "that's not it", "undo that"],
        "none": ["what time is it", "open the browser", "set a timer for ten minutes", "tell me a joke", "what's the weather", "remind me to call mom", "play some music", "who is the president of france"],
    }


class PhraseBook:
    def __init__(self, path: Optional[str] = None, clock=None):
        self.path = path
        self.stats: Dict[str, Dict[str, Dict[str, float]]] = {}      # "<head>|<tone>" -> option -> {"n", "sum"}
        self._uses: Dict[str, int] = {}
        self._pending: Optional[Tuple[str, str, float]] = None
        if path and os.path.exists(path):
            try:
                self.stats = json.load(open(path, encoding="utf-8")).get("stats", {})
            except (OSError, ValueError):
                self.stats = {}

    @staticmethod
    def _key(head: str, tone: str) -> str:
        return f"{head}|{tone}"

    def _best(self, key: str, head: str) -> Optional[str]:
        st = self.stats.get(key, {})
        base = st.get(head, {"n": 0, "sum": 0.0})
        base_mean = base["sum"] / base["n"] if base["n"] else 0.0
        best, best_mean = None, MIN_MEAN - 1e-9
        for opt, v in st.items():
            if opt == head or v["n"] < MIN_TRIALS:
                continue
            m = v["sum"] / v["n"]
            if m >= MIN_MEAN and m > base_mean and m > best_mean:
                best, best_mean = opt, m
        return best

    def apply(self, line: str, now: float, tone: Optional[str]) -> str:
        for head, options in _OPTIONS.items():
            if not line.startswith(head):
                continue
            self._pending = None
            if not tone or tone in NO_LEARNING or tone == "none":
                return line
            key = self._key(head, tone)
            choice = self._best(key, head)
            if choice is None and tone in EXPLORE_IN:
                n = self._uses.get(key, 0)
                self._uses[key] = n + 1
                if n % 2 == 1:                                     # every other time, try the next alternative in turn so there is something to learn from
                    choice = options[1 + (n // 2) % (len(options) - 1)]
            choice = choice or head
            self._pending = (key, choice, now)
            return choice + line[len(head):]
        return line

    def feedback(self, sign: int, now: float) -> None:
        p, self._pending = self._pending, None
        if p is None or sign == 0 or now - p[2] > 90.0:
            return
        key, opt, _ = p
        v = self.stats.setdefault(key, {}).setdefault(opt, {"n": 0, "sum": 0.0})
        v["n"] += 1
        v["sum"] += 1.0 if sign > 0 else -1.0
        self.save()

    def rows(self) -> List[Dict[str, Any]]:
        out = []
        for key, st in sorted(self.stats.items()):
            head, tone = key.split("|", 1)
            c = self._best(key, head)
            if c:
                out.append({"situation": head.strip(" ,-"), "tone": tone, "phrase": c.strip(" ,-"), "n": int(st[c]["n"]), "mean": round(st[c]["sum"] / st[c]["n"], 2)})
        return out

    def forget(self, situation: Optional[str] = None, tone: Optional[str] = None) -> int:
        gone = [k for k in self.stats if (situation is None or k.split("|", 1)[0].strip(" ,-") == situation) and (tone is None or k.split("|", 1)[1] == tone)]
        for k in gone:
            self.stats.pop(k, None)
        if gone:
            self.save()
        return len(gone)

    def save(self) -> None:
        if not self.path:
            return
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            tmp = self.path + ".tmp"
            json.dump({"stats": self.stats}, open(tmp, "w", encoding="utf-8"))
            os.replace(tmp, self.path)
        except OSError:
            pass
