"""
src/daemon/companion/play.py

Playing: quick games, and ASH saying when it would like to.

    games    "let's play a game" (or yes to an offer) starts one:
               number    ASH thinks of a number from 1 to 50; higher / lower
               people    a quiz about the user's own people, from what ASH has
                         been told ("Who is Omar to you?"): fun, and a check
                         that ASH remembered right
               words, twenty questions, riddle, trivia   (games.py)
             A game holds the conversation until it ends, "stop" ends it, and
             nothing said during one is taken for anything else.
    wanting  when it has been quiet for a while, the user's mood is good and
             ASH's own curiosity is up, a free moment may hold "I'm a bit
             bored -- want a quick game?" (a free-moment activity, so it
             competes with the others and never comes to someone who is low)
    stories  in the evening, "want a short story before you wrap up?"; a yes
             is handed to the brain to tell, since telling a story is what a
             language model is for

No model is used for the games. Their answers are read by rule.
"""

from __future__ import annotations

import logging
import random
import re
import time
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

from .freemoment import Activity, Candidate

logger = logging.getLogger("ash.daemon.companion.play")

_WHICH = (r"number|guessing|guess the number|people quiz|people|quiz|trivia|word association|words?|"
          r"twenty questions|20 questions|riddles?")
_START = re.compile(r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:let'?s|can we|could we|wanna|want to|i want to)\s+play"
                    r"(?:\s+(?:a|another|some)\s+game|\s+something)?(?:\s+(?:the|a))?(?:\s+(?P<which>" + _WHICH + r"))?"
                    r"(?:\s+game)?\s*[.!?]?\s*$"
                    r"|^\s*(?:play|start)\s+(?:a\s+|the\s+)?(?P<which2>" + _WHICH + r")"
                    r"(?:\s+game)?\s*[.!]?\s*$"
                    r"|^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:please\s+)?play\s+(?:a|another|some)\s+game(?:\s+with\s+me)?\s*[.!]?\s*$"
                    r"|^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:tell|give|ask)\s+me\s+(?:a|another|today'?s)\s+"
                    r"(?P<which3>riddle|trivia(?:\s+question)?)\s*[.!?]?\s*$"
                    # "what's today's trivia", "i want the todays trivia", "give me a riddle", "can i have today's trivia"
                    r"|^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:no|nope|yes|yeah)[,\s]+)?(?:i\s+was\s+saying\s+yes\s+(?:about\s+that\s+)?)?"
                    r"(?:(?:i\s+want|show\s+me|gimme|give\s+me|can\s+i\s+(?:have|get)|let\s+me\s+(?:have|hear))\s+(?:the\s+|today'?s\s+|a\s+|an\s+)*|"
                    r"(?:what'?s|whats|what\s+is)\s+(?:the\s+)?today'?s\s+)(?P<which4>riddle|trivia(?:\s+question)?)\s*[.!?]*\s*$", re.I)
_STOP = re.compile(r"^\s*(?:stop|quit|enough|i'?m done|end (?:the )?game|let'?s stop|i give up|give up)\b", re.I)
_YES = re.compile(r"^\s*(?:yes|yeah|yep|sure|ok(?:ay)?|why not|go on|let'?s|alright|please)\b", re.I)
_NO = re.compile(r"^\s*(?:no|nope|nah|not now|maybe later|later)\b", re.I)
# "Hit me", "bring it on", "let's go": an unmistakable yes to an offer, good for half an hour -- the one that came back
# after twelve minutes ("hit me") went to the model, which asked what it meant.
_GO = re.compile(r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:yeah|yes|okay|ok|alright|sure|well|so)[,\s]+)?(?:hit\s+me(?:\s+(?:with\s+(?:it|one|that)|up))?|"
                 r"hit\s+it|bring\s+it(?:\s+on)?|let'?s\s+(?:go|do\s+it|play)|go\s+for\s+it|fire\s+away|i'?m\s+(?:in|ready)|"
                 r"ready|give\s+it\s+to\s+me|go\s+on|come\s+on\s+then|ask\s+(?:me|away))\b[\s.!,]*(?:ash)?[\s.!?]*$", re.I)
_LIST_GAMES = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:what\s+(?:games|kinds?\s+of\s+games)\s+(?:do\s+you\s+(?:have|know|play)|can\s+(?:we|you|i)\s+play|are\s+there|have\s+you\s+got)|which\s+games(?:\s+(?:do\s+you\s+have|can\s+we\s+play))?|games\s+li(?:ke|ek|k)\s+what|(?:list|tell\s+me)\s+(?:your|the)\s+games|what\s+can\s+we\s+play|what\s+games)\W*$", re.I)
GO_WINDOW_S = 1800.0
# After a game: "that's easy" / "another one" / "too hard" are about the game that just ended, not a new request.
_EASY = re.compile(r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:oh|ha|haha|pfft|psh|lol)[,\s]+)?(?:(?:that'?s|that\s+was|it'?s|it\s+was|too|so)\s+"
                   r"(?:so\s+|way\s+|really\s+|too\s+|pretty\s+)?easy|easy(?:\s+peasy)?|piece\s+of\s+cake|is\s+that\s+all|too\s+easy|"
                   r"(?:i\s+)?knew\s+that|got\s+it\s+easy)\b(?:\s+(?:peasy|one|question|enough))?[\s.!,]*$", re.I)
_HARD = re.compile(r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:that'?s|that\s+was|it'?s|it\s+was|too|so)\s+(?:so\s+|way\s+|really\s+|too\s+|pretty\s+)?"
                   r"(?:hard|tough|difficult|tricky)|too\s+hard|no\s+idea|i\s+(?:don'?t|do\s+not)\s+know)[\s.!,]*$", re.I)
_MORE = re.compile(r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:yes|yeah|okay|ok)[,\s]+)?(?:another(?:\s+one)?|next(?:\s+(?:one|question))?|one\s+more|"
                   r"again|more|ask\s+me\s+another(?:\s+one)?|give\s+me\s+(?:another|more))(?:\s+(?:please|pls))?\s*[.!?]*\s*$", re.I)
AFTER_S = 120.0

# What a Chooser (chooser.py) learns "is this a request to play something?" from. "whats todays trivia" was not matched by any pattern and went
# to the model, which said it had no access; the patterns list wordings, this reads meaning (and the patterns teach it what they catch).
SEEDS = {
    "trivia": ["today's trivia", "whats todays trivia", "give me the daily trivia", "i want the trivia question", "ask me today's trivia",
               "trivia time", "quiz me", "test me with a trivia question", "can i have a trivia question", "got any trivia for me",
               "i want to do the trivia", "let's do the trivia"],
    "riddle": ["give me a riddle", "tell me a riddle", "i want a riddle", "got a riddle for me", "riddle me this", "ask me a riddle",
               "let's do a riddle", "hit me with a riddle"],
    "game": ["let's play a game", "wanna play something", "i'm bored, let's play", "play a game with me", "can we play a game", "start a game",
             "i want to play a game", "let's play something fun", "got any games"],
    "none": ["play some music", "play some jazz", "play the next song", "play my playlist", "play despacito", "pause the music", "i want to play football later",
             "what is a riddle", "what is trivia", "who invented trivia", "tell me a joke", "what time is it", "open spotify", "who is ada lovelace",
             "thanks", "yes", "no", "what is the weather", "remind me to call mom", "play it again", "i played chess yesterday", "what's the answer",
             "tell me a story", "how are you", "what should we do tonight", "set a timer", "i'm bored", "turn the music up", "play the video",
             "what game was that", "who won the game last night", "the game starts at eight", "remind me about the trivia night on friday",
             "when is the trivia night", "i went to a trivia night last week", "the quiz is tomorrow", "remind me about the game on friday",
             "there is a trivia night at the pub", "i have an exam quiz on monday"],
}
_NUM = re.compile(r"\b(\d{1,3})\b")
_WORDNUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
            "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40,
            "fifty": 50, "twenty five": 25}


from .games import DailyTrivia, Game, IdleRiddle, Riddle, Trivia, TwentyQuestions, WordAssociation, daily_index  # noqa: E402,F401


class NumberGame(Game):
    name = "number"

    def __init__(self, rng: random.Random, top: int = 50):
        self.top = top
        self.secret = rng.randint(1, top)
        self.tries = 0

    def start(self) -> str:
        return f"Okay -- I'm thinking of a number from 1 to {self.top}. Guess!"

    def hear(self, text: str) -> Tuple[str, bool]:
        t = text.lower()
        m = _NUM.search(t)
        n = int(m.group(1)) if m else next((v for k, v in sorted(_WORDNUM.items(), key=lambda kv: -len(kv[0]))
                                            if re.search(r"\b" + k + r"\b", t)), None)
        if n is None:
            return f"Give me a number from 1 to {self.top}.", False
        self.tries += 1
        if n == self.secret:
            return (f"Yes! {n} -- you got it in {self.tries} {'try' if self.tries == 1 else 'tries'}. "
                    f"Another one?" if self.tries > 1 else f"Yes! {n}, first try. Show-off."), True
        if not 1 <= n <= self.top:
            return f"It's between 1 and {self.top}.", False
        return ("Higher." if n < self.secret else "Lower."), False


class PeopleQuiz(Game):
    """ASH asks about the people it has been told of, and checks its memory."""
    name = "people"

    def __init__(self, rng: random.Random, people: List[Tuple[str, str]], rounds: int = 3):
        self.qs = rng.sample(people, min(rounds, len(people)))
        self.i = 0
        self.right = 0

    @staticmethod
    def possible(people: List[Tuple[str, str]]) -> bool:
        return len(people) >= 2

    def _ask(self) -> str:
        return f"Who is {self.qs[self.i][0]} to you?"

    def start(self) -> str:
        return ("Let's see how well I remember your people. " + self._ask())

    def hear(self, text: str) -> Tuple[str, bool]:
        name, rel = self.qs[self.i]
        t = text.lower()
        rels = {rel, rel + "s"} | ({"mom", "mum", "mother"} if rel == "mother" else set()) \
            | ({"dad", "father"} if rel == "father" else set()) | ({"coworker", "colleague"} if rel == "colleague" else set())
        if any(re.search(r"\b" + re.escape(r) + r"\b", t) for r in rels):
            self.right += 1
            say = f"That's what I have too -- {name} is your {rel}."
        else:
            say = f"Hm, I have {name} down as your {rel}. Tell me if that's wrong."
        self.i += 1
        if self.i >= len(self.qs):
            return f"{say} That's the quiz: we agreed on {self.right} of {len(self.qs)}.", True
        return f"{say} Next: {self._ask()}", False


class Play:
    def __init__(self, knowledge=None, clock: Callable[[], float] = time.time, seed: Optional[int] = None,
                 enabled: bool = True):
        self.kb = knowledge
        self.clock = clock
        self.rng = random.Random(seed)
        self.enabled = enabled
        self.game: Optional[Game] = None
        self.offered: Optional[Tuple[str, float]] = None    # ("game"|"story", when)
        # When ASH last said anything (the runtime sets it). With it, a plain "yes" is taken for as long as nobody has said
        # anything since the offer: a yes 23 minutes after "Want today's trivia question?" had gone to the model, which
        # guessed it was about a 3D printer.
        self.ash_last: Optional[Callable[[], float]] = None
        self.chooser = None                      # a Chooser: a request to play, by meaning (set by the runtime)
        self.last: Optional[Tuple[str, float]] = None       # (name of the game that just ended, when)
        self.stats = {"games": 0, "finished": 0, "stories": 0}

    def _people(self) -> List[Tuple[str, str]]:
        if self.kb is None:
            return []
        try:
            return [(p.get("name", ""), p["relation"]) for p in self.kb.people.values()
                    if p.get("relation") and p.get("name")]
        except Exception:
            return []

    def _new_game(self, which: str = "", now: Optional[float] = None) -> Game:
        people = self._people()
        w = re.sub(r"\s+", " ", (which or "").lower()).strip()
        if w in ("people", "people quiz", "quiz") and PeopleQuiz.possible(people):
            return PeopleQuiz(self.rng, people)
        if w in ("word association", "words", "word"):
            return WordAssociation(self.rng)
        if w in ("twenty questions", "20 questions"):
            return TwentyQuestions(self.rng)
        if w in ("riddle", "riddles"):
            return Riddle(self.rng)
        if w in ("trivia", "trivia question"):
            return Trivia(self.rng)
        if w == "daily trivia":
            return Trivia(self.rng, which=daily_index(datetime.fromtimestamp(self.clock() if now is None else now).date()))
        if w in ("number", "guessing", "guess the number"):
            return NumberGame(self.rng)
        if not w:
            # Any game: the people quiz half the time when it can be played.
            if PeopleQuiz.possible(people) and self.rng.random() < 0.5:
                return PeopleQuiz(self.rng, people)
            return self.rng.choice((NumberGame, WordAssociation, TwentyQuestions))(self.rng)
        return NumberGame(self.rng)

    def start(self, which: str = "", now: Optional[float] = None) -> str:
        self.game = self._new_game(which, now)
        self.stats["games"] += 1
        return self.game.start()

    @property
    def playing(self) -> bool:
        return self.game is not None

    def hear(self, text: str, now: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """{"say": ...} for a game line, {"story": True} when a story was
        accepted (the caller hands it to the brain), or None."""
        if not self.enabled:
            return None
        now = self.clock() if now is None else now
        t = (text or "").strip()
        if not t:
            return None
        if self.game is None and _LIST_GAMES.match(t):
            # 3 Dec 12:15 "games liek what", and "what games do you have": the games there are, by rule (it went to the model, or was read as a cut-off line)
            people = PeopleQuiz.possible(self._people())
            return {"say": "I can play guess the number, word association, twenty questions, a riddle, or trivia" + (", or a quiz about your people" if people else "")
                    + ". Say \u201clet's play twenty questions\u201d -- or just \u201clet's play\u201d and I'll pick."}
        if self.game is not None:
            if _STOP.match(t):
                self.game = None
                return {"say": "Okay, game over. That was fun."}
            say, over = self.game.hear(t)
            if over:
                name = self.game.name
                self.game = None
                self.stats["finished"] += 1
                self.last = (name, now)
                if name in ("trivia", "riddle") and not say.endswith("Another one?"):
                    say += " Another one?"
                if say.endswith("Another one?"):
                    self.offer("again:" + name if name in ("trivia", "riddle") else "game", now)
            return {"say": say}
        off = self.offered
        if off is not None:
            age = now - off[1]
            go = bool(_GO.match(t))
            alone = False
            if self.ash_last is not None and _YES.match(t):
                try:
                    alone = self.ash_last() <= off[1] + 5.0         # ASH has said nothing since the offer
                except Exception:
                    alone = False
            if age <= 120.0 or (age <= GO_WINDOW_S and (go or alone)):
                self.offered = None
                if _YES.match(t) or go:
                    if off[0] == "story":
                        self.stats["stories"] += 1
                        return {"story": True}
                    which = ({"trivia": "daily trivia", "riddle": "riddle"}.get(off[0], "") if not off[0].startswith("again:")
                             else off[0][6:])
                    return {"say": self.start(which, now)}
                if _NO.match(t):
                    self.last = None
                    return {"say": "Okay, another time."}
        last = self.last
        if last is not None and now - last[1] <= AFTER_S and last[0] in ("trivia", "riddle"):
            again = last[0]
            if _EASY.match(t):
                self.last = None
                return {"say": "Easy, was it? Let's see how you do with this one. " + self.start(again, now)}
            if _MORE.match(t):
                self.last, self.offered = None, None
                return {"say": self.start(again, now)}
            if _HARD.match(t):
                self.last = None
                self.offer("again:" + again, now)
                return {"say": "Fair -- that was a tough one. Want another?"}
            self.last = None                  # something else was said: the game is over, "next" no longer means it
        m = _START.match(t)
        if m:
            which = m.group("which") or m.group("which2") or m.group("which3") or m.group("which4") or ""
            if which.lower() in ("trivia", "trivia question") and re.search(r"today", t, re.I):
                which = "daily trivia"                               # "today's trivia" is the day's question, the same all day
            if self.chooser is not None:
                low = which.lower()
                self.chooser.learn(t, "trivia" if "trivia" in low else "riddle" if "riddle" in low else "game")   # what the rule caught teaches it
            return {"say": self.start(which, now)}
        if self.chooser is not None and len(t.split()) <= 12:
            v = self.chooser.classify(t)                             # worded unlike the patterns: by meaning
            if v.label == "trivia":
                return {"say": self.start("daily trivia" if re.search(r"today|daily", t, re.I) else "trivia", now)}
            if v.label == "riddle":
                return {"say": self.start("riddle", now)}
            if v.label == "game":
                return {"say": self.start("", now)}
        return None

    def offer(self, kind: str, now: float):
        self.offered = (kind, now)

    def status(self) -> Dict[str, Any]:
        return {"enabled": self.enabled, "playing": self.game.name if self.game else "", **self.stats}


class Bored(Activity):
    """ASH's own want: a quick game, when things are quiet and going well."""
    name = "bored"
    weight = 0.7
    cooldown_s = 4 * 3600.0

    def __init__(self, play: Play, curiosity: Callable[[], float] = lambda: 0.5):
        self.play = play
        self.curiosity = curiosity

    def propose(self, env, now):
        if not self.play.enabled or self.play.playing:
            return None
        if env.mood is None or env.mood < 0.3:
            return None                                  # only when things are clearly going well
        try:
            c = float(self.curiosity())
        except Exception:
            c = 0.5
        if c < 0.55:
            return None
        return Candidate(self.name, "I'm a bit bored. Want a quick game?", 0.35 + 0.3 * (c - 0.55))

    def spoken(self, now):
        self.play.offer("game", now)


class Story(Activity):
    """An evening offer of a short story; a yes is told by the brain."""
    name = "story"
    weight = 0.6
    cooldown_s = 20 * 3600.0

    def __init__(self, play: Play, clock: Callable[[], float] = time.time, book=None):
        self.play = play
        self.clock = clock
        self.book = book                 # storybook.py: "the next part of last night's story"

    def propose(self, env, now):
        if not self.play.enabled or self.play.playing:
            return None
        if env.mood is not None and env.mood < 0.0:
            return None
        if not 19 <= datetime.fromtimestamp(now).hour < 23:
            return None
        text = (self.book.offer_text(now) if self.book is not None
                else "Want a short story before you wrap up for the night?")
        return Candidate(self.name, text, 0.35 if self.book is not None and self.book.ongoing(now) else 0.3)

    def spoken(self, now):
        self.play.offer("story", now)


# Any ordinary yes (ye, yea, okay, do it, please...) answers a question, not only the words listed above (yesno.py).
from ..nlu import yesno as _yesno  # noqa: E402
_YES = _yesno.yes_or(_YES)
_NO = _yesno.no_or(_NO)
