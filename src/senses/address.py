"""
src/senses/address.py

"Was that meant for me?"

The old answer was a wake word: a transcript counted as addressed only if it
contained the name, or opened with one of four polite forms. That is cheap and
it is wrong in the way that matters most -- nobody says the name twice in a
row, and almost nobody says it at all. "what's your status", "how are you",
"are you there", "what time is it", and every follow-up in an ongoing
conversation all scored zero and fell through to the volunteering path, where
a 0.55-salience event has to clear a 0.62 bar it cannot reach. The result:
heard, remembered, never answered. Being spoken to and ignored is the single
worst failure an assistant has, and the wake word was causing it constantly.

So this is evidence, not a keyword. Each signal below contributes to a
confidence in 0..1:

    name in vocative position     decisive on its own
    second person ("your", "you") the user is talking TO someone
    a question                    questions want answers
    an imperative verb            "open", "remind me", "turn it down"
    a polite request opener       "can you", "please"
    the conversation is open      ASH spoke seconds ago; this is the reply

and some of it subtracts:

    another addressee named          "hey Sam," is not for ASH
    the name used as a noun          "ash tray", "volcanic ash", "ashes"
    the name in a referential frame  "I told ash about it" (about, not to)

Two thresholds, not one
-----------------------
ADDRESSED (>= 0.60) behaves exactly as the wake word used to: an
unconditional override, answered regardless of drives, budget or refractory
period.

LIKELY (>= 0.32) is the band the wake word had no way to express -- probably
for ASH, not certainly. These do not override the attention gate; they enter
it with the politeness timer and the unsolicited budget waived and a score
floor set by the confidence, so a bare "what time is it" gets answered in a
quiet room and stays quiet in the middle of a busy one. See
src/daemon/companion/attention.py, route 1b.

State
-----
`conversation` is a module-level singleton because the two existing callers
(MicrophoneSensor.is_addressed and the daemon's `simulate mic`) are both
static, and because there is only ever one conversation: the turn-taking
clock belongs to the room, not to a sensor instance. The daemon pokes it from
src/daemon/ambient.py when ASH speaks or the user takes a turn.
"""

from __future__ import annotations

import math
import re
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional

__all__ = ["AddressVerdict", "Conversation", "conversation", "score", "is_addressed",
           "ADDRESSED_AT", "LIKELY_AT"]

ADDRESSED_AT = 0.60
LIKELY_AT = 0.32

# How long after ASH speaks the next utterance is read as a reply to it.
FOLLOW_UP_S = 45.0

# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------

# The name, including the initialism the user actually writes it as.
_NAME = r"(?:ash|a\.\s?s\.\s?h\.?)"

# Vocative: the name opening the sentence, closing it, or set off by commas.
# This is the "hey ash", "ash, stop", "what time is it, ash" shape.
_VOCATIVE = re.compile(
    r"^\s*(?:hey|hi|hello|ok|okay|yo|um|uh)?[\s,]*" + _NAME + r"\b[\s,.!?:;-]"
    r"|[\s,]" + _NAME + r"\s*[?.!]*\s*$",
    re.I,
)
_NAME_ANYWHERE = re.compile(r"\b" + _NAME + r"\b", re.I)

# The name as an ordinary noun. Vetoes the name signal entirely.
_NAME_AS_NOUN = re.compile(
    r"\bash(?:tray|trays|es|en|y)\b"
    r"|\bash\s+(?:tray|trays|wednesday|cloud|clouds|fall|heap|pile|blond|blonde|tree|wood)\b"
    r"|\b(?:volcanic|cigarette|cigar|wood|coal|fire|burnt|burned|mountain|the)\s+ash\b",
    re.I,
)
# The name as a thing talked ABOUT rather than talked TO.
_NAME_REFERENTIAL = re.compile(
    r"\b(?:about|with|told|telling|tells|and|than|like)\s+" + _NAME + r"\b"
    r"|\b" + _NAME + r"\s+(?:is|was|isn't|wasn't|does|did|said|says|thinks|keeps|"
    r"never|always)\b",
    re.I,
)

# Someone else is being spoken to by name.
_OTHER_ADDRESSEE = re.compile(
    r"^\s*(?:hey|hi|hello|yo|yeah)\s+(?!" + _NAME + r"\b)([a-z]+)\b\s*[,!]", re.I
)

_SECOND_PERSON = re.compile(
    r"\b(?:you|your|yours|yourself|you're|youre|you've|youve|you'll|youll|u)\b", re.I
)
_QUESTION = re.compile(
    r"\?\s*$"
    r"|^\s*(?:so|and|but|ok|okay|hey)?[\s,]*"
    r"(?:what|what's|whats|who|who's|whose|when|when's|where|where's|why|how|how's|hows|"
    r"which|is|are|am|was|were|do|does|did|can|could|would|will|won't|should|shall|have|"
    r"has|had|may|might|any|anything)\b",
    re.I,
)
_COMMAND = re.compile(
    r"^\s*(?:please\s+|just\s+|go\s+ahead\s+and\s+)*"
    r"(?:open|close|shut|start|stop|pause|resume|play|skip|mute|unmute|turn|set|setup|"
    r"remind|tell|show|give|find|search|look|read|write|send|call|text|email|add|remove|"
    r"delete|create|make|run|check|list|note|save|load|translate|calculate|convert|"
    r"summarize|summarise|repeat|say|speak|wake|sleep|lock|take|put|schedule|cancel|"
    r"snooze|remember|forget|explain|describe|compare|draw|fix|help)\b",
    re.I,
)
_POLITE_OPENER = re.compile(
    r"^\s*(?:hey\s+)?(?:can|could|would|will|do)\s+(?:you|u)\b"
    r"|^\s*(?:please|pls)\b"
    r"|^\s*i\s+(?:need|want|would\s+like)\s+(?:you\s+to|to\s+know)\b",
    re.I,
)

# Short turns that only make sense as a reply to something just said. Written
# as one-or-more tokens so "no thanks" and "ok cool" land here too.
_REPLY_TOKEN = (
    r"(?:yes|yeah|yep|yup|no|nope|nah|ok|okay|sure|right|exactly|correct|wrong|"
    r"thanks|thank\s+you|cheers|nice|cool|great|perfect|good|bad|stop|wait|hold\s+on|"
    r"go\s+on|carry\s+on|continue|again|louder|slower|never\s*mind|nevermind|forget\s+it|"
    r"please|then|the\s+(?:first|second|third|last)\s+one|that\s+one|both|neither|either)"
)
_REPLY_TOKENS = re.compile(
    r"^\s*" + _REPLY_TOKEN + r"\b(?:[\s,.!]+" + _REPLY_TOKEN + r"\b)*[\s.!,?]*$", re.I
)

# An imperative aimed at the speaker's own business -- "remind me", "show me
# my calendar". Nobody says this to the room.
_FIRST_PERSON_OBJECT = re.compile(r"\b(?:me|my|mine|us|our)\b", re.I)

# Backchannel: the noises a listener makes to show they are listening. They
# are a response TO speech, not a request, and the right reply is almost
# always none. "Mm-hmm" arriving a second after ASH spoke scored 0.34 --
# "mid-conversation" -- which cleared the 0.32 bar and got a full model
# answer: a recital of every window the user had switched between, to a
# sound. Unless ASH just asked something, these are not addressed to it.
_BACKCHANNEL = re.compile(
    r"^\s*(?:m+[\s-]*h?m+|uh[\s-]*huh|uh[\s-]*uh|hm+|huh|ah+|oh+|ok(?:ay)?|"
    r"yeah|yep|yup|yes|right|sure|cool|nice|alright|i\s+see|got\s+it|gotcha|"
    r"true|exactly|indeed)[\s.!,?]*$", re.I)

# Remarks about how the listener is doing, said to the listener: "you are working really fast", "you're wrong",
# "you need a few improvements". With "you" as the subject and no other addressee this is feedback to ASH -- the
# only thing in the room it can be said to -- and it scored 0.25, under the bar, so it was never answered.
_CORRECTING = re.compile(r"^\W*(?:no+[,.\s]+|nope[,.\s]+|hey[,.\s]+|but[,.\s]+|well[,.\s]+)?(?:i\s+(?:did\s+|already\s+|have\s+)?(?:told|tell)\s+you\b.{0,80}|i\s+(?:did\s+|already\s+)?(?:said|mentioned)\s+(?:it|that|something)\b.{0,80}|(?:that|this|it)(?:'?s|\s+is)\s+(?:not|never)\s+(?:correct|right|true|accurate|it)|(?:that|this|it)(?:'?s|\s+is)\s+(?:wrong|incorrect|false|not\s+what\s+i\s+(?:said|asked|meant))|(?:that|this)\s+isn'?t\s+(?:correct|right|true)|you(?:'?re|\s+are)\s+(?:wrong|mistaken)|(?:that|this)\s+was\s+(?:wrong|incorrect|not\s+correct))\W*$", re.I)

_FEEDBACK = re.compile(
    r"^\s*(?:(?:so|but|and|well|oh|hey|wow|damn|hmm+|ok(?:ay)?|honestly|actually|man)[,\s]+)*"
    r"(?:oh\s+my\s+(?:god|gosh)[,\s]+)?"
    r"you(?:'re|\s+are|\s+were|\s+need\s+to|\s+should|\s+keep|\s+did|\s+didn'?t|\s+don'?t|\s+never|\s+always|\s+sound|"
    r"\s+seem|\s+just|\s+really|\s+actually|\s+still|\s+better|\s+can'?t|\s+cannot)\b", re.I)

# ...also after a first clause: "So fix that, but otherwise you are working well actually."
_FEEDBACK_MID = re.compile(r"[,;]\s*(?:but|and|though|although)?\s*(?:otherwise\s+|honestly\s+|actually\s+)?you(?:'re|\s+are|\s+were)\b", re.I)

# Plain narration about oneself, with nobody else in it.
_FIRST_PERSON_ONLY = re.compile(r"^\s*(?:i|i'm|im|i've|ive|my|we|we're)\b", re.I)

# Said to someone else in the room. "Can you pass me that cable" is a polite request (+0.55) with "you" (+0.25),
# a question (+0.35) and the pair bonus (+0.15): 1.3, certain, for a sentence about a cable. Stacked weak cues
# are not evidence of ASH when the sentence itself says who it is for.
_OTHER_PEOPLE = re.compile(
    r"\byou\s+(?:guys|all|two|both|lot|folks)\b|\by'?all\b|\b(?:guys|everyone|everybody|folks|kids|children)\b"
    r"|,\s*(?:mom|mum|mama|dad|papa|honey|babe|baby|sweetie|bro|dude|buddy|sir|boss)\s*[?!.]*\s*$"
    r"|^\s*(?:tell|ask)\s+(?:him|her|them|everyone|everybody)\b", re.I)
# A favour that needs hands, or a question about the other person's day. (Not "can you hear me" / "can you see":
# those are very likely a check on ASH's own microphone and camera.)
_HUMAN_ERRAND = re.compile(
    r"^\s*(?:hey\s+)?(?:can|could|would|will|do)\s+(?:you|u)\s+(?:please\s+)?(?:pass|hand|bring|grab|fetch|carry|pour|hold|"
    r"move|come|wait|eat|sleep|wanna|mind|know\s+(?:him|her|them|where|who))\b"
    r"|^\s*(?:did|do|are|were)\s+(?:you|u)\s+(?:see|hear|watch|eat|sleep|coming|going|want|wanna|like|get|catch|finish|"
    r"go|have\s+(?:a|any|fun|dinner|lunch))\b", re.I)
# Kitchen and laundry appliances ASH has no hold of. Only a cue when no handler recognises the sentence:
# "set the timer on the oven for me" is for a person, "remind me in an hour to check the oven" is for ASH.
_OTHER_DEVICE = re.compile(r"\b(?:oven|stove|microwave|kettle|washer|washing\s+machine|dryer|dishwasher|toaster|fridge)\b", re.I)
CAP_OTHERS = 0.30        # just under "probably for ASH": heard, not acted on
OTHERS_S = 120.0         # how long after a line to someone else by name the next ones are taken to be for them too

# Hooks that let the daemon say "that is a command one of my handlers understands" (daemon/nlu/grammar.py). Returns
# 0..1; it lifts the confidence to at least that, never above it, so a recognised command is "probably" for ASH.
_GRAMMARS: List = []


def register_grammar(fn) -> None:
    """Add (or replace the daemon's) command-grammar hook. `fn(text) -> float`."""
    _GRAMMARS.clear()
    if fn is not None:
        _GRAMMARS.append(fn)


def _grammar(text: str) -> float:
    best = 0.0
    for fn in _GRAMMARS:
        try:
            best = max(best, float(fn(text) or 0.0))
        except Exception:
            continue
    return best


@dataclass
class AddressVerdict:
    """What the evidence came to, and what it was."""

    confidence: float = 0.0
    reasons: List[str] = field(default_factory=list)

    @property
    def addressed(self) -> bool:
        return self.confidence >= ADDRESSED_AT

    @property
    def likely(self) -> bool:
        return LIKELY_AT <= self.confidence < ADDRESSED_AT

    def __bool__(self) -> bool:
        return self.addressed

    def as_dict(self) -> dict:
        return {
            "addressed": self.addressed,
            "likely": self.likely,
            "confidence": round(self.confidence, 3),
            "reasons": list(self.reasons),
        }


class Conversation:
    """The turn-taking clock: when either side last spoke.

    This is the whole of the continuity story. A human does not re-say your
    name every sentence; for a window after ASH speaks, what it hears is
    assumed to be the other half of the exchange unless the words argue
    otherwise.
    """

    def __init__(self, window_s: float = FOLLOW_UP_S):
        self.window_s = float(window_s)
        self._lock = threading.Lock()
        self._ash_spoke: float = 0.0
        self._user_turn: float = 0.0
        self._asked: bool = False
        self._other_at: float = 0.0            # when the speaker last said something to another person by name

    def note_other(self, ts: Optional[float] = None) -> None:
        """A line was said to somebody else in the room ("Linda, look at this")."""
        with self._lock:
            self._other_at = ts or time.time()

    def clear_other(self) -> None:
        """ASH was called by name: the speaker has turned back to it."""
        with self._lock:
            self._other_at = 0.0

    def with_someone(self, now: Optional[float] = None, window: float = OTHERS_S) -> bool:
        """The speaker was talking to another person a moment ago, and has not said ASH's name since."""
        now = now or time.time()
        with self._lock:
            return bool(self._other_at) and 0.0 <= now - self._other_at <= window

    def note_ash_spoke(self, ts: Optional[float] = None, asked: bool = False) -> None:
        """`asked` is whether what ASH said invites an answer -- a question,
        or an offer. It is what separates "yeah" meaning yes from "yeah"
        meaning go on."""
        with self._lock:
            self._ash_spoke = ts or time.time()
            self._asked = bool(asked)

    def last_ash_spoke(self) -> float:
        """When ASH last said anything (0.0 if it has not)."""
        with self._lock:
            return self._ash_spoke

    def expects_reply(self, now: Optional[float] = None) -> bool:
        """ASH asked something and the exchange is still open."""
        with self._lock:
            asked = self._asked
        return asked and self.openness(now) > 0.02

    def note_user_turn(self, ts: Optional[float] = None) -> None:
        """The user addressed ASH. Holds the window open for their next
        sentence even before ASH has managed to answer."""
        with self._lock:
            self._user_turn = ts or time.time()

    def close(self) -> None:
        """The exchange is over (muted, paused, or told to stop)."""
        with self._lock:
            self._ash_spoke = self._user_turn = self._other_at = 0.0
            self._asked = False

    def openness(self, now: Optional[float] = None) -> float:
        """0..1: how live the exchange is right now. Decays smoothly -- a hard
        window makes ASH deaf one second and credulous the next."""
        now = now or time.time()
        with self._lock:
            last = max(self._ash_spoke, self._user_turn)
        if not last or now < last:
            return 0.0
        elapsed = now - last
        if elapsed > self.window_s * 2:
            return 0.0
        return math.exp(-elapsed / max(1.0, self.window_s / 2.0))


conversation = Conversation()


# First names of the people ASH knows (set by the runtime from what it was told: Linda, Afif ...). Said to one of them -- "Linda, where did
# I go now? Linda?" -- is not said to ASH, though it is a question and has "I" in it: it was answered "Linda Iqnaibi is your sister."
KNOWN_OTHERS: set = set()


def spoken_to_someone_else(raw: str) -> Optional[str]:
    """The known person the line is said to ("Linda, ..." / "... Linda?" / "hey Omar, ..."), if ASH's own name is not in it."""
    if not KNOWN_OTHERS or _NAME_ANYWHERE.search(raw):
        return None
    m = re.match(r"^\s*(?:(?:hey|hi|hello|oh|yo|ok(?:ay)?)[,\s]+)?([A-Za-z]{2,20})\s*[,?!.]", raw)
    if m and m.group(1).lower() in KNOWN_OTHERS:
        return m.group(1)
    m = re.search(r"[,?!.]\s*([A-Za-z]{2,20})\s*[?!.]*\s*$", raw)
    if m and m.group(1).lower() in KNOWN_OTHERS:
        return m.group(1)
    return None


# ---------------------------------------------------------------------------
_NARRATION_RX = re.compile(r"^\W*(?:he|she|they|[a-z]+)\s+(?:is|was|are|were|has|had|will|would|said|says|just|got|went|comes?|coming|came)\b", re.I)


def score(text: str, now: Optional[float] = None,
          convo: Optional[Conversation] = None) -> AddressVerdict:
    """Weigh the evidence that `text` was said to ASH."""
    raw = (text or "").strip()
    if not raw:
        return AddressVerdict(0.0, ["empty"])

    convo = conversation if convo is None else convo
    reasons: List[str] = []
    conf = 0.0

    other = spoken_to_someone_else(raw)
    if other:
        convo.note_other(now)
        return AddressVerdict(0.0, [f"said to {other}"])

    second = bool(_SECOND_PERSON.search(raw))
    question = bool(_QUESTION.search(raw))
    command = bool(_COMMAND.search(raw))
    polite = bool(_POLITE_OPENER.search(raw))
    vocative = bool(_VOCATIVE.search(raw))
    if vocative and _NAME_REFERENTIAL.search(raw) and not (second or command or question):
        # "I told Linda about ash." (the name closes the sentence) and "Ash is slow today." (it opens it) have the vocative's shape and
        # are about ASH, not to it: they scored 0.95 'named' because the vocative was checked first and the veto only ran after.
        vocative = False
    if vocative:
        convo.clear_other()
    open_now = convo.openness(now)

    # ---- a noise made to show someone is listening -----------------------
    if _BACKCHANNEL.match(raw) and not vocative:
        if convo.expects_reply(now):
            conf = 0.45 + 0.20 * open_now
            return AddressVerdict(min(1.0, conf), ["answering what was just asked"])
        return AddressVerdict(0.0, ["just acknowledging"])

    # ---- the name ------------------------------------------------------
    if _NAME_ANYWHERE.search(raw) and not _NAME_AS_NOUN.search(raw):
        if vocative:
            conf += 0.95
            reasons.append("named")
        elif _NAME_REFERENTIAL.search(raw) and not (second or command):
            # "I told ash about it" -- said to someone else, about ASH.
            reasons.append("name used in the third person")
        else:
            conf += 0.45
            reasons.append("name mentioned")

    # ---- who is being spoken to ----------------------------------------
    if polite:
        conf += 0.55
        reasons.append("direct request")
    if second:
        conf += 0.25
        reasons.append("second person")
    if question:
        conf += 0.35
        reasons.append("a question")
    if second and question:
        # "what's your status", "how are you", "are you there" -- the pair is
        # worth more than its parts. A question with "you" in it is for
        # whoever is listening, and ASH is always listening.
        conf += 0.15
        reasons.append("asking you something")
    if (_FEEDBACK.match(raw) or _FEEDBACK_MID.search(raw)) and not _OTHER_PEOPLE.search(raw) and not _OTHER_ADDRESSEE.search(raw):
        conf += 0.30
        reasons.append("remarking on you")
    if command:
        conf += 0.20 if second else 0.45
        reasons.append("an instruction")
        if _FIRST_PERSON_OBJECT.search(raw):
            # "remind me", "show me my calendar" -- an order about the
            # speaker's own affairs has exactly one plausible recipient.
            conf += 0.25
            reasons.append("about their own business")

    # ---- the conversation already running -------------------------------
    # ASH asked something and the exchange is still warm: a whole sentence back is the answer, not only "yeah". ASH asked "Is this
    # microcode part of the chip?" and "Yes, yes, this is the microcode for the chip, I'm just working on it" scored 0.10 as
    # "mid-conversation" -- ignored, and said three times before it got through with the name in it.
    answering = convo.expects_reply(now) and open_now >= 0.08 and not vocative
    if answering:
        conf += 0.40 + 0.10 * open_now
        reasons.append("answering what was just asked")
    elif open_now > 0.02:
        if _REPLY_TOKENS.match(raw):
            conf += 0.45 * open_now
            reasons.append("answering what was just said")
        else:
            conf += 0.35 * open_now
            reasons.append("mid-conversation")

    # A short line in an exchange that is still warm is the next part of it ("No, not like this.", "Try multiple of them.", "Click image.", "And that was
    # wrong." -- 28 Nov, twelve of these scored 0.07-0.28 and were never answered, the worst thing an assistant can do). It is only a floor at "probably":
    # nothing is stretched into a command, the loose-matching rules still decide, and the evidence against (someone else, first person only) is applied below.
    _NARRATION = _NARRATION_RX
    continuing = (not answering and open_now >= 0.2 and len(raw.split()) <= 9 and not vocative
                  and not _OTHER_PEOPLE.search(raw) and not _OTHER_ADDRESSEE.search(raw)
                  and not (_FIRST_PERSON_ONLY.match(raw) and not (second or question or command))
                  and not (_NARRATION.match(raw) and not (second or question or command)))
    if continuing and conf < LIKELY_AT + 0.02:
        conf = LIKELY_AT + 0.02
        reasons.append("continuing the exchange")

    # Telling ASH its last answer was wrong ("That's not correct.") is for ASH while the exchange is anywhere near warm, however short the line. 5 Dec 23:13 that came
    # 40 s after a wrong "Kept: fix laptops -- Dell Inspiron..." and scored 0.07 ("mid-conversation"): ignored, so the wrong lesson stayed.
    if _CORRECTING.match(raw) and open_now > 0.02 and not vocative and not _OTHER_PEOPLE.search(raw) and not _OTHER_ADDRESSEE.search(raw):
        if conf < LIKELY_AT + 0.02:
            conf = LIKELY_AT + 0.02
            reasons.append("correcting the last answer")

    # ---- evidence against ------------------------------------------------
    other = _OTHER_ADDRESSEE.search(raw)
    if other and not vocative:
        conf -= 0.60
        reasons.append("addressed to " + other.group(1).lower())
    if _FIRST_PERSON_ONLY.match(raw) and not (second or question or command or vocative or answering):
        # "I'm exhausted", "my back hurts" -- said out loud, not to anyone.
        conf -= 0.20
        reasons.append("talking to themselves")

    # ---- a command one of ASH's own handlers understands -----------------
    # Asked of the handlers, not guessed from a verb list: "next song", "work mode", "switch to spotify".
    g = _grammar(raw)
    if g > 0 and g > conf and not other:
        conf = g
        reasons.append("a command I know")

    # ---- plainly for someone else, whatever else adds up ----------------
    # The name settles it: "ash, can you pass the salt" is for ASH. Without it, a sentence that says it is for
    # the room ("you guys"), or for a pair of hands, or about another person's day, is capped below "probably".
    if not vocative and open_now < 0.3 and (_OTHER_PEOPLE.search(raw) or _HUMAN_ERRAND.search(raw)
                                            or (g == 0 and _OTHER_DEVICE.search(raw))):
        if conf > CAP_OTHERS:
            conf = CAP_OTHERS
            reasons.append("said to someone else")

    # ---- in the middle of talking to another person ---------------------
    # 26 Dec: "Hello, Linda." was left alone, then "Love?" and "Alright, you like it?" were answered a minute and a half late, out loud: only the first line had her name in it.
    # For two minutes after a line to someone by name, a line without ASH's name is taken to be for them -- unless it is a command ASH knows, or the answer to what ASH just asked.
    if (conf > CAP_OTHERS and g == 0 and not vocative and not answering and convo.with_someone(now)
            and not _NAME_ANYWHERE.search(raw)):
        conf = CAP_OTHERS
        reasons.append("you were talking to someone else")

    conf = max(0.0, min(1.0, conf))
    return AddressVerdict(conf, reasons)


def is_addressed(text: str, now: Optional[float] = None) -> bool:
    """Back-compatible boolean: certainly spoken to."""
    return score(text, now).addressed
