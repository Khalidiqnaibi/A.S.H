"""
src/daemon/nlu/meaning.py

Reading what was MEANT, so a request does not have to be worded the way its author expected.

Every feature that ASH answers by rule used to start with a regex written for the phrasings its author thought of. Measured on 28 Nov with 51 natural rewordings
of 17 features, those regexes recognised 12 (23%), and the fallback ("nearest known command", by shared words) one more. The sentence encoder ASH already loads,
given ONE example sentence per feature, put 41 of the 51 on the right feature (80%), with ordinary sentences kept out by a "none" class.

So: the encoder decides WHICH request it is (chooser.py already holds the examples, the none class, the margin and learning from corrections), a small builder turns the
sentence into the canonical phrase that feature's rule already understands, filling the slots (a number, a length of time, a day, a time, a title) with tolerant extractors,
and the existing rule then does the work -- the same path "Did you mean...?" and the nearest-command fallback already use. The regex handlers stay; they stop being the router.

    classify(chooser, text)  ->  Route(label, phrase, score, margin, runner_up)  or None when it is not clear
    SEEDS / NONE / BUILD     the catalogue: examples, ordinary sentences, and how each label becomes its canonical phrase
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

from .numwords import digits

# ---------------------------------------------------------------------------------------------------------------------------- slots
_DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_PARTS = {"morning": 9, "noon": 12, "afternoon": 15, "evening": 19, "tonight": 20, "night": 20}


def number(text: str) -> Optional[int]:
    m = re.search(r"\b(\d{1,3})\b", digits((text or "").lower()))
    return int(m.group(1)) if m else None


def duration(text: str) -> Optional[str]:
    """'for a couple of hours' / 'the next two hours' / 'about 45 minutes' / 'an hour' / 'half an hour' -> '2 hours' / '45 minutes' / '1 hour' / '30 minutes'."""
    t = digits((text or "").lower())
    if re.search(r"half\s+an?\s+hour", t):
        return "30 minutes"
    m = re.search(r"(?:a\s+)?couple\s+of\s+(hour|minute)s?", t)
    if m:
        return f"2 {m.group(1)}s"
    m = re.search(r"(?:a\s+)?few\s+(hour|minute)s?", t)
    if m:
        return f"3 {m.group(1)}s"
    m = re.search(r"(\d+(?:\.\d+)?)\s*(hour|hr|minute|min)s?\b", t)
    if m:
        n = m.group(1)
        return f"{n} {'hour' if m.group(2).startswith('h') else 'minute'}{'' if n == '1' else 's'}"
    if re.search(r"\b(?:an|one|the\s+next|next)\s+hour\b", t) or re.search(r"\ban?\s+hour\b", t):
        return "1 hour"
    return None


def day(text: str) -> Optional[str]:
    t = (text or "").lower()
    for d in _DAYS:
        if re.search(r"\b" + d + r"\b", t):
            return d
    if re.search(r"\btomorrow\b", t):
        return "tomorrow"
    if re.search(r"\b(?:today|tonight|this\s+evening)\b", t):
        return "today"
    return None


def clock(text: str) -> Optional[str]:
    """'at 8' / 'around eight' / 'eight in the evening' / '9:30 am' -> '8 pm' / '9:30 am' (a part of the day settles am/pm)."""
    t = digits((text or "").lower())
    m = re.search(r"(?:\bat\b|\baround\b|\babout\b|\bfor\b|\bby\b)?\s*\b(\d{1,2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)?(?!\d)", t)
    cand = [x for x in re.finditer(r"\b(\d{1,2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)?(?![\d%])", t)]
    best = None
    for x in cand:
        before = t[max(0, x.start() - 8):x.start()]
        if x.group(3) or x.group(2) or re.search(r"(?:at|around|about|by)\s*$", before):
            best = x
            break
    if best is None:
        return None
    h, mi, ap = int(best.group(1)), best.group(2), (best.group(3) or "").replace(".", "")
    if h > 12 and not ap:
        return f"{h}:{mi or '00'}"
    if not ap:
        ap = "pm" if re.search(r"evening|night|tonight|dinner|supper|afternoon", t) else "am" if re.search(r"morning|breakfast", t) else ""
    return f"{h}{':' + mi if mi else ''}{' ' + ap if ap else ''}"


def strip_lead(text: str) -> str:
    t = re.sub(r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:ok(?:ay)?|so|and|please|um+)[,\s]+)*(?:(?:can|could|would)\s+you\s+)?(?:please\s+)?", "", (text or "").strip(), flags=re.I)
    return t.strip(" .?!")


# ---------------------------------------------------------------------------------------------------------------------------- builders
def _mine(build: Callable[[str], Optional[str]]) -> Callable[[str], Optional[str]]:
    """Only a line about the person's own thinking or asks: 'summarize what you just said' and 'ask what you want to ask ASH' are about ASH, and used to be taken for them (4 Dec)."""
    def f(t: str) -> Optional[str]:
        if re.search(r"\b(?:you|your)\b", t or "", re.I) and not re.search(r"\b(?:i|my|me|i've|i'm)\b", t or "", re.I):
            return None
        return build(t)
    return f


def _fixed(phrase: str) -> Callable[[str], Optional[str]]:
    return lambda text: phrase


def _volume(text: str) -> Optional[str]:
    n = number(text)
    return f"volume to {n}" if n is not None and 0 <= n <= 100 else ("what's the volume" if re.search(r"\b(?:what|how\s+loud)\b", text.lower()) else None)


def _awake(text: str) -> Optional[str]:
    if re.search(r"\b(?:let|allow)\b.*\bsleep\b|\bsleep\s+again\b", text.lower()):
        return "let it sleep"
    d = duration(text)
    return f"keep my pc awake for {d}" if d else "keep my pc awake for 3 hours"


def _quiet(text: str) -> Optional[str]:
    d = duration(text)
    if d:
        return f"quiet for {d}"
    c = clock(text)
    if c and re.search(r"\b(?:until|till|til)\b", text.lower()):
        return f"quiet until {c}"
    return None


def _event(text: str) -> Optional[str]:
    d, c = day(text), clock(text)
    if not d or not c:
        return None
    t = strip_lead(text)
    t = re.sub(r"\b(?:to|in|on|into)\s+my\s+(?:calendar|diary|schedule|agenda)\b", " ", t, flags=re.I)
    t = re.sub(r"\b(?:put|add|schedule|book|create|enter|note)\s+(?:it|that|this)?\s*(?:in|down)?\b", " ", t, flags=re.I)
    t = re.sub(r"^\s*i(?:'ve|\s+have)\s+got\s+|^\s*i\s+have\s+|^\s*i'm\s+(?:having|meeting)\s+", " ", t, flags=re.I)
    t = re.sub(r"\b(?:this|on|next|for|at|around|about|by)\b", " ", t, flags=re.I)
    t = re.sub(r"\b(?:" + "|".join(_DAYS) + r"|tomorrow|today|tonight|morning|evening|night|afternoon)\b", " ", t, flags=re.I)
    t = re.sub(r"\b\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?)?\b", " ", digits(t))
    t = re.sub(r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|o'?clock)\b", " ", t, flags=re.I)
    t = re.sub(r"[,.;]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip(" ,.")
    t = re.sub(r"^(?:a|an|the)\s+", "", t, flags=re.I)
    if not t or len(t.split()) > 8:
        return None
    return f"put {t} on {d} at {c}"


def _search(text: str) -> Optional[str]:
    t = strip_lead(text)
    t = re.sub(r"^(?:i\s+want\s+to\s+(?:see|find|look\s+up)|find\s+me|show\s+me|get\s+me|search\s+for|look\s+for)\s+", "", t, flags=re.I)
    t = re.sub(r"^(?:google|look\s+up|search)\s+", "", t, flags=re.I)
    t = re.sub(r"\s+(?:online|on\s+google|on\s+the\s+web|on\s+the\s+internet)$", "", t, flags=re.I)
    t = t.strip(" .?!")
    return f"look up {t}" if t and len(t.split()) <= 8 else None


def _listfolder(text: str) -> Optional[str]:
    m = re.search(r"\b(documents|downloads|desktop|pictures|music|videos)\b", (text or "").lower())
    return f"list the files in my {m.group(1)}" if m else None


def _note(text: str) -> Optional[str]:
    t = strip_lead(text)
    t = re.sub(r"^(?:make\s+a\s+note\s+that|keep\s+in\s+mind\s+(?:that\s+)?|don'?t\s+forget\s+(?:that\s+)?|note\s+(?:down\s+)?(?:that\s+)?|remember\s+(?:that\s+)?)", "", t, flags=re.I)
    t = re.sub(r"[,]?\s*(?:don'?t\s+forget|remember\s+that|keep\s+that\s+in\s+mind)$", "", t, flags=re.I).strip(" ,.")
    return f"remember that {t}" if len(t.split()) >= 2 else None


_REMIND_LEAD = re.compile(
    r"^(?:please\s+)?(?:remind\s+me|ping\s+me|nudge\s+me|alert\s+me|notify\s+me|tell\s+me|let\s+me\s+know|give\s+me\s+a\s+(?:shout|heads[\s-]?up|nudge)|shout\s+at\s+me|buzz\s+me|"
    r"don'?t\s+let\s+me\s+forget|make\s+sure\s+(?:that\s+)?i\s+(?:(?:remember|don'?t\s+forget)\s+)?|"
    r"(?:remember\s+to\s+)?(?:ping|buzz|nudge|alert|notify)\s+me\s+(?:when|once|after)\s+|(?:shoot|send|text|message)\s+me\s+(?:a\s+)?(?:notification|alert|message|text|reminder)|i(?:'d|\s+would)\s+like\s+to\s+be\s+(?:nudged|reminded|told|pinged)|"
    r"i\s+(?:need|want)\s+(?:to\s+be\s+(?:told|reminded)|(?:a|an)\s+(?:reminder|alert|nudge|heads[\s-]?up))|"
    r"set\s+(?:something|a\s+reminder|an\s+alert)\s+(?:up\s+)?(?:so\s+(?:that\s+)?i\s+(?:remember|don'?t\s+forget)|for\s+me\s+)?)\s*"
    r"(?:to\s+|about\s+|that\s+(?:i\s+(?:need|have)\s+to\s+)?|when\s+it'?s\s+time\s+to\s+)?", re.I)
_TIME_WORDS = re.compile(
    r"\b(?:in|after)\s+(?:about\s+|around\s+)?(?:an?\s+|a\s+couple\s+of\s+|a\s+few\s+|half\s+an?\s+)?\d*(?:\.\d+)?\s*(?:hours?|hrs?|minutes?|mins?)\b"
    r"|\b(?:at|around|by)\s+\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?)?(?![\d%])"
    r"|\b(?:on\s+)?(?:" + "|".join(_DAYS) + r"|tomorrow|tonight|today)\b|\b(?:(?:this|in\s+the|tomorrow|today)\s+)?(?:morning|evening|afternoon)\b", re.I)


def _clock_words(t: str) -> str:
    """'half past five' -> '5:30', 'quarter past 5' -> '5:15', 'quarter to 6' -> '5:45' (numbers already digits)."""
    t = re.sub(r"\bhalf\s+past\s+(\d{1,2})\b", lambda m: f"{m.group(1)}:30", t)
    t = re.sub(r"\bquarter\s+past\s+(\d{1,2})\b", lambda m: f"{m.group(1)}:15", t)
    return re.sub(r"\bquarter\s+to\s+(\d{1,2})\b", lambda m: f"{(int(m.group(1)) - 2) % 12 + 1}:45", t)


def _reminder(text: str) -> Optional[str]:
    t = _clock_words(digits(strip_lead(text)))
    d, c, dy = duration(t), clock(t), day(t)
    part = re.search(r"\b(morning|evening|afternoon)\b", t)
    task = _TIME_WORDS.sub(" ", _REMIND_LEAD.sub("", t, count=1))
    task = re.sub(r"\s+", " ", task).strip(" ,.")
    task = re.sub(r"^(?:(?:me|that|about|to|when)\s+)+", "", task).strip()
    if not _REMIND_LEAD.match(t) and not (d or c or dy or part):
        return None                                  # no way of asking to be reminded and no time: not a reminder ("nope forget that" is not one)
    if not task or task in ("me", "it", "that"):
        return f"set a timer for {d}" if d else None
    if len(task.split()) > 12:
        return None
    if re.match(r"(?:the|my|a|an|our)\s|(?!(?:string|spring)\b)[a-z]{3,}ing\b", task, re.I):
        task = "remember " + task                   # "remember the dentist on friday": a thing, not a verb
    dyw = f"on {dy}" if dy and dy not in ("tomorrow", "today") else dy
    if re.search(r"\btonight\b", t) and not c:
        dyw = "tonight"
    if part and not c and not d:
        dyw = (dyw + " " + part.group(1)) if dyw else "this " + part.group(1)
    when = f"in {d}" if d else (f"{dyw} at {c}" if dyw and c else (f"at {c}" if c else (dyw or "")))
    return f"remind me to {task} {when}".strip()


def _weather(text: str) -> Optional[str]:
    return "what's the weather tomorrow" if re.search(r"\btomorrow\b", (text or "").lower()) else "what's the weather"


def _findfile(text: str) -> Optional[str]:
    t = strip_lead(text)
    t = re.sub(r"^(?:where\s+(?:is|are|was|did\s+i\s+(?:put|save|leave|store|keep)|have\s+i\s+(?:put|saved|left|stored))|(?:help\s+me\s+)?(?:find|locate|dig\s+up|pull\s+up|track\s+down|get\s+me)|(?:i'?m|i\s+am)\s+(?:looking\s+for|trying\s+to\s+find)|i\s+(?:need\s+to\s+find|can'?t\s+find|want\s+to\s+(?:open|find))|i\s+need)(?:\s+me)?\s+", "", t, flags=re.I)
    t = re.sub(r"\s+(?:please|for\s+me|if\s+you\s+can)$", "", t.strip(" .?!"), flags=re.I).strip(" .?!")
    return f"find {t}" if t and len(t.split()) <= 12 and t != strip_lead(text).strip(" .?!") else None


# ---------------------------------------------------------------------------------------------------------------------------- the catalogue

def _prereq_topic(t):
    from ..learn.study import prereq_topic
    return prereq_topic(t)


def _diff_terms(t):
    from ..learn.study import diff_terms
    return diff_terms(t)


# label -> examples. Written for MEANING, in different words each, not as the regexes' phrasings; "none" holds ordinary sentences that must not be read as any of them.
SEEDS: Dict[str, List[str]] = {
    "memory": ["what's using my memory", "why is my ram so full", "which program is eating all my memory", "what's hogging the memory", "is my memory almost full"],
    "slow": ["diagnose my pc", "run a diagnosis on my computer", "diagnosis", "what is wrong with my pc right now", "check why my machine is struggling", "why is my computer slow", "my laptop feels sluggish", "what's making my pc lag", "everything is running slowly right now"],
    "volume": ["volume to 30", "set the volume to forty percent", "make the sound level fifty", "put the volume at twenty", "turn the sound down to 10 percent"],
    "internet": ["is the internet down", "my wifi isn't working", "why can't I get online", "am I connected to the network", "the connection seems dead"],
    "awake": ["keep my pc awake for 2 hours", "don't let the laptop sleep for a couple of hours", "stop the computer from going to sleep for the next hour", "I need it to stay on while I'm away"],
    "calendar": ["put dinner with Omar on Saturday at 8", "add a meeting to my calendar tomorrow at 3", "schedule lunch with the team on Friday at noon", "I have a dentist appointment on Monday at 9, put it in my calendar"],
    "downloads": ["tidy my downloads", "my downloads folder is a mess, sort it out", "clean up the files in downloads", "organise what I've downloaded"],
    "plan": ["plan my day", "what should I do first today", "help me decide what to work on this morning", "what's on my plate today", "where should I start today"],
    "reflect": ["let's reflect on my day", "how did my day go", "did I get anything done today", "what went well today and what didn't"],
    "yesterday": ["what did I do yesterday", "what was I working on yesterday", "what had I been up to last night", "remind me what I did the day before"],
    "update": ["what's your latest update", "what's new with you", "did you change anything recently", "what have you added lately"],
    "away": ["what happened while I was away", "did I miss anything", "anything happen while I was gone", "catch me up"],
    "mic_off": ["turn off the mic", "stop listening for a bit", "mute your microphone", "I don't want you to hear me right now"],
    "mic_on": ["turn on the mic", "start listening again", "unmute your microphone"],
    "quiet": ["quiet for an hour", "leave me alone for the next hour", "don't talk to me for thirty minutes", "give me an hour of silence", "be quiet until three"],
    "smile": ["smile", "give me a big grin", "show me a happy face", "look cheerful"],
    "surprised": ["look surprised", "show me a shocked face", "act amazed"],
    "sad": ["make a sad face", "look sad", "show me you're upset"],
    "wink": ["wink", "give me a wink", "wink at me"],
    "search": ["look up cat pics", "find me pictures of cats online", "google how to boil an egg", "I want to see photos of the moon", "search for the best laptop deals"],
    "note": ["remember that I parked on level 3", "I parked on level three, don't forget", "make a note that the car is on three", "keep in mind my passport is in the top drawer"],
    "skills": ["what have I taught you", "what things can you do that I showed you", "list the skills I taught you", "which lessons did I give you"],
    "joke": ["tell me a joke", "got anything funny", "make me laugh", "say something amusing"],
    "doctor": ["is everything installed properly", "am I missing anything you need to run", "do you have all the packages you need", "why aren't you starting, is something not installed", "verify your installation"],
    "selftest": ["did the update break anything in you", "is anything broken in you", "make sure you still work", "run a self check", "are all your features still working", "test yourself please", "verify that nothing broke"],
    "project_list": ["show me all my projects", "which projects am I working on", "list the projects I have started", "what projects do I have going", "give me an overview of my projects"],
    "recommend_video": ["can you recommend me a youtube video on what I am studying", "suggest a video to help me understand this topic", "find me a good lecture on what I have been learning", "what should I watch to learn this better", "pick a video for my studies"],
    "video_notes": ["take notes from this video", "save what he said about stacks as a note", "jot down what the speaker is saying", "keep notes of this tutorial for me"],
    "maker_builds": ["what can I build with the parts I have", "what could I make out of what is in my box", "suggest a project from my spare parts", "is there anything I can build with these salvaged parts", "what projects are possible with my components", "given my parts, what should I make"],
    "think_start": ["let me think out loud for a bit", "I'm going to talk this through, just listen", "I want to think aloud, stay quiet", "can I ramble for a while and you just keep track", "start listening while I work this out"],
    "think_end": ["that's enough, you can answer people again", "I'm finished, you can respond now", "stop keeping track of what I say", "that's all from me, back to normal", "I've worked it out, thanks for listening", "okay I'm done thinking out loud", "that's it, stop listening now", "I've finished thinking, you can talk again", "end the thinking session", "alright, I'm done rambling"],
    "think_summary": ["summarise what I just said", "what were the main points of that", "give me the gist of my own thinking", "what did I just work out", "pull out the key points from what I said"],
    "think_note": ["note that as an idea", "save that thought as an idea", "keep that idea for later", "write down that idea I just had", "that was a good idea, hold on to it"],
    "lexicon_list": ["which words do you say differently now", "list the words you learned to pronounce", "show me my pronunciation list", "what special pronunciations have I taught you", "how many names have I taught you to say right"],
    "my_rules": ["what rules do you follow", "what are the things you will never do", "list your own hard rules", "what are you not allowed to do", "tell me your limits", "which rules are you bound by"],
    "rule_check": ["would that break any of your rules", "is it against your rules to send that for me", "are you allowed to do that on your own", "does that go against what you follow", "would you be breaking a rule if you emailed him"],
    "would_break": ["what would that break if I asked you to read my mail automatically", "which of your rules and tests does that touch", "what could go wrong with your rules if you did that", "if you started downloading files by yourself what would it conflict with"],
    "wish": ["it would be amazing if you could read my emails aloud", "I wish you could translate what I say live", "you should also learn to track my gym days", "one day you should be able to order food for me", "I want you to be able to wake me up gently", "it would be great if you could sort my photos"],
    "wish_list": ["what have I asked you to add so far", "show me my wish list", "list the features I have requested", "what did I ask you to learn", "remind me what I wanted you to be able to do"],
    "review": ["which of my lessons should I look at again", "which lessons are due for another look", "what should I go over again today", "anything I should revise from what I learned", "lessons I haven't seen in a while", "go over the things that are due for review", "what do I need to revise today", "time for my spaced review", "revise the lessons I am about to forget", "which of my lessons should I look at again", "run through my flashcards for today"],
    "prereq": ["what should I learn before pushdown automata", "what do I need to know first to understand compilers", "which basics come before turing machines", "where do I start with logic gates", "give me a reading order for automata theory", "what are the prerequisites for matrix multiplication"],
    "concept_diff": ["what separates a stack from a queue", "how is a turing machine different from a pushdown automaton", "compare dfa and nfa for me", "tell me the difference between tcp and udp", "is a compiler the same as an interpreter", "stack versus heap, what is the difference"],
    "quiz": ["quiz me on what you taught me", "test what I remember from the lessons", "ask me a question about what I studied", "give me a pop quiz", "see if I know the things you learned", "drill me on the terms"],
    "glossary": ["show me all the terms you have learned", "what words are in my glossary", "list the terms and what they mean", "give me my study glossary", "read me the definitions you have kept", "a list of every concept with a one line meaning"],
    "logic_suggest": ["suggest some rules from what you have learned", "what rules could you work out from my lessons", "propose logical rules based on what I taught you", "can you come up with if-then rules from what you know", "turn what you learned into rules"],
    "logic_follows": ["what can you conclude from what I told you", "what follows from my rules", "run the logic on my facts", "what is implied by what I said", "work out what must be true given my rules", "what do my facts and rules lead to"],
    "learned_list": ["show me everything you have learned as a list", "list all the lessons you kept", "give me the full list of what you learned", "I want to see every lesson in a numbered list", "what is in your learned list", "open the list of things you taught yourself"],
    "proposals": ["what have you not understood lately", "show me the lines you had to ask the model about", "what did you miss that you should know", "teach yourself from what you got wrong", "which of my sentences confused you", "what should you learn from me", "list the things I said that you couldn't handle", "which of my lines went to the model", "show me what I said that you did not get", "what have I asked that you needed the model for", "any sentences of mine you should have understood", "what keeps getting past your rules"],
    "hygiene_check": ["is anything wrong with your memory", "look for duplicates in what you remember", "is your memory messy", "scan your memory for problems"],
    "hygiene_clean": ["fix the mess in your memory", "merge the duplicate people in your memory", "tidy what you remember", "clear the junk out of your memory"],
    "model": ["which language model do you use", "what ai is behind you", "what llm are you using right now", "which brain are you running on", "what's your model"],
    "teach_how": ["how can I get you to learn something", "what's the way to teach you a topic", "how do I make you learn new concepts from google", "how can I teach you new concepts", "how to teach you things from videos"],
    "know_all": ["what's in your head", "tell me what you've picked up", "what knowledge do you have", "what do you know"],
    "listfolder": ["list the files in my documents", "what's in my downloads folder", "show me what is on my desktop", "what files do I have in pictures", "give me the contents of my documents folder",
                   "what is inside my music folder"],
    "capabilities": ["what can you do", "what are you able to do", "list your abilities", "what are all your features"],
    "reminder": ["remind me to stretch in an hour", "I need a nudge to submit the form tomorrow morning", "ping me when it's four so I leave for the airport", "can you remind me to pay the rent on the first",
                 "tell me in ten minutes that the tea is ready", "wake me with a reminder at seven to call the bank", "make sure I remember my pills tonight", "don't let me forget the parcel pickup on wednesday", "I keep forgetting the meeting on tuesday, set something up", "alert me before the train leaves"],
    "weather": ["is it going to rain later", "how cold is it out there", "what's the forecast", "should I take a jacket", "what's it like outside", "will it be sunny this weekend"],
    "clipboard": ["what did I just copy", "tell me what's in the clipboard", "read out the text I copied", "what's the last thing I copied"],
    "email": ["do I have any unread email", "has anybody written to me", "what's new in my inbox", "did I get any mail today", "is there anything from my manager in my email"],
    "filesearch": ["where is that pdf I downloaded about taxes", "help me locate the presentation from last month", "I can't find my resume, where is it", "dig up the receipt I saved in march"],
    "music_pause": ["pause the music", "stop the song for a second", "hold the track", "freeze whatever is playing"],
    "music_play": ["resume the music", "carry on playing", "continue the song", "unpause it", "put some music on", "start the music again", "let the song keep going", "start playing again"],
    "music_next": ["skip to the next track", "next song please", "play something else", "I don't like this one, skip it"],
    "music_prev": ["go back to the previous song", "play the last track again", "back one song"],
    "music_up": ["turn the music up", "make the music louder", "I can't hear the song, raise it", "bump the volume a bit"],
    "music_down": ["turn the music down", "make it quieter", "lower the volume a little", "it's too loud, bring it down"],
}
NONE: List[str] = [
    "what do you remember about what I told you", "what did I tell you earlier", "what do you remember about everything I said",      # read back by a rule (_told_you_request); 5 Dec it was routed as logic_follows
    "diagnose my rash", "can you diagnose a cough", "the doctor gave me a diagnosis", "what is the diagnosis for the flu", "diagnose the bug in my parser",
    "what's the capital of France", "tell me about the roman empire", "how do transformers work in machine learning", "I think the game was great last night",
    "my brother is coming over tomorrow", "can you explain recursion to me", "that movie was too long", "I'm tired today", "who won the match yesterday",
    "what is a black hole", "the weather in my city is nice", "how do I learn python quickly", "write me a poem about the sea", "I like jazz music a lot",
    "do you think AI will replace programmers", "what does ephemeral mean", "she said she would call me back", "the meeting went really well",
    "I need to buy milk and eggs", "my sister lives in Amman", "this keyboard is so loud", "it was a long day at work", "the sound in that film was amazing",
    # 28 Nov: "How to teach you new concepts" was read as 'what have I taught you' and answered "I haven't been taught anyone or anything yet".
    "how can you learn from youtube videos",
    # a feature's own words in ordinary talk
    "I'll remind him tomorrow", "my mom called me about dinner", "he asked me to buy milk on the way", "the clipboard on the desk is broken", "the mail was late today",
    "the weather channel is so boring", "I copied that file yesterday", "the music in that cafe was great", "my inbox at work is a mess honestly", "I lost my wallet somewhere in the house",
    # 27-29 Nov, the lines of the real journal that were taken by a feature they were not for
    "what?", "huh", "write a file to desktop with what you can do", "you did nothing all the time", "what type of ram do you use", "nope forget that", "forget that one",
    "the glossary at the back of the book is useless", "I have a quiz tomorrow in physics", "that was a hard test at school", "our teacher gave a surprise quiz yesterday", "the definitions in this textbook are confusing", "my vocabulary is terrible in french",
    "show me your concept map", "show me the concept tree for you", "show me the concept tree", "what skills do you have", "show me what you can do", "did you say samsung notes", "and that was wrong ash", "that was wrong",
    "I'd like to hear a bit more about that", "can I see the menu", "I want to know more", "let me see the picture", "I need to go to the shop", "give me a minute to find my keys",
    "I was thinking about the exam all day", "she is thinking out loud again in the meeting", "that was a good idea, you know", "my summary of the book was one page", "he is done with school this year",
    "the project at work is a mess", "my group project is due friday", "she finished her science project early", "what projects did you work on in college",
    "I watched a great video yesterday", "that video you showed me was funny", "my brother recommended a restaurant", "what should I wear to work",
    "I took notes in class all morning", "my notes from the lecture are a mess", "he talked about stacks for an hour", "write a note for the landlord",
    "I built a treehouse with my dad when I was ten", "what can I cook with these vegetables", "she can build anything with lego", "what should I wear to the wedding",
    "my neighbour has strict rules about noise", "the rules of chess are complicated", "he broke the rules of the game", "your rules are too strict said the kids", "what are the rules of this game",
    "I wish I could fly like a bird", "I wish I had more time to read", "she wants to be able to swim before summer", "it would be great if it stopped raining", "you should be able to see the stars from there",
    "clean up what you learned", "tidy the lessons you kept", "delete the lessons that look wrong", "remove the junk you learned",
    "the song was too loud at the concert", "play some coldplay", "play a song by adele on youtube", "put on the new album by drake", "the forecast was wrong again last week", "that playlist is my favourite",
]
BUILD: Dict[str, Callable[[str], Optional[str]]] = {
    "memory": _fixed("what's using my memory"), "slow": _fixed("why is my computer slow"), "volume": _volume, "internet": _fixed("is the internet down"),
    "awake": _awake, "calendar": _event, "downloads": _fixed("tidy my downloads"), "plan": _fixed("plan my day"), "reflect": _fixed("let's reflect on my day"),
    "yesterday": _fixed("what did I do yesterday"), "update": _fixed("what's your latest update"), "away": _fixed("what happened while I was away"),
    "mic_off": _fixed("turn off the mic"), "mic_on": _fixed("turn on the mic"), "quiet": _quiet, "smile": _fixed("smile"), "surprised": _fixed("look surprised"),
    "sad": _fixed("make a sad face"), "wink": _fixed("wink"), "search": _search, "note": _note, "skills": _fixed("what have I taught you"), "joke": _fixed("tell me a joke"),
    "capabilities": _fixed("what can you do"), "doctor": _fixed("check your setup"), "selftest": _fixed("run your tests"), "project_list": _fixed("show my projects"), "recommend_video": _fixed("recommend me a video"), "video_notes": _fixed("take notes from this video"), "maker_builds": _fixed("what can I build with what I have"), "think_start": _fixed("think out loud"), "think_end": _fixed("done thinking"), "think_summary": _mine(_fixed("summarise that")), "think_note": _fixed("note that as an idea"), "lexicon_list": _fixed("which words have you learned to pronounce"), "my_rules": _fixed("what are your rules"), "rule_check": _fixed("check the rules"), "would_break": _fixed("what would that break"), "wish": _fixed("i want you to be able to"), "wish_list": _mine(_fixed("what have i asked you to add")), "review": _fixed("review what's due"), "prereq": lambda t: (lambda x: f"what should I learn before {x}" if x else None)(_prereq_topic(t)), "concept_diff": lambda t: (lambda d: f"difference between {d[0]} and {d[1]}" if d else None)(_diff_terms(t)), "quiz": _fixed("quiz me"), "glossary": _fixed("show my glossary"), "logic_suggest": _fixed("suggest some rules"), "logic_follows": _fixed("what follows"), "learned_list": _fixed("show me everything you have learned"), "proposals": _fixed("what have you not understood"), "hygiene_check": _fixed("check my memory"),
    "listfolder": _listfolder, "hygiene_clean": _fixed("clean up my memory"), "model": _fixed("what model are you running"), "teach_how": _fixed("how to teach you a new concept"), "know_all": _fixed("what do you know"),
    "reminder": _reminder, "weather": _weather, "clipboard": _fixed("what's on my clipboard"), "email": _fixed("any new email"), "filesearch": _findfile,
    "music_pause": _fixed("pause the music"), "music_play": _fixed("resume the music"), "music_next": _fixed("next song"), "music_prev": _fixed("previous song"),
    "music_up": _fixed("turn the volume up"), "music_down": _fixed("turn the volume down"),
}
_ORDINALS = {w: i for i, w in enumerate("first second third fourth fifth sixth seventh eighth ninth tenth".split(), 1)}


def _forget_rule(text: str) -> Optional[str]:
    low = (text or "").lower()
    n = next((i for w, i in _ORDINALS.items() if re.search(rf"\b{w}\b", low)), None) or number(low)
    return f"forget rule {n}" if n else None


SEEDS["rule_forget"] = ["get rid of the second rule", "I don't want rule 3 anymore", "scrap that logic rule, number two", "take rule 1 off your list", "that first rule is wrong, throw it out"]
BUILD["rule_forget"] = _forget_rule
# Deletes something: asked about however sure the match is.
ALWAYS_ASK = {"rule_forget"}
# The feature is clear but a detail its builder needs was not said: (what to ask, the line to build from once answered).
ASK_DETAIL: Dict[str, tuple] = {
    "volume": ("What volume, from 0 to 100?", "volume to {a}"),
    "rule_forget": ("Which rule number?", "forget rule {a}"),
    "awake": ("For how long?", "{said} for {a}"),
    "quiet": ("For how long?", "quiet for {a}"),
    "reminder": ("When?", "{said} {a}"),
    "calendar": ("What day and time?", "{said} {a}"),
    "search": ("Look up what?", "look up {a}"),
    "note": ("Remember what?", "remember that {a}"),
    "listfolder": ("Which folder?", "list the files in my {a}"),
    "filesearch": ("Which file?", "where is {a}"),
}


def missing_detail(chooser, text: str) -> Optional[str]:
    """The label of a clearly meant feature whose builder cannot fill its slots from `text`; None otherwise."""
    if chooser is None or not getattr(chooser, "ready", False):
        return None
    v = chooser.classify(text)
    if v.label not in ASK_DETAIL or v.score < chooser.accept + 0.1:
        return None
    others = [s for k, s in v.scores.items() if k != v.label]
    if others and v.score - max(others) < chooser.margin:
        return None
    return None if BUILD[v.label](text) else v.label


def build_with(label: str, said: str, answer: str) -> Optional[str]:
    """The canonical phrase once the missing detail has been said."""
    return BUILD[label](ASK_DETAIL[label][1].format(said=said.strip(" .?!"), a=answer.strip(" .?!")))


# Things that change something are confirmed when the match is not certain; these only look or say.
EFFECT = {"awake", "calendar", "downloads", "mic_off", "mic_on", "quiet", "volume", "note", "reminder", "music_pause", "music_play", "music_next", "music_prev", "music_up", "music_down"}
# Features about the same stretch of time are easily confused: close scores between them are asked about, not guessed.
SIBLINGS = [{"quiz", "review"}, {"plan", "reflect", "yesterday", "away"}, {"memory", "slow"}, {"mic_off", "quiet"}, {"smile", "surprised", "sad", "wink"}, {"hygiene_check", "hygiene_clean"}, {"doctor", "selftest"},
            {"know_all", "skills", "teach_how", "capabilities"}, {"search", "filesearch"}, {"music_pause", "music_play", "music_next", "music_prev", "music_up", "music_down"}, {"reminder", "note", "calendar"}]


@dataclass
class Route:
    label: str
    phrase: str
    score: float
    margin: float
    runner_up: Optional[str] = None
    runner_phrase: Optional[str] = None
    sure: bool = True


# The features added after the router was written: wordings by construction (a way of asking x something to ask about), so a new phrasing is near one of them, not near whichever few sentences were
# written down. (The unit and live tests use other sentences.)
NEW_FEATURES = {"project_list", "recommend_video", "video_notes", "maker_builds", "think_start", "think_end", "think_summary", "think_note", "lexicon_list", "my_rules", "rule_check", "would_break", "wish", "wish_list", "review", "prereq", "logic_suggest", "concept_diff", "quiz", "glossary", "logic_follows", "learned_list", "proposals", "doctor", "selftest", "hygiene_check", "hygiene_clean", "model", "teach_how", "know_all", "listfolder", "reminder", "weather", "clipboard", "email", "filesearch",
                "music_pause", "music_play", "music_next", "music_prev", "music_up", "music_down"}
_GEN = {
    "doctor": (["is", "are", "did I install", "check whether you have", "verify"], ["everything installed that you need", "all your packages in place", "anything missing for you to run", "your setup complete", "your dependencies there"]),
    "proposals": (["show me", "list", "tell me", "which are", "what are"], ["the sentences I said that you didn't understand", "the lines you had to ask the model about", "what I said that you got wrong", "the wordings you should learn", "the things that got past your rules", "what you missed from me lately"]),
    "learned_list": (["show me", "list", "give me", "print out", "I want to see", "let me see"], ["everything you have learned", "all the lessons you hold", "the whole list of what you picked up", "every lesson you kept, numbered", "what you have learned so far, one by one", "all the things you taught yourself"]),
    "logic_follows": (["work out", "tell me", "show me", "figure out", "derive", "can you work out"], ["what follows from my rules", "the consequences of my rules", "what my facts and rules imply", "what must be true given my rules", "everything my rules lead to", "what you can conclude from my facts"]),
    "quiz": (["quiz", "test", "drill", "examine", "ask"], ["me on what you taught me", "me on the lessons", "me on the things I studied", "me on the terms you learned", "me about what I learned this week"]),
    "glossary": (["show me", "list", "read me", "give me", "open", "print"], ["my glossary", "all the terms you have kept", "every term and what it means", "the definitions you learned", "the vocabulary I have been building", "a rundown of the concepts I studied"]),
    "rule_check": (["may you", "are you permitted to", "do you have permission to", "are you allowed to", "would you be breaking a rule if you", "is it against your rules to", "does it go against what you follow if you", "could you even"], ["email my boss without asking me", "delete my files on your own", "post something for me without checking", "go online by yourself", "buy things for me", "send a message in my name", "read my private window", "type my password for me"]),
    "think_start": (["let me", "give me a minute to", "I'd like to", "I want to", "can I", "I need to"], ["think out loud", "reason this through out loud", "talk this through, just listen", "think aloud for a bit", "ramble while you keep track", "work this out by talking"]),
    "think_end": (["okay", "alright", "that's it", "right", "I'm"], ["done thinking out loud", "finished rambling, you can talk again", "done, stop listening now", "that's enough thinking out loud", "done reasoning aloud"]),
    "think_summary": (["summarise", "sum up", "what did", "give me", "pull out"], ["what I just said", "my ramble in three points", "the main points of my thinking", "what my thinking boiled down to", "the key points I made"]),
    "think_note": (["note", "save", "keep", "file away", "hold on to", "write down"], ["that as an idea", "that thought for later", "that idea I just had", "that as one of my ideas"]),
    "video_notes": (["write down", "jot down", "save", "take", "note", "keep", "capture"], ["what the speaker is saying about stacks", "notes from this video", "notes on this talk while it plays", "notes of this clip as I watch", "what he says about queues", "what the presenter explains about trees"]),
    "selftest": (["run", "do", "make", "check", "verify"], ["a health check on yourself", "a quick self test", "sure all your features still work", "that nothing in you broke", "your own tests"]),
    "hygiene_check": (["inspect", "scan", "look through", "audit", "is there anything wrong in"], ["your memory for errors", "your memory for duplicates", "what you remember for problems", "your memory, is it healthy"]),
    "hygiene_clean": (["repair", "fix", "tidy", "declutter", "purge the junk from"], ["your memory", "what you remember", "the duplicates in your memory", "the mess in your memory"]),
    "know_all": (["show me", "tell me", "list", "describe", "what's in"], ["everything you know", "all your knowledge", "what's stored in your head", "what knowledge you hold", "the things you've picked up"]),
    "model": (["which", "what", "tell me which", "show me which"], ["model is powering you", "ai model do you run on", "brain do you use", "llm are you running", "language model are you using"]),
    "listfolder": (["list the files in", "show me what's in", "what's inside", "tell me what's in", "what files are in", "give me everything in", "open up and list", "what do I have in"],
                   ["my documents", "my downloads folder", "downloads", "my desktop", "the pictures folder", "my music", "my videos folder", "documents"]),
    "teach_how": (["how do I", "how can I", "what should I say to", "explain how to", "what's the way to"], ["teach you something new", "make you learn a topic", "get you to learn things", "teach you new concepts"]),
    "reminder": (["remind me to", "ping me to", "don't let me forget to", "make sure I remember to", "nudge me to", "set something up so I remember to", "alert me to", "buzz me about", "give me a heads up to",
                  "can you make sure I", "I need to be told to", "I want a reminder to", "I'd like to be nudged to", "shoot me a notification to", "tell me when it's time to", "I need an alert to", "set a reminder for me to", "notify me to"],
                 ["water the plants tonight", "take my pills at eight", "pay the rent on friday", "submit the form tomorrow morning", "call the bank in twenty minutes", "stretch in an hour", "send the invoice on monday at nine", "ring the plumber on thursday", "book the car service for the first", "feed the cat when I get home"]),
    "weather": (["what's", "how's", "tell me", "give me"], ["the weather like", "the weather today", "the weather tomorrow", "the forecast", "the temperature outside"]),
    "clipboard": (["what's", "read me", "show me", "tell me", "what did I put in"], ["on my clipboard", "in my clipboard", "the text I copied", "the last thing I copied", "what I copied"]),
    "email": (["do I have", "any", "check for", "are there"], ["new emails", "unread mail", "new messages in my inbox", "new mail from anyone", "emails I haven't read"]),
    "filesearch": (["find", "where is", "where did I put", "where did I save", "help me find", "dig up", "locate"], ["my cv", "the invoice from last week", "the lease", "my passport scan", "that spreadsheet from march", "the contract I was editing"]),
    "email2": (["did", "has", "have"], ["my boss send me anything", "anyone written to me", "my bank emailed me", "the school replied yet", "I got any messages today"]),
    "filesearch2": (["I'm looking for", "I need to find", "I can't find", "help me track down", "I want to open"], ["my tax return pdf", "that old budget spreadsheet", "the photo of my passport", "the document about the lease", "my degree certificate"]),
    "music_down2": (["make the song", "can you make the music", "make it", "I'd like the track", "could the song be"], ["quieter", "softer", "a bit lower", "less loud", "not so loud"]),
    "music_up2": (["make the song", "can you make the music", "make it", "I'd like the track", "could the song be"], ["louder", "a bit higher", "easier to hear", "much louder"]),
    "music_prev2": (["go back to", "play again", "replay", "put on"], ["the previous song", "the last track", "the song before this one", "the one that just finished"]),
    "music_play2": (["keep", "carry on with", "don't stop", "continue", "resume"], ["the music going", "playing the song", "the tunes", "the track"]),
    "music_pause": (["pause", "stop", "hold"], ["the music", "the song", "this track", "what's playing"]),
    "music_next": (["skip", "next", "change", "move on from"], ["song", "this song", "the track", "to the next track"]),
    "music_up": (["turn up", "raise", "bump up", "increase"], ["the music", "the song volume", "the sound of the music", "the music a little"]),
    "music_down": (["turn down", "lower", "reduce", "decrease"], ["the music", "the song volume", "the sound of the music", "the music a little"]),
}


def generated() -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for label, (starts, ends) in _GEN.items():
        out.setdefault(label.rstrip("2"), [])
        out[label.rstrip("2")] += [f"{a} {b}" for a in starts for b in ends] + (list(starts) if label == "reminder" else [])      # the bare opening too: "don't let me forget to" is a reminder whatever follows
    return out


def make_seeds() -> Dict[str, List[str]]:
    s = {k: list(v) for k, v in SEEDS.items()}
    for k, v in generated().items():
        s[k] = s.get(k, []) + v
    s["none"] = list(NONE) + ["can you teach me guitar", "teach me how to cook pasta", "show me how to use excel", "how do I teach my dog to sit", "I want to learn spanish", "I need to test the new build tomorrow",
                              "I installed a new graphics card", "my memory is terrible, I forget everything", "the model on that poster was gorgeous", "he knows everything about cars",
                              "what a head of hair she has", "what a nice day", "what a mess this is", "what's in this box", "what's in the fridge", "what's on your mind today", "tell me about your day"]
    # A request is not a mention: the same topics in ordinary talk (statements, things told, things past) are ordinary sentences. By construction, so every feature topic has them.
    topics = ["weather", "forecast", "email", "inbox", "mail", "music", "song", "track", "clipboard", "reminder", "file", "volume", "playlist", "album", "copy"]
    templates = ["the {t} was awful yesterday", "I really loved the {t} at the party", "my {t} is so annoying lately", "everyone keeps talking about the {t}", "I found my old {t} and it was funny",
                 "she said the {t} was fine", "the next {t} on that album is my favourite", "he never lets me forget the {t}", "we argued about the {t} all night"]
    s["none"] += [t.format(t=w) for w in topics for t in templates]
    return s


# Labels whose meaning is in HOW the line starts ("don't let me forget to ...", "where did I put ..."): what follows is the thing, and a thing that sounds like ordinary talk (mom, dinner) pulls the whole
# sentence away from the feature (30 Nov: "don't let me forget to call mom tonight" scored 0.55 for a reminder, 0.54 for ordinary talk). The opening alone is classified too, and counts only when it is strong.
HEAD_LABELS = {"reminder", "filesearch", "note"}


def classify(chooser, text: str) -> Optional[Route]:
    """The feature `text` means, as the canonical phrase its rule understands; None when it is not clear (the caller falls through as before)."""
    if chooser is None or not getattr(chooser, "ready", False):
        return None
    r = _classify(chooser, text, text)
    if r is not None and r.label in ALWAYS_ASK:
        r.sure = False
    if r is None:
        words = (text or "").split()
        if len(words) > 5:
            h = _classify(chooser, " ".join(words[:5]), text)
            if h is not None and h.label in HEAD_LABELS and h.score >= chooser.accept + 0.1 and h.margin >= 0.1:
                return h
    return r


def _classify(chooser, text: str, said: str) -> Optional[Route]:
    """`text` is what the encoder reads; `said` is the whole line the builders take their slots from."""
    v = chooser.classify(text)
    if not v.label or v.label == "none" or v.label not in BUILD:
        # Close between two features about the same thing: say so and let the caller ask which.
        ranked = sorted(((k, s) for k, s in v.scores.items() if k != "none"), key=lambda kv: -kv[1])
        if len(ranked) >= 2 and ranked[0][1] >= chooser.accept + 0.1 and ranked[0][1] - v.scores.get("none", 0.0) >= 0.03:
            a, b = ranked[0][0], ranked[1][0]
            if any(a in g and b in g for g in SIBLINGS) and ranked[0][1] - ranked[1][1] < chooser.margin and a in BUILD and b in BUILD:
                pa, pb = BUILD[a](said), BUILD[b](said)
                if pa and pb:
                    return Route(a, pa, ranked[0][1], ranked[0][1] - ranked[1][1], b, pb, sure=False)
                if pa or pb:                     # only one of the two can take its slots from this line: that one is offered
                    return Route(a if pa else b, pa or pb, ranked[0][1], ranked[0][1] - ranked[1][1], b if pa else a, None, sure=False)
        return None
    phrase = BUILD[v.label](said)
    if not phrase:
        # The best feature cannot take its slots from this line (a calendar entry needs a time); a close sibling that can ("remember the dentist on friday" is a reminder) is offered, not guessed.
        for k, sc in sorted(((k, s2) for k, s2 in v.scores.items() if k not in ("none", v.label)), key=lambda kv: -kv[1])[:2]:
            if k in BUILD and any(v.label in g and k in g for g in SIBLINGS) and v.score - sc < 2 * chooser.margin and sc >= chooser.accept + 0.1:
                alt = BUILD[k](said)
                if alt:
                    return Route(k, alt, sc, v.score - sc, v.label, None, sure=False)
        return None
    ranked = sorted(((k, s) for k, s in v.scores.items() if k not in ("none", v.label)), key=lambda kv: -kv[1])
    runner = ranked[0][0] if ranked else None
    sure = True
    if runner is not None and any(v.label in g and runner in g for g in SIBLINGS) and v.margin < 2 * chooser.margin:
        sure = False
    if v.label in EFFECT and v.score < chooser.accept + 0.08:
        sure = False
    if not sure and v.score < chooser.accept + 0.1:
        return None                                  # a weak match is not worth interrupting for: an ordinary line goes on as it always did
    return Route(v.label, phrase, v.score, v.margin, runner, BUILD[runner](said) if runner and runner in BUILD else None, sure)


# Computer control, the page in front, installed apps, can-it-run, what left this computer and learn-from-the-web, reached by meaning too (meaning_more.py).
from . import meaning_more as _more  # noqa: E402

SEEDS.update(_more.SEEDS)
BUILD.update(_more.BUILD)
EFFECT |= _more.EFFECT
SIBLINGS.extend(_more.SIBLINGS)
NONE.extend(_more.NONE)


# What is said about or after a control action, a key pressed until something shows, reading the screen or a list, a mood face (meaning_ctl.py).
from . import meaning_ctl as _ctl  # noqa: E402

SEEDS.update(_ctl.SEEDS)
BUILD.update(_ctl.BUILD)
EFFECT |= _ctl.EFFECT
SIBLINGS.extend(_ctl.SIBLINGS)
NONE.extend(_ctl.NONE)

# The memory front desk and the 1 Dec manual / planning / learning labels (meaning_mem.py).
from . import meaning_mem as _mem  # noqa: E402

SEEDS.update(_mem.SEEDS)
BUILD.update(_mem.BUILD)
EFFECT |= _mem.EFFECT
SIBLINGS.extend(_mem.SIBLINGS)
NONE.extend(_mem.NONE)

# The JARVIS-direction features (meaning_jarvis.py): action ledger, recommender, anticipation, delegation, scenes.
from . import meaning_jarvis as _jv  # noqa: E402
SEEDS.update(_jv.SEEDS)
BUILD.update(_jv.BUILD)
EFFECT |= _jv.EFFECT
SIBLINGS.extend(_jv.SIBLINGS)
NONE.extend(_jv.NONE)
