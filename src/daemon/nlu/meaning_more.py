"""
src/daemon/nlu/meaning_more.py

The computer-control, page, apps, can-it-run, what-left-this-computer and learn-from-the-web features, reached by MEANING (meaning.py merges this in).

30 Nov: "Click the first video", "Unbose my video", "learn from this video everything it has to offer", "what am I watching", "switch to claude" each depended on a regex written for the phrasings their
author thought of. The coverage rule (coverage.py) says a feature may not be added by wording alone: these have example sentences, a builder that turns the line into the canonical phrase the existing rule
already understands, and ordinary sentences about the same topics ("I scrolled down the page and it lagged") that must NOT be taken. The regex handlers stay as the fall back; they stop being the router.
"""

from __future__ import annotations

import re
from typing import Callable, Dict, List, Optional


def _ord(text: str) -> Optional[str]:
    m = re.search(r"\b(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|last|(?:\d{1,2})(?:st|nd|rd|th))\b", text or "", re.I)
    return f"click the {m.group(1).lower()} result" if m else None


def _pl(text: str) -> Optional[str]:
    from ..devices.player import canon
    return canon(text)


def _fixed(phrase: str) -> Callable[[str], Optional[str]]:
    return lambda text: phrase


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip(" .?!,'\"")).strip()


_POLITE = re.compile(r"^(?:(?:hey\s+)?ash[,\s]+)?(?:(?:please|can\s+you|could\s+you|would\s+you|i\s+want\s+you\s+to|i\s+need\s+you\s+to|i'd\s+like\s+you\s+to)\s+)*", re.I)


def _canrun(text: str) -> Optional[str]:
    """'will cyberpunk run on this laptop' / 'is my pc good enough for elden ring' / 'can this thing handle valorant' -> 'can my pc run <the game>'; None without a name."""
    t = _clean(_POLITE.sub("", text or ""))
    for rx in (r"(?:will|would|does|can|could)\s+(?P<g>.+?)\s+(?:even\s+)?(?:run|work|play)\s+(?:(?:well|okay|ok|fine|smoothly|properly|decently|at\s+all)\s+)?(?:on|with)\s+(?:my|this|the)\b.*",
               r"(?:can|could|will|would)\s+(?:my|this|the)\b.*?\s+(?:run|handle|play|cope\s+with|manage)\s+(?P<g>.+)",
               r"(?:is|are)\s+(?:my|this|the)\b.*?\s+(?:good|powerful|fast|strong)\s+enough\s+(?:for|to\s+run|to\s+play)\s+(?P<g>.+)",
               r"(?:can|could)\s+i\s+(?:even\s+)?(?:run|play)\s+(?P<g>.+?)(?:\s+on\s+(?:my|this)\b.*)?",
               r"(?:does|do)\s+(?:my|this)\b.*?\s+meet\s+the\s+(?:system\s+)?requirements\s+(?:for|of)\s+(?P<g>.+)"):
        m = re.match(rx + "$", t, re.I)
        if m:
            g = _clean(re.sub(r"\s+(?:on|with)\s+(?:my|this|the)\b.*$", "", m.group("g"), flags=re.I))
            g = re.sub(r"^(?:the\s+)?(?:game\s+)?", "", g, flags=re.I)
            if g and len(g.split()) <= 6 and not re.fullmatch(r"(?:it|that|this|games?|anything|stuff)", g, re.I):
                return f"can my pc run {g}"
    return None


def _apps(text: str) -> Optional[str]:
    return "what games do I have" if re.search(r"\bgames?\b|\bsteam\b|\bepic\b", text or "", re.I) else "what apps do I have installed"


def _app_target(text: str) -> str:
    t = _clean(_POLITE.sub("", text or ""))
    m = re.search(r"(?:to|over\s+to|up|into|back\s+to|onto|on|let\s+me\s+see|show\s+me|get\s+me|put)\s+(?:the\s+)?(?P<a>[\w][\w .'&+-]{1,28}?)(?:\s+(?:app|window|program|please|now|for\s+me|in\s+front))*$", t, re.I)
    return _clean(m.group("a")) if m else ""


def _switch(text: str) -> Optional[str]:
    a = _app_target(text)
    return f"switch to {a}" if a and not re.fullmatch(r"(?:it|that|this|there|here|screen|page|tab)", a, re.I) else None


def _graph(text: str) -> Optional[str]:
    """'how is omar connected to the chip project' / 'what links lieth and my sister' / 'how do I know omar' -> 'how is X connected to Y' (Y is 'me' when only one thing is named)."""
    t = _clean(_POLITE.sub("", text or ""))
    for rx in (r"(?:how|in\s+what\s+way)\s+(?:is|are)\s+(?P<a>.+?)\s+(?:connected|related|linked|tied)\s+(?:to|with)\s+(?P<b>.+)",
               r"(?:what|which)\s+(?:connects|links|ties|relates)\s+(?P<a>.+?)\s+(?:and|with|to)\s+(?P<b>.+)",
               r"(?:is\s+there|what(?:'s|\s+is)\s+the)\s+(?:a\s+)?(?:link|connection|relationship|relation)\s+between\s+(?P<a>.+?)\s+and\s+(?P<b>.+)",
               r"how\s+do\s+i\s+know\s+(?P<a>.+)(?P<b>)"):
        m = re.match(rx + "$", t, re.I)
        if m:
            a, b = _clean(m.group("a")), _clean(m.group("b")) or "me"
            a, b = re.sub(r"^(?:the\s+)?", "", a, flags=re.I), re.sub(r"^(?:the\s+)?", "", b, flags=re.I)
            if a and b and len(a.split()) <= 4 and len(b.split()) <= 4:
                return f"how is {a} connected to {b}"
    return None


def _learn(text: str) -> Optional[str]:
    """'go and study push down automata' / 'I want you to research how a stack works online' -> 'learn about push down automata'."""
    t = _clean(_POLITE.sub("", text or ""))
    m = re.search(r"(?:learn|study|research|figure\s+out|find\s+out|look\s+into|read\s+up\s+on|get\s+to\s+know|get\s+(?:yourself\s+)?up\s+to\s+speed\s+on|teach\s+yourself)\s+(?:about\s+|more\s+about\s+|on\s+|how\s+to\s+|how\s+|what\s+)?(?P<x>.+)", t, re.I)
    if not m:
        return None
    x = re.sub(r"\s+(?:from|on|using|through)\s+(?:google|the\s+(?:web|internet)|online)\b.*$|\s+online$", "", m.group("x"), flags=re.I)
    x = re.sub(r"^(?:go\s+and\s+|to\s+)", "", _clean(x), flags=re.I)
    x = re.sub(r"\s*(?:,\s*)?(?:and\s+)?(?:then\s+)?(?:tell|show|explain)\s+me.*$", "", x, flags=re.I)
    if not x or len(x.split()) > 12 or re.fullmatch(r"(?:it|that|this|video|page|something|anything)", x, re.I):
        return None
    return f"learn about {x}"


SEEDS: Dict[str, List[str]] = {
    "ctl_fullscreen": ["make it full screen", "go fullscreen", "fill the whole screen with it", "can you expand this to the entire display", "I want the video to take up the whole screen", "put this in full screen mode"],
    "ctl_scroll_down": ["scroll down", "move further down the page", "go down a bit", "show me what's lower on the page", "I need to see the rest of this page", "keep going down"],
    "ctl_scroll_up": ["scroll up", "go back up the page", "take me to the top of the page", "move up a little", "show me what was above", "head back to the top"],
    "ctl_newtab": ["open a new tab", "give me a fresh tab", "I need another tab", "start a blank tab for me", "put a new tab next to this one"],
    "ctl_closetab": ["close this tab", "get rid of this tab", "shut the current tab", "I'm done with this tab, close it", "kill this tab"],
    "ctl_number": ["number the screen", "what can I click on here", "label the buttons and links", "show me what's clickable", "list the things I can press on this page", "put numbers on the links", "what on this screen can I press", "which things here can I press on"],
    "dictate": ["start dictating", "I want to dictate something", "type what I say", "take down everything I say", "switch to dictation mode", "write out my words as I speak",
                "I'll talk and you type it all out", "turn my speech into typed text", "keep typing whatever I say from now on"],
    "watch_what": ["what am I watching", "what video is this", "which show is playing right now", "what's this I'm looking at on the screen", "tell me what this video is called", "what is currently playing in front of me",
                   "what's the name of this clip", "which movie have I got on", "what episode is this"],
    "watch_who": ["who made this video", "which channel is this", "who uploaded this", "whose video am I watching", "who is the creator of this clip", "what channel posted this one"],
    "watch_save": ["save this video", "bookmark this one", "keep this video for later", "remember this video for me", "note down this video so I can come back to it", "add this video to my list"],
    "watch_gist": ["summarize this video", "what is this video about", "give me the gist of this clip", "sum up what this lecture covers", "what does this tutorial teach", "tell me what's in this video"],
    "pl_ord": ["open the second video", "play the third one", "go to the first result", "watch the last recommendation", "click the fourth link", "pick the fifth suggestion on the page", "choose the second title on the screen"],
    "pl_like": ["give this video a thumbs up", "like this video for me", "hit the like button", "smash that like", "I enjoyed this, thumbs up", "leave a like on this one"],
    "pl_sub": ["subscribe to this channel", "hit subscribe for me", "follow this channel", "I want to subscribe to him", "press the subscribe button", "sign me up to this creator"],
    "pl_speed": ["make the video play faster", "speed it up a bit", "slow the video down", "play it a little slower", "go at one and a half speed", "this is too slow, speed up the video"],
    "pl_cc": ["turn on the subtitles", "show the captions", "switch the captions off", "I can't hear it, put the subtitles on", "hide the subtitles", "enable closed captions on the video"],
    "pl_seek": ["go back ten seconds", "rewind the video thirty seconds", "skip ahead a minute", "jump forward twenty seconds", "I missed that, go back a bit", "fast forward half a minute", "replay the last few seconds"],
    "pl_theater": ["switch to theater mode", "make the video wider", "put it in cinema mode", "go to theatre view", "widen the player"],
    "apps_list": ["what apps do I have installed", "which games are on this computer", "list the programs on my pc", "show me my installed applications", "do I have any games installed", "what software is on this machine"],
    "canrun": ["can my pc run cyberpunk", "will elden ring run on this laptop", "is my computer good enough for the new gta", "could this machine handle minecraft", "does my pc meet the requirements for valorant", "can I play starfield on this",
              "would this laptop cope with a big game like doom", "is this machine powerful enough to play red dead", "my computer is old, will it handle the new call of duty", "is my graphics card strong enough for hogwarts legacy", "do I have the specs to run diablo", "think my computer can manage the witcher"],
    "net_sent": ["what did you send out today", "did you go online today", "what has left this computer", "what have you looked up on the internet", "have you sent anything over the network today", "show me what you asked the web",
                 "what information did you share with websites today", "which sites did you contact", "was anything of mine transmitted over the internet", "tell me every request you made to the web"],
    "app_switch": ["go to chrome", "bring up spotify", "jump over to discord", "take me back to word", "switch to the claude app", "let me see my browser", "change over to visual studio code",
                   "hop into notepad", "get me to the file explorer", "I want to be in excel now", "put the calculator in front"],
    "graph_path": ["how is omar connected to the chip project", "what links lieth and my sister", "is there a connection between khalid and linda", "how do I know omar", "what's the relationship between omar and lieth",
                   "in what way are my cousin and the chip project related", "how are linda and the robotics club tied together"],
    "learn_web": ["go and study push down automata", "I want you to research how a stack works", "look into logic gates online", "find out how matrix multiplication can be faster", "read up on turing machines for me", "learn about finite automata from the web",
                  "do a bit of research on binary trees", "do some reading up on sorting algorithms", "go research how compilers work", "get yourself up to speed on compilers", "I'd like you to understand how dns works, look it up", "teach yourself about neural networks"],
}

BUILD: Dict[str, Callable[[str], Optional[str]]] = {
    "ctl_fullscreen": _fixed("full screen"), "ctl_scroll_down": _fixed("scroll down"), "ctl_scroll_up": _fixed("scroll up"), "ctl_newtab": _fixed("new tab"), "ctl_closetab": _fixed("close this tab"),
    "ctl_number": _fixed("number the screen"), "dictate": _fixed("start dictating"), "watch_what": _fixed("what am I watching"), "watch_who": _fixed("who made this video"),
    "watch_save": _fixed("save this video"), "watch_gist": _fixed("summarize this video"), "apps_list": _apps, "canrun": _canrun, "net_sent": _fixed("what did you send out today"),
    "app_switch": _switch, "learn_web": _learn, "graph_path": _graph,
    "pl_ord": _ord, "pl_like": lambda t: "like this video", "pl_sub": lambda t: "subscribe to this channel", "pl_speed": _pl,
    "pl_cc": lambda t: _pl(t), "pl_seek": lambda t: _pl(t), "pl_theater": _pl,
}

# Closing a tab changes what is on the screen; the others look, say, or move the view. Confirmed when the match is not certain.
EFFECT = {"pl_ord", "pl_like", "pl_sub", "ctl_closetab", "ctl_newtab", "dictate", "app_switch", "learn_web"}
SIBLINGS = [{"pl_speed", "pl_seek"}, {"pl_like", "pl_sub"}, {"ctl_scroll_down", "ctl_scroll_up"}, {"ctl_newtab", "ctl_closetab"}, {"watch_what", "watch_who", "watch_save", "watch_gist"}, {"apps_list", "canrun"}, {"app_switch", "ctl_newtab"},
            {"ctl_fullscreen", "ctl_scroll_down"}]

# Ordinary talk about the same things: a request is not a mention.
_TOPICS = ["page", "tab", "video", "channel", "screen", "game", "app", "laptop", "browser"]
_TEMPLATES = ["I scrolled through the {t} for ages last night", "the {t} was so slow yesterday", "my brother loves that {t}", "she told me the {t} crashed again", "we talked about the {t} all evening",
              "I can't believe how good the {t} looked", "he said the {t} was too expensive"]
NONE: List[str] = ([t.format(t=w) for w in _TOPICS for t in _TEMPLATES] + [
    "the screen in the cinema was huge", "we watched it at the cinema last night", "the theatre was packed on friday", "I love the theater, it is so lively", "the player on my team is injured", "that actor is wide awake on stage",
    "I like this video a lot", "he subscribed to ten channels last year", "the subtitles in that movie were badly translated", "my phone speed is so slow today", "go back to bed it is late", "she skipped ahead in the queue",
    "that thumbnail looks like a cartoon", "the theater down the road is closing", "I jumped forward in my career quickly",
    "I watched a documentary about space last week", "the guy who made that movie is a genius", "she saves every receipt for her taxes", "I wish I could learn the piano someday",
    "my cousin studies physics in Berlin", "the internet at my cousin's place is so bad", "I sent my mom a postcard yesterday", "the tab at the restaurant was huge",
    "he switched to a new phone last month", "we need to go to the market before it closes", "that game ran really well on his computer", "I downloaded a lot of apps for the trip"])
