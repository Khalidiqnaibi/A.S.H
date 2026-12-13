"""
src/daemon/selfaware/selfknow.py

ASH knows what it is running on, and does not claim what is not so.

    facts(rt)                      a dictionary read from the live runtime: the model, whether the face / camera / screen / microphone / voice are on, how much it remembers
    asks(text) -> topic            "what model are you running", "what can you see right now", "can you hear me", "what are you running on" -> answered from facts(), no model
    answer(topic, facts)           one honest sentence
    ungrounded(reply, facts)       a model answer that says ASH sees / hears / is looking at something it cannot right now -> what to say instead (None when the claim is fine)
    model_change(old, new)         "I'm running on X now; last time it was Y." -- said once, when the model ASH thinks with changed since it last ran (a flip was seen on 28 Nov)

Nothing here needs a model or the network.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional


def facts(rt) -> Dict[str, Any]:
    ash = getattr(rt, "ash", None)
    llm = getattr(ash, "llm", None)
    gate = getattr(rt, "gate", None)
    priv = getattr(rt, "privacy", None)
    looking = getattr(rt, "looking", None)
    cam = False
    try:
        cam = bool(looking is not None and getattr(looking, "camera_on", None) and looking.camera_on())
    except Exception:
        cam = False
    store = getattr(getattr(ash, "episodic_memory", None), "store", None)
    try:
        n_eps = len(store.all()) if store is not None else 0
    except Exception:
        n_eps = 0
    ents = getattr(getattr(getattr(ash, "entity_memory", None), "store", None), "entities", None) or {}
    return {
        "model": str(getattr(llm, "_ollama_model", "") or ""),
        "light_model": str(getattr(llm, "_light_model", "") or ""),
        "face": getattr(rt, "face", None) is not None,
        "camera": cam,
        "screen": bool(getattr(rt, "desktop", None) is not None),
        "muted": bool(getattr(gate, "muted", False)),
        "paused": bool(getattr(priv, "paused", False)),
        "episodes": n_eps, "entities": len(ents),
        "tabs": getattr(getattr(getattr(rt, "periphery", None), "sensors", None), "get", lambda _k: None)("browser_tabs") is not None,
    }


_BASE = r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:so|ok(?:ay)?|and)[,\s]+)?"
def _t(alts: str):
    return re.compile(_BASE + r"(?:" + alts + r")\W*$", re.I)


_TOPICS = [
    ("model", _t(r"(?:what|which)\s+(?:model|llm|brain|ai)\s+(?:are\s+you\s+(?:running|using|on|thinking\s+with)|do\s+you\s+(?:use|run\s+on)|is\s+(?:this|that|answering(?:\s+me)?))|"
                r"(?:tell\s+me\s+)?(?:what|which)\s+(?:model|llm)\s+you\s+(?:run|use)(?:\s+on)?|"
                r"what\s+are\s+you\s+(?:running|thinking)\s+(?:on|with)")),
    ("see", _t(r"(?:what|who)\s+(?:can|are\s+you\s+able\s+to|do)\s+(?:you\s+)?(?:see|look\s+at)(?:\s+(?:right\s+)?now)?|can\s+you\s+see\s+(?:me|my\s+screen|anything|right\s+now)|are\s+you\s+(?:watching|looking\s+at)\s+(?:me|my\s+screen)")),
    ("hear", _t(r"(?:can|did|do)\s+you\s+(?:hear|listen\s+to|get)\s+(?:me|us|anything|that|what\s+i\s+(?:said|just\s+said))(?:\s+(?:right\s+)?now)?|are\s+you\s+listening(?:\s+to\s+(?:me|us))?(?:\s+(?:right\s+)?now)?|is\s+(?:your|the)\s+(?:mic|microphone)\s+(?:on|working|live)")),
    ("extension", _t(r"(?:how\s+(?:do|can|could|would)\s+(?:i|we)\s+(?:connect|install|set\s*up|add|get|load|turn\s+on|enable)\s+(?:the|your|that|this)\s+(?:ash\s+)?(?:tabs?\s+|browser\s+)?extension|"
                     r"(?:what|which)\s+(?:is\s+(?:the|that|this)\s+)?(?:ash\s+)?(?:tabs?\s+|browser\s+)?extension|"
                     r"is\s+(?:the|your)\s+(?:ash\s+)?(?:tabs?\s+|browser\s+)?extension\s+(?:connected|installed|on|working|loaded)|"
                     r"(?:where|how)\s+(?:is|do\s+i\s+find)\s+(?:the|your)\s+(?:ash\s+)?(?:tabs?\s+|browser\s+)?extension)")),
    ("state", _t(r"(?:what|how)\s+(?:are\s+you|is\s+your\s+setup)\s+(?:set\s+up|configured)|what(?:'?s|\s+is|\s+do\s+you\s+have)\s+(?:switched\s+on|turned\s+on|on)(?:\s+right\s+now)?")),
]


def asks(text: str) -> Optional[str]:
    t = (text or "").strip()
    if not t or len(t) > 80:
        return None
    for name, rx in _TOPICS:
        if rx.match(t):
            return name
    return None


def answer(topic: str, f: Dict[str, Any]) -> str:
    if topic == "model":
        if not f["model"]:
            return "I can't tell which model is answering from here."
        light = f" (and {f['light_model']} for quick things)" if f["light_model"] and f["light_model"] != f["model"] else ""
        return f"I'm thinking with {f['model']}{light} -- but most of what I do is rules and memory, not the model."
    if topic == "see":
        if f["paused"]:
            return "No -- privacy is on, so I'm not looking at anything."
        parts = []
        parts.append("the camera is on" if f["camera"] else "the camera is off")
        parts.append("I can read your screen when you ask" if f["screen"] else "I have no screen access here")
        how = "" if f["camera"] else " Say \u201clook around\u201d and I'll take one picture" + (", or \u201cwhat's on my screen\u201d and I'll read it." if f["screen"] else ".")
        return "Right now " + " and ".join(parts) + "." + how        # 4 Dec: "What do you see?" with both off went to the model, which made something up
    if topic == "hear":
        if f["paused"] or f["muted"]:
            return "No -- the microphone is off." if f["muted"] else "No -- privacy is on."
        return "Yes, I'm listening."
    if topic == "extension":
        if f.get("tabs"):
            return ("The ASH tabs extension feeds me what's open in your browser, and the sensor is on -- if \u201cswitch to the X tab\u201d fails, check the extension is loaded "
                    "(its page is chrome://extensions, or opera://extensions in Opera).")
        return ("The ASH tabs extension lets me see and switch your browser's tabs. To connect it: 1) open your browser's extensions page (chrome://extensions, or opera://extensions), "
                "2) turn on Developer mode, 3) choose Load unpacked and pick the folder extension/ash-tabs inside my folder, 4) set sensors, browser_tabs, enabled to true in daemon.json "
                "and restart me. I write the port and token for it myself.")
    if topic == "state":
        bits = [f"model {f['model'] or 'unknown'}", "face on" if f["face"] else "no face", "camera on" if f["camera"] else "camera off",
                "microphone off" if f["muted"] else "microphone on", f"{f['episodes']} episodes and {f['entities']} people and things remembered"]
        return "Right now: " + ", ".join(bits) + "."
    return ""


# ---------------------------------------------------------------------------------------------------------------------------- claims
_SEE_CLAIM = re.compile(r"\bI\s+(?:can\s+see|am\s+seeing|'m\s+seeing|can\s+tell\s+from\s+(?:the|your)\s+(?:camera|screen))\s+(?:you(?![’']|\s+(?:are|have|had|were|want|mean|said|think|feel|need|know|seem)\b)|your\s+(?:face|screen|desk|room|hands)|that\s+you|the\s+(?:screen|room))\b|"
                        # a bare "I see you ..." is usually "I understand" (30 Nov: "I see you've been ..." was replaced by 'I can't see you right now -- the camera is off'): only when what follows is not a clause
                        r"\bI\s+see\s+(?:you(?![’']|\s+(?:are|have|had|were|want|mean|said|think|feel|need|can|could|will|would|do|did|just|really|might|may|must|should|know|like|seem)\b)|your\s+(?:face|screen|desk|room|hands))\b|"
                        r"\bI'?m\s+(?:looking|watching)\s+(?:at\s+)?(?:you|your\s+(?:screen|face))\b|\bthrough\s+(?:the|your)\s+camera\b", re.I)
_HEAR_CLAIM = re.compile(r"\bI\s+(?:can\s+hear|heard|am\s+hearing|'m\s+hearing)\s+(?:you|your\s+voice|that|the\s+music|someone)\b", re.I)


_OPEN_CLAIM = re.compile(r"\bI(?:'ve|\s+have)?\s+(?:just\s+|already\s+|now\s+)?(?:opened|launched|started|closed|switched\s+to|minimi[sz]ed|maximi[sz]ed|muted|unmuted|turned\s+(?:on|off)|set\s+the\s+volume)\b", re.I)
# 8 Dec 15:21 "Understood. I'll switch to Gemini now." (nothing switched) and 15:05 "I see you've been clicking around" (nothing was watched):
_WILL_CLAIM = re.compile(r"^\W*(?:understood|okay|ok|sure|got\s+it|alright)[.,!]*\s+(?:I(?:'ll|\s+will)|let\s+me)\s+(?:now\s+|just\s+)?(?:switch|open|launch|close|click|press|mute|unmute|minimi[sz]e|maximi[sz]e|go\s+to|scroll|search|play)\b", re.I)
_WATCH_CLAIM = re.compile(r"\bI\s+(?:see|notice|can\s+tell|noticed)\s+(?:that\s+)?you(?:'ve|\s+have|\s+were|\s+are)\s+(?:been\s+)?(?:clicking|typing|working|scrolling|browsing|using|switching|opening)\b", re.I)
_REMEMBER_CLAIM = re.compile(r"\bI\s+(?:do\s+)?(?:remember|recall)\s+(?:that\s+|when\s+|how\s+|you\s+|your\s+)?(?P<what>[^.?!]{6,160})", re.I)
_STOP = {"that", "this", "with", "have", "were", "when", "what", "your", "about", "from", "they", "them", "then", "there", "told", "said", "just", "like", "also", "very", "really"}


def _content_words(t: str):
    return [w for w in re.findall(r"[a-z0-9]{4,}", (t or "").lower()) if w not in _STOP]


def ungrounded(reply: str, f: Dict[str, Any], recall=None) -> Optional[str]:
    """`recall(words)` says whether memory holds anything about those words; with it, "I remember you said X" is checked against what is kept."""
    r = reply or ""
    if _SEE_CLAIM.search(r) and not f.get("camera"):
        return "I can't see you right now -- " + answer("see", f)[len("Right now "):] if not f.get("paused") else "I can't see anything -- privacy is on."
    if _HEAR_CLAIM.search(r) and (f.get("muted") or f.get("paused")):
        return "I can't hear anything right now -- the microphone is off."
    if _WATCH_CLAIM.search(r):
        return "I haven't been watching what you do -- I only look at the screen when you ask me to."
    if _OPEN_CLAIM.search(r) or _WILL_CLAIM.search(r):
        return "I haven't done that -- nothing ran. Say it as a command (“open chrome”, “mute the mic”) and I will."
    m = _REMEMBER_CLAIM.search(r)
    if m and not re.search(r"\b(?:earlier|just\s+(?:now|said)|a\s+(?:moment|minute)\s+ago|this\s+(?:chat|conversation)|you\s+just)\b", r, re.I) and (f.get("episodes", 1) == 0 or (recall is not None and _content_words(m.group("what")) and not recall(_content_words(m.group("what"))))):
        return "I don't actually have that in my memory -- I'd be guessing. Tell me again and I'll keep it."
    return None


def model_change(old: str, new: str) -> str:
    old, new = (old or "").strip(), (new or "").strip()
    if not old or not new or old == new:
        return ""
    return f"I'm thinking with {new} now; last time it was {old}."
