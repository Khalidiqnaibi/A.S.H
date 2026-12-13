"""
src/daemon/learn/maker.py

C3 and C4 of documentation/plan-2026-11-30-remaining.md, for the person building things where some parts do not arrive: a profile (what can't be had here, a budget, where) checked against every thing they
think of buying, and a list of the parts on hand (salvaged, spare) that a build is matched to -- "what can I build with what I have".

    Maker(path)
      .cant_get(phrase) / .have(parts) / .budget(n) / .place(text)        what the person said
      .check_buy(thing)           "that's on your can't-get list" | "over your budget" | None
      .builds()                   [(name, needs, missing)] from the parts on hand, best first
    parse_cant_get(text) / parse_have(text) / parse_budget(text) / parse_buy(text)
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

_LEAD = r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:so|and|also|okay|ok|oh)[,\s]+)*(?:please\s+)?(?:remember\s+(?:that\s+)?)?"
_CANT = re.compile(_LEAD + r"(?:i\s+can(?:'|no)?t\s+(?:get|buy|order|find)|(?:i\s+)?(?:can(?:'|no)?t|cannot)\s+(?:get|buy|order|find)|nobody\s+(?:sells|ships)|there(?:'s|\s+is)\s+no\s+way\s+to\s+(?:get|buy))\s+(?P<w>[\w ,&/'-]{3,80}?)\s*(?:here|where\s+i\s+live|in\s+my\s+(?:country|city|town))?\W*$|"
                   + _LEAD + r"(?P<w2>[\w ,&/'-]{3,80}?)\s+(?:doesn'?t|don'?t|does\s+not|do\s+not|never)\s+(?:arrive|ship|get\s+(?:here|delivered)|reach\s+(?:me|here))(?:\s+(?:here|to\s+me|where\s+i\s+live))?\W*$", re.I)
_HAVE = re.compile(_LEAD + r"(?:i\s+(?:have|got|salvaged|found|own|kept)|i've\s+(?:got|salvaged|found)|add\s+to\s+my\s+parts(?:\s+box)?:?)\s+(?P<w>.{4,160}?)(?:\s+(?:lying\s+around|in\s+(?:a|my)\s+(?:box|drawer)|as\s+spare\s+parts?|spare|to\s+build\s+with|for\s+(?:a\s+)?project))\W*$", re.I)
_BUDGET = re.compile(_LEAD + r"(?:my\s+)?(?:budget|limit)\s+(?:for\s+(?:this|parts|projects?)\s+)?is\s+(?:about\s+|around\s+)?[$€£]?\s*(?P<n>\d{1,6})(?:\s*(?:dollars?|usd|jd|dinars?|euros?|pounds?|bucks))?\W*$", re.I)
_BUY = re.compile(_LEAD + r"(?:(?:should|can|could|may)\s+i|(?:i\s+(?:want|plan|am\s+going|'m\s+going|will)\s+to)|is\s+it\s+ok(?:ay)?\s+to)\s+(?:buy|order|get)\s+(?:an?\s+|the\s+|some\s+)?(?P<w>[\w ,&/'-]{2,80}?)(?:\s+(?:from|on|off)\s+(?P<where>[\w. ]{2,40}?))?(?:\s+(?:for|at)\s+[$€£]?\s*(?P<p>\d{1,6}))?\W*$", re.I)

# What can be built from what, for someone with a drawer of salvaged parts. Words are matched against the parts on hand.
BUILDS: List[Tuple[str, List[str]]] = [
    ("a line-following robot", ["motor", "sensor", "battery", "board"]),
    ("a phone-controlled car", ["motor", "bluetooth", "battery"]),
    ("a smart plug", ["relay", "wifi"]),
    ("a plant-watering alarm", ["sensor", "buzzer", "battery"]),
    ("a door-open alarm", ["switch", "buzzer", "battery"]),
    ("a small LED lamp", ["led", "battery", "switch"]),
    ("a servo-driven desk pointer", ["servo", "board", "battery"]),
    ("a temperature logger", ["sensor", "board", "display"]),
    ("a wireless doorbell", ["buzzer", "radio", "battery"]),
    ("a USB fan", ["motor", "usb", "switch"]),
]
_SYN = {"motor": ["motor", "dc motor", "stepper"], "sensor": ["sensor", "ldr", "ultrasonic", "ir ", "thermistor", "dht"], "battery": ["battery", "cell", "18650", "lipo", "power bank"],
        "board": ["arduino", "esp", "raspberry", "pico", "microcontroller", "board", "stm32", "nano"], "bluetooth": ["bluetooth", "hc-05", "hc05", "esp32"], "relay": ["relay"],
        "wifi": ["wifi", "wi-fi", "esp8266", "esp32", "esp-01"], "buzzer": ["buzzer", "speaker", "piezo"], "switch": ["switch", "button", "reed"], "led": ["led", "light"],
        "servo": ["servo"], "display": ["display", "lcd", "oled", "screen"], "radio": ["radio", "433", "rf ", "nrf"], "usb": ["usb", "charger", "cable"]}


def parse_cant_get(text: str) -> Optional[str]:
    m = _CANT.match((text or "").strip())
    if m:
        w = (m.group("w") or m.group("w2") or "").strip(" .,")
        if w and not re.match(r"(?:over|through|used|along|away|by|to|into|back|around|ahead)\b", w, re.I) and not re.fullmatch(r"(?:it|that|this|them|anything|nothing|enough)", w, re.I):
            return w
    return None


def parse_have(text: str) -> Optional[List[str]]:
    m = _HAVE.match((text or "").strip())
    if not m:
        return None
    parts = [re.sub(r"^(?:an?|the|some|two|three|four|five|old)\s+", "", p.strip(" .")) for p in re.split(r"\s*,\s*(?:and\s+)?|\s+and\s+", m.group("w")) if p.strip(" .")]
    return parts[:12] or None


def parse_budget(text: str) -> Optional[int]:
    m = _BUDGET.match((text or "").strip())
    return int(m.group("n")) if m else None


def parse_buy(text: str) -> Optional[Dict[str, Any]]:
    m = _BUY.match((text or "").strip())
    if not m:
        return None
    return {"thing": m.group("w").strip(" ."), "where": (m.group("where") or "").strip(), "price": int(m.group("p")) if m.group("p") else None}


class Maker:
    def __init__(self, path: Optional[str] = None):
        self.path = path
        self.d: Dict[str, Any] = {"cant": [], "have": [], "budget": None}
        if path and os.path.exists(path):
            try:
                self.d.update(json.load(open(path, encoding="utf-8")))
            except (OSError, ValueError):
                pass

    def save(self) -> None:
        if not self.path:
            return
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            tmp = self.path + ".tmp"
            json.dump(self.d, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
            os.replace(tmp, self.path)
        except OSError:
            pass

    def cant_get(self, phrase: str) -> None:
        if phrase.lower() not in [x.lower() for x in self.d["cant"]]:
            self.d["cant"].append(phrase)
            self.save()

    def have(self, parts: List[str]) -> None:
        for p in parts:
            if p.lower() not in [x.lower() for x in self.d["have"]]:
                self.d["have"].append(p)
        self.save()

    def budget(self, n: int) -> None:
        self.d["budget"] = n
        self.save()

    def check_buy(self, thing: str, where: str = "", price: Optional[int] = None) -> Optional[str]:
        t = (thing + " " + where).lower()
        abroad = re.search(r"amazon|aliexpress|ebay|banggood|temu|adafruit|sparkfun|mouser|digikey|digi-key|taobao|shein|\.com\b", where.lower())
        for c in self.d["cant"]:
            if abroad and re.search(r"import|abroad|overseas|international|foreign|online", c.lower()):
                return f"You told me {c} don't reach you, and {where} ships from abroad, so it may never arrive. Want me to look at what you could build from your own parts instead?"
        for c in self.d["cant"]:
            words = [w for w in re.findall(r"[a-z0-9]{3,}", c.lower()) if w not in ("from", "here", "the", "and", "any")]
            if words and any(w in t for w in words):
                return f"You told me you can't get {c} where you are, so that one may not arrive. Want me to look at what you could build from your own parts instead?"
        if price is not None and self.d.get("budget") and price > self.d["budget"]:
            return f"That's {price}, over the {self.d['budget']} you set as your budget."
        return None

    def builds(self) -> List[Tuple[str, List[str], List[str]]]:
        have = " ".join(self.d["have"]).lower() + " "
        out = []
        for name, needs in BUILDS:
            missing = [n for n in needs if not any(s in have for s in _SYN.get(n, [n]))]
            out.append((name, needs, missing))
        out.sort(key=lambda x: (len(x[2]), x[0]))
        return out

    def say_builds(self) -> str:
        if not self.d["have"]:
            return "I don't know what parts you have yet. Tell me like “I have a servo, a battery and an old phone in a box”."
        rows = self.builds()
        ready = [n for n, _, m in rows if not m]
        close = [(n, m) for n, _, m in rows if len(m) == 1][:3]
        out = []
        if ready:
            out.append("You could build " + ", ".join(ready[:4]) + " with what you have.")
        if close:
            out.append("One part short: " + "; ".join(f"{n} (needs a {m[0]})" for n, m in close) + ".")
        return " ".join(out) or "With those parts alone I can't match a build yet -- tell me more of what is in the box."
