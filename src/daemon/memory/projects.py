"""
src/daemon/memory/projects.py

C5 of documentation/plan-2026-11-30-remaining.md: a project space. A project is a name with the things that belong to it: to-dos, notes, videos and links, people, constraints (what can't be had, a budget).
"Start a project called robot arm", "add to the robot arm project: buy two servos", "note for robot arm: servo torque is 5 kg", "add this video to the robot arm project", "what's in the robot arm project",
"mark buy two servos done in robot arm", "show my projects". One JSON file; nothing leaves the machine.

    Projects(path, clock)
      .create(name) / .find(name) / .add(name, kind, text, extra) / .done(name, text) / .say(name) / .say_all()
    parse(text) -> {"op": "create"|"add"|"show"|"done"|"list", "name", "kind", "text"} | None
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Dict, List, Optional

_LEAD = r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:so|and|also|okay|ok|oh)[,\s]+)*(?:please\s+)?"
_NAME = r"[A-Za-z0-9][\w' .&-]{1,40}?"
_CREATE = re.compile(_LEAD + r"(?:start|create|open|begin|make|set\s+up)\s+(?:a\s+|an\s+)?(?:new\s+)?project\s*(?:called|named|for|on|about|:)?\s*(?P<n>" + _NAME + r")\W*$", re.I)
_ADD_TODO = re.compile(_LEAD + r"add\s+(?:to\s+(?:the\s+)?(?P<n>" + _NAME + r")\s+project|to\s+project\s+(?P<n2>" + _NAME + r"))\s*[:,-]?\s*(?P<t>.{3,200})$", re.I)
_NOTE = re.compile(_LEAD + r"(?:note|remember|jot\s+down)\s+for\s+(?:the\s+)?(?:project\s+)?(?P<n>" + _NAME + r")(?:\s+project)?\s*[:,-]\s*(?P<t>.{3,240})$", re.I)
_VIDEO = re.compile(_LEAD + r"add\s+(?:this|the)\s+(?P<k>video|page|link|tab)\s+to\s+(?:the\s+)?(?:project\s+)?(?P<n>" + _NAME + r")(?:\s+project)?\W*$", re.I)
_SHOW = re.compile(_LEAD + r"(?:what(?:'s|\s+is)\s+(?:in|on)|show\s+(?:me\s+)?|open\s+|list\s+)\s*(?:the\s+)?(?:project\s+)?(?P<n>" + _NAME + r")\s+project\W*$|" + _LEAD + r"(?:show|open)\s+(?:me\s+)?project\s+(?P<n2>" + _NAME + r")\W*$", re.I)
_DONE = re.compile(_LEAD + r"(?:mark|tick|check)\s+(?:off\s+)?[\"“']?(?P<t>.{3,120}?)[\"”']?\s+(?:as\s+)?done\s+(?:in|for|on)\s+(?:the\s+)?(?:project\s+)?(?P<n>" + _NAME + r")(?:\s+project)?\W*$", re.I)
_LIST = re.compile(_LEAD + r"(?:show|list|what\s+are)\s+(?:me\s+)?(?:all\s+)?(?:my\s+)?projects\W*$", re.I)


# What the person is working on, said in passing: 4 Dec 19:17 "I'm working on this diagram for my relational database" and 19:44 "I'm just working on this project for
# my NoSQL class" kept nothing but the words "diagram" and "project", so later answers had lost what it was for. "<thing> for my <project>" is kept as that project.
_WORKING = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:so|and|well|okay|ok)[,\s]+)*(?:i'?m|i\s+am|we'?re|we\s+are)\s+(?:just\s+|still\s+)?(?:working\s+on|making|building|doing|writing|drawing|designing|preparing)"
                      r"\s+(?:this\s+|that\s+|a\s+|an\s+|the\s+|my\s+|some\s+)?(?P<item>[\w .'-]{2,40}?)\s+for\s+(?:my|our|the|a)\s+(?P<proj>[\w .&'-]{2,40}?)(?:\s+(?:now|today|ash))?\W*$", re.I)
# "It's for non relational database class actually": what it is for, corrected.
_FOR_ACTUALLY = re.compile(r"^\W*(?:(?:no|well|oh)[,\s]+)?(?:it'?s|it\s+is|that'?s|this\s+is|its)\s+(?:for|about)\s+(?:my\s+|a\s+|the\s+|our\s+)?(?P<proj>[\w .&'-]{2,40}?)(?:[,\s]+actually|\s+not\s+[\w .'-]{2,40})?\W*$", re.I)


_NOT_A_PROJECT = re.compile(r"^(?:you|me|him|her|them|it|us|fun|now|a\s+while|real|mom|mum|dad|mother|father|brother|sister|wife|husband|girlfriend|boyfriend|son|daughter|family|kids?|friends?|boss|teacher|parents?|grandma|grandpa|aunt|uncle|cousin|partner|dog|cat)\b", re.I)


def working_on(text: str) -> Optional[Dict[str, str]]:
    """'I'm working on this diagram for my relational database' -> {"item": "diagram", "project": "relational database"}; None otherwise."""
    m = _WORKING.match((text or "").strip())
    if not m:
        return None
    item, proj = m.group("item").strip(" ."), m.group("proj").strip(" .")
    if _NOT_A_PROJECT.search(proj):
        return None                                # "a cake for my mom" is for a person, not a project
    return {"item": item, "project": proj}


def corrected_for(text: str) -> Optional[str]:
    """'It's for non relational database class actually' -> 'non relational database class'; None otherwise."""
    m = _FOR_ACTUALLY.match((text or "").strip())
    return m.group("proj").strip(" .") if m and not _NOT_A_PROJECT.search(m.group("proj")) else None


def parse(text: str) -> Optional[Dict[str, str]]:
    t = (text or "").strip()
    if len(t) > 300:
        return None
    if _LIST.match(t):
        return {"op": "list", "name": "", "kind": "", "text": ""}
    m = _DONE.match(t)
    if m:
        return {"op": "done", "name": m.group("n").strip(), "kind": "todo", "text": m.group("t").strip()}
    m = _VIDEO.match(t)
    if m:
        return {"op": "add", "name": m.group("n").strip(), "kind": "video", "text": ""}
    m = _NOTE.match(t)
    if m:
        return {"op": "add", "name": m.group("n").strip(), "kind": "note", "text": m.group("t").strip()}
    m = _ADD_TODO.match(t)
    if m:
        return {"op": "add", "name": (m.group("n") or m.group("n2")).strip(), "kind": "todo", "text": m.group("t").strip()}
    m = _CREATE.match(t)
    if m:
        return {"op": "create", "name": m.group("n").strip(" ."), "kind": "", "text": ""}
    m = _SHOW.match(t)
    if m and not re.match(r"(?:my|all)$", (m.group("n") or m.group("n2") or ""), re.I):
        return {"op": "show", "name": (m.group("n") or m.group("n2")).strip(), "kind": "", "text": ""}
    return None


class Projects:
    def __init__(self, path: Optional[str] = None, clock=time.time):
        self.path, self.clock = path, clock
        self.items: Dict[str, Dict[str, Any]] = {}
        if path and os.path.exists(path):
            try:
                self.items = json.load(open(path, encoding="utf-8"))
            except (OSError, ValueError):
                self.items = {}

    def save(self) -> None:
        if not self.path:
            return
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            tmp = self.path + ".tmp"
            json.dump(self.items, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
            os.replace(tmp, self.path)
        except OSError:
            pass

    def find(self, name: str) -> Optional[str]:
        n = re.sub(r"\s+", " ", (name or "").strip().lower())
        if n in self.items:
            return n
        hits = [k for k in self.items if n and (n in k or k in n)]
        return hits[0] if len(hits) == 1 else None

    def create(self, name: str) -> bool:
        k = re.sub(r"\s+", " ", name.strip().lower())
        if k in self.items:
            return False
        self.items[k] = {"name": name.strip(), "at": round(self.clock(), 1), "todo": [], "note": [], "video": []}
        self.save()
        return True

    def rename(self, name: str, new: str) -> Optional[str]:
        """The project `name` is now called `new`, with everything in it. The new key, or None when there is no such project."""
        k = self.find(name)
        if k is None:
            return None
        nk = re.sub(r"\s+", " ", new.strip().lower())
        p = self.items.pop(k)
        p["name"] = new.strip()
        if nk in self.items:                       # merged into one that already has that name
            for kind in ("todo", "note", "video"):
                self.items[nk][kind] += p.get(kind, [])
        else:
            self.items[nk] = p
        self.save()
        return nk

    def add(self, name: str, kind: str, text: str, extra: str = "") -> Optional[str]:
        k = self.find(name)
        if k is None:
            return None
        self.items[k][kind].append({"text": text, "extra": extra, "at": round(self.clock(), 1), "done": False})
        self.save()
        return k

    def done(self, name: str, text: str) -> Optional[str]:
        k = self.find(name)
        if k is None:
            return None
        want = re.sub(r"\W+", " ", text.lower()).strip()
        for it in self.items[k]["todo"]:
            have = re.sub(r"\W+", " ", it["text"].lower()).strip()
            if not it["done"] and (want in have or have in want):
                it["done"] = True
                self.save()
                return it["text"]
        return ""

    def say(self, name: str) -> str:
        k = self.find(name)
        if k is None:
            return f"I don't have a project called {name}. Say “start a project called {name}”."
        p = self.items[k]
        open_t = [t["text"] for t in p["todo"] if not t["done"]]
        done_t = [t["text"] for t in p["todo"] if t["done"]]
        parts = [f"Project {p['name']}:"]
        parts.append("to do: " + "; ".join(open_t) + "." if open_t else "nothing left to do.")
        if done_t:
            parts.append(f"done: {len(done_t)}.")
        if p["note"]:
            parts.append("notes: " + "; ".join(n["text"] for n in p["note"][-3:]) + ".")
        if p["video"]:
            parts.append("videos: " + "; ".join(v["text"] for v in p["video"][-3:]) + ".")
        return " ".join(parts)

    def say_all(self) -> str:
        if not self.items:
            return "You have no projects yet. Say “start a project called robot arm”."
        return "Your projects: " + "; ".join(f"{p['name']} ({sum(1 for t in p['todo'] if not t['done'])} to do)" for p in self.items.values()) + "."
