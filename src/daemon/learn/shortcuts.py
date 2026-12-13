"""Keyboard shortcuts as atomic skills: one action, one key chord, learned and run alone (7 Dec: 'learn how to copy and paste' kept a dictionary blurb; 'copy is Ctrl plus C' was
a note ASH could not run). A page of shortcuts is split into one atom per line, so each can be taught, asked about and run by itself, and a longer task can be made of them."""
import re
from typing import Any, Dict, List, Optional, Tuple

# action -> (chord as said, other names for it). The chord is parsed by skills.parse_step, so it is whatever the skill runner presses.
TABLE: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    "copy": ("ctrl+c", ()), "paste": ("ctrl+v", ()), "cut": ("ctrl+x", ()), "undo": ("ctrl+z", ()), "redo": ("ctrl+y", ()),
    "select all": ("ctrl+a", ("select everything",)), "save": ("ctrl+s", ()), "find": ("ctrl+f", ("search the page",)),
    "print": ("ctrl+p", ()), "new tab": ("ctrl+t", ("open a new tab",)), "close tab": ("ctrl+w", ("close the tab",)),
    "reopen tab": ("ctrl+shift+t", ("reopen the closed tab", "restore tab")), "refresh": ("f5", ("reload", "reload the page")),
    "next tab": ("ctrl+tab", ()), "previous tab": ("ctrl+shift+tab", ()), "address bar": ("ctrl+l", ("focus the address bar",)),
    "switch window": ("alt+tab", ("switch app",)), "close window": ("alt+f4", ("close the app",)), "new window": ("ctrl+n", ()),
    "bold": ("ctrl+b", ()), "italic": ("ctrl+i", ()), "zoom in": ("ctrl+plus", ()), "zoom out": ("ctrl+minus", ()),
    "show desktop": ("windows+d", ()), "lock screen": ("windows+l", ()), "screenshot": ("windows+shift+s", ("take a screenshot", "snip")),
    "task manager": ("ctrl+shift+escape", ()), "rename": ("f2", ()), "new folder": ("ctrl+shift+n", ("make a new folder", "create a new folder", "make a folder", "create a folder")), "full screen": ("f11", ("fullscreen",)),
}

_ALIAS = {a: k for k, (_c, al) in TABLE.items() for a in al}
_LEAD = re.compile(r"^(?:how\s+(?:to|do\s+(?:i|you))\s+|the\s+(?:shortcut\s+(?:for|to)\s+)?|to\s+)", re.I)
_LINE = [re.compile(r"^\s*(?P<k>(?:ctrl|control|alt|shift|win(?:dows)?|f\d{1,2}|esc(?:ape)?|tab|enter|delete)(?:\s*(?:\+|plus)\s*[\w]+)+|f\d{1,2})\s*[:\-–—=]+\s*(?P<a>[A-Za-z][\w ]{1,30}?)\s*\.?\s*$", re.I),
         re.compile(r"^\s*(?P<a>[A-Za-z][\w ]{1,30}?)\s*[:\-–—=]+\s*(?P<k>(?:ctrl|control|alt|shift|win(?:dows)?)(?:\s*(?:\+|plus)\s*\w+)+|f\d{1,2})\s*\.?\s*$", re.I)]


def _name(concept: str) -> str:
    c = _LEAD.sub("", (concept or "").strip().lower()).strip(" .?!")
    c = re.sub(r"\s+(?:shortcut|hotkey|key\s+combination)$", "", c)
    c = re.sub(r"^(?:(?:the\s+)?(?:keyboard\s+)?(?:shortcut|hotkey|key)s?\s+(?:for|to)\s+)", "", c)
    if c not in TABLE and c not in _ALIAS:
        for g, base in _GERUND:                    # "copying" -> "copy", "saving" -> "save" (7 Dec: 'learn the keyboard shortcut for copying')
            if re.fullmatch(g, c):
                b = re.sub(g, base, c)
                if b in TABLE or b in _ALIAS:
                    c = b
                    break
    return _ALIAS.get(c, c)


_GERUND = [(r"(\w+?)(\w)\2ing", r"\1\2"), (r"(\w+)ying", r"\1y"), (r"(\w+)ing", r"\1e"), (r"(\w+)ing", r"\1")]
_ALL = re.compile(r"^(?:(?:a|the)\s+)?(?:list\s+of\s+|all\s+(?:the\s+)?|some\s+|basic\s+|common\s+|useful\s+)?(?:(?:windows|keyboard|computer|pc|chrome|browser)\s+)*(?:shortcuts|hotkeys|key\s+combinations)$", re.I)
_FOR = re.compile(r"^(?:the\s+)?(?:keyboard\s+)?(?:shortcut|hotkey|key(?:\s+combination)?)s?\s+(?:for|to)\s+(?P<a>[a-z][a-z ]{1,30})$", re.I)


def wants_all(problem: str) -> bool:
    """'learn keyboard shortcuts' / 'learn a list of keyboard shortcuts': every shortcut in the table, each its own skill (7 Dec 21:53: a definition was kept)."""
    return bool(_ALL.match((problem or "").strip(" .?!")))


def asked_for(problem: str) -> Optional[str]:
    """'the keyboard shortcut for copying' -> 'copy' when the table has it, else None."""
    m = _FOR.match((problem or "").strip(" .?!"))
    if not m:
        return None
    n = _name(m.group("a"))
    return n if n in TABLE else None


def known(concept: str) -> Optional[str]:
    """The chord for an action ('copy' -> 'ctrl+c'), or None."""
    n = _name(concept)
    return TABLE[n][0] if n in TABLE else None


def step_for(chord: str) -> Optional[Dict[str, Any]]:
    from . import skills
    return skills.parse_step("press " + chord.replace("+", " + "), [])


def say_chord(chord: str) -> str:
    return " plus ".join({"ctrl": "Control", "alt": "Alt", "shift": "Shift", "windows": "the Windows key"}.get(p, p.upper() if len(p) == 1 else p.capitalize()) for p in chord.split("+"))


def how_answer(concept: str) -> Optional[str]:
    n = _name(concept)
    k = known(n)
    return None if k is None else "To %s, press %s." % (n, say_chord(k))


def atoms(text: str) -> List[Tuple[str, str]]:
    """(action, chord) for every shortcut line in a page ('Ctrl+C: copy', 'paste - Ctrl+V'): each is its own skill, not one blob."""
    out: List[Tuple[str, str]] = []
    for line in re.split(r"\n+|(?<=[.;])\s+", text or ""):
        for rx in _LINE:
            m = rx.match(line)
            if m:
                chord = re.sub(r"\s*(?:\+|plus)\s*", "+", m.group("k").strip().lower()).replace("control", "ctrl").replace("windows+", "windows+").replace("win+", "windows+").replace("escape", "escape")
                act = _name(m.group("a"))
                if act and (act, chord) not in out:
                    out.append((act, chord))
                break
    return out


def teach_atom(action: str, chord: str, teach) -> bool:
    """Teach one shortcut to the skill runner as its own named skill."""
    st = step_for(chord)
    if st is None or teach is None:
        return False
    teach({"phrase": action, "slots": [], "steps": [st]})
    return True


_HOW = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:so|and|ok(?:ay)?)[,\s]+)*(?:how\s+(?:do\s+(?:i|you)|can\s+(?:i|you)|to)\s+|what(?:'s|\s+is)\s+the\s+shortcut\s+(?:for|to)\s+)(?P<a>[a-z][a-z ]{1,24}?)(?:\s+(?:with|using|on)\s+(?:the\s+)?(?:keyboard|keys|a\s+shortcut|shortcuts?))?\W*$", re.I)
_TEACH = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:please|ok(?:ay)?)[,\s]+)*(?:remember[,\s]+(?:that\s+)?)?(?P<a>[a-z][a-z ]{1,24}?)\s+is\s+(?P<k>(?:ctrl|control|alt|shift|win(?:dows)?)(?:\s*(?:\+|plus)\s*\w+)+|f\d{1,2})\W*$", re.I)


def parse(text: str):
    """('how', action) for 'how to copy?' when the chord is known; ('teach', action, chord) for 'remember, copy is Ctrl plus C'; None otherwise."""
    t = (text or "").strip()
    m = _TEACH.match(t)
    if m:
        chord = re.sub(r"\s*(?:\+|plus)\s*", "+", m.group("k").strip().lower()).replace("control", "ctrl").replace("win+", "windows+")
        return ("teach", _name(m.group("a")), chord)
    m = _HOW.match(t)
    if m and known(m.group("a")):
        return ("how", _name(m.group("a")))
    return None
