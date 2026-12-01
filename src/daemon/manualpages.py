"""
src/daemon/manualpages.py

Man-style manual pages GENERATED from the coverage table (ideas-2026-12-01, items 5-8 and 20), so the manual cannot fall behind the code: one page per handler of ambient._rules, with the fixed sections
of a man page --

    NAME      one line: the handler's own first docstring line
    SYNOPSIS  what to say: the first example
    EXAMPLES  the label's seed sentences (the sentences the real router is built from; a test sends them through the real router)
    LIMITS    what it does not do / what it needs
    SEE ALSO  the other pages of its section
    STATE     on, off or needs something here (live, from the runtime)

    pages()                      {handler: Page}
    sections()                   {section: [Page]}
    find_section(text)           a section named in the text
    render(page, state, short)   the page for the console, or NAME + one example spoken
    apropos_seeds()              {handler: [sentences]} for the meaning search over the pages ("which command is for X")
    export_markdown(rt, path)    pages + what was taught + the glossary in one Markdown file ("export what you know")
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

SECTION_OF = {
    "reminders": ["_reminder_request", "_calendar_request", "_timetable_request", "_ritual_request", "_briefing_request", "_weekly_request", "_away_request"],
    "media": ["_media_request", "_playing_request", "_taste_request", "_recommend_request", "_watching_request", "_videonotes_request", "_read_aloud_request"],
    "control": ["_control_request", "_desktop_request", "_voice_command", "_tab_request", "_dial_request", "_inventory_request", "_machine_request", "_listfolder_request", "_filesearch_request",
                "_clipboard_request", "_storage_request", "_speed_request", "_smarthome_request", "_pocket_request", "_phone_request"],
    "learning": ["_learn_request", "_learned_request", "_study_request", "_kept_request", "_lexicon_request", "_wish_request", "_proposals_request", "_define_request", "_research_request", "_teach_request"],
    "memory": ["_memdesk_request", "_know_about_request", "_recall_request", "_notes_request", "_selfmodel_request", "_remember_request", "_forget_request", "_about_me_request", "_who_request",
               "_who_is_request", "_relations_request", "_hygiene_request", "_facts_request", "_graph_request"],
    "logic": ["_logic_request", "_constraints_request", "_thinking_request"],
    "projects": ["_projects_request", "_task_request", "_maker_request", "_builder_request", "_drafts_request", "_pipeline_request"],
    "self": ["_selfknow_request", "_capability_request", "_doctor_request", "_selftest_request", "_sent_request", "_pcdoctor_request", "_persona_request", "_digest_request"],
    "world": ["_weather_request", "_email_request", "_search_request", "_fun_request"],
}
_SECTION_BY = {h: s for s, hs in SECTION_OF.items() for h in hs}
LIMITS = {
    "_weather_request": "Needs the internet and a place; says so when either is missing.", "_email_request": "Reads mail only when an inbox is connected; never sends or deletes.",
    "_search_request": "Needs the internet.", "_learn_request": "Learning from the web needs the internet; from a folder or your history it works offline.",
    "_media_request": "Presses the media keys: it cannot choose a track in an app it cannot see.", "_reminder_request": "Reminders are kept here; nothing is sent to a phone unless one is linked.",
    "_control_request": "Acts only on the window in front, and asks before anything it cannot undo.", "_memdesk_request": "Reads what is kept here; it never guesses what is not in a store.",
}
NEEDS = {"_weather_request": "weather", "_email_request": "inbox", "_media_request": "media", "_reminder_request": "reminders", "_filesearch_request": "filesearch", "_clipboard_request": "clipboard",
         "_desktop_request": "desktop", "_define_request": "define", "_research_request": "research", "_projects_request": "projects", "_notes_request": "notes"}


@dataclass
class Page:
    handler: str
    name: str
    section: str
    synopsis: str
    examples: List[str] = field(default_factory=list)
    label: str = ""
    limits: str = ""
    see_also: List[str] = field(default_factory=list)

    @property
    def title(self) -> str:
        return re.sub(r"^_|_request$|_step$", "", self.handler).replace("_", " ")


NAMES = {
    "_reminder_request": "set reminders, timers and alarms", "_calendar_request": "read and add calendar events", "_notes_request": "keep and find short notes", "_weather_request": "tell the weather and forecast",
    "_email_request": "read what is new in the inbox", "_media_request": "control the music and the volume", "_clipboard_request": "read and reuse what you copied", "_filesearch_request": "find a file by what it is about",
    "_search_request": "search the web", "_learn_request": "learn a topic from the web, a folder or your history", "_learned_request": "list what I have learned, to forget or correct by number",
    "_study_request": "quiz you on what you studied", "_projects_request": "keep projects with to-dos, notes and videos", "_memdesk_request": "say what I hold about a topic, from every store, with its source",
    "_know_about_request": "say everything I know about a topic", "_recall_request": "find what was on screen or in notifications", "_logic_request": "reason over the rules and facts you gave me",
    "_constraints_request": "tell the rules I keep and what would break them", "_thinking_request": "keep what you say while you think aloud", "_maker_request": "suggest what to build from your parts",
    "_recommend_request": "recommend a video for what you study", "_videonotes_request": "take notes from the video in front", "_watching_request": "say what is playing on the screen",
    "_control_request": "click, scroll and press keys in the window in front", "_desktop_request": "switch to and open apps", "_inventory_request": "list the apps and games installed",
    "_machine_request": "say whether this machine can run a game", "_listfolder_request": "list what is in a folder", "_graph_request": "say how two people or things are connected",
    "_selfknow_request": "say which model I run on and what I can see or hear", "_capability_request": "say what I can do and how to teach me", "_selfmodel_request": "say how much I remember and what is new",
    "_doctor_request": "check that everything I need is installed", "_selftest_request": "run my own checks", "_hygiene_request": "look for duplicates and mess in my memory", "_kept_request": "tidy or forget what I learned",
    "_lexicon_request": "list the words I was taught to pronounce", "_wish_request": "keep the features you wish I had", "_proposals_request": "show the lines I did not understand", "_voice_command": "turn the microphone or privacy mode on and off",
    "_away_request": "tell what happened while you were away", "_speed_request": "say why the computer is slow", "_digest_request": "tell what you did yesterday", "_briefing_request": "plan your day",
    "_fun_request": "tell a joke or play", "_storage_request": "tidy the downloads folder", "_sent_request": "say what left this computer", "_timetable_request": "keep your study timetable",
}


def _docs() -> Dict[str, str]:
    return NAMES


def _handlers() -> List[str]:
    here = os.path.dirname(os.path.abspath(__file__))
    src = open(os.path.join(here, "ambient.py"), encoding="utf8").read()
    i = src.index("def _rules(self, ev, now")
    j = src.index("\n    def ", i + 10)
    return list(dict.fromkeys(re.findall(r"self\.(_\w+)\(", src[i:j])))


def _quoted(doc: str) -> List[str]:
    return re.findall(r"[“\"']([^”\"']{6,60})[”\"']", doc)


_CACHE: Optional[Dict[str, Page]] = None


def pages(refresh: bool = False) -> Dict[str, Page]:
    global _CACHE
    if _CACHE is not None and not refresh:
        return _CACHE
    from .coverage import COVERAGE
    from . import meaning
    seeds = meaning.make_seeds()
    docs = _docs()
    out: Dict[str, Page] = {}
    for h in _handlers():
        how = COVERAGE.get(h, "regex")
        label = how.split(":", 1)[1] if how.startswith("meaning:") and how != "meaning:intents" else ""
        ex = [s for s in seeds.get(label, []) if 12 <= len(s) <= 70][:4] if label else []
        if not ex:
            ex = _quoted(docs.get(h, ""))[:3]
        doc = docs.get(h, "")
        if len(doc) < 14:
            doc = "the " + h.strip("_").replace("_request", "").replace("_", " ") + " feature"
        out[h] = Page(h, doc, _SECTION_BY.get(h, "other"), ex[0] if ex else "", ex, label, LIMITS.get(h, "Works offline." if how != "regex" else "Reached by its wording only."))
    for sec in {p.section for p in out.values()}:
        names = [p for p in out.values() if p.section == sec]
        for p in names:
            p.see_also = [q.title for q in names if q is not p][:4]
    _CACHE = out
    return out


def sections() -> Dict[str, List[Page]]:
    out: Dict[str, List[Page]] = {}
    for p in pages().values():
        out.setdefault(p.section, []).append(p)
    return out


def find_section(text: str) -> str:
    t = (text or "").lower()
    for s in sorted(sections(), key=len, reverse=True):
        if re.search(r"\b" + re.escape(s) + r"\b", t):
            return s
    return ""


def state_of(rt: Any, p: Page) -> str:
    attr = NEEDS.get(p.handler)
    if attr is None:
        return "on"
    return "on" if getattr(rt, attr, None) is not None else "off here (nothing connected)"


def render(p: Page, state: str = "on", short: bool = False) -> str:
    if short:
        say = f"{p.title}: {p.name.rstrip('.')}."
        return say + (f" Say: “{p.synopsis}”." if p.synopsis else "")
    lines = [f"NAME\n  {p.title} -- {p.name.rstrip('.')}", f"SYNOPSIS\n  “{p.synopsis}”" if p.synopsis else "SYNOPSIS\n  (reached by its wording)"]
    if p.examples:
        lines.append("EXAMPLES\n" + "\n".join(f"  “{e}”" for e in p.examples))
    lines.append(f"LIMITS\n  {p.limits}")
    if p.see_also:
        lines.append("SEE ALSO\n  " + ", ".join(p.see_also))
    lines.append(f"STATE\n  {state}")
    return "\n".join(lines)


def apropos_seeds() -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for h, p in pages().items():
        if p.examples and h != "_manualdesk_request":      # the manual's own questions are not what it is asked about
            out[h] = list(p.examples) + [p.name.rstrip(".")]
    return out


def features_index() -> str:
    secs = sections()
    return "My features by section: " + "; ".join(f"{s} ({len(ps)})" for s, ps in sorted(secs.items())) + ". Say “show section learning” or “how do I set a reminder”."


def section_text(sec: str) -> str:
    ps = sections().get(sec) or []
    return f"Section {sec}: " + "; ".join(f"{p.title} -- say “{p.synopsis}”" if p.synopsis else p.title for p in ps[:12]) + "."


def how_to(p: Page) -> str:
    bits = [f"Say: “{p.synopsis}”." if p.synopsis else f"{p.title}: {p.name.rstrip('.')}."]
    if p.limits:
        bits.append("Limits: " + p.limits)
    if p.see_also:
        bits.append("See also: " + ", ".join(p.see_also[:3]) + ".")
    return " ".join(bits)


def export_markdown(rt: Any, path: str, now: float = 0.0) -> str:
    """One Markdown file: the generated pages by section, what was learned with its sources, and the glossary. Returns the path."""
    lines = ["# What ASH can do and what it knows", ""]
    for sec, ps in sorted(sections().items()):
        lines += [f"## {sec}", ""]
        for p in ps:
            lines += [f"### {p.title}", "", f"- **Name:** {p.name}", f"- **Say:** {'; '.join('“' + e + '”' for e in p.examples) or '(by its wording)'}", f"- **Limits:** {p.limits}",
                      f"- **See also:** {', '.join(p.see_also) or '-'}", ""]
    try:
        from . import learned
        rs = learned.rows(rt._learn_store(), rt._skills_obj(), now or 0.0)
    except Exception:
        rs = []
    lines += ["## What you taught me", ""] + ([f"- **{r['name']}** ({r['source'] or 'unknown source'}): {' '.join(str(r['text']).split())[:240]}" for r in rs] or ["(nothing yet)"]) + [""]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    open(path, "w", encoding="utf8").write("\n".join(lines))
    return path


# ---- what is asked of the manual --------------------------------------------------------------------------------------------------------------------------------------------------------------
_Q = r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:so|and|ok(?:ay)?|but|now)[,\s]+)*(?:please\s+)?"
_LIST = re.compile(_Q + r"(?:list|show|give\s+me|read)(?:\s+me)?\s+(?:all\s+)?(?:your|the)\s+(?:features|commands|sections|manual\s+sections|abilities\s+by\s+section)\W*$", re.I)
_SECTION = re.compile(_Q + r"(?:show|read|open|list)(?:\s+me)?\s+(?:the\s+)?(?:manual\s+)?section\s+(?:on\s+|about\s+)?(?P<s>[a-z ]{3,30}?)\W*$|" + _Q + r"man\s+(?P<s2>[a-z ]{3,30}?)\W*$", re.I)
_EXPORT = re.compile(_Q + r"export\s+(?:what\s+you\s+know|everything\s+you\s+know|your\s+(?:manual|knowledge)|the\s+manual|everything)(?:\s+(?:to|as)\s+(?:a\s+)?(?:markdown|file|md))?\W*$", re.I)
_TIPS_OFF = re.compile(_Q + r"(?:no\s+(?:more\s+)?tips|stop\s+(?:the\s+)?(?:daily\s+)?tips|(?:don'?t|do\s+not)\s+(?:give|tell|show)\s+me\s+(?:any\s+)?tips|turn\s+(?:the\s+)?tips\s+off)\W*$", re.I)
_TIPS_ON = re.compile(_Q + r"(?:tips\s+on|give\s+me\s+tips|turn\s+(?:the\s+)?tips\s+on|(?:start|resume)\s+(?:the\s+)?tips)\W*$", re.I)
_FIND = re.compile(_Q + r"(?:which|what)\s+(?:command|feature|page|thing)\s+(?:is\s+)?(?:for|to|that)\s+(?P<q>.{3,80}?)\W*$|" + _Q + r"(?:what(?:'s|\s+is)\s+the\s+(?:command|way)\s+(?:for|to)|is\s+there\s+a\s+(?:command|way|feature)\s+(?:for|to))\s+(?P<q2>.{3,80}?)\W*$|"
                   + _Q + r"how\s+(?:do|can|would)\s+(?:i|we)\s+(?:use\s+|get\s+you\s+to\s+|make\s+you\s+)?(?P<q3>.{3,80}?)\W*$", re.I)
_NOT_ME = re.compile(r"\b(?:teach\s+you|learn\s+(?:new|from)|get\s+you\s+to\s+learn|my\s+dog|cook|install|fix\s+my|lose\s+weight|tie|get\s+to\s+the)\b", re.I)


def parse(text: str):
    """(op, arg) -- op in list, section, export, tips_off, tips_on, find; None when the line is not for the manual."""
    t = (text or "").strip()
    if not t or len(t.split()) > 16:
        return None
    if _LIST.match(t):
        return "list", ""
    m = _SECTION.match(t)
    if m:
        sec = find_section(m.group("s") or m.group("s2") or "")
        return ("section", sec) if sec else None
    if _EXPORT.match(t):
        return "export", ""
    if _TIPS_OFF.match(t):
        return "tips_off", ""
    if _TIPS_ON.match(t):
        return "tips_on", ""
    m = _FIND.match(t)
    if m and not _NOT_ME.search(t):
        q = (m.group("q") or m.group("q2") or m.group("q3") or "").strip(" .?!")
        return ("find", q) if q else None
    return None


def match(chooser, query: str):
    """The page that fits `query` by meaning (the chooser over every page's examples), or None."""
    if chooser is None:
        return None
    v = chooser.classify(query)
    if not v.label or v.label == "none":
        return None
    return pages().get(v.label)
