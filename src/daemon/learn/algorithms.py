"""
src/daemon/learn/algorithms.py

A folder of algorithms -- plain text files that say, step by step, how to do something -- read by rule and turned into skills ASH can run (skills.py). Point ASH at
the folder ("learn from C:\\my\\algorithms") and every file it FULLY understands becomes something it can do by name; a file with a line it cannot do is not
half-learned: ASH names the file, the line number and the line. Nothing here is guessed and no language model reads any of it.

A file (.txt, .md, .algo), one algorithm, or several under their own headings:

    # Search YouTube for {topic}            the name; {topic} (or <topic>) is an input, said when asked: "search youtube for cats"
    Inputs: topic                           (optional) inputs named on their own line
    1. Open youtube.com                     each line is one step, numbered, bulleted or plain
    2. Click the search box
    3. Type {topic} and press Enter          "and" joins two steps on one line
    4. Wait until the screen shows "views"
    5. If the screen shows "Sign in":       a block: the lines under it, indented, run only then
           Say "You need to sign in first."
           Stop
       Otherwise:
           Click the first result
    6. Repeat 3 times:                      repeat N times, or "repeat until the screen shows X"
           Press down
    7. Run take a screenshot                another skill, by name

What a step can be: everything skills.parse_step knows (open an app or a page, go to, search an engine for X, type, press any key combination, click what is
written on the screen, click the first result, wait N seconds, read the title or the screen, keep it as a note, copy it, remember it as a name, run another
skill), plus: say "..." (a sentence for the person), stop, wait until the screen shows X, if / otherwise / unless blocks, repeat N times, repeat until.
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Tuple

EXTS = (".txt", ".md", ".algo", ".algorithm")
_NUM = re.compile(r"^(?:step\s*)?(?:\d+(?:\.\d+)*[.):]?|[-*\u2022+]|[a-z][.)])\s+", re.I)
_HEAD = re.compile(r"^(?:#{1,6}\s*|(?:algorithm|procedure|skill|task|how\s+to)\s*[:\-]\s*|to\s+(?=.+:\s*$))(?P<n>.+?)\s*:?\s*$", re.I)
_INPUTS = re.compile(r"^(?:inputs?|given|parameters?|args?|arguments?)\s*[:\-]\s*(?P<v>.+)$", re.I)
_SLOT = re.compile(r"[{<]\s*([A-Za-z][\w ]{0,24}?)\s*[}>]")
_SCREEN = r"(?:(?:the\s+)?(?:screen|page|window)\s+(?:shows?|says?|has|contains)|you\s+(?:see|can\s+see)|there\s+is|there's)"
_IF = re.compile(r"^(?P<neg>if\s+not|unless|if)\s+(?:" + _SCREEN + r")\s+(?P<t>\"[^\"]+\"|\u201c[^\u201d]+\u201d|'[^']+'|[^:,\"\u201c]+?)\s*(?::|,?\s*then\s*:?|,)\s*(?P<rest>.*)$", re.I)
_IFNOT = re.compile(r"^if\s+(?:the\s+)?(?:screen|page|window)\s+(?:doesn'?t|does\s+not)\s+(?:show|say|have|contain)\s+(?P<t>\"[^\"]+\"|\u201c[^\u201d]+\u201d|'[^']+'|[^:,\"\u201c]+?)\s*(?::|,?\s*then\s*:?|,)\s*(?P<rest>.*)$", re.I)
_ELSE = re.compile(r"^(?:otherwise|else)\s*[:,]?\s*(?P<rest>.*)$", re.I)
_REPEAT_N = re.compile(r"^(?:repeat|do\s+(?:this|the\s+following))\s+(?P<n>\d+|once|twice|two|three|four|five|six|seven|eight|nine|ten)\s*(?:times?)?\s*[:,]?\s*(?P<rest>.*)$", re.I)
_REPEAT_U = re.compile(r"^(?:repeat|keep\s+(?:doing\s+(?:this|the\s+following)|going))\s+(?P<neg>until|while)\s+(?:" + _SCREEN + r")\s+(?P<t>\"[^\"]+\"|\u201c[^\u201d]+\u201d|'[^']+'|[^:,\"\u201c]+?)\s*[:,]?\s*(?P<rest>.*)$", re.I)
_WAIT_U = re.compile(r"^wait\s+(?:until|till|for)\s+(?:" + _SCREEN + r"\s+)?(?P<t>\"[^\"]+\"|\u201c[^\u201d]+\u201d|'[^']+'|[^:,\"\u201c]+?)(?:\s+(?:to\s+)?(?:appears?|shows?\s+up|is\s+(?:on\s+the\s+screen|visible)))?\s*(?:\(?(?:up\s+to|at\s+most|for\s+up\s+to)\s+(?P<s>\d+)\s+seconds?\)?)?$", re.I)
_SAY = re.compile(r"^(?:say|tell\s+(?:me|the\s+(?:user|person))|announce|print)\s*:?\s+(?P<t>.+)$", re.I)
_STOP = re.compile(r"^(?:stop|end|finish|quit|done|exit)(?:\s+(?:here|the\s+(?:algorithm|procedure|task)))?(?:\s*(?:and|,)\s*(?:say|tell\s+me)\s+(?P<t>.+))?$", re.I)
_END = re.compile(r"^end(?:\s+(?:if|repeat|loop|block))?$", re.I)
_NUMW = {"once": 1, "twice": 2, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
MAX_REPEAT = 50


def _q(t: str) -> str:
    return (t or "").strip().strip(" .").strip("\"'\u201c\u201d").strip()


class Unclear(Exception):
    pass


def _lines(text: str) -> List[Tuple[int, int, str]]:
    """(line number, indent, text without its number or bullet) for each line that says something."""
    out = []
    for i, raw in enumerate((text or "").replace("\t", "    ").splitlines(), 1):
        if not raw.strip() or raw.strip().startswith(("//", "```")) or re.match(r"^\s*(?:note|comment)\s*:", raw, re.I):
            continue
        ind = len(raw) - len(raw.lstrip(" "))
        t = raw.strip()
        sub = re.match(r"^(\d+(?:\.\d+)+)[.):]?\s+", t)            # "2.1 ..." is under step 2
        if sub:
            ind += 4 * (sub.group(1).count("."))
        t = _NUM.sub("", t, count=1).strip()
        out.append((i, ind, t))
    return out


def _slotify(t: str, slots: List[str]) -> str:
    """'{topic}' / '<topic>' -> the slot name as skills.py writes it: alone it is the slot ("$topic"); inside a sentence it is "{topic}" (filled when run)."""
    return _SLOT.sub(lambda m: "{" + m.group(1).strip().lower() + "}", t)


def _one(t: str, slots: List[str]) -> List[Dict[str, Any]]:
    """One plain line -> its steps (a line may join two with 'and' / 'then'); Unclear when any part is not a step ASH can do."""
    from . import skills
    t = _slotify(t, slots).strip(" .;")
    m = _SAY.match(t)
    if m:
        return [{"do": "tell", "text": _q(m.group("t")), "said": True}]
    m = _STOP.match(t)
    if m:
        return ([{"do": "tell", "text": _q(m.group("t")), "said": True}] if m.group("t") else []) + [{"do": "halt"}]
    m = _WAIT_U.match(t)
    if m:
        return [{"do": "wait_until", "text": _q(m.group("t")), "s": float(m.group("s") or 30)}]
    out: List[Dict[str, Any]] = []
    parts = [p for p in re.split(r"\s*(?:,\s*)?\b(?:and\s+then|then|and)\b\s+(?=(?:open|go|search|type|write|enter|press|hit|click|wait|read|take|save|keep|copy|remember|run|do|say|tell|stop)\b)", t, flags=re.I) if p.strip()]
    for p in parts:
        whole = p.strip(" .,")
        m2 = re.match(r"^(?:run|do|use|follow)\s+(?:the\s+)?(?:skill|algorithm|procedure)?\s*[\"\u201c]?(?P<n>[^\"\u201d]{2,60})[\"\u201d]?$", whole, re.I)
        st = None
        if not re.match(r"^(?:say|tell)\b", whole, re.I):
            st = skills.parse_step(whole, [])
        if st is None and m2:
            st = {"do": "run_skill", "text": m2.group("n").strip()}
        if st is None:
            sm = _SAY.match(whole)
            st = {"do": "tell", "text": _q(sm.group("t")), "said": True} if sm else None
        if st is None:
            raise Unclear(whole)
        for k in ("text", "q", "app", "name"):          # "{topic}" (or a declared input's bare name) alone is the slot itself
            v = st.get(k)
            if isinstance(v, str):
                mm = re.fullmatch(r"\{([a-z][\w ]*)\}", v.strip().lower())
                if mm:
                    st[k] = "$" + mm.group(1)
                elif v.strip().lower() in slots:
                    st[k] = "$" + v.strip().lower()
        out.append(st)
    return out


def _block(rows: List[Tuple[int, int, str]], i: int, ind: int, slots: List[str], errors: List[Tuple[int, str]]) -> Tuple[List[Dict[str, Any]], int]:
    """The steps from rows[i] on, at this indent or deeper; returns (steps, next row). Each control line takes the deeper lines under it as its body."""
    steps: List[Dict[str, Any]] = []
    while i < len(rows):
        n, d, t = rows[i]
        if d < ind:
            break
        if _END.match(t):
            return steps, i + 1
        if _ELSE.match(t) and steps and steps[-1].get("do") == "if" and "else" not in steps[-1]:
            rest = _ELSE.match(t).group("rest")
            if rest:
                steps[-1]["else"] = _safe(rest, n, slots, errors)
                i += 1
            else:
                body, i = _block(rows, i + 1, _deeper(rows, i, d), slots, errors)
                steps[-1]["else"] = body
            continue
        ctl = None
        for rx, kind in ((_IFNOT, "ifnot"), (_IF, "if"), (_REPEAT_U, "until"), (_REPEAT_N, "times")):
            m = rx.match(t)
            if m:
                ctl = (kind, m)
                break
        if ctl is None:
            steps.extend(_safe(t, n, slots, errors))
            i += 1
            continue
        kind, m = ctl
        rest = (m.group("rest") or "").strip()
        if rest:
            body = _safe(rest, n, slots, errors)
            i += 1
        else:
            body, i = _block(rows, i + 1, _deeper(rows, i, d), slots, errors)
            if not body:
                errors.append((n, t + "  -- nothing under it to do"))
        if kind in ("if", "ifnot"):
            neg = kind == "ifnot" or m.group("neg").lower() in ("unless", "if not")
            steps.append({"do": "if", "text": _q(m.group("t")), "not": neg, "body": body})
        elif kind == "until":
            steps.append({"do": "repeat", "until": _q(m.group("t")), "while": m.group("neg").lower() == "while", "max": MAX_REPEAT, "body": body})
        else:
            w = m.group("n").lower()
            steps.append({"do": "repeat", "n": min(MAX_REPEAT, int(w) if w.isdigit() else _NUMW.get(w, 1)), "body": body})
    return steps, i


def _deeper(rows, i, d) -> int:
    return rows[i + 1][1] if i + 1 < len(rows) and rows[i + 1][1] > d else d + 1


def _safe(t: str, n: int, slots: List[str], errors: List[Tuple[int, str]]) -> List[Dict[str, Any]]:
    try:
        return _one(t, slots)
    except Unclear as e:
        errors.append((n, str(e)))
        return []


def _name_of(first: str, fallback: str) -> Optional[str]:
    m = _HEAD.match(first.strip())
    return m.group("n").strip(" .:#") if m else None


def parse(text: str, fallback_name: str = "") -> List[Dict[str, Any]]:
    """Every algorithm in a text: [{"phrase", "slots", "steps", "errors": [(line, text)], "line": first line}]. A text with no steps gives []."""
    rows = _lines(text)
    out: List[Dict[str, Any]] = []
    # split into algorithms at each heading line (a "# Title" or a "To X:" line at the outermost indent)
    groups: List[Tuple[str, int, List[Tuple[int, int, str]]]] = []
    cur_name, cur_line, cur = None, 0, []
    raw_lines = (text or "").replace("\t", "    ").splitlines()
    for n, d, t in rows:
        raw = raw_lines[n - 1].strip()
        is_head = bool(re.match(r"^#{1,6}\s", raw) or re.match(r"^(?:algorithm|procedure|skill|task)\s*[:\-]", raw, re.I)
                       or (re.match(r"^(?:to|how\s+to)\s+.+:\s*$", raw, re.I) and not _NUM.match(raw)))
        if is_head:
            if cur_name is not None or cur:
                groups.append((cur_name or fallback_name, cur_line, cur))
            cur_name, cur_line, cur = _name_of(raw, fallback_name), n, []
        else:
            cur.append((n, d, t))
    if cur_name is not None or cur:
        groups.append((cur_name or fallback_name, cur_line, cur))
    for name, line, body in groups:
        if not name or not body:
            continue
        slots: List[str] = [s.strip().lower() for s in _SLOT.findall(name)]
        lines = []
        for n, d, t in body:
            m = _INPUTS.match(t)
            if m:
                for v in re.split(r"\s*(?:,|\band\b)\s*", m.group("v")):
                    v = _q(v).strip("{}<> ").lower()
                    if v and v not in slots:
                        slots.append(v)
            else:
                lines.append((n, d, t))
        for _n, _d, t in lines:
            for s in _SLOT.findall(t):
                if s.strip().lower() not in slots:
                    slots.append(s.strip().lower())
        phrase = re.sub(r"\s+", " ", _SLOT.sub(lambda m: m.group(1).strip().lower(), name)).strip(" .:").lower()
        phrase = re.sub(r"^(?:how\s+to|to)\s+", "", phrase)
        for s in slots:                                   # an input not in the name is added to it, so it can be said: "greet {name}"
            if not re.search(r"\b" + re.escape(s) + r"\b", phrase):
                phrase += " " + s
        errors: List[Tuple[int, str]] = []
        base = min((d for _n, d, _t in lines), default=0)
        steps, _ = _block(lines, 0, base, slots, errors) if lines else ([], 0)
        if not steps and not errors:
            continue
        out.append({"phrase": phrase, "slots": slots, "steps": steps, "errors": errors, "line": line})
    return out


def looks_like(text: str) -> bool:
    """Is this file a set of steps (an algorithm), not a document to read? At least two step lines (numbered, bulleted, or a control line)."""
    rows = _lines(text)
    raw = (text or "").splitlines()
    stepish = sum(1 for n, d, t in rows if _NUM.match(raw[n - 1].strip()) or _IF.match(t) or _REPEAT_N.match(t) or _REPEAT_U.match(t) or _WAIT_U.match(t))
    return stepish >= 2


def count_steps(steps: List[Dict[str, Any]]) -> int:
    return sum(1 + count_steps(s.get("body", [])) + count_steps(s.get("else", [])) for s in steps)


def scan(folder: str, read=None) -> List[Dict[str, Any]]:
    """Every algorithm file in a folder (or one file): [{"file", "phrase", "slots", "steps", "errors", "line"}], files that are not steps left out."""
    rd = read or (lambda p, n=200000: open(p, encoding="utf-8", errors="replace").read(n))

    def read(p):
        try:
            got = rd(p, 200000)
        except TypeError:
            got = rd(p)
        if not got:                                   # a reader that skips unknown file types (.algo): plain text is read as it is
            with open(p, encoding="utf-8", errors="replace") as fh:
                got = fh.read(200000)
        return got
    paths: List[str] = []
    if os.path.isfile(folder):
        paths = [folder]
    elif os.path.isdir(folder):
        for root, _dirs, files in os.walk(folder):
            for f in sorted(files):
                if f.lower().endswith(EXTS):
                    paths.append(os.path.join(root, f))
            if len(paths) > 300:
                break
    out = []
    for p in paths:
        try:
            text = read(p)
        except Exception:
            continue
        if not looks_like(text):
            continue
        stem = re.sub(r"[_\-]+", " ", os.path.splitext(os.path.basename(p))[0]).strip()
        if re.match(r"^(?:readme|license|changelog)\b", os.path.basename(p), re.I):
            continue
        for a in parse(text, stem):
            if len(a["errors"]) * 2 > count_steps(a["steps"]) + len(a["errors"]):
                continue                         # mostly not steps: a document that happens to have a list in it, read as a document
            a["file"] = p
            out.append(a)
    return out


def learn(found: List[Dict[str, Any]], teach) -> Dict[str, Any]:
    """Teach every algorithm that was fully understood; the rest are reported with the line that stopped them. {"learned": [...], "unclear": [...], "refused": [...]}"""
    from . import skills
    got: Dict[str, Any] = {"learned": [], "unclear": [], "refused": []}
    for a in found:
        if a["errors"]:
            got["unclear"].append(a)
            continue
        try:
            skills.check_allowed(flat(a["steps"]))
            teach({"phrase": a["phrase"], "slots": a["slots"], "steps": a["steps"]})
            got["learned"].append(a)
        except Exception as e:                    # noqa: BLE001 -- a step that sends, buys, deletes, installs or types a secret
            a["why"] = str(e)
            got["refused"].append(a)
    return got


def flat(steps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for s in steps:
        out.append(s)
        out.extend(flat(s.get("body", [])))
        out.extend(flat(s.get("else", [])))
    return out


def say(got: Dict[str, Any], where: str) -> str:
    """What was learned from the folder, what each is called, and exactly which line stopped the others."""
    bits = []
    L = got["learned"]
    if L:
        names = [("\u201c" + a["phrase"].replace(s, "<" + s + ">") if False else "\u201c" + _said(a) + "\u201d") for a in L]
        bits.append(f"I can now do {len(L)} thing{'s' if len(L) != 1 else ''} from {where}: " + ", ".join(names[:8]) + (", and more" if len(names) > 8 else "")
                    + ". The first times, I read the steps back and wait for your yes.")
    for a in got["unclear"][:4]:
        n, t = a["errors"][0]
        more = f" (and {len(a['errors']) - 1} more line{'s' if len(a['errors']) > 2 else ''})" if len(a["errors"]) > 1 else ""
        bits.append(f"I didn't learn \u201c{a['phrase']}\u201d ({os.path.basename(a.get('file', ''))}): I don't know how to do line {n}, \u201c{t}\u201d{more}. "
                    "Write that line with steps I know (open, go to, search, type, press, click, wait, read, say, if the screen shows, repeat) and ask me again.")
    for a in got["refused"][:3]:
        bits.append(f"I won't learn \u201c{a['phrase']}\u201d: {a.get('why', 'a step in it is not allowed')}")
    if not bits:
        return f"I didn't find any step-by-step files in {where}."
    return " ".join(bits)


def _said(a: Dict[str, Any]) -> str:
    p = a["phrase"]
    for s in a["slots"]:
        p = re.sub(r"\b" + re.escape(s) + r"\b", "<" + s + ">", p)
    return p
