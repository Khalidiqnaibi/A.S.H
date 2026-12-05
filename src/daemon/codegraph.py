"""
src/daemon/codegraph.py

K0-K1 of the Mind design: ASH knows its own code. The source is read (never imported, never run) into a small graph:

    module  -> what it is for (the first line of its docstring), its size, the modules it uses, the modules that use it, the tests that name it
    handler -> every `_xxx_request` handler of the ambient loop and how it is reached (meaning label, conversational, or wording rules only: coverage.py)

and three honest answers come off it, each from what is really there:

    describe(g, text)   "how does your chooser work" -> what that module is for, its size, who uses it, which tests cover it
    weak(g)             "what are the weak spots in your code" -> the handlers reached by wording only, the modules with no test of their own, the biggest files
    next_steps(g, root) "what would you build next" -> what the last status note in documentation/ says is not built, then the numbers above

No model and no network. Where the source is not on the machine (an installed copy without the repository), it says so instead of guessing.
"""

from __future__ import annotations

import ast
import os
import re
from typing import Any, Dict, List, Optional

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_CACHE: Dict[str, Any] = {}
_GENERIC = {"base", "core", "main", "code", "utils", "common", "types", "models", "model"}   # words people say about code in general, not a module asked about


def _first_line(doc: str) -> str:
    for ln in (doc or "").splitlines():
        ln = ln.strip().strip('"').strip()
        if ln and not ln.startswith("src/") and not ln.endswith(".py"):
            ln = re.sub(r"^[^A-Za-z0-9]*", "", ln).rstrip(" .")
            return ln[:160]
    return ""


def build(root: Optional[str] = None) -> Dict[str, Any]:
    root = root or _ROOT
    src = os.path.join(root, "src")
    key = root
    stamp = 0.0
    mods: Dict[str, Dict[str, Any]] = {}
    if not os.path.isdir(src):
        return {"root": root, "modules": {}, "handlers": {}, "ok": False}
    files = []
    for dp, _dn, fn in os.walk(src):
        if "__pycache__" in dp:
            continue
        for f in fn:
            if f.endswith(".py") and f != "__init__.py":
                p = os.path.join(dp, f)
                files.append(p)
                stamp = max(stamp, os.path.getmtime(p))
    c = _CACHE.get(key)
    if c is not None and c[0] == stamp and c[1] == len(files):
        return c[2]
    for p in files:
        name = os.path.splitext(os.path.basename(p))[0]
        try:
            text = open(p, encoding="utf-8").read()
            tree = ast.parse(text)
        except (OSError, SyntaxError, ValueError):
            continue
        uses = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom):
                if n.level and n.module:
                    uses.add(n.module.split(".")[-1])
                elif n.level:
                    uses.update(a.name for a in n.names)
                elif n.module and n.module.startswith("src."):
                    uses.update([n.module.split(".")[-1]] + [a.name for a in n.names])
            elif isinstance(n, ast.Import):
                uses.update(a.name.split(".")[-1] for a in n.names if a.name.startswith("src."))
        mods[name] = {"path": os.path.relpath(p, root).replace(os.sep, "/"), "doc": _first_line(ast.get_docstring(tree) or ""), "lines": text.count("\n") + 1,
                      "uses": uses, "used_by": set(), "tests": [], "funcs": sum(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) for n in ast.walk(tree))}
    for name, m in mods.items():
        m["uses"] = {u for u in m["uses"] if u in mods and u != name}
        for u in m["uses"]:
            mods[u]["used_by"].add(name)
    tdir = os.path.join(root, "tests")
    if os.path.isdir(tdir):
        names = sorted(mods, key=len, reverse=True)
        pat = re.compile(r"\b(" + "|".join(re.escape(n) for n in names) + r")\b") if names else None
        for f in sorted(os.listdir(tdir)):
            if f.startswith("tst_") and f.endswith(".py") and pat is not None:
                try:
                    t = open(os.path.join(tdir, f), encoding="utf-8").read()
                except OSError:
                    continue
                for n in set(pat.findall(t)):
                    mods[n]["tests"].append(f)
    handlers: Dict[str, str] = {}
    try:
        from .coverage import COVERAGE
        handlers = dict(COVERAGE)
    except Exception:
        pass
    g = {"root": root, "modules": mods, "handlers": handlers, "ok": True}
    _CACHE[key] = (stamp, len(files), g)
    return g


# One line per feature saying how it really goes, in code order. Kept here, beside the graph, and checked against the graph by tests/tst_codegraph.py (every module named must exist).
FLOWS: Dict[str, str] = {
    "learning": "a 'learn ...' line is read by learnweb (a topic), learnfolder (a folder or file path) or learnlink (a link; a video with captions is read in full by videojob: sections with their times, points picked by rule, coverage said); learnweb.learn fetches through net.py (every request is written to state/network.jsonl), gists the text, and keeps it as a lesson in the learned store; the 'Is that right?' question follows and a yes keeps it; later, ambient adds the matching lessons as a note when the model is asked, and 'what did you learn' / quiz (study.py) read them back",
    "memory": "what you say is kept as an episode by memory_router (entities, episodes, core rules), as a claim by claims.py when it is a belief or a fact about a subject, and as a person or relation by remember.py; 'what do you know/remember about X' goes through memdesk and knowabout, which gather the sources and say where each came from",
    "routing": "a line is read (comprehend) and then tried against the rules in ambient._rules in order; a line no rule takes is matched against example sentences by meaning (meaning.py, chooser.py, 1-nearest-neighbour on the sentence encoder) and rewritten into the phrase a rule understands; only a line nothing takes goes to the language model (brain.py)",
    "hearing": "mic.py records and the recogniser writes the words; address.py decides whether they are for ASH; ambient takes the line from there like a typed one",
    "knowing": "before the model answers a question about a concept ASH holds nothing on, the knowing gate (knowing.py, ambient._knowing_gate) learns it from the web within a small budget and asks again with the concept held",
    "control": "'press / click / switch / open' lines are read by control.py and ctlmore.py into steps, run through the desktop actuator, and checked afterwards; each reversible act is written to the action ledger (actledger.py) so 'undo that' works",
    "mind": "concepts grow in src/concepts as clusters of sentences (network.py, Hebbian and decay), are named by mindnames.py, and are read by comprehend.py, topicstack.py and mindbrief.py when a belief or an opinion is asked about",
    "self knowledge": "selfknow.py answers what ASH is running on from live state; codegraph.py answers about the source: what a module is for, who uses it, what tests it, how a feature flows, the weak spots",
}
_FEATURE_WORDS: Dict[str, List[str]] = {
    "learning": ["learn", "lesson", "study", "taught", "teach"], "memory": ["memory", "memories", "remember", "claim", "episode"], "routing": ["routing", "route", "classif", "which handler"],
    "hearing": ["hear", "microphone", "voice", "speech", "recogni"], "knowing": ["knowing gate"], "control": ["click", "press", "keyboard", "computer control"], "mind": ["mind", "concept"],
    "self knowledge": ["knowledge of your code", "self knowledge", "know yourself", "know your own code"],
}
_FEATURE_MODULES: Dict[str, List[str]] = {
    "learning": ["learnweb", "learnfolder", "learnlink", "learned", "lessons", "study", "knowing", "youtube", "videojob", "videofetch", "net"],
    "memory": ["memory_router", "remember", "claims", "memdesk", "knowabout", "memory_engine", "entity_manager", "episodic_manager"],
    "routing": ["ambient", "meaning", "chooser", "comprehend", "arbiter", "coverage", "brain"],
    "hearing": ["mic", "address", "misheard", "ctlhear"], "knowing": ["knowing"], "control": ["control", "ctlmore", "ctlhear", "ctlbridge", "actledger", "desktop"],
    "mind": ["mind", "mindnames", "comprehend", "topicstack", "mindbrief", "dialogue", "claims", "network"], "self knowledge": ["selfknow", "codegraph", "selfmodel"],
}


def _feature_of(text: str) -> str:
    t = (text or "").lower()
    best, hit = "", 0
    for f, ws in _FEATURE_WORDS.items():
        n = sum(1 for w in ws if re.search(r"\b" + re.escape(w), t))
        if n > hit:
            best, hit = f, n
    return best


def _modules_of(g: Dict[str, Any], feature: str) -> List[str]:
    return [n for n in _FEATURE_MODULES.get(feature, []) if n in g["modules"]]


def closest(g: Dict[str, Any], name: str) -> List[str]:
    """The modules a mistaken name may mean: close in spelling, or sharing its first four letters ("knowme" -> knowing, selfknow, knowabout)."""
    import difflib
    names = list(g["modules"])
    low = (name or "").lower()
    out = difflib.get_close_matches(low, [n.lower() for n in names], n=3, cutoff=0.6)
    stem = re.sub(r"(?:me|my|you|your)$", "", low)[:4]
    out += [n for n in names if len(stem) >= 4 and stem in n.lower() and n.lower() not in out]
    return list(dict.fromkeys(out))[:3]


def _named_things(text: str) -> List[str]:
    """Names said as a code thing: "your knowme code", "the file selfknow.py", "the knowme module/feature"."""
    out = []
    t = text or ""
    out += re.findall(r"\b([A-Za-z_][\w]*)\.py\b", t)
    out += re.findall(r"\b(?:your|the|this)\s+\"?([A-Za-z_][\w]{3,})\"?\s+(?:code|module|file|feature|features|script)\b", t, re.I)
    return [o.lower() for o in out if o.lower() not in {"learning", "memory", "voice", "own", "whole", "main", "python", "source", "this", "that", "your"}]



def _find(g: Dict[str, Any], text: str) -> List[str]:
    """The modules a line is about: a module name said as a word ('the chooser', 'meaning router', 'ambient')."""
    t = re.sub(r"[^a-z0-9_ ]", " ", re.sub(r"code\s*base", "codebase", (text or "").lower()))
    words = set(t.split())
    out = [n for n in g["modules"] if n not in _GENERIC and (n.lower() in words or (n.count("_") and n.lower().replace("_", " ") in t))]
    for alias, mod in (("router", "meaning"), ("memory", "memory_router"), ("encoder", "chooser"), ("mind", "mind")):
        if alias in words and mod in g["modules"] and mod not in out and not out:
            out.append(mod)
    if not out:                                   # a module name misheard ("productive model" for "predictive model", 5 Dec 15:26): the one name a word of the line is close to
        from difflib import SequenceMatcher
        best, score = None, 0.0
        for w in words:
            if len(w) < 7 or w in _GENERIC or w in ("module", "modules", "model", "models", "program", "function"):
                continue
            for n in g["modules"]:
                if n in _GENERIC or len(n) < 6:
                    continue
                r = SequenceMatcher(None, w, n.lower()).ratio()
                if r > score:
                    best, score = n, r
        if best and score >= 0.78:
            out.append(best)
    return sorted(set(out), key=lambda n: -g["modules"][n]["lines"])[:2]


def is_code_question(text: str) -> bool:
    """'What does youtube.py do', 'what does your predictive model do', 'what is the chooser module for': the frame of a question about one of ASH's own parts -- the fallback when the encoder has not seen the module's name."""
    t = (text or "").strip().lower()
    return bool(re.match(r"^\W*(?:(?:and|so|ok(?:ay)?|ash)[,\s]+)*(?:what|how)\s+(?:does|do|is|are)\s+(?!you\s+(?:think|feel|reckon|find)\b)(?:your\s+|the\s+|my\s+)?[a-z0-9_ ]{2,30}?(?:\.py|\s+(?:module|model|file|code|router|engine|layer))\b.*$", t)) or \
        bool(re.match(r"^\W*(?:(?:and|so|ok(?:ay)?|ash)[,\s]+)*what\s+does\s+[a-z0-9_]+\.py\s+do\W*$", t))


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            w = w[: -len(suf)]
            break
    return w[:-1] if len(w) > 4 and w.endswith("e") else w


def describe(g: Dict[str, Any], text: str, taught: Optional[Dict[str, str]] = None) -> str:
    if not g.get("ok"):
        return "My source isn't on this machine, so I can't read my own code here."
    found = _find(g, text)
    mods = g["modules"]
    said = {_stem(w) for w in re.sub(r"[^a-z0-9 ]", " ", (text or "").lower()).split()}
    for nm, src in (taught or {}).items():                         # something you taught me is not part of my code (3 Dec: "large output handling" was a lesson from the KB, answered as if it were a feature)
        key = re.sub(r"[^a-z0-9 ]", " ", nm.lower()).strip()
        if key and len(key.split()) >= 2 and not found and all(_stem(w) in said for w in key.split()):
            return f"“{nm}” is something you taught me ({src}), not part of my own code. Ask “what do you know about {nm}” and I'll read it back."
    for nm in _named_things(text):                                  # a name said as a code thing that is not a module: say so, and the nearest one
        if nm not in mods:
            cs = closest(g, nm)
            hint = (" Did you mean " + "; ".join(f"{c} ({mods[c]['doc'][:70] or 'no description'})" for c in cs) + "?") if cs else ""
            return f"I have no module or file called {nm}.{hint}"
    feat = _feature_of(text)
    generic = {w for ws in _FEATURE_WORDS.values() for w in ws} | set(_FEATURE_WORDS)
    if feat and feat in FLOWS and all(n in generic for n in found):
        ms = _modules_of(g, feat)
        names = ", ".join(f"{n} ({mods[n]['lines']:,} lines)" for n in ms[:5])
        return f"My {feat}: {FLOWS[feat]}." + (f" The code is in {names}." if names else "")
    if not found:
        big = sorted(mods.items(), key=lambda kv: -kv[1]["lines"])[:4]
        return (f"I'm {len(mods)} modules, about {sum(m['lines'] for m in mods.values()):,} lines. The biggest are " + ", ".join(f"{n} ({m['lines']:,} lines)" for n, m in big)
                + ". Name one and I'll say what it's for, who uses it and what tests it.")
    n = found[0]
    m = mods[n]
    bits = [f"{n} ({m['path']}, {m['lines']:,} lines): " + (m["doc"] or "it has no description of itself") + "."]
    if m["used_by"]:
        ub = sorted(m["used_by"])
        bits.append("Used by " + ", ".join(ub[:5]) + (f" and {len(ub) - 5} more" if len(ub) > 5 else "") + ".")
    else:
        bits.append("Nothing else uses it directly.")
    bits.append(("Covered by " + ", ".join(sorted(m["tests"])[:3]) + (f" and {len(m['tests']) - 3} more" if len(m["tests"]) > 3 else "") + ".") if m["tests"]
                else "No test names it, which is a weakness.")
    return " ".join(bits)


def weaknesses(g: Dict[str, Any]) -> List[str]:
    mods = g["modules"]
    out: List[str] = []
    rx = sorted(h for h, how in g["handlers"].items() if how == "regex")
    if rx:
        out.append(f"{len(rx)} of my {len(g['handlers'])} handlers are reached by exact wording only, so a new phrasing of the same request is missed ({', '.join(rx[:3])}...)")
    untested = sorted((n for n, m in mods.items() if not m["tests"] and m["lines"] >= 120), key=lambda n: -mods[n]["lines"])
    if untested:
        out.append(f"{len(untested)} sizeable modules are named by no test, the largest {untested[0]} ({mods[untested[0]]['lines']:,} lines)")
    big = sorted(mods.items(), key=lambda kv: -kv[1]["lines"])[:1]
    if big and big[0][1]["lines"] > 3000:
        out.append(f"{big[0][0]} is {big[0][1]['lines']:,} lines: too much in one place, which makes it slow to change safely")
    return out


def weak(g: Dict[str, Any]) -> str:
    if not g.get("ok"):
        return "My source isn't on this machine, so I can't look at my own weak spots here."
    w = weaknesses(g)
    return ("Reading my own code: " + "; ".join(w) + ".") if w else "I can't find a weak spot by reading my code, which usually means I'm not looking hard enough."


def _not_built(root: str) -> List[str]:
    d = os.path.join(root, "documentation")
    try:
        notes = sorted(f for f in os.listdir(d) if f.startswith("status-") and f.endswith(".md"))
    except OSError:
        return []
    if not notes:
        return []
    out: List[str] = []
    on = False
    for ln in open(os.path.join(d, notes[-1]), encoding="utf-8").read().splitlines():
        if ln.startswith("## "):
            on = "not built" in ln.lower()
            continue
        if on and ln.strip().startswith("- "):
            item = re.sub(r"[*_`]", "", ln.strip()[2:])
            item = re.split(r"[;(]", item, maxsplit=1)[0].strip()
            out.append(item[:95].rsplit(" ", 1)[0] + "..." if len(item) > 95 else item)
    return out


def _note_date(root: str) -> str:
    try:
        notes = sorted(f for f in os.listdir(os.path.join(root, "documentation")) if f.startswith("status-") and f.endswith(".md"))
        return notes[-1][len("status-"):-3] if notes else "undated"
    except OSError:
        return "undated"


def next_steps(g: Dict[str, Any]) -> str:
    if not g.get("ok"):
        return "My source isn't on this machine, so I can't tell what is next for my code."
    nb = _not_built(g["root"])
    nb_date = _note_date(g["root"])
    w = weaknesses(g)
    bits = []
    if nb:
        bits.append(f"My last status note ({nb_date}) lists as not built: " + " | ".join(nb[:3]) + ".")
    if w:
        bits.append("And from my own code: " + w[0] + ".")
    return " ".join(bits) or "I can't find a recorded plan, so I'd start with whichever handler is reached by wording only."


def answer(label: str, text: str, root: Optional[str] = None, taught: Optional[Dict[str, str]] = None) -> str:
    g = build(root)
    if label == "code_weak":
        return weak(g)
    if label == "code_next":
        return next_steps(g)
    return describe(g, text, taught)
