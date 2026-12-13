"""
src/daemon/selfaware/codegraph.py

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

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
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
    funcs: Dict[str, List[Any]] = {}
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
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                funcs.setdefault(n.name, []).append((name, n.lineno, _first_line(ast.get_docstring(n) or "")))
        mods[name] = {"path": os.path.relpath(p, root).replace(os.sep, "/"), "doc": _first_line(ast.get_docstring(tree) or ""), "lines": text.count("\n") + 1,
                      "uses": uses, "used_by": set(), "tests": [], "funcs": sum(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) for n in ast.walk(tree))}
    for name, m in mods.items():
        m["uses"] = {u for u in m["uses"] if u in mods and u != name}
        for u in m["uses"]:
            mods[u]["used_by"].add(name)
    # Imports from a package's __init__.py and from the start-up scripts at the root (ashd.py, app.py ...) count as being used: `from .ambient import AmbientRuntime` is in daemon/__init__.py.
    extra = []
    for dp, _dn, fn in os.walk(src):
        if "__pycache__" not in dp and "__init__.py" in fn:
            extra.append((os.path.join(dp, "__init__.py"), "(package)"))
    for f in os.listdir(root):
        if f.endswith(".py"):
            extra.append((os.path.join(root, f), f))
    for ep, who in extra:
        try:
            tree = ast.parse(open(ep, encoding="utf-8").read())
        except (OSError, SyntaxError, ValueError):
            continue
        for n in ast.walk(tree):
            names_ = []
            if isinstance(n, ast.ImportFrom) and n.module:
                names_ = [n.module.split(".")[-1]] + [a_.name for a_ in n.names]
            elif isinstance(n, ast.ImportFrom) and n.level:
                names_ = [a_.name for a_ in n.names]
            elif isinstance(n, ast.Import):
                names_ = [a_.name.split(".")[-1] for a_ in n.names]
            for u in names_:
                if u in mods:
                    mods[u]["used_by"].add(who)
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
        from ..nlu.coverage import COVERAGE
        handlers = dict(COVERAGE)
    except Exception:
        pass
    g = {"root": root, "modules": mods, "handlers": handlers, "funcs": funcs, "ok": True}
    _CACHE[key] = (stamp, len(files), g)
    return g


# One line per feature saying how it really goes, in code order. Kept here, beside the graph, and checked against the graph by tests/tst_codegraph.py (every module named must exist).
FLOWS: Dict[str, str] = {
    "learning": "a 'learn ...' line is read by learnweb (a topic), learnfolder (a folder or file path) or learnlink (a link; a video with captions is read in full by videojob: sections with their times, points picked by rule, coverage said); learnweb.learn fetches through net.py (every request is written to state/network.jsonl), gists the text, and keeps it as a lesson in the learned store; the 'Is that right?' question follows and a yes keeps it; later, ambient adds the matching lessons as a note when the model is asked, and 'what did you learn' / quiz (study.py) read them back",
    "memory": "what you say is kept as an episode by memory_router (entities, episodes, core rules), as a claim by claims.py when it is a belief or a fact about a subject, and as a person or relation by remember.py; 'what do you know/remember about X' goes through memdesk and knowabout, which gather the sources and say where each came from",
    "routing": "a line is read (comprehend) and then tried against the routes in routes.py (by meaning confidence first, then in priority order); a line no rule takes is matched against example sentences by meaning (meaning.py, chooser.py, 1-nearest-neighbour on the sentence encoder) and rewritten into the phrase a rule understands; only a line nothing takes goes to the language model (brain.py)",
    "hearing": "mic.py records and the recogniser writes the words; address.py decides whether they are for ASH; ambient takes the line from there like a typed one",
    "knowing": "before the model answers a question about a concept ASH holds nothing on, the knowing gate (knowing.py, ambient._knowing_gate) learns it from the web within a small budget and asks again with the concept held",
    "control": "'press / click / switch / open' lines are read by control.py and ctlmore.py into steps, run through the desktop actuator, and checked afterwards; each reversible act is written to the action ledger (actledger.py) so 'undo that' works",
    "mind": "concepts grow in src/concepts as clusters of sentences (network.py, Hebbian and decay), are named by mindnames.py, and are read by comprehend.py, topicstack.py and mindbrief.py when a belief or an opinion is asked about",
    "seeing": "two kinds of eyes, both only when asked or switched on: the camera (eye.py takes one frame; looking.py names what is held up or who is there with the object and face "
               "models in backends.py, and votes over three pictures when unsure; presence.py and scene.py keep who and what was seen as labels, never pictures; vlm.py answers open "
               "questions about a picture only if switched on) and the screen (screen.py takes the screenshot and the window's name, screenread.py turns it into words, and a "
               "question about the screen is read before the model is asked)",
    "self knowledge": "selfknow.py answers what ASH is running on from live state; codegraph.py answers about the source: what a module is for, who uses it, what tests it, how a feature flows, the weak spots",
}
_FEATURE_WORDS: Dict[str, List[str]] = {
    "learning": ["learn", "lesson", "study", "taught", "teach"], "memory": ["memory", "memories", "remember", "claim", "episode"], "routing": ["routing", "route", "classif", "which handler"],
    "hearing": ["hear", "microphone", "voice", "speech", "recogni"], "knowing": ["knowing gate"], "control": ["click", "press", "keyboard", "computer control"], "mind": ["mind", "concept"], "seeing": ["eyes", "vision", "camera", "see", "seeing", "sight", "look"],
    "self knowledge": ["knowledge of your code", "self knowledge", "know yourself", "know your own code"],
}
_FEATURE_MODULES: Dict[str, List[str]] = {
    "learning": ["learnweb", "learnfolder", "learnlink", "learned", "lessons", "study", "knowing", "youtube", "videojob", "videofetch", "net"],
    "memory": ["memory_router", "remember", "claims", "memdesk", "knowabout", "memory_engine", "entity_manager", "episodic_manager"],
    "routing": ["ambient", "meaning", "chooser", "comprehend", "arbiter", "coverage", "brain"],
    "hearing": ["mic", "address", "misheard", "ctlhear"], "knowing": ["knowing"], "control": ["control", "ctlmore", "ctlhear", "ctlbridge", "actledger", "desktop"],
    "mind": ["mind", "mindnames", "comprehend", "topicstack", "mindbrief", "dialogue", "claims", "network"], "self knowledge": ["selfknow", "codegraph", "selfmodel"],
    "seeing": ["looking", "eye", "backends", "presence", "scene", "vlm", "screen", "screenread"],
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
    t = re.sub(r"\b(?:doe|dose|doez)\b", "does", t)             # 4 Dec 13:01 "how doe your concepts connections work"
    if is_architecture_question(t):
        return True
    if re.match(r"^\W*(?:(?:and|so|ok(?:ay)?|ash)[,\s]+)*how\s+(?:does|do)\s+your\s+[a-z' ]{2,40}?\s+work\W*$", t) and _feature_of(t):
        return True                                               # "how do your concepts' connections work": one of the features whose flow is written down (FLOWS)
    if re.match(r"^\W*(?:(?:and|so|ok(?:ay)?|ash)[,\s]+)*(?:what|how)\s+(?:does|do|is)\s+(?:your|the)\s+[a-z0-9_ ]{3,40}?\s+(?:do|work|works|for|mean)\W*$", t):
        try:
            if function_about(build(), t, min_width=2) is not None:             # two words at least: "how does your memory work" is the self-model's, not a function called memory
                return True                                   # "what does your response sink do": a function of mine, by the words for it
        except Exception:
            pass
    return bool(re.match(r"^\W*(?:(?:and|so|ok(?:ay)?|ash)[,\s]+)*(?:what|how)\s+(?:does|do|is|are)\s+(?!an?\s)(?!you\s+(?:think|feel|reckon|find|see|notice|make)\b)(?:your\s+|the\s+|my\s+)?[a-z0-9_ ]{2,30}?(?:\.py|\s+(?:module|model|file|code|router|engine|layer))\b.*$", t)) or \
        bool(re.match(r"^\W*(?:(?:and|so|ok(?:ay)?|ash)[,\s]+)*what\s+does\s+[a-z0-9_]+\.py\s+do\W*$", t))


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            w = w[: -len(suf)]
            break
    return w[:-1] if len(w) > 4 and w.endswith("e") else w


_LAYERS = {
    "senses": "what I perceive: the microphone and who it is for, the screen, the active window, the camera, idle, the system",
    "daemon": "the loop that listens, decides and speaks: the rules, the honesty checks, the follow-up and learning features",
    "brain": "thinking: the fast rule path, the slow language-model path, and the record of how my answers did",
    "concepts": "concepts that grow from what has been said and are named and read back",
    "memory": "what is kept: episodes, people, entities, core notes",
    "face": "the face and its animations",
    "ui": "the console window and what it shows",
    "vision": "reading pictures: the camera frame and the screenshots",
    "py": "small helpers",
}
_ENTRY = {"service", "ashd", "app", "ashctl", "main", "server", "player"}          # started from outside, so nothing imports them


def layers(g: Dict[str, Any]) -> str:
    """"Describe your architecture / what are your main parts": the real folders under src, with how many modules and lines each, and what each is for."""
    if not g.get("ok"):
        return "My source isn't on this machine, so I can't describe how I am built."
    by: Dict[str, List[str]] = {}
    for n, m in g["modules"].items():
        parts = m["path"].split("/")
        by.setdefault(parts[1] if len(parts) > 2 else "src", []).append(n)
    rows = []
    for d, ns in sorted(by.items(), key=lambda kv: -sum(g["modules"][n]["lines"] for n in kv[1])):
        lines = sum(g["modules"][n]["lines"] for n in ns)
        rows.append(f"{d} ({len(ns)} modules, {lines:,} lines): {_LAYERS.get(d, 'part of me')}")
    return "I'm built in layers under src. " + "; ".join(rows) + ". Ask about one by name and I'll say how it works."


def unused(g: Dict[str, Any]) -> str:
    """"Which of your parts are never used?": modules that no other module imports (apart from the ones started from outside), read from the imports."""
    if not g.get("ok"):
        return "My source isn't on this machine, so I can't check which parts of me are used."
    mods = g["modules"]
    orphan = sorted((n for n, m in mods.items() if not m["used_by"] and n not in _ENTRY and not m["path"].startswith("src/js")), key=lambda n: -mods[n]["lines"])
    if not orphan:
        return "Every module of mine is imported by another one."
    shown = ", ".join(f"{n} ({mods[n]['lines']:,} lines)" for n in orphan[:6])
    return (f"{len(orphan)} of my {len(mods)} modules are imported by no other module: {shown}"
            + (f" and {len(orphan) - 6} more" if len(orphan) > 6 else "")
            + ". Each is either wired in another way (wrapped at start-up, found by name) or not used at all; ask about one and I'll say which tests name it.")


def journey(g: Dict[str, Any]) -> str:
    """"What happens to a line I say, from start to finish": the real order, with the real count of rules from ambient._rules."""
    n_rules = len(g.get("handlers") or {})
    mods = g.get("modules") or {}
    steps = []
    if "mic" in mods or "address" in mods:
        steps.append("the microphone records it and the recogniser writes the words; address.py scores whether it is for me")
    steps.append("the loop (ambient) turns it into an event and reads it (comprehend)")
    steps.append(f"it is tried against my {n_rules} rule handlers in order; the first that owns it answers" if n_rules else "it is tried against my rule handlers in order; the first that owns it answers")
    steps.append("a line no rule owns is matched by meaning against example sentences, and only then goes to the language model")
    steps.append("every reply passes response_sink: honesty checks, the grounding and echo checks, then it is shown and spoken, and logged with what was changed")
    return "A line goes: " + "; then ".join(steps) + "."


_STOP = {"what", "does", "do", "is", "the", "your", "my", "a", "an", "how", "work", "works", "for", "of", "function", "method", "handler", "step", "stage", "part", "tell", "me", "about", "explain", "describe", "i", "you"}


def function_about(g: Dict[str, Any], text: str, min_width: int = 1) -> Optional[str]:
    """"What does your response sink do?" -> the function response_sink: where it lives and what its own docstring says. None when the words name no function of mine."""
    funcs = g.get("funcs") or {}
    toks = [t for t in re.sub(r"[^a-z0-9_ ]", " ", (text or "").lower()).split() if t not in _STOP]
    for width in (3, 2, 1):
        if width < min_width:
            continue
        for i in range(len(toks) - width + 1):
            base = "_".join(toks[i:i + width])
            if len(base) < 5:
                continue
            for cand in (base, "_" + base, base + "_request", "_" + base + "_request", "_" + base + "_step"):
                if cand in funcs:
                    mod, line, doc = funcs[cand][0]
                    more = f" ({len(funcs[cand])} functions share that name)" if len(funcs[cand]) > 1 else ""
                    return f"{cand} is in {mod}.py at line {line}{more}: " + (doc + "." if doc else "it has no description of itself.")
    return None


_ARCH = re.compile(r"\b(?:architecture|your\s+(?:main\s+)?(?:parts|layers|structure|components)|how\s+are\s+you\s+(?:built|made|put\s+together|structured)|what\s+are\s+you\s+made\s+of|what\s+is\s+your\s+structure)\b", re.I)
_UNUSED = re.compile(r"\b(?:never\s+used|not\s+used|unused|dead\s+code|nothing\s+uses|orphan(?:ed)?|which\s+(?:of\s+your\s+)?(?:parts|modules)\s+(?:don'?t|do\s+not|aren'?t|are\s+not)\s+(?:work|used|connected|wired))\b", re.I)
_JOURNEY = re.compile(r"\b(?:start\s+to\s+finish|from\s+(?:the\s+)?start|journey|life\s+of\s+a\s+line|what\s+happens\s+(?:to|when)\s+(?:a\s+|the\s+)?(?:line|sentence|thing|question|request|word)|how\s+do\s+you\s+(?:process|handle)\s+(?:a\s+|what\s+)?(?:line|sentence|i\s+say))", re.I)


def is_architecture_question(text: str) -> bool:
    t = text or ""
    return bool(_ARCH.search(t) or _UNUSED.search(t) or _JOURNEY.search(t)) and bool(re.search(r"\b(?:you|your|yourself)\b", t, re.I))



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
    exact = [n for n in found if re.search(r"\b" + re.escape(n.lower()) + r"\b", (text or "").lower())]
    if feat and feat in FLOWS and (all(n in generic for n in found) or not exact):     # "concepts connections": a feature named, a module only sounded like ("corrections")
        ms = _modules_of(g, feat)
        names = ", ".join(f"{n} ({mods[n]['lines']:,} lines)" for n in ms[:5])
        return f"My {feat}: {FLOWS[feat]}." + (f" The code is in {names}." if names else "")
    if _UNUSED.search(text or ""):
        return unused(g)
    if _JOURNEY.search(text or ""):
        return journey(g)
    if _ARCH.search(text or "") and not any(n not in {"code", "architecture"} and n in mods for n in found):
        return layers(g)
    fn = function_about(g, text) if (not found or all(n in generic for n in found)) else None
    if fn:
        return fn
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
