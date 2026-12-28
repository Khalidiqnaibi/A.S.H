"""
src/daemon/companion/logic.py

L1 / L5 / L3 of documentation/plan-2026-11-30-remaining.md: a small propositional engine, no model. Rules ("if the camera is off then I can't see you"), facts ("assume the camera is off"), forward chaining
with the proof of every derived fact ("why": because A, and A gives B by rule 2), contradictions found and said, a truth table for an expression, and "is this valid" (premises -> conclusion, checked over every
row). Each rule is mirrored into the GraphStore as implies-edges from every premise to the conclusion, so "how is X connected to Y" can walk it.

    Logic(path, graph, clock)
      .add_rule(text) / .add_fact(text)         -> what was stored (None when the words are not a rule)
      .derive()                                -> ({literal: proof}, [conflicts])
      .why(literal)                            -> the chain, said
      .forget_rule(n) / .rules / .facts
    parse_rule(text) -> ([premise literals], conclusion literal) | None
    table(expr)      -> (rows text, kind)       kind: tautology | contradiction | contingent
    valid(premises, conclusion) -> (bool, counterexample)

A literal is a normalised phrase, "~" in front when negated ("I can't see you" -> "~i can see you"; "the camera is not on" -> "~the camera is on").
"""

from __future__ import annotations

import itertools
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

_NEG_PREFIX = re.compile(r"^(?:it\s+is\s+not\s+(?:true\s+)?that|it's\s+not\s+the\s+case\s+that|not|no)\s+", re.I)
_CONTR = (("can't", "can"), ("cannot", "can"), ("won't", "will"), ("isn't", "is"), ("aren't", "are"), ("doesn't", "does"), ("don't", "do"), ("wasn't", "was"), ("weren't", "were"), ("hasn't", "has"),
          ("haven't", "have"), ("shouldn't", "should"), ("couldn't", "could"), ("wouldn't", "would"))


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip(" .,;:!?\"'“”")).strip()


def lit(phrase: str) -> str:
    """A phrase as a literal: lower-case, negation moved to a '~' in front."""
    t = _clean(phrase).lower()
    neg = False
    t = re.sub(r"(\w)'s\s+(?:switched\s+|turned\s+)?(on|off)\b", r"\1 is \2", t)    # "camera's switched off" is "camera is off"
    t = re.sub(r"\b(is|are)\s+(?:switched|turned)\s+(on|off)\b", r"\1 \2", t)
    m = _NEG_PREFIX.match(t)
    if m:
        t, neg = t[m.end():], True
    for short, pos in _CONTR:
        if re.search(r"\b" + re.escape(short) + r"\b", t):
            t, neg = re.sub(r"\b" + re.escape(short) + r"\b", pos, t, count=1), not neg
            break
    m = re.search(r"\b(is|are|was|were|am|does|do|did|can|could|will|would|should|has|have)\s+not\b", t)
    if m:
        t, neg = t[:m.start()] + m.group(1) + t[m.end():], not neg
    t = re.sub(r"\b(?:the|a|an)\s+", "", t)
    t = _clean(t)
    return ("~" if neg else "") + t


def neg(l: str) -> str:
    return l[1:] if l.startswith("~") else "~" + l


def show(l: str) -> str:
    return ("not " + l[1:]) if l.startswith("~") else l


_RULES = [
    re.compile(r"^(?:if|whenever|when|once)\s+(?P<a>.+?)\s*(?:,\s*then|,|\s+then)\s+(?P<b>.+)$", re.I),
    re.compile(r"^(?P<b>.+?)\s+(?:if|whenever|provided that)\s+(?P<a>.+)$", re.I),
    re.compile(r"^(?P<a>.+?)\s+(?:implies|means(?: that)?|leads to|therefore|so)\s+(?P<b>.+)$", re.I),
]


def _conj(part: str) -> List[str]:
    return [lit(x) for x in re.split(r"\s+and\s+|\s*,\s*(?:and\s+)?|\s*&\s*", part) if _clean(x)]


def parse_rule(text: str) -> Optional[Tuple[List[str], str]]:
    t = _clean(re.sub(r"^(?:please\s+)?(?:remember|note|assume|suppose|take|keep)(?:\s+(?:that|this rule|the rule))?[:,]?\s+", "", _clean(text), flags=re.I))
    for rx in _RULES:
        m = rx.match(t)
        if m and len(m.group("a").split()) <= 14 and len(m.group("b").split()) <= 14:
            prem = _conj(m.group("a"))
            concl = _conj(m.group("b"))
            if prem and len(concl) == 1:
                return prem, concl[0]
    return None


class Logic:
    def __init__(self, path: Optional[str] = None, graph=None, clock=time.time):
        self.path, self.graph, self.clock = path, graph, clock
        self.rules: List[Dict[str, Any]] = []
        self.facts: List[Dict[str, Any]] = []
        self.declined: List[str] = []
        self.clauses: List[str] = []                 # predicate rules the person typed (reasoner.py)
        if path and os.path.exists(path):
            try:
                d = json.load(open(path, encoding="utf-8"))
                self.rules, self.facts, self.declined = d.get("rules", []), d.get("facts", []), d.get("declined", [])
                self.clauses = d.get("clauses", [])
            except (OSError, ValueError):
                pass

    def save(self) -> None:
        if not self.path:
            return
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            tmp = self.path + ".tmp"
            json.dump({"rules": self.rules, "facts": self.facts, "declined": self.declined, "clauses": self.clauses}, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
            os.replace(tmp, self.path)
        except OSError:
            pass

    def _mirror(self, prem: List[str], concl: str, on: bool) -> None:
        if self.graph is None:
            return
        try:
            c = self.graph.add_node("prop", show(concl)) if on else self.graph.find(show(concl), "prop")
            for p in prem:
                a = self.graph.add_node("prop", show(p)) if on else self.graph.find(show(p), "prop")
                if on:
                    self.graph.add_edge(a, c, "implies", source="you said", directed=True)
                elif a and c:
                    self.graph.remove_edge(a, c, "implies")
        except Exception:
            pass

    def add_rule(self, text: str, source: str = "you said") -> Optional[Dict[str, Any]]:
        p = parse_rule(text)
        if p is None:
            return None
        r = {"if": p[0], "then": p[1], "source": source, "at": round(self.clock(), 1)}
        if any(x["if"] == r["if"] and x["then"] == r["then"] for x in self.rules):
            return r
        self.rules.append(r)
        self._mirror(p[0], p[1], True)
        self.save()
        return r

    def add_fact(self, text: str, source: str = "you said") -> Optional[str]:
        l = lit(re.sub(r"^(?:please\s+)?(?:assume|suppose|remember|note|take it)(?:\s+that)?\s+", "", _clean(text), flags=re.I))
        if not l or len(l.split()) > 14 or parse_rule(text) is not None and not re.match(r"^\W*(?:assume|suppose)\s+[^,]*$", text, re.I):
            return None
        if not any(f["lit"] == l for f in self.facts):
            self.facts.append({"lit": l, "source": source, "at": round(self.clock(), 1)})
            self.save()
        return l

    def forget_rule(self, n: int) -> bool:
        if 1 <= n <= len(self.rules):
            r = self.rules.pop(n - 1)
            self._mirror(r["if"], r["then"], False)
            self.save()
            return True
        return False

    def forget_fact(self, l: str) -> bool:
        k = len(self.facts)
        self.facts = [f for f in self.facts if f["lit"] != lit(l)]
        self.save()
        return len(self.facts) < k

    def derive(self) -> Tuple[Dict[str, Dict[str, Any]], List[Tuple[str, str]]]:
        """Forward chaining. {literal: proof} where proof says how: {"how": "said"} or {"how": "rule", "n": i, "from": [literals]}; and the contradictions found."""
        known: Dict[str, Dict[str, Any]] = {f["lit"]: {"how": "said"} for f in self.facts}
        changed = True
        while changed:
            changed = False
            for i, r in enumerate(self.rules, 1):
                if r["then"] not in known and all(p in known for p in r["if"]):
                    known[r["then"]] = {"how": "rule", "n": i, "from": list(r["if"])}
                    changed = True
        conflicts = sorted({(x, neg(x)) for x in known if not x.startswith("~") and neg(x) in known})
        return known, conflicts

    def why(self, l: str, known: Optional[Dict[str, Dict[str, Any]]] = None) -> str:
        known = known if known is not None else self.derive()[0]
        l = lit(l) if l not in known else l
        if l not in known:
            return f"I don't have {show(l)} as true."
        out: List[str] = []

        def walk(x: str, depth: int = 0) -> None:
            pr = known[x]
            if pr["how"] == "said":
                out.append(f"{show(x)} -- you told me")
                return
            for p in pr["from"]:
                walk(p, depth + 1)
            out.append(f"so {show(x)} -- by rule {pr['n']}: if {' and '.join(show(p) for p in pr['from'])} then {show(x)}")
        walk(l)
        seen = []
        return "Because " + "; ".join(x for x in out if not (x in seen or seen.append(x))) + "."

    def say_follows(self) -> str:
        known, conflicts = self.derive()
        if not self.facts and not self.rules:
            return "I have no facts or rules yet. Tell me “remember if the camera is off then I can't see you” and “assume the camera is off”."
        new = [x for x, p in known.items() if p["how"] == "rule"]
        parts = []
        if new:
            parts.append("From what you told me it follows that " + "; ".join(show(x) for x in new[:6]) + ".")
        else:
            parts.append("Nothing new follows yet from " + f"{len(self.facts)} fact{'s' if len(self.facts) != 1 else ''} and {len(self.rules)} rule{'s' if len(self.rules) != 1 else ''}.")
        for a, b in conflicts:
            parts.append(f"But I can derive both “{show(a)}” and “{show(b)}” -- they can't both hold. Which one is wrong?")
        return " ".join(parts)


# ---- truth tables ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
_TOK = re.compile(r"\s*(\(|\)|\band\b|\bor\b|\bnot\b|\bimplies\b|\biff\b|\bif\b|\bthen\b|&|\||~|!|->|<->|[A-Za-z_][A-Za-z_0-9]*)", re.I)


def _tokens(expr: str) -> List[str]:
    out, pos = [], 0
    s = expr.strip()
    while pos < len(s):
        m = _TOK.match(s, pos)
        if not m:
            raise ValueError("unexpected " + s[pos:pos + 5])
        out.append(m.group(1).lower() if m.group(1).isalpha() else m.group(1))
        pos = m.end()
    return out


def _parse(tokens: List[str]):
    """or < and < not; implies/iff are the loosest ("if A then B" = A implies B). Returns an evaluator f(env) and the variables."""
    pos = [0]
    vars_: List[str] = []

    def peek():
        return tokens[pos[0]] if pos[0] < len(tokens) else None

    def take():
        pos[0] += 1
        return tokens[pos[0] - 1]

    def p_imp():
        if peek() == "if":
            take()
            a = p_imp_inner()
            if peek() == "then":
                take()
            b = p_imp()
            return lambda e: (not a(e)) or b(e)
        return p_imp_inner()

    def p_imp_inner():
        a = p_or()
        while peek() in ("implies", "->", "iff", "<->"):
            op = take()
            b = p_or()
            a = (lambda a, b: lambda e: (not a(e)) or b(e))(a, b) if op in ("implies", "->") else (lambda a, b: lambda e: a(e) == b(e))(a, b)
        return a

    def p_or():
        a = p_and()
        while peek() in ("or", "|"):
            take()
            b = p_and()
            a = (lambda a, b: lambda e: a(e) or b(e))(a, b)
        return a

    def p_and():
        a = p_not()
        while peek() in ("and", "&"):
            take()
            b = p_not()
            a = (lambda a, b: lambda e: a(e) and b(e))(a, b)
        return a

    def p_not():
        if peek() in ("not", "~", "!"):
            take()
            a = p_not()
            return lambda e: not a(e)
        if peek() == "(":
            take()
            a = p_imp()
            if peek() != ")":
                raise ValueError("missing )")
            take()
            return a
        t = take() if peek() else None
        if t is None or t in ("and", "or", "implies", "iff", "then", ")", "->", "<->", "&", "|"):
            raise ValueError("expected a name")
        if t not in vars_:
            vars_.append(t)
        return lambda e, t=t: e[t]
    f = p_imp()
    if pos[0] != len(tokens):
        raise ValueError("left over: " + " ".join(tokens[pos[0]:]))
    return f, vars_


def table(expr: str) -> Tuple[str, str]:
    f, vs = _parse(_tokens(expr))
    if not vs or len(vs) > 5:
        raise ValueError("between one and five names")
    rows, vals = [], []
    for combo in itertools.product([True, False], repeat=len(vs)):
        env = dict(zip(vs, combo))
        v = bool(f(env))
        vals.append(v)
        rows.append(" ".join("T" if env[x] else "F" for x in vs) + " -> " + ("T" if v else "F"))
    kind = "tautology" if all(vals) else ("contradiction" if not any(vals) else "contingent")
    return " | ".join(vs) + "\n" + "\n".join(rows), kind


def valid(premises: List[str], conclusion: str) -> Tuple[bool, Optional[Dict[str, bool]]]:
    fs = [_parse(_tokens(p)) for p in premises]
    fc, vc = _parse(_tokens(conclusion))
    names = sorted({v for _, vs in fs for v in vs} | set(vc))
    for combo in itertools.product([True, False], repeat=len(names)):
        env = dict(zip(names, combo))
        if all(f(env) for f, _ in fs) and not fc(env):
            return False, env
    return True, None


# ---- L2: rules proposed from what was learned -------------------------------------------------------------------------------------------------------------------------------------------------
_ISA = re.compile(r"^(?:an?\s+|the\s+)?(?P<a>[A-Za-z][\w -]{2,40}?)\s+(?:is\s+an?|is\s+the|are)\s+(?P<b>[A-Za-z][\w -]{2,40}?)(?:\s+(?:that|which|with|of|used|in|for|made)\b.*)?[.!]?$", re.I)
_NEEDS = re.compile(r"^(?:an?\s+|the\s+)?(?P<a>[A-Za-z][\w -]{2,40}?)\s+(?:requires|needs|uses|depends\s+on|relies\s+on)\s+(?:an?\s+|the\s+)?(?P<b>[A-Za-z][\w -]{2,40}?)(?:\s+(?:to|for|that|which|when)\b.*)?[.!]?$", re.I)


def propose(store, have: List[Dict[str, Any]], declined=(), limit: int = 5) -> List[Dict[str, str]]:
    """Implications read off the first sentence of each lesson ("A stack is a data structure ..." -> if something is a stack then it is a data structure), not already a rule, not declined."""
    out: List[Dict[str, str]] = []
    have_keys = {(tuple(r["if"]), r["then"]) for r in have}
    for name, v in store.items.items():
        sent = re.split(r"(?<=[.!?])\s", str(v.get("summary", "")).strip())[0] if v.get("summary") else ""
        for rx, form in ((_ISA, "is"), (_NEEDS, "needs")):
            m = rx.match(sent.strip())
            if not m:
                continue
            a, b = _clean(m.group("a")).lower(), _clean(m.group("b")).lower()
            if not a or not b or a == b or len(a.split()) > 4 or len(b.split()) > 4:
                continue
            ant = f"it is {a}" if form == "is" else f"it is {a}"
            con = f"it is {b}" if form == "is" else f"it needs {b}"
            key = ((lit(ant),), lit(con))
            text = f"if it is {a} then " + (f"it is {b}" if form == "is" else f"it needs {b}")
            if key in have_keys or text in declined:
                continue
            out.append({"rule": text, "from": name, "why": f"“{name}”: {sent.strip()[:120]}"})
            break
        if len(out) >= limit:
            break
    return out
