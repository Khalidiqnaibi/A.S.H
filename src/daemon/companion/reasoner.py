"""
src/daemon/companion/reasoner.py

A small Datalog-style engine beside logic.py: predicates with variables, facts that expire, answers of true / false / unknown with the proof, and what is
still missing for a goal. No model, nothing kept on disk here.

    can(see_screen) <- reader(screen) & not paused(privacy)          an atom is (negated, predicate, args); Capitalised args are variables

"not x" is something known to be false, never merely unheard of, so what nothing is known about stays unknown.
Facts come from sensors and from pages; they only ever feed the rules. Nothing read off a screen can add a rule.
"""

from __future__ import annotations

import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

Atom = Tuple[bool, str, Tuple[str, ...]]
Rule = Tuple[Atom, Tuple[Atom, ...]]

_ATOM = re.compile(r"^\s*(?P<neg>not\s+|~)?(?P<p>[a-z_]\w*)\s*\((?P<a>[^()]*)\)\s*$", re.I)


def atom(pred: str, *args: str, neg: bool = False) -> Atom:
    return (neg, pred, tuple(args))


def _is_var(a: str) -> bool:
    return a[:1].isupper()


def parse_clause(text: str) -> Optional[Rule]:
    """"front_app(X) & is_private(X) -> may_not_read(X)" -> (head, body); None when it is not that, or the head has a variable the body never binds."""
    sides = (text or "").strip(" .").split("->")
    if len(sides) != 2:
        return None

    def read(s: str) -> Optional[Atom]:
        m = _ATOM.match(s)
        if not m:
            return None
        args = tuple(a.strip() if _is_var(a.strip()) else a.strip().lower() for a in m.group("a").split(",") if a.strip())
        return (bool(m.group("neg")), m.group("p").lower(), args)

    body = tuple(read(s) for s in re.split(r"&|\band\b", sides[0]))
    head = read(sides[1])
    if head is None or not body or any(b is None for b in body):
        return None
    bound = {a for b in body for a in b[2] if _is_var(a)}
    return None if any(_is_var(a) and a not in bound for a in head[2]) else (head, body)


def show(a: Atom) -> str:
    return ("not " if a[0] else "") + f"{a[1]}({', '.join(a[2])})"


def _match(pattern: Atom, fact: Atom, env: Dict[str, str]) -> Optional[Dict[str, str]]:
    if pattern[:2] != fact[:2] or len(pattern[2]) != len(fact[2]):
        return None
    out = dict(env)
    for p, f in zip(pattern[2], fact[2]):
        if _is_var(p):
            if out.setdefault(p, f) != f:
                return None
        elif p != f:
            return None
    return out


def _fill(a: Atom, env: Dict[str, str]) -> Atom:
    return (a[0], a[1], tuple(env.get(x, x) for x in a[2]))


class Reasoner:
    def __init__(self, rules: Optional[List[Rule]] = None, clock: Callable[[], float] = time.time):
        self.rules: List[Rule] = list(rules or [])
        self.facts: Dict[Atom, Optional[float]] = {}           # fact -> when it stops being true (None: it does not)
        self.clock = clock

    def tell(self, pred: str, *args: str, value: Optional[bool] = True, ttl: Optional[float] = 10.0) -> None:
        """value None: nothing is known, so nothing is stored (and what was stored is dropped)."""
        for neg in (False, True):
            self.facts.pop((neg, pred, tuple(args)), None)
        if value is not None:
            self.facts[(not value, pred, tuple(args))] = None if ttl is None else self.clock() + ttl

    def solve(self) -> Dict[Atom, List[Atom]]:
        """{atom: the atoms it was derived from ([] for a fact)}."""
        now = self.clock()
        self.facts = {a: t for a, t in self.facts.items() if t is None or t > now}
        known: Dict[Atom, List[Atom]] = {a: [] for a in self.facts}
        changed = True
        while changed and len(known) < 5000:
            changed = False
            for head, body in self.rules:
                found: List[Tuple[Dict[str, str], List[Atom]]] = [({}, [])]
                for cond in body:
                    found = [(e, used + [f]) for env, used in found for f in known for e in [_match(cond, f, env)] if e is not None][:500]
                for env, used in found:
                    new = _fill(head, env)
                    if new not in known:
                        known[new] = used
                        changed = True
        return known

    def ask(self, pred: str, *args: str) -> Tuple[Any, List[Atom]]:
        """(True | False | "conflict" | None for unknown, the facts it rests on)."""
        known = self.solve()
        yes, no = atom(pred, *args), atom(pred, *args, neg=True)
        value: Any = "conflict" if yes in known and no in known else True if yes in known else False if no in known else None
        root = no if no in known else yes
        leaves: List[Atom] = []

        def walk(a: Atom, depth: int = 0) -> None:
            if a not in known or depth > 20:
                return
            if not known[a] and a not in leaves:
                leaves.append(a)
            for b in known[a]:
                walk(b, depth + 1)

        walk(root)
        return value, leaves

    def missing(self, pred: str, *args: str, depth: int = 3) -> List[Atom]:
        """Backwards from the goal: the conditions that do not hold yet, down to ones no rule can produce."""
        known = self.solve()
        out: List[Atom] = []

        def need(goal: Atom, left: int) -> None:
            if goal in known:
                return
            ways = [(env, body) for head, body in self.rules for env in [_match(head, goal, {})] if env is not None]
            if not ways or not left:
                if goal not in out:
                    out.append(goal)
                return
            env, body = min(ways, key=lambda w: sum(_fill(b, w[0]) not in known for b in w[1]))   # the nearest way there
            for b in body:
                need(_fill(b, env), left - 1)

        need(atom(pred, *args), depth)
        return out


# ---- what ASH knows about itself --------------------------------------------------------------------------------------------------------------
_R = lambda s: parse_clause(s)
BASE_RULES: List[Rule] = [_R(s) for s in (
    "reader(screen) & not paused(privacy) & not blocked(window) & not private(window) -> can(see_screen)",
    "not reader(screen) -> not can(see_screen)",
    "paused(privacy) -> not can(see_screen)",
    "blocked(window) -> not can(see_screen)",
    "private(window) -> not can(see_screen)",
    "disabled(B) -> not may_click(B)",
)]

_SAID = {
    (False, "reader", "screen"): "I have a screen reader", (True, "reader", "screen"): "I have no screen reader set up",
    (False, "paused", "privacy"): "privacy mode is on", (True, "paused", "privacy"): "privacy mode is off",
    (False, "blocked", "window"): "the window in front is on your blocklist", (True, "blocked", "window"): "the window in front isn't blocked",
    (False, "private", "window"): "the window in front looks private", (True, "private", "window"): "the window in front doesn't look private",
}


def say_fact(a: Atom) -> str:
    """A fact as a sentence; the predicate itself when there is no wording for it."""
    if a[1] == "disabled" and not a[0]:
        return f"“{a[2][0]}” is disabled"
    return _SAID.get((a[0], a[1], a[2][0] if a[2] else ""), show(a))
