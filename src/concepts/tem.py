"""
src/concepts/tem.py

The "where" half of ASH's hippocampus: a Tolman-Eichenbaum machine, by rule.
Plan: documentation/design-2026-12-08-hippocampus-tem.md.  Source: documentation/hipocamus.md.

What hippocampus.py stores is *what* happened.  This adds *where* it happened, in a structure
that is learned once and reused everywhere:

  EVENT        (environment, action, observation).  An action is what changed; an observation is
               what was seen.  Nothing else goes in, and an action outside the family's
               vocabulary is refused, never guessed.
  ENVIRONMENT  one map: a family tree, one project's apps, one document.  Its nodes are the
               things seen in it and its edges are the actions observed between them.
               These are the FAST weights: one per environment, cheap to forget.
  FAMILY       a kind of environment (people, pc, grid, conversation ...).  Its rules are
               the SLOW weights, shared by every environment of that family.
  RULE         "uncle  =  (child-of, sibling-of)": an action is the same as a path of other
               actions, walked forwards or backwards ("~sister" walks a sister edge back).
               Rules are found whenever an observed edge closes a loop, are scored on every
               later observation (that is the prediction error), and are trusted only after
               they held in at least two places.
  PATH INTEGRATION
               where an action leads is read from the edge if it was seen, otherwise worked out
               from the trusted rules -- the position comes from the actions, not from seeing.
               That is why accuracy grows with the *nodes* visited rather than every edge
               (the video's lookup-table comparison, 12:05-13:16).

The deterministic, symbolic form is deliberate (ASH never lets a model route): every
prediction comes with the path that produced it, so it can be read back and corrected.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import zlib
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np

logger = logging.getLogger("ash.concepts.tem")

MAX_RULE_LEN = 3
MAX_RULES_PER_ACTION = 120
MAX_FRONTIER = 12
MAX_EVIDENCE = 400
TRUST_MIN_PLACES = 2
TRUST_MIN_PRECISION = 0.8

FAMILIES: Dict[str, Tuple[str, ...]] = {
    "grid": ("north", "south", "east", "west"),
    "people": ("father", "mother", "parent", "son", "daughter", "child", "brother", "sister", "sibling", "husband", "wife", "partner",
               "uncle", "aunt", "nephew", "niece", "cousin", "grandfather", "grandmother", "grandparent", "grandson", "granddaughter",
               "grandchild", "friend", "colleague", "boss", "neighbour", "teacher", "student", "roommate", "fiance", "fiancee"),
    "conversation": ("new_topic", "follow_up", "back_to", "aside"),
    "pc": ("switch_app", "open_file", "back", "idle", "return"),
    "day": ("next_hour", "event", "wake", "sleep", "arrive", "leave"),
    "skill": ("step",),
    "document": ("next", "back", "section"),
    "video": ("next",),
    "place": ("arrive", "leave", "switch_on", "switch_off"),
}
_ALIAS = {"neighbor": "neighbour", "kid": "child", "dad": "father", "mom": "mother", "mum": "mother", "bro": "brother", "sis": "sister",
          "spouse": "partner", "girlfriend": "partner", "boyfriend": "partner", "grandma": "grandmother", "grandpa": "grandfather",
          "coworker": "colleague", "co-worker": "colleague", "workmate": "colleague", "manager": "boss"}

Step = Tuple[str, bool]                      # (action, forwards)
Rule = Tuple[Step, ...]


def key(obs: str) -> str:
    return re.sub(r"\s+", " ", str(obs or "").strip().lower())


def say_path(path: Rule) -> str:
    return ", ".join((a if fw else "~" + a) for a, fw in path)


def where_vec(env: str, node: str, dim: int = 384) -> np.ndarray:
    """A fixed code for one place in one environment -- what makes the same thing seen in two places two memories."""
    rng = np.random.default_rng(zlib.crc32(f"{env}\x00{node}".encode("utf-8")))
    v = rng.standard_normal(dim).astype(np.float32)
    return v / float(np.linalg.norm(v))


@dataclass
class RuleStats:
    evidence: Dict[str, float] = field(default_factory=dict)       # "env|node" -> precision seen there

    @property
    def places(self) -> int:
        return len(self.evidence)

    @property
    def precision(self) -> float:
        return sum(self.evidence.values()) / len(self.evidence) if self.evidence else 0.0

    def trusted(self) -> bool:
        return self.places >= TRUST_MIN_PLACES and self.precision >= TRUST_MIN_PRECISION

    def note(self, where: str, prec: float) -> None:
        self.evidence.pop(where, None)
        self.evidence[where] = float(prec)
        while len(self.evidence) > MAX_EVIDENCE:
            self.evidence.pop(next(iter(self.evidence)))


class Family:
    """The slow, shared half: which actions exist, and the rules that relate them."""

    def __init__(self, name: str, actions: Iterable[str]):
        self.name = name
        self.actions = tuple(actions)
        self.rules: Dict[str, Dict[Rule, RuleStats]] = {}
        self.target_tags: Dict[str, Counter] = {}

    def action(self, a: Optional[str]) -> Optional[str]:
        if not a:
            return None
        a = key(a).replace(" ", "_")
        a = _ALIAS.get(a, a)
        if a.endswith("s") and a[:-1] in self.actions:
            a = a[:-1]
        return a if a in self.actions else None

    def required_tag(self, a: str) -> Optional[str]:
        c = self.target_tags.get(a)
        if not c:
            return None
        tag, n = c.most_common(1)[0]
        total = sum(c.values())
        return tag if total >= 3 and n / total >= 0.95 else None

    def trusted_rules(self, a: str) -> List[Tuple[Rule, RuleStats]]:
        out = [(r, s) for r, s in (self.rules.get(a) or {}).items() if s.trusted()]
        out.sort(key=lambda rs: (-rs[1].precision, len(rs[0]), -rs[1].places))
        return out

    def prune(self, a: str) -> None:
        """Rules that were tried in several places and failed go first; a rule seen once is never crowded out by older ones
        just for being new (it would never get the second place it needs to be trusted)."""
        rs = self.rules.get(a) or {}
        if len(rs) <= MAX_RULES_PER_ACTION:
            return
        for r in [r for r, st in rs.items() if st.places >= 3 and st.precision < 0.5]:
            del rs[r]
        if len(rs) > 2 * MAX_RULES_PER_ACTION:
            keep = sorted(rs.items(), key=lambda kv: (-(kv[1].precision * min(kv[1].places, 5)), len(kv[0])))[:MAX_RULES_PER_ACTION]
            self.rules[a] = dict(keep)


class Env:
    """The fast half: one map, its own nodes and edges, and where ASH is in it now."""

    def __init__(self, name: str, family: str):
        self.name = name
        self.family = family
        self.nodes: Dict[str, Dict[str, Any]] = {}
        self.out: Dict[str, Dict[str, Set[str]]] = {}
        self.back: Dict[str, Dict[str, Set[str]]] = {}
        self.cur: Optional[str] = None
        self.private = False
        self.count: Dict[Tuple[str, str, str], int] = {}       # how often each link was taken: a habit is the link taken most

    def node(self, obs: str, tag: Optional[str] = None) -> str:
        k = key(obs)
        n = self.nodes.setdefault(k, {"obs": str(obs).strip(), "seen": 0})
        n["seen"] += 1
        if tag:
            n["tag"] = tag
        return k

    def has_edge(self, u: str, a: str, w: str) -> bool:
        return w in (self.out.get(u) or {}).get(a, ())

    def add_edge(self, u: str, a: str, w: str, n: int = 1) -> None:
        self.count[(u, a, w)] = self.count.get((u, a, w), 0) + n
        self.out.setdefault(u, {}).setdefault(a, set()).add(w)
        self.back.setdefault(w, {}).setdefault(a, set()).add(u)

    def drop_edge(self, u: str, a: str, w: str) -> None:
        (self.out.get(u) or {}).get(a, set()).discard(w)
        (self.back.get(w) or {}).get(a, set()).discard(u)
        self.count.pop((u, a, w), None)

    def neighbours(self, u: str) -> Iterable[Tuple[Step, str]]:
        for a, ws in (self.out.get(u) or {}).items():
            for w in ws:
                yield (a, True), w
        for a, us in (self.back.get(u) or {}).items():
            for v in us:
                yield (a, False), v

    def walk(self, u: str, path: Rule) -> Dict[str, List[str]]:
        """Every end of `path` from u, each with the nodes it went through."""
        frontier: Dict[str, List[str]] = {u: [u]}
        for a, fw in path:
            nxt: Dict[str, List[str]] = {}
            for x, via in frontier.items():
                tbl = (self.out if fw else self.back).get(x) or {}
                for y in sorted(tbl.get(a, ())):
                    if y not in nxt:
                        nxt[y] = via + [y]
            if not nxt or len(nxt) > MAX_FRONTIER:
                return {}
            frontier = nxt
        return frontier


@dataclass
class Prediction:
    node: str
    obs: str
    conf: float
    direct: bool
    path: Rule = ()
    via: Tuple[str, ...] = ()

    def why(self, env: Optional[Env] = None) -> str:
        if self.direct:
            return "seen before"
        names = [((env.nodes.get(v) or {}).get("obs") if env else v) or v for v in self.via]
        steps = []
        for i, (a, fw) in enumerate(self.path):
            nxt = names[i + 1] if i + 1 < len(names) else "?"
            steps.append(f"{nxt} is {names[i]}'s {a}" if fw else f"{names[i]} is {nxt}'s {a}")
        return "; ".join(steps)


class TEM:
    def __init__(self, families: Optional[Dict[str, Iterable[str]]] = None, path: Optional[str] = None,
                 hippocampus: Any = None, clock: Callable[[], float] = time.time):
        self.families: Dict[str, Family] = {n: Family(n, a) for n, a in (families or FAMILIES).items()}
        self.envs: Dict[str, Env] = {}
        self.path = path
        self.hippocampus = hippocampus
        self.clock = clock
        self.score: Dict[str, deque] = {}            # family -> recent prediction hits (1/0), for thresholds
        self.events = 0
        if path:
            self.load()

    # ------------------------------------------------------------------ environments
    def env(self, name: str, family: str) -> Env:
        e = self.envs.get(name)
        if e is None:
            if family not in self.families:
                raise KeyError(f"unknown family {family!r}")
            e = self.envs[name] = Env(name, family)
        return e

    def forget_env(self, name: str) -> bool:
        """Clears one map; the family's rules are kept (step 40)."""
        e = self.envs.pop(name, None)
        if e is not None and self.hippocampus is not None:
            for tid in [t.id for t in list(self.hippocampus.traces.values()) if (getattr(t, "where", None) or ("",))[0] == name]:
                self.hippocampus._remove(tid)
        return e is not None

    # ------------------------------------------------------------------ learning
    def _learn(self, env: Env, u: str, a: str, w: str) -> None:
        fam = self.families[env.family]
        tag = (env.nodes.get(w) or {}).get("tag")
        if tag:
            fam.target_tags.setdefault(a, Counter())[tag] += 1
        req = fam.required_tag(a)
        truth = set((env.out.get(u) or {}).get(a, ()))
        found = self._paths(env, u, w, exclude=(u, a, w))
        rules = fam.rules.setdefault(a, {})
        for r in found:
            rules.setdefault(r, RuleStats())
        here = f"{env.name}|{u}"
        for r, st in rules.items():
            ends = self._ends(env, u, r, req)
            if not ends:
                continue
            st.note(here, len(ends & truth) / len(ends))
        fam.prune(a)

    def _ends(self, env: Env, u: str, r: Rule, req: Optional[str]) -> Set[str]:
        ends = set(env.walk(u, r)) - {u}
        if req:
            ends = {x for x in ends if (env.nodes.get(x) or {}).get("tag") in (None, req)}
        return ends

    def _paths(self, env: Env, u: str, w: str, exclude: Tuple[str, str, str]) -> List[Rule]:
        out: List[Rule] = []
        stack: deque = deque([(u, (), (u,))])            # shortest paths first, so a busy map cannot crowd them out
        eu, ea, ew = exclude
        while stack:
            x, path, seen = stack.popleft()
            if len(path) >= MAX_RULE_LEN:
                continue
            for (a, fw), y in env.neighbours(x):
                if (fw and (x, a, y) == (eu, ea, ew)) or (not fw and (y, a, x) == (eu, ea, ew)):
                    continue
                if y in seen and y != w:
                    continue
                p = path + ((a, fw),)
                if y == w:
                    out.append(p)
                elif len(p) < MAX_RULE_LEN:
                    stack.append((y, p, seen + (y,)))
            if len(out) > 60:
                break
        return out

    # ------------------------------------------------------------------ the event
    def observe(self, env_name: str, family: str, action: Optional[str], obs: str, vec: Optional[np.ndarray] = None,
                tag: Optional[str] = None, learn: bool = True) -> Dict[str, Any]:
        """One step: predict where `action` leads, then see `obs` there, and learn from the difference."""
        env = self.env(env_name, family)
        fam = self.families[family]
        a = fam.action(action) if action else None
        if action and a is None:
            return {"refused": True, "why": f"{action!r} is not a {family} action"}
        u = env.cur
        pred = self.predict(env_name, a, frm=u) if (u and a) else []
        w = env.node(obs, tag)
        hit: Optional[bool] = None
        if pred:
            hit = pred[0].node == w
            # Scored when there was something to get wrong: a link worked out by rule, or a habit with more than one way
            # out (after VS Code: Chrome 9 times, Slack twice). A place with only one way out is not a prediction.
            if not pred[0].direct or len(pred) > 1 or pred[0].conf < 1.0:
                self.score.setdefault(family, deque(maxlen=100)).append(1 if hit else 0)
        if u and a and learn and not env.private:
            new = not env.has_edge(u, a, w)
            env.add_edge(u, a, w)
            if new:
                self._learn(env, u, a, w)
        env.cur = w
        self.events += 1
        if self.hippocampus is not None and vec is not None and not env.private:
            self.hippocampus.store(vec, text=str(obs), where=(env_name, w), where_code=where_vec(env_name, w, len(vec)))
        surprise = 0.5 if hit is None else (0.0 if hit else 1.0)
        return {"node": w, "predicted": pred[0] if pred else None, "hit": hit, "surprise": surprise}

    def tell(self, env_name: str, family: str, src: str, action: str, dst: str, src_tag: Optional[str] = None,
             dst_tag: Optional[str] = None) -> Dict[str, Any]:
        """A stated fact ("Kate is Mary's daughter"): an edge without moving. Returns what was expected first."""
        env = self.env(env_name, family)
        a = self.families[family].action(action)
        if a is None:
            return {"refused": True}
        u, w = env.node(src, src_tag), env.node(dst, dst_tag)
        pred = self.predict(env_name, a, frm=u)
        if not env.private and not env.has_edge(u, a, w):
            env.add_edge(u, a, w)
            self._learn(env, u, a, w)
        hit = (w in {p.node for p in pred}) if pred else None
        if pred and not pred[0].direct:
            self.score.setdefault(family, deque(maxlen=100)).append(1 if hit else 0)
        return {"predicted": pred, "hit": hit}

    def teleport(self, env_name: str, family: str, obs: str, tag: Optional[str] = None) -> str:
        env = self.env(env_name, family)
        env.cur = env.node(obs, tag)
        return env.cur

    # ------------------------------------------------------------------ reading it
    def predict(self, env_name: str, action: Optional[str], frm: Optional[str] = None) -> List[Prediction]:
        env = self.envs.get(env_name)
        if env is None:
            return []
        fam = self.families[env.family]
        a = fam.action(action)
        u = key(frm) if frm else env.cur
        if a is None or u is None or u not in env.nodes:
            return []
        direct = (env.out.get(u) or {}).get(a, ())
        if direct:
            n = {w: env.count.get((u, a, w), 1) for w in direct}
            total = float(sum(n.values()))
            if fam.name == "people" or total <= 1:
                return [Prediction(w, env.nodes[w]["obs"], 1.0, True) for w in sorted(direct)]
            return [Prediction(w, env.nodes[w]["obs"], n[w] / total, True) for w in sorted(direct, key=lambda w: (-n[w], w))]
        req = fam.required_tag(a)
        votes: Dict[str, float] = {}
        sure: Dict[str, float] = {}
        best: Dict[str, Tuple[Rule, List[str]]] = {}
        for r, st in fam.trusted_rules(a)[:40]:
            ends = env.walk(u, r)
            ends = {x: v for x, v in ends.items() if x != u and (not req or (env.nodes.get(x) or {}).get("tag") in (None, req))}
            if not ends:
                continue
            for x, via in ends.items():
                votes[x] = votes.get(x, 0.0) + st.precision / len(ends)
                sure[x] = max(sure.get(x, 0.0), st.precision)          # a rule with many true ends (two nephews) is as sure of each
                if x not in best:
                    best[x] = (r, via)
        if not votes:
            return []
        out = []
        for x, v in sorted(votes.items(), key=lambda kv: -kv[1]):
            r, via = best[x]
            conf = sure[x]
            out.append(Prediction(x, env.nodes[x]["obs"], float(conf), False, r, tuple(via)))
        return out

    def simulate(self, env_name: str, actions: Iterable[str], frm: Optional[str] = None) -> List[Prediction]:
        """Run ahead without moving (step 35): where each action in turn would lead, by the same rules. Stops at the
        first step it cannot tell."""
        out: List[Prediction] = []
        cur = frm
        for a in actions:
            p = self.predict(env_name, a, frm=cur)
            if not p:
                break
            out.append(p[0])
            cur = p[0].node
        return out

    def route(self, env_name: str, src: str, dst: str, max_len: int = 4) -> Optional[List[Tuple[Step, str]]]:
        """The shortest way from one place to another on a map (step 36): [((action, forwards), node), ...]."""
        env = self.envs.get(env_name)
        s, d = key(src), key(dst)
        if env is None or s not in env.nodes or d not in env.nodes:
            return None
        if s == d:
            return []
        prev: Dict[str, Tuple[str, Step]] = {s: ("", ("", True))}
        q = deque([(s, 0)])
        while q:
            x, n = q.popleft()
            if n >= max_len:
                continue
            for step, y in sorted(env.neighbours(x), key=lambda sy: (not sy[0][1], sy[0][0], sy[1])):
                if y in prev:
                    continue
                prev[y] = (x, step)
                if y == d:
                    path = []
                    while y != s:
                        px, st = prev[y]
                        path.append((st, y))
                        y = px
                    return list(reversed(path))
                q.append((y, n + 1))
        return None

    def what_at(self, env_name: str, node: str) -> Optional[str]:
        env = self.envs.get(env_name)
        n = (env.nodes.get(key(node)) if env else None)
        return n["obs"] if n else None

    def where(self, obs: str) -> List[Tuple[str, str]]:
        """Every place this was seen: (environment, node)."""
        k = key(obs)
        return [(e.name, k) for e in self.envs.values() if k in e.nodes]

    def where_like(self, vec: np.ndarray, n: int = 5) -> List[Tuple[Tuple[str, str], float, str]]:
        """Where was I last time I saw something like this (by meaning, through the hippocampus)."""
        if self.hippocampus is None:
            return []
        return [(t.where, s, t.text) for t, s in self.hippocampus.recall(vec, n=n * 3) if getattr(t, "where", None)][:n]

    def accuracy(self, family: str) -> Tuple[float, int]:
        d = self.score.get(family)
        return ((sum(d) / len(d)) if d else 0.0, len(d) if d else 0)

    def status(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"events": self.events, "families": {}}
        for name, fam in self.families.items():
            envs = [e for e in self.envs.values() if e.family == name]
            if not envs and not fam.rules:
                continue
            acc, n = self.accuracy(name)
            out["families"][name] = {"environments": len(envs), "places": sum(len(e.nodes) for e in envs),
                                     "rules_trusted": sum(1 for a in fam.rules for _ in fam.trusted_rules(a)),
                                     "accuracy": round(acc, 3), "predictions": n}
        return out

    # ------------------------------------------------------------------ persistence (step 10)
    def save(self) -> None:
        if not self.path:
            return
        data = {"v": 1, "families": {}, "envs": {}, "score": {f: list(d) for f, d in self.score.items()}, "events": self.events}
        for n, fam in self.families.items():
            data["families"][n] = {"actions": list(fam.actions), "tags": {a: dict(c) for a, c in fam.target_tags.items()},
                                   "rules": {a: [[[list(s) for s in r], {k: v for k, v in st.evidence.items() if not k.startswith("__prior")}] for r, st in rs.items()]
                                     for a, rs in fam.rules.items()}}
        for n, e in self.envs.items():
            data["envs"][n] = {"family": e.family, "nodes": e.nodes, "cur": e.cur, "private": e.private,
                               "edges": [[u, a, w, e.count.get((u, a, w), 1)] for u, d in e.out.items() for a, ws in d.items() for w in sorted(ws)]}
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(tmp, self.path)

    def load(self) -> bool:
        try:
            with open(self.path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return False
        if not isinstance(data, dict) or data.get("v") != 1:
            logger.warning("tem state %s is not version 1; starting fresh", self.path)
            return False
        try:
            for n, fd in (data.get("families") or {}).items():
                fam = self.families.get(n)
                if fam is None:
                    continue
                fam.target_tags = {a: Counter(c) for a, c in (fd.get("tags") or {}).items()}
                for a, rs in (fd.get("rules") or {}).items():
                    for r, ev in rs:
                        fam.rules.setdefault(a, {})[tuple((s[0], bool(s[1])) for s in r)] = RuleStats(dict(ev))
            for n, ed in (data.get("envs") or {}).items():
                if ed.get("family") not in self.families:
                    continue
                e = self.envs[n] = Env(n, ed["family"])
                e.nodes, e.cur, e.private = dict(ed.get("nodes") or {}), ed.get("cur"), bool(ed.get("private"))
                for row in ed.get("edges") or []:
                    e.add_edge(row[0], row[1], row[2], int(row[3]) if len(row) > 3 else 1)
            self.score = {f: deque(v, maxlen=100) for f, v in (data.get("score") or {}).items()}
            self.events = int(data.get("events") or 0)
        except (TypeError, ValueError, KeyError, IndexError):
            logger.warning("tem state %s is damaged; starting fresh", self.path)
            self.families = {n: Family(n, f.actions) for n, f in self.families.items()}
            self.envs, self.score = {}, {}
            return False
        return True


# ---------------------------------------------------------------------------------------------------------------------------------------
# A prior for the people family.  The video's model learns kinship from many family trees before it meets yours; ASH does the same,
# once, from made-up families (seeded, so every install learns the same rules).  Your own people are then one more environment.
_F = {"mother", "wife", "daughter", "sister", "aunt", "niece", "grandmother", "granddaughter", "fiancee"}
_M = {"father", "husband", "son", "brother", "uncle", "nephew", "grandfather", "grandson", "fiance"}


def gender_of(relation: str) -> Optional[str]:
    return "f" if relation in _F else "m" if relation in _M else None


def synthetic_family(m: "TEM", name: str, rng) -> None:
    ids = iter(range(10 ** 6))

    def person(g):
        return (f"{name}-{next(ids)}", g)
    links: List[Tuple[Tuple[str, str], str, Tuple[str, str]]] = []

    def rel(a, gendered_m, gendered_f, generic, b):
        links.append((a, gendered_m if b[1] == "m" else gendered_f, b))
        if generic:
            links.append((a, generic, b))
    gp = [person("m"), person("f")]
    rel(gp[0], "husband", "wife", "partner", gp[1])
    rel(gp[1], "husband", "wife", "partner", gp[0])
    kids = [person(rng.choice("mf")) for _ in range(3)]
    fams = []
    for k in kids:
        for p in gp:
            rel(p, "son", "daughter", "child", k)
            rel(k, "father", "mother", "parent", p)
        for o in kids:
            if o != k:
                rel(k, "brother", "sister", "sibling", o)
        mate = person("f" if k[1] == "m" else "m")
        rel(k, "husband", "wife", "partner", mate)
        rel(mate, "husband", "wife", "partner", k)
        gk = [person(rng.choice("mf")) for _ in range(2)]
        fams.append((k, mate, gk))
        for g in gk:
            for p in (k, mate):
                rel(p, "son", "daughter", "child", g)
                rel(g, "father", "mother", "parent", p)
            for p in gp:
                rel(p, "grandson", "granddaughter", "grandchild", g)
                rel(g, "grandfather", "grandmother", "grandparent", p)
            for o in gk:
                if o != g:
                    rel(g, "brother", "sister", "sibling", o)
            for o in kids:
                if o != k:
                    rel(g, "uncle", "aunt", None, o)
                    rel(o, "nephew", "niece", None, g)
    for i, (_k, _m, gk) in enumerate(fams):
        for j, (_k2, _m2, gk2) in enumerate(fams):
            if i != j:
                for g in gk:
                    for o in gk2:
                        rel(g, "cousin", "cousin", None, o)
    rng.shuffle(links)
    for a, r, b in links:
        m.tell(name, "people", a[0], r, b[0], a[1], b[1])


def kinship_prior(m: "TEM", trees: int = 6, seed: int = 0x7E4) -> None:
    import random as _r
    rng = _r.Random(seed)
    for i in range(trees):
        synthetic_family(m, f"__prior{i}", rng)
    for i in range(trees):
        m.envs.pop(f"__prior{i}", None)            # the rules stay; the made-up people go
