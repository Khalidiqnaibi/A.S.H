"""
src/daemon/learn/temlink.py

Where ASH's "where" engine (src/concepts/tem.py) meets what ASH already does.  Phase C-E of
documentation/design-2026-12-08-hippocampus-tem.md.  Every part of ASH that sees things happen
in order feeds one engine, each as its own family of maps:

    conversation   the subjects talked about (topicstack), moved between by new topic / follow up / back to
    pc             the apps used in each project (the active-window events), by switching
    day            what is usually going on at each hour of each weekday
    people         who is who (the people ASH was told about), by relation -- with relations never stated
                   worked out from the rest ("Lina is your niece": your sister Sara's daughter)
    skill          each taught skill's steps and how each went
    document/video the parts of a document or the lines of a video, in order
    place          arriving at and leaving places and devices

Rules for speaking (step 48): the engine always learns, silently, and writes what it expected and what
happened to logs/tem_shadow.jsonl.  A family may say something only once it has been right often
enough -- a bar per family, measured on its own predictions.  A relation worked out for people is
always said as a guess ("I think") with the path that gave it, and kept only on a yes.
ASH_TEM=0 turns the whole thing off and every hook falls back to what ASH did before.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from collections import deque
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.concepts import tem as T

logger = logging.getLogger("ash.daemon.learn.temlink")

BARS = {"pc": 0.8, "conversation": 0.8, "day": 0.8, "skill": 0.8, "document": 0.8, "video": 0.8, "place": 0.8, "people": 0.9}
MIN_PREDICTIONS = 20
PEOPLE_CONF = 0.9
ME = "me"
GENERIC = {"brother": "sibling", "sister": "sibling", "father": "parent", "mother": "parent", "son": "child", "daughter": "child",
           "husband": "partner", "wife": "partner", "spouse": "partner", "boyfriend": "partner", "girlfriend": "partner",
           "grandfather": "grandparent", "grandmother": "grandparent", "grandson": "grandchild", "granddaughter": "grandchild"}
SYMMETRIC = {"married": "partner", "partners": "partner", "siblings": "sibling", "cousins": "cousin", "colleagues": "colleague",
             "friends": "friend", "neighbors": "neighbour", "neighbours": "neighbour", "roommates": "roommate"}
_TOLD = re.compile(r"^\s*(?P<a>.+?)\s+is\s+(?P<b>.+?)'s\s+(?P<r>[a-z -]+?)\s*$", re.I)


PROJECT_MIN = 20
_COMMANDY = re.compile(r"^(?:click|press|open|close|switch|scroll|type|go|show|play|stop|search|find|select|copy|paste|refresh|minimi[sz]e|maximi[sz]e|ash)\b", re.I)

_PRIOR = None


def enabled() -> bool:
    return str(os.environ.get("ASH_TEM", "1")).strip().lower() not in ("0", "off", "false", "no")


_FILLER = {"huh", "yo", "uh", "um", "umm", "hmm", "ah", "oh", "ya", "yeah", "yep", "okay", "ok", "hey", "mm", "er", "eh", "like", "so", "well", "the", "a", "an"}


def misheard_topic(f: str) -> bool:
    """A subject that is most likely the recogniser's noise (8 Dec: "huh yo", "breath f11"): filler words only, a word glued to digits, or no word of 4+ letters."""
    ws = f.split()
    if not ws or all(w in _FILLER for w in ws):
        return True
    if any(any(c.isdigit() for c in w) and any(c.isalpha() for c in w) for w in ws):
        return True
    if sum(1 for w in ws if w in _FILLER) * 2 >= len(ws):
        return True
    return not any(len(w) >= 4 and w.isalpha() and w not in _FILLER for w in ws)


class Link:
    def __init__(self, state_dir: str, clock: Callable[[], float] = time.time, log_dir: Optional[str] = None, prior: bool = True):
        from src.concepts.hippocampus import Hippocampus
        os.makedirs(state_dir, exist_ok=True)
        self.clock = clock
        self.engine = T.TEM(path=os.path.join(state_dir, "tem.json"), hippocampus=Hippocampus(), clock=clock)
        self.shadow_path = os.path.join(log_dir or state_dir, "tem_shadow.jsonl")
        self._lock = threading.RLock()
        self._dirty = 0
        self._synced: set = set()
        self.trail: deque = deque(maxlen=12)              # the conversation's subjects, in order (where were we)
        self.last_guess: Optional[Dict[str, Any]] = None  # the relation last offered as a guess, for "yes" / "no, she's my cousin"
        self.asked: set = set()
        self.rejected: set = set()                        # (person, relation) guesses the person said no to
        self._want_prior = prior
        self._prior_done = False
        self._proj = {}
        self._side = os.path.join(state_dir, "temlink.json")     # what was asked and refused, kept across restarts
        try:
            with open(self._side, encoding="utf-8") as f:
                d = json.load(f)
            self.asked = {tuple(x) for x in d.get("asked", [])}
            self.rejected = {tuple(x) for x in d.get("rejected", [])}
        except (OSError, ValueError, TypeError):
            pass

    def _prior(self) -> None:
        """The kinship rules, learned once per process from made-up families, the first time people are needed -- not at
        start-up, where a second of training would hold up whatever touched the engine first."""
        if not self._want_prior or self._prior_done:
            return
        self._prior_done = True
        global _PRIOR
        if _PRIOR is None:
            scratch = T.TEM()
            T.kinship_prior(scratch)
            _PRIOR = (scratch.families["people"].rules, scratch.families["people"].target_tags)
        fam = self.engine.families["people"]
        for a, rs in _PRIOR[0].items():
            mine = fam.rules.setdefault(a, {})
            for r, st in rs.items():
                if r not in mine:
                    mine[r] = T.RuleStats(dict(st.evidence))
                else:
                    for k, v in st.evidence.items():                  # the made-up places are not saved (they were most of the file); they are learned again here
                        mine[r].evidence.setdefault(k, v)
        for a, c in _PRIOR[1].items():
            fam.target_tags.setdefault(a, T.Counter()).update(c)

    # ------------------------------------------------------------------ bookkeeping
    def _shadow(self, family: str, env: str, action: str, r: Dict[str, Any]) -> None:
        p = r.get("predicted")
        if p is None or getattr(p, "direct", False):
            return
        try:
            os.makedirs(os.path.dirname(self.shadow_path) or ".", exist_ok=True)
            with open(self.shadow_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"t": round(self.clock(), 1), "family": family, "env": env, "action": action, "expected": p.obs,
                                    "actual": (self.engine.envs[env].nodes.get(r.get("node")) or {}).get("obs", r.get("node")),
                                    "hit": bool(r.get("hit")), "why": T.say_path(p.path)}) + "\n")
        except OSError:
            pass

    def _touch(self, n: int = 1) -> None:
        self._dirty += n
        if self._dirty >= 25:
            self.save()

    def save(self) -> None:
        with self._lock:
            self._dirty = 0
            try:
                self.engine.save()
                with open(self._side + ".tmp", "w", encoding="utf-8") as f:
                    json.dump({"asked": sorted(self.asked), "rejected": sorted(self.rejected)}, f)
                os.replace(self._side + ".tmp", self._side)
            except OSError:
                logger.debug("tem save failed", exc_info=True)

    def may_speak(self, family: str) -> bool:
        if not enabled():
            return False
        acc, n = self.engine.accuracy(family)
        return n >= MIN_PREDICTIONS and acc >= BARS.get(family, 0.9)

    def _observe(self, env: str, family: str, action: Optional[str], obs: str, **kw) -> Dict[str, Any]:
        with self._lock:
            r = self.engine.observe(env, family, action, obs, **kw)
            if action and not r.get("refused"):
                self._shadow(family, env, action, r)
            self._touch()
            return r

    # ------------------------------------------------------------------ pc (step 21)
    def window(self, app: str, project: str = "", private: bool = False) -> Optional[Dict[str, Any]]:
        app = re.sub(r"\.exe$", "", str(app or "").strip(), flags=re.I).lower()
        if private or not app or not enabled():
            return None
        # Every switch goes on the computer's one map (8 Dec replay: split by project, 297 switches made 35 maps too thin
        # to learn a habit from); a project with a name also keeps its own.
        out = None
        proj = project.strip().lower()
        if proj:
            self._proj[proj] = self._proj.get(proj, 0) + 1
        own = ["pc:" + proj] if proj and ("pc:" + proj in self.engine.envs or self._proj[proj] >= PROJECT_MIN) else []   # a project's own map only once it has enough to learn from
        for env in ["pc:general"] + own:
            e = self.engine.envs.get(env)
            if e is not None and e.cur == T.key(app):
                continue
            r = self._observe(env, "pc", "switch_app" if (e is not None and e.cur) else None, app)
            out = out or r
        return out

    def next_app(self, project: str = "") -> Optional[T.Prediction]:
        env = "pc:" + (project.strip().lower() or "general")
        p = self.engine.predict(env, "switch_app")
        return p[0] if p and p[0].conf >= 0.6 and (len(p) > 1 or not p[0].direct or self._taken(env, p[0].node) >= 3) else None

    def _taken(self, env_name: str, w: str) -> int:
        e = self.engine.envs.get(env_name)
        return e.count.get((e.cur, "switch_app", w), 0) if e is not None and e.cur else 0

    def usual_after(self, app: str, project: str = "", steps: int = 3) -> List[Tuple[str, int]]:
        """What usually follows `app`, as a short chain: ("chrome", 9) -- from how often each link was taken."""
        env = self.engine.envs.get("pc:" + (project.strip().lower() or "general"))
        if env is None:
            return []
        out, cur = [], T.key(app)
        for _ in range(steps):
            nxt = sorted((env.out.get(cur) or {}).get("switch_app", ()), key=lambda w, c=cur: -env.count.get((c, "switch_app", w), 1))
            nxt = [w for w in nxt if w not in [o for o, _ in out] and w != T.key(app)]
            if not nxt:
                break
            out.append((nxt[0], env.count.get((cur, "switch_app", nxt[0]), 1)))
            cur = nxt[0]
        return out

    # ------------------------------------------------------------------ conversation (steps 19-20)
    def topic(self, focus: str, before: List[str], vec: Any = None) -> None:
        f = T.key(focus)
        if not f or not enabled() or _COMMANDY.match(f) or len(f.replace(" ", "")) < 4 or misheard_topic(f):
            return                                           # a command or a mishearing is not a subject
        env = "conversation:" + datetime.fromtimestamp(self.clock()).date().isoformat()
        if before and before[0] == f:
            return
        act = "back_to" if f in before else "new_topic"
        e = self.engine.envs.get(env)
        self._observe(env, "conversation", act if (e is not None and e.cur) else None, f, vec=vec)
        if not self.trail or self.trail[-1] != f:
            self.trail.append(f)

    def talked_about(self, vec: Any, n: int = 3) -> List[Tuple[str, str]]:
        """When something like this came up before, by meaning: [(day, the subject as it was said)] -- the
        content-to-place direction of the memory (the video's "where was I last time I saw this?")."""
        out: List[Tuple[str, str]] = []
        for (env, _node), score, text in self.engine.where_like(vec, n=n * 2):
            if env.startswith("conversation:") and score >= 0.3 and (env[13:], text) not in out:
                out.append((env[13:], text))
        return out[:n]

    def where_were_we(self, asking: str = "") -> Optional[str]:
        """The subject before the one just taken up: what "where were we?" goes back to (the question's own subject left out)."""
        t = list(self.trail)
        if t and asking and t[-1] == T.key(asking):
            t = t[:-1]
        return t[-2] if len(t) >= 2 else (t[-1] if t else None)

    # ------------------------------------------------------------------ people (steps 25-26, 42-43)
    def _tell(self, a: str, rel: str, b: str) -> None:
        a_tag = None
        b_tag = T.gender_of(rel)
        r = self.engine.tell("people:me", "people", a, rel, b, a_tag, b_tag)
        p = (r.get("predicted") or [None])[0]
        if p is not None and not p.direct:
            self._shadow("people", "people:me", rel, {"predicted": p, "node": T.key(b), "hit": r.get("hit")})
        g = GENERIC.get(rel)
        if g:
            self.engine.tell("people:me", "people", a, g, b, a_tag, b_tag)

    def sync_people(self, kb: Any) -> int:
        """What ASH was told about people becomes the people map; once per fact."""
        if kb is None or not enabled():
            return 0
        self._prior()
        n = 0
        with self._lock:
            for k, p in list((getattr(kb, "people", {}) or {}).items()):
                name = str((p or {}).get("name") or k)
                rel = self.engine.families["people"].action(str((p or {}).get("relation") or ""))
                if rel and ("me", rel, name) not in self._synced:
                    self._synced.add(("me", rel, name))
                    self._tell(ME, rel, name)
                    n += 1
                for other, label in ((p or {}).get("between") or {}).items():
                    o = str(((getattr(kb, "people", {}) or {}).get(other) or {}).get("name") or other)
                    sig = (name, str(label), o)
                    if sig in self._synced:
                        continue
                    self._synced.add(sig)
                    lab = str(label).strip().lower()
                    m = _TOLD.match(lab)
                    if m:                                          # "kate is mary's daughter": mary -daughter-> kate
                        r = self.engine.families["people"].action(m.group("r"))
                        if r and T.key(m.group("a")) == T.key(name):
                            self._tell(o, r, name)
                            n += 1
                    elif lab in SYMMETRIC:
                        self._tell(name, SYMMETRIC[lab], o)
                        self._tell(o, SYMMETRIC[lab], name)
                        n += 1
            if n:
                self._touch(n)
        return n

    def guesses(self, about: Optional[str] = None) -> List[Tuple[str, T.Prediction]]:
        """Relations to you that were never said, worked out from the ones that were: (relation, prediction)."""
        self._prior()
        env = self.engine.envs.get("people:me")
        if env is None:
            return []
        told = {w for d in (env.out.get(ME) or {}).values() for w in d}
        out: Dict[str, Tuple[str, T.Prediction]] = {}
        for a in self.engine.families["people"].actions:
            if a in GENERIC.values() and a not in ("cousin",):
                continue                                            # "sibling" when "sister" is known says less
            for p in self.engine.predict("people:me", a, frm=ME):
                if p.direct or p.node in told or p.conf < PEOPLE_CONF or (about and p.node != T.key(about)) or (p.node, a) in self.rejected:
                    continue
                if p.node not in out or p.conf > out[p.node][1].conf:
                    out[p.node] = (a, p)
        return sorted(out.values(), key=lambda ap: (-ap[1].conf, ap[1].obs))

    def why_line(self, p: T.Prediction) -> str:
        env = self.engine.envs.get("people:me")
        if env is not None and p.path:                       # "Sara is your sister", not "sibling", when the exact word was said
            path = []
            for i, (a, fw) in enumerate(p.path):
                u, w = (p.via[i], p.via[i + 1]) if fw else (p.via[i + 1], p.via[i])
                exact = [x for x, g in GENERIC.items() if g == a and env.has_edge(u, x, w)]
                path.append((exact[0] if exact else a, fw))
            p = T.Prediction(p.node, p.obs, p.conf, p.direct, tuple(path), p.via)
        return p.why(env).replace("me's", "your").replace(" is me's", " is your").replace("me is", "you are")

    def relative_of(self, name: str, word: str, kb: Any = None) -> Optional[str]:
        """"Who is Afif's daughter?": asked of the people map, whether it was said or only worked out. None when the map holds nothing."""
        if not enabled():
            return None
        self._prior()
        rel = self.engine.families["people"].action(word)
        if not rel:
            return None
        ps = [p for p in self.engine.predict("people:me", rel, frm=name) if p.node != T.key(name) and p.conf >= PEOPLE_CONF]
        if not ps:
            return None
        parts = []
        for p in ps[:3]:
            if p.node == ME:
                parts.append("you")
                continue
            known = ((getattr(kb, "people", {}) or {}).get(p.node) or {}) if kb is not None else {}
            mine = f", your {known['relation']}" if known.get("relation") else ""
            parts.append(f"{p.obs}{mine}")
        owner = self.engine.envs["people:me"].nodes.get(T.key(name), {}).get("obs") or name
        how = "" if ps[0].direct else " (I worked it out -- " + self.why_line(ps[0]) + ")"
        parts.sort(key=lambda x: x == "you")
        return f"{owner}'s {rel} is " + " and ".join(parts) + how + "."

    def told_relative(self, owner: str, word: str, other: str, kb: Any) -> Optional[str]:
        """"Afif's daughter is Linda": kept as a link, never answered as if it were a question. None if the word is not a relation."""
        rel = self.engine.families["people"].action(word)
        if not rel or not enabled() or T.key(owner) in ("my", "your", "me", "you") or T.key(other) in ("me", "you"):
            return None
        known = getattr(kb, "people", {}) or {}
        if T.key(owner) not in known and T.key(owner) not in (self.engine.envs.get("people:me").nodes if "people:me" in self.engine.envs else {}):
            return None
        with self._lock:
            if hasattr(kb, "store_between"):
                kb.store_between(other.strip().title(), owner.strip().title(), f"{other.strip().title()} is {owner.strip().title()}'s {rel}")
            self._synced.discard((other.strip().title(), f"{other.strip().title()} is {owner.strip().title()}'s {rel}", owner.strip().title()))
            self._tell(T.key(owner), rel, other.strip().title())
            self._touch(3)
        rel_me = ((known.get(T.key(other)) or {}).get("relation"))
        return f"Got it -- {owner.strip().title()}'s {rel} is {other.strip().title()}" + (f", your {rel_me}" if rel_me else "") + "."

    def relation_line(self, name: str) -> Optional[str]:
        g = self.guesses(name)
        if not g:
            return None
        rel, p = g[0]
        self.last_guess = {"name": p.obs, "rel": rel, "path": p.path}
        return f"I think {p.obs} is your {rel} -- {self.why_line(p)}. Is that right?"

    def confirm(self, yes: bool, kb: Any = None, actual: Optional[str] = None) -> Optional[str]:
        """The answer to a guess: a yes keeps it (as told, step 42); a no, or the right relation, corrects the rules (step 43)."""
        g, self.last_guess = self.last_guess, None
        if not g:
            return None
        name, rel = g["name"], g["rel"]
        fam = self.engine.families["people"]
        with self._lock:
            if yes:
                self._tell(ME, rel, name)
                if kb is not None and hasattr(kb, "store_relation"):
                    kb.store_relation(name, role=rel, via="confirmed", source=f"{name} is your {rel} (worked out, then confirmed)")
                self._touch(5)
                return f"Got it -- {name} is your {rel}."
            before = {(p.obs, r) for r, p in self.guesses() if p.obs != name}
            self.rejected.add((T.key(name), rel))                      # never offered again for this person
            st = (fam.rules.get(rel) or {}).get(tuple(g["path"]))
            if st is not None:
                st.note(f"people:me|{ME}", 0.0)                        # one counterexample counts against the rule, here; it does not erase what held elsewhere
            if actual:
                a = fam.action(actual)
                if a:
                    self._tell(ME, a, name)
                    if kb is not None and hasattr(kb, "store_relation"):
                        kb.store_relation(name, role=a, via="corrected", source=f"{name} is your {a}")
            after = {(p.obs, r) for r, p in self.guesses() if p.obs != name}
            changed = [f"{n} (your {r})" for n, r in sorted(before - after)]
            self._touch(5)
            return f"Okay, not your {rel}." + (f" {name} is your {fam.action(actual)} -- noted." if actual and fam.action(actual) else "") + \
                (" I've also stopped assuming that for " + ", ".join(sorted(changed)) + "." if changed else "")

    def question(self) -> Optional[str]:
        """A free moment's question from a gap: a relation it worked out but was never told (step 37)."""
        for rel, p in self.guesses():
            k = (p.node, rel)
            if k in self.asked:
                continue
            self.asked.add(k)
            self.last_guess = {"name": p.obs, "rel": rel, "path": p.path}
            return f"Is {p.obs} your {rel}? I worked it out -- {self.why_line(p)} -- but you never said."
        return None

    # ------------------------------------------------------------------ skills (step 27)
    def skill_ran(self, name: str, steps: List[Dict[str, Any]], res: Dict[str, Any]) -> Optional[str]:
        """Each run is a walk through the skill's steps; a run that ends somewhere the last ones didn't is said."""
        if not enabled():
            return None
        env = "skill:" + T.key(name)
        failed_at = None if res.get("ok") else int(res.get("step") or 0)
        e = self.engine.envs.get(env)
        before = None
        if e is not None and failed_at is not None:
            before = [n for n in e.nodes if n == f"step {failed_at + 1}: ok"]
        with self._lock:
            self.engine.teleport(env, "skill", "start")
            for i, _s in enumerate(steps):
                if failed_at is not None and i > failed_at:
                    break
                outcome = "failed" if failed_at == i else "ok"
                self.engine.observe(env, "skill", "step", f"step {i + 1}: {outcome}")
            self._touch()
        if before:
            return f"That went differently from before: step {failed_at + 1} worked the other times."
        return None

    # ------------------------------------------------------------------ documents and videos (steps 29-30)
    def sequence(self, family: str, env: str, items: List[str]) -> int:
        items = [str(x).strip() for x in items if str(x).strip()]
        if not items or not enabled() or family not in ("document", "video"):
            return 0
        if family == "document":                     # a document's passages are long: its sentences are the parts
            items = [s.strip() for x in items for s in re.split(r"(?<=[.!?])\s+", x) if len(s.strip()) > 2][:3000]
        name = f"{family}:{T.key(env)[:80]}"
        with self._lock:
            self.engine.forget_env(name)
            self.engine.teleport(name, family, items[0])
            for x in items[1:]:
                self.engine.observe(name, family, "next", x)
            self.save()
        return len(items)

    def neighbour(self, text: str, after: bool = True) -> Optional[Tuple[str, str]]:
        """(source, the part right after / before the one that says `text`) in what was read or watched."""
        q = T.key(text)
        if len(q) < 3:
            return None
        for env in reversed(list(self.engine.envs.values())):
            if env.family not in ("document", "video"):
                continue
            hit = next((n for n in env.nodes if q in n), None)
            if hit is None:
                continue
            nxt = (env.out.get(hit) if after else env.back.get(hit)) or {}
            ws = sorted(nxt.get("next", ()))
            if ws:
                return env.name.split(":", 1)[1], env.nodes[ws[0]]["obs"]
        return None

    # ------------------------------------------------------------------ place and day (steps 24, 31)
    def place(self, event: str, where: str) -> Optional[Dict[str, Any]]:
        if not where or not enabled():
            return None
        e = self.engine.envs.get("place:home")
        return self._observe("place:home", "place", event if (e is not None and e.cur) else None, where)

    def day(self, now: float, activity: str) -> Optional[Dict[str, Any]]:
        a = T.key(activity)
        if not a or not enabled():
            return None
        d = datetime.fromtimestamp(now)
        env = "day:" + d.strftime("%A").lower()
        e = self.engine.envs.get(env)
        obs = f"{d.hour:02d}h {a}"
        if e is not None and e.cur == obs:
            return None
        return self._observe(env, "day", "next_hour" if (e is not None and e.cur) else None, obs)

    # ------------------------------------------------------------------ routes and runs ahead (steps 35-36)
    def people_route(self, a: str, b: str) -> Optional[str]:
        """How two people are connected, by the shortest chain of relations ASH holds."""
        r = self.engine.route("people:me", T.key(a) if T.key(a) not in ("me", "i", "myself") else ME, b)
        env = self.engine.envs.get("people:me")
        if not r or env is None:
            return None
        name = lambda k: "you" if k == ME else env.nodes[k]["obs"]
        cur, bits = (ME if T.key(a) in ("me", "i", "myself") else T.key(a)), []
        for (act, fw), y in r:
            if act in GENERIC.values():
                exact = [x for x, g in GENERIC.items() if g == act and (env.has_edge(cur, x, y) if fw else env.has_edge(y, x, cur))]
                act = exact[0] if exact else act
            bits.append(f"{name(y)} is {name(cur)}'s {act}" if fw else f"{name(cur)} is {name(y)}'s {act}")
            cur = y
        return "; ".join(bits).replace("you's", "your").replace("you is", "you are")

    def next_apps(self, project: str = "", n: int = 3) -> List[str]:
        env = "pc:" + (project.strip().lower() or "general")
        return [p.obs for p in self.engine.simulate(env, ["switch_app"] * n)]

    # ------------------------------------------------------------------ the day (step 24)
    def day_expect(self, now: float, activity: str) -> Optional[str]:
        """What usually goes on at this hour of this weekday, when it is not what is going on now."""
        d = datetime.fromtimestamp(now)
        env = self.engine.envs.get("day:" + d.strftime("%A").lower())
        if env is None or not self.may_speak("day"):
            return None
        here = [n for n in env.nodes if n.startswith(f"{d.hour:02d}h ") and env.nodes[n]["seen"] >= 3]
        if not here:
            return None
        usual = max(here, key=lambda n: env.nodes[n]["seen"]).split(" ", 1)[1]
        return None if usual == T.key(activity) else usual

    # ------------------------------------------------------------------ skills by analogy (step 28)
    _STOP = {"my", "the", "a", "an", "me", "it", "this", "that", "for", "to", "in", "on", "of", "and", "some", "all", "your"}

    def analogy(self, text: str, skills: Dict[str, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """"search spotify for jazz" when only "search youtube for <topic>" was taught: the same steps with the one
        word that differs swapped where the steps use it (the site or the app). Offered, read back, never run unasked."""
        words = re.findall(r"[a-z0-9.+-]+", str(text or "").lower())
        if not words or not enabled():
            return None
        for phrase, sk in skills.items():
            pw = phrase.split()
            slots = list(sk.get("slots") or [])
            if not pw or len(slots) > 1 or (slots and pw[-1] != slots[0]):
                continue
            fixed = pw[:-1] if slots else pw
            if len(words) < len(fixed) + (1 if slots else 0) or (not slots and len(words) != len(fixed)):
                continue
            diff = [i for i, w in enumerate(fixed) if words[i] != w]
            if len(diff) != 1:
                continue
            i = diff[0]
            old, new = fixed[i], words[i]
            if new in self._STOP or old in self._STOP or len(new) < 3 or not re.fullmatch(r"[a-z][a-z0-9.+-]*", new):
                continue
            steps = sk.get("steps") or []
            blob = json.dumps(steps).lower()
            if old not in blob:
                continue
            new_steps = json.loads(re.sub(re.escape(old), lambda _m: new, json.dumps(steps), flags=re.I))
            new_phrase = " ".join(fixed[:i] + [new] + fixed[i + 1:] + ([slots[0]] if slots else []))
            if new_phrase in skills:
                continue
            return {"phrase": new_phrase, "slots": slots, "steps": new_steps, "from": phrase, "old": old, "new": new}
        return None

    # ------------------------------------------------------------------ reading it
    def where_seen(self, text: str) -> List[str]:
        q = T.key(text)
        out = []
        for env in self.engine.envs.values():
            if any(q == n or (len(q) >= 4 and q in n) for n in env.nodes):
                out.append(env.name)
        return out

    def forget(self, name: str) -> List[str]:
        q = T.key(name)
        gone = [n for n in list(self.engine.envs) if n.split(":", 1)[-1] == q]
        for n in gone:
            self.engine.forget_env(n)
        if gone:
            self.save()
        return gone

    def sleep(self) -> Dict[str, Any]:
        """Offline: every map's links are scored again against the rules (step 33), the rules that failed in many
        places are dropped, and the state is written."""
        with self._lock:
            checked = 0
            for env in list(self.engine.envs.values()):
                for u, d in list(env.out.items()):
                    for a, ws in list(d.items()):
                        for w in list(ws)[:4]:
                            self.engine._learn(env, u, a, w)
                            checked += 1
                            if checked > 4000:
                                break
            dropped = 0
            for n in [n for n, e in self.engine.envs.items() if n.startswith("pc:") and n != "pc:general" and len(e.nodes) < 3]:
                self.engine.forget_env(n)                  # a project map too thin to learn anything from
                dropped += 1
            for fam in self.engine.families.values():
                for a, rs in fam.rules.items():
                    for r in [r for r, st in rs.items() if st.places >= 3 and st.precision < 0.5]:
                        del rs[r]
                        dropped += 1
            self.save()
        return {"checked": checked, "dropped": dropped}

    def status_line(self) -> str:
        st = self.engine.status()["families"]
        if not st:
            return "I haven't mapped anything yet."
        parts = []
        for fam, s in sorted(st.items()):
            if fam == "grid":
                continue
            acc = f", right {round(100 * s['accuracy'])}% of {s['predictions']} guesses" if s["predictions"] else ""
            parts.append(f"{fam}: {s['environments']} map{'s' if s['environments'] != 1 else ''}, {s['places']} places, "
                         f"{s['rules_trusted']} rules{acc}" + (" (speaking)" if self.may_speak(fam) else ""))
        return "What I've mapped -- " + "; ".join(parts) + "."
