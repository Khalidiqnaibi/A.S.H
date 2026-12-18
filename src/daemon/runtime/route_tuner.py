"""
src/daemon/runtime/route_tuner.py

ASH changing which rule hears a line first, from what the decision log (state/routes.jsonl) shows over many days -- as data, never as code.

What it may change lives in an overlay file next to the log (state/routes_overlay.json) and is read by routes.py every time it classifies a line:

    seeds_add   {route: [example lines]}   a route given examples (promote: a rule that keeps catching one kind of line becomes pickable by meaning)
    none_add    [lines]                    ordinary lines that must not be read as a route (what people corrected)
    accept      {route: threshold}         a stricter or looser bar for one route than route_accept
    disabled    [routes]                   a route nobody has reached by meaning for weeks stops being picked by meaning (its rule still runs, in priority order)
    veto        {route: [lines]}           lines like these were corrected for this route: it is not offered them (any route that is not HARD_PINNED, picked by meaning or not)
    unrouted    [{lines, n}]               lines that fell to the model again and again, grouped: what ASH could be taught next (no behaviour changes)

Nothing here touches a handler. The pinned routes (everything up to routes.PINNED_UNTIL: kids mode, pending replies, privacy and microphone commands) are never edited.

How a change is made, and unmade:
    * evidence first: a minimum of lines on a minimum of days, or of corrections ("nope", "that's wrong" within 30 s of a route's answer);
    * the change is replayed over the logged lines (held-out ones, not the ones it was built from); it is applied only if precision does not fall and F1 does not fall (stricter)
      or rises (looser or new);
    * making a route that DOES things fire more easily is never applied by itself: it waits as "needs_ok" until `--approve` (below);
    * at most CAP_PER_WEEK changes a week; every change is logged with its reason;
    * an applied change is a canary for CANARY_DAYS: if the route's corrected rate afterwards is clearly worse than before, it is reverted.

    python -m src.daemon.runtime.route_tuner state/routes_overlay.json                 what has changed, what waits
    python -m src.daemon.runtime.route_tuner state/routes_overlay.json --approve ID    apply one that waits (the running ASH picks the file up)
    python -m src.daemon.runtime.route_tuner state/routes_overlay.json --decline ID
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import threading
import time
from collections import defaultdict, deque
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger("ash.daemon.runtime.route_tuner")

CAP_PER_WEEK = 3
CANARY_DAYS = 7
CANARY_MIN = 8
TUNE_EVERY_S = 6 * 3600.0
MIN_LINES = 60                 # logged lines before new routes, looser bars or retirements are considered (corrections can act on fewer)
PROMOTE_MIN = 4                # lines one route took, on at least two days, before it may become pickable by meaning
TUNE_EVERY_ROWS = 50           # a round of tuning after this many new decisions (and once, early, after a start)
CORRECTION_S = 90.0            # a "no" this soon after a route's answer is about it
VETO_SIM = 0.85                # how close a line must be to a vetoed one to be kept from the route
MIN_ACC, MAX_ACC = 0.5, 0.85
REPLAY_ROWS = 1500
_NEG2 = re.compile(r"^\s*(?:that\s+(?:was|is)\s+(?:wrong|not\s+(?:right|it|what\s+i\s+wanted))|(?:wrong|not\s+the\s+right)\s+(?:one|thing|answer)|(?:stop|don'?t)\s+(?:doing\s+)?that|why\s+did\s+you\s+(?:do|say|open|switch|press)\b)", re.I)

_NEG = re.compile(r"^\s*(?:no+|nope|nah|wrong|that'?s\s+(?:not\s+(?:right|what\s+i\s+(?:asked|meant|said))|wrong|incorrect)|not\s+that|"
                  r"i\s+(?:didn'?t|did\s+not)\s+(?:ask|mean|say)\s+that|undo(?:\s+that)?|cancel\s+that)\b", re.I)


# ---- the overlay -----------------------------------------------------------------------------------------------------------------------------------------
class Overlay:
    def __init__(self, path: Optional[str]):
        self.path = path
        self.mtime = 0.0
        self.data: Dict[str, Any] = self._blank()
        self.load()

    @staticmethod
    def _blank() -> Dict[str, Any]:
        return {"version": 1, "seeds_add": {}, "none_add": [], "accept": {}, "disabled": [], "veto": {}, "changes": [], "unrouted": [], "last_run": {}}

    def load(self) -> None:
        data = self._blank()
        if self.path:
            try:
                with open(self.path, "r", encoding="utf-8") as fh:
                    data.update({k: v for k, v in json.load(fh).items() if k in data})
                self.mtime = os.path.getmtime(self.path)
            except (OSError, ValueError):
                pass
        self.data = data

    def stale(self) -> bool:
        try:
            return bool(self.path) and os.path.getmtime(self.path) != self.mtime
        except OSError:
            return False

    def save(self) -> None:
        if not self.path:
            return
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)) or ".", exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(self.data, fh, ensure_ascii=False, indent=1)
            os.replace(tmp, self.path)
            self.mtime = os.path.getmtime(self.path)
        except OSError:
            logger.exception("Could not save the route overlay")


def _path(rt) -> Optional[str]:
    lp = getattr(rt.cfg, "route_log_path", None)
    return os.path.join(os.path.dirname(lp) or ".", "routes_overlay.json") if lp else None


def overlay(rt) -> Overlay:
    ov = rt.__dict__.get("_route_overlay")
    if ov is None:
        ov = rt.__dict__["_route_overlay"] = Overlay(_path(rt))
        _sync(rt, ov)
        announce(rt, ov)
    elif ov.stale():
        ov.load()
        _sync(rt, ov)
    return ov


def effective_seeds(rt, ov: Optional[Overlay] = None) -> Dict[str, List[str]]:
    """The seeds routes.py classifies with: its own, plus what the overlay added, minus what it disabled; NONE holds the ordinary lines and the corrected ones."""
    from . import routes as R
    from ..nlu.chooser import NONE
    from ..nlu.meaning import NONE as ORDINARY
    ov = ov or overlay(rt)
    dis = set(ov.data.get("disabled", []))
    seeds = {k: list(v) for k, v in R.SEEDS.items() if k not in dis}
    for k, lines in (ov.data.get("seeds_add") or {}).items():
        if k in R._BY_NAME and k not in dis:
            have = seeds.setdefault(k, [])
            have += [l for l in lines if l not in have]
    seeds[NONE] = list(ORDINARY) + [l for l in ov.data.get("none_add", []) if l not in ORDINARY]
    return seeds


def disabled(rt) -> set:
    return set(overlay(rt).data.get("disabled", []))


def accept_map(rt) -> Dict[str, float]:
    return dict(overlay(rt).data.get("accept", {}))


def _chooser(rt, ov: Optional[Overlay] = None):
    return rt.chooser("routes", effective_seeds(rt, ov), accept=rt.cfg.route_accept, margin=0.0)


def _sync(rt, ov: Overlay) -> None:
    """Teach the live chooser what the overlay holds (lines it already has are skipped, so this is cheap when nothing is new)."""
    try:
        from ..nlu.chooser import NONE
        ch = _chooser(rt, ov)
        if ch is None:
            return
        for route, lines in (ov.data.get("seeds_add") or {}).items():
            for l in lines:
                ch.learn(l, route)
        for l in ov.data.get("none_add", []):
            ch.learn(l, NONE)
    except Exception:
        logger.debug("overlay sync failed", exc_info=True)


def _unlearn(rt, lines: Sequence[str], from_label: str, to_label: str) -> None:
    """Move lines out of `from_label` in the live chooser (a reverted change)."""
    try:
        ch = _chooser(rt)
        if ch is None:
            return
        with ch._lock:
            ch.seeds[from_label] = [x for x in ch.seeds.get(from_label, []) if x not in lines]
            ch._dirty = True
        for l in lines:
            ch.learn(l, to_label)
    except Exception:
        logger.debug("overlay unlearn failed", exc_info=True)


# ---- a correction after a route's answer ----------------------------------------------------------------------------------------------------------------
def note_followup(rt, text: str, now: float) -> None:
    """Called for every line before it is routed: when it is a 'no / that's wrong / undo' within 30 s of what a route just did, that is written to the decision log against the route."""
    last = rt.__dict__.get("_route_last")
    if not last or not text:
        return
    taker, prev, ts = last
    if taker and now - ts <= CORRECTION_S and (_NEG.match(text) or _NEG2.match(text)):
        from . import routes as R
        R._decision_log(rt).add({"ts": round(now, 1), "event": "corrected", "route": taker, "text": prev, "said": text[:60]})
        rt.__dict__["_route_last"] = None


# ---- reading the log ----------------------------------------------------------------------------------------------------------------------------------
def load_rows(path: str, limit: int = 6000) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for ln in deque(fh, maxlen=limit):
                try:
                    r = json.loads(ln)
                except ValueError:
                    continue
                if isinstance(r, dict):
                    rows.append(r)
    except OSError:
        pass
    return rows


def analyse(rows: Sequence[Dict[str, Any]]):
    """Per route: lines taken, picked by meaning, declined, corrected, the days, the lines; and the lines nothing took."""
    per: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"taken": 0, "picked": 0, "declined": 0, "corrected": 0, "days": set(), "lines": [], "cor_lines": []})
    fell: List[Tuple[int, str]] = []
    total, days_all = 0, set()
    for r in rows:
        ts = float(r.get("ts", 0) or 0)
        day = int(ts // 86400)
        if r.get("event") == "corrected":
            s = per[str(r.get("route", ""))]
            s["corrected"] += 1
            s["cor_lines"].append(str(r.get("text", "")))
            continue
        if r.get("via") == "split":
            for part in r.get("parts") or []:         # a line with several requests: each clause counts for the route that took it
                name, pt = str(part.get("route") or ""), str(part.get("text") or "")
                if name and pt:
                    s = per[name]
                    s["taken"] += 1
                    s["picked"] += 1
                    s["days"].add(day)
                    s["lines"].append(pt)
            continue
        if "text" not in r:
            continue
        total += 1
        days_all.add(day)
        for d in r.get("declined", []) or []:
            per[d]["declined"] += 1
        taker = str(r.get("taker") or "")
        if taker:
            s = per[taker]
            s["taken"] += 1
            s["days"].add(day)
            s["lines"].append(str(r["text"]))
            if r.get("via") == "picked":
                s["picked"] += 1
        elif r.get("via") == "priority":
            fell.append((day, str(r["text"])))
    return per, fell, total, days_all


# ---- embeddings and replay ----------------------------------------------------------------------------------------------------------------------------
def _vec(rt, texts: Sequence[str], cache: Dict[str, np.ndarray]) -> Optional[np.ndarray]:
    need = [t for t in dict.fromkeys(texts) if t not in cache]
    if need:
        try:
            v = np.asarray(rt.cfg.chooser_embed(need), dtype=np.float32)
        except Exception:
            return None
        if v.ndim != 2 or len(v) != len(need):
            return None
        v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
        for t, x in zip(need, v):
            cache[t] = x
    return np.stack([cache[t] for t in texts]) if texts else np.zeros((0, 1), dtype=np.float32)


def replay(rt, rows: Sequence[Dict[str, Any]], seeds: Dict[str, List[str]], accept: Dict[str, float], dis: set, cache, known: set) -> Optional[Tuple[float, float, float]]:
    """(precision, recall, F1) of picking the route by meaning for the logged lines, under these seeds, thresholds and disabled routes. The score of a route is its nearest seed, as in Chooser."""
    from . import routes as R
    from ..nlu.chooser import NONE
    qv = _vec(rt, [r["text"] for r in rows], cache)
    if qv is None or not len(rows):
        return None
    best: Dict[str, np.ndarray] = {}
    for label, lines in seeds.items():
        if not lines or (label != NONE and label in dis):
            continue
        sv = _vec(rt, lines, cache)
        if sv is None:
            return None
        best[label] = (qv @ sv.T).max(axis=1)
    tp = fp = fn = 0
    for i, r in enumerate(rows):
        scores = {k: float(v[i]) for k, v in best.items()}
        picked = R.decide(scores, rt.cfg.route_accept, rt.cfg.route_band, accept)
        pred = picked[0] if picked else ""
        truth = r["_t"] if r["_t"] in known else ""
        if pred and pred == truth:
            tp += 1
        else:
            fp += 1 if pred else 0
            fn += 1 if truth else 0
    p = tp / (tp + fp) if tp + fp else 1.0
    rc = tp / (tp + fn) if tp + fn else 1.0
    return p, rc, (2 * p * rc / (p + rc) if p + rc else 0.0)


def _passes(kind: str, m0, m1) -> bool:
    if m0 is None or m1 is None:
        return False
    (p0, _r0, f0), (p1, _r1, f1) = m0, m1
    if kind == "tighten":
        return p1 >= p0 and f1 >= f0 - 0.005
    return f1 >= f0 + 0.01 and p1 >= p0 - 0.01


def _cohesive(rt, lines: Sequence[str], cache) -> List[str]:
    """The lines a route took that are alike enough to be examples of one thing (nearest the centre), or [] when they are not one thing."""
    uniq = list(dict.fromkeys(l for l in (x.strip() for x in lines[-60:]) if 3 <= len(l) <= 120))
    if len(uniq) < 9:
        return []
    v = _vec(rt, uniq, cache)
    if v is None:
        return []
    c = v.mean(axis=0)
    c = c / max(float(np.linalg.norm(c)), 1e-9)
    sims = v @ c
    keep = [(float(s), l) for s, l in zip(sims, uniq) if s >= 0.55]
    if len(keep) < 9 or float(np.mean([s for s, _ in keep])) < 0.65:
        return []
    keep.sort(reverse=True)
    return [l for _s, l in keep[:16]]


def _clusters(rt, fell: Sequence[Tuple[int, str]], cache) -> List[Dict[str, Any]]:
    items = list(dict.fromkeys((d, t) for d, t in fell[-400:] if 3 <= len(t) <= 120))
    if len(items) < 20:
        return []
    v = _vec(rt, [t for _d, t in items], cache)
    if v is None:
        return []
    groups: List[Dict[str, Any]] = []
    for (d, t), x in zip(items, v):
        for g in groups:
            if float(g["c"] @ x) >= 0.8:
                g["lines"].append(t)
                g["days"].add(d)
                break
        else:
            groups.append({"c": x, "lines": [t], "days": {d}})
    out = [{"n": len(g["lines"]), "days": len(g["days"]), "lines": g["lines"][:5]} for g in groups if len(g["lines"]) >= 5 and len(g["days"]) >= 3]
    return sorted(out, key=lambda g: -g["n"])[:10]


# ---- proposals --------------------------------------------------------------------------------------------------------------------------------------------
def propose(rt, ov: Overlay, per, total: int, days_all: set) -> List[Dict[str, Any]]:
    from . import routes as R
    from ..nlu.chooser import NONE
    out: List[Dict[str, Any]] = []
    classifiable = set(effective_seeds(rt, ov)) - {NONE}
    pinned = set(R.HARD_PINNED)
    bulk = total >= MIN_LINES                                # new routes, looser bars and retirements want a log of some size; a correction needs only itself
    span = (max(days_all) - min(days_all) + 1) if days_all else 0
    vetoes = ov.data.get("veto") or {}
    for route, s in per.items():
        if route not in R._BY_NAME or route in pinned:
            continue
        fresh = [l for l in dict.fromkeys(s["cor_lines"]) if l and l not in vetoes.get(route, [])][-8:]
        if s["corrected"] >= 3 and len(fresh) >= 2 and len(vetoes.get(route, [])) < 40:
            out.append({"kind": "veto", "route": route, "lines": fresh})
        if route not in classifiable:
            if bulk and route not in set(ov.data.get("disabled", [])) and len(s["lines"]) >= PROMOTE_MIN and len(s["days"]) >= 2 and s["corrected"] * 4 <= len(s["lines"]):
                out.append({"kind": "promote", "route": route, "lines": s["lines"]})
            continue
        acc = float(ov.data["accept"].get(route, rt.cfg.route_accept))
        if s["corrected"] >= 3 and s["taken"] >= 4 and s["corrected"] / max(1, s["taken"]) >= 0.25:
            out.append({"kind": "tighten", "route": route, "to": round(min(MAX_ACC, acc + 0.05), 2), "none": list(dict.fromkeys(s["cor_lines"]))[-5:]})
        elif bulk and s["taken"] - s["picked"] >= 6 and len(s["days"]) >= 2 and s["corrected"] == 0 and acc > MIN_ACC:
            out.append({"kind": "loosen", "route": route, "to": round(max(MIN_ACC, acc - 0.03), 2)})
    if total >= 300 and span >= 14:
        for route in sorted(classifiable & set(R._BY_NAME)):
            s = per.get(route)
            if route not in pinned and (s is None or (s["taken"] == 0 and s["declined"] == 0)):
                out.append({"kind": "retire", "route": route})
    return out


def _mutate(data: Dict[str, Any], ch: Dict[str, Any]) -> Dict[str, Any]:
    """The overlay data with change `ch` applied -- new containers, the old ones untouched (the main thread may be reading them)."""
    d = dict(data)
    k, r = ch["kind"], ch["route"]
    if k == "promote":
        d["seeds_add"] = {**d["seeds_add"], r: list(d["seeds_add"].get(r, [])) + [l for l in ch["seeds"] if l not in d["seeds_add"].get(r, [])]}
    elif k in ("tighten", "loosen"):
        d["accept"] = {**d["accept"], r: ch["to"]}
        if k == "tighten":
            d["none_add"] = list(d["none_add"]) + [l for l in ch.get("none", []) if l not in d["none_add"]]
    elif k == "retire":
        d["disabled"] = list(d["disabled"]) + ([r] if r not in d["disabled"] else [])
    elif k == "veto":
        d["veto"] = {**d["veto"], r: list(d["veto"].get(r, [])) + [l for l in ch["lines"] if l not in d["veto"].get(r, [])]}
    return d


def _revert(data: Dict[str, Any], ch: Dict[str, Any]) -> Dict[str, Any]:
    d = dict(data)
    k, r = ch["kind"], ch["route"]
    if k == "promote":
        left = [l for l in d["seeds_add"].get(r, []) if l not in ch["seeds"]]
        d["seeds_add"] = {**{a: b for a, b in d["seeds_add"].items() if a != r}, **({r: left} if left else {})}
    elif k in ("tighten", "loosen"):
        acc = {a: b for a, b in d["accept"].items() if a != r}
        if ch.get("before") is not None:
            acc[r] = ch["before"]
        d["accept"] = acc
        if k == "tighten":
            d["none_add"] = [l for l in d["none_add"] if l not in ch.get("none", [])]
    elif k == "retire":
        d["disabled"] = [x for x in d["disabled"] if x != r]
    elif k == "veto":
        left = [l for l in d["veto"].get(r, []) if l not in ch["lines"]]
        d["veto"] = {**{a: b for a, b in d["veto"].items() if a != r}, **({r: left} if left else {})}
    return d


def _needs_ok(ch: Dict[str, Any]) -> bool:
    """A route that only reads can be made easier to reach by itself; one that does things (opens, sends, deletes, switches) waits for a yes."""
    from . import routes as R
    return ch["kind"] in ("promote", "loosen") and ch["route"] not in R.SPLITTABLE


def _canaries(rt, ov: Overlay, rows: Sequence[Dict[str, Any]], now: float) -> int:
    reverted = 0
    for ch in ov.data["changes"]:
        if ch.get("status") != "canary" or now - ch["at"] < CANARY_DAYS * 86400:
            continue
        taken = sum(1 for r in rows if r.get("taker") == ch["route"] and float(r.get("ts", 0)) > ch["at"])
        cor = sum(1 for r in rows if r.get("event") == "corrected" and r.get("route") == ch["route"] and float(r.get("ts", 0)) > ch["at"])
        if taken < CANARY_MIN and ch["kind"] != "retire":
            continue
        rate = cor / max(1, taken)
        if ch["kind"] != "retire" and rate > float(ch.get("base", {}).get("rate", 0.0)) + 0.10:
            ov.data = _revert(ov.data, ch)
            if ch["kind"] == "promote":
                from ..nlu.chooser import NONE
                _unlearn(rt, ch["seeds"], ch["route"], NONE)
            elif ch["kind"] == "tighten":
                _unlearn(rt, ch.get("none", []), "none", ch["route"])
            ch["status"] = "reverted"
            ch["note"] = f"corrected {cor} of {taken} lines since, was {ch.get('base', {}).get('rate', 0.0):.0%}"
            logger.warning("Route change %s (%s %s) reverted: %s", ch["id"], ch["kind"], ch["route"], ch["note"])
            reverted += 1
        else:
            ch["status"] = "kept"
    return reverted


def run(rt, now: Optional[float] = None) -> Dict[str, int]:
    """One round: judge the changes that are on trial, then look for new ones. Writes the overlay -- always, with what the round found and why it changed nothing when it did not -- and the live
    chooser is taught as changes are applied."""
    from ..nlu.chooser import NONE
    now = time.time() if now is None else now
    path = getattr(rt.cfg, "route_log_path", None)
    res = {"reverted": 0, "applied": 0, "waiting": 0}
    ov = overlay(rt)
    why: List[str] = []
    rows: List[Dict[str, Any]] = []
    total = 0
    if not path:
        why.append("route_log_path is not set, so no decisions are logged and there is nothing to learn from")
    elif getattr(rt.cfg, "chooser_embed", None) is None:
        why.append("no sentence encoder is loaded (chooser_embed): lines are neither classified nor compared")
    else:
        rows = load_rows(path)
        per, fell, total, days_all = analyse(rows)
        res["reverted"] = _canaries(rt, ov, rows, now)
        cache: Dict[str, np.ndarray] = {}
        if total >= MIN_LINES:
            ov.data["unrouted"] = _clusters(rt, fell, cache) or ov.data.get("unrouted", [])
        else:
            why.append(f"{total} of the {MIN_LINES} logged lines needed before new routes, looser bars or retirements (corrections can already act)")
        if not sum(s["corrected"] for s in per.values()):
            why.append("no corrections logged (a 'no' or 'that's wrong' within 90 s of a route's answer)")
        week = [c for c in ov.data["changes"] if c["at"] >= now - 7 * 86400 and c.get("status") in ("canary", "kept")]
        recent = {(c["kind"], c["route"]) for c in ov.data["changes"] if now - c["at"] < (30 if c.get("status") in ("declined", "reverted") else 14) * 86400}
        replay_rows, seen = [], set()
        for r in rows:
            t = str(r.get("text", ""))
            if t and t not in seen and r.get("via") in ("picked", "priority") and not str(r.get("taker", "")).startswith("("):
                seen.add(t)
                replay_rows.append({"text": t, "_t": str(r.get("taker") or "")})
        replay_rows = replay_rows[-REPLAY_ROWS:]
        props = propose(rt, ov, per, total, days_all)
        if not props:
            why.append("nothing met the evidence needed for a change")
        for p in props:
            if (p["kind"], p["route"]) in recent:
                continue
            if len(week) >= CAP_PER_WEEK:
                why.append(f"{p['kind']} {p['route']}: this week's limit of {CAP_PER_WEEK} changes is reached")
                continue
            s = per.get(p["route"], {"taken": 0, "corrected": 0, "picked": 0, "days": set(), "lines": [], "cor_lines": []})
            ch = {"id": f"c{int(now)}-{len(ov.data['changes'])}", "at": now, "kind": p["kind"], "route": p["route"], "status": "", "before": ov.data["accept"].get(p["route"]),
                  "base": {"rate": round(s["corrected"] / max(1, s["taken"]), 3), "n": s["taken"]}}
            if p["kind"] == "promote":
                lines = _cohesive(rt, p["lines"], cache)
                if not lines:
                    why.append(f"promote {p['route']}: the lines it took are not one kind of line")
                    continue
                ch["seeds"], held = [l for i, l in enumerate(lines) if i % 3 != 0], [l for i, l in enumerate(lines) if i % 3 == 0]
                ch["why"] = f"{len(p['lines'])} lines on {len(s['days'])} days, one kind of line; {len(held)} kept back to test it"
            elif p["kind"] == "veto":
                ch["lines"] = p["lines"]
                ch["why"] = f"{s['corrected']} corrections, on lines like: {' | '.join(p['lines'][:3])}"
                if not _veto_safe(rt, p["lines"], [l for l in s["lines"] if l not in s["cor_lines"]], cache):
                    why.append(f"veto {p['route']}: the corrected lines also describe ones it got right")
                    continue
            else:
                ch["to"], ch["none"] = p.get("to"), p.get("none", [])
                ch["why"] = {"tighten": f"{s['corrected']} corrections after {s['taken']} lines it took", "loosen": f"{s['taken'] - s['picked']} lines it took that the classifier did not pick",
                             "retire": "never picked, declined or taken in the whole log"}[p["kind"]]
            if p["kind"] not in ("retire", "veto"):
                skip = set(ch.get("seeds", [])) | set(ch.get("none", []))
                test = [r for r in replay_rows if r["text"] not in skip]
                before = effective_seeds(rt, ov)
                after_ov = Overlay(None)
                after_ov.data = _mutate(ov.data, ch)
                after = effective_seeds(rt, after_ov)
                known = (set(before) | set(after)) - {NONE}
                dis0, dis1 = set(ov.data["disabled"]), set(after_ov.data["disabled"])
                m0 = replay(rt, test, before, ov.data["accept"], dis0, cache, known)
                m1 = replay(rt, test, after, after_ov.data["accept"], dis1, cache, known)
                if not _passes(p["kind"], m0, m1):
                    why.append(f"{p['kind']} {p['route']}: replayed over the logged lines it did not improve them")
                    continue
                ch["replay"] = {"before": [round(x, 3) for x in m0], "after": [round(x, 3) for x in m1]}
            if _needs_ok(ch):
                ch["status"] = "needs_ok"
                res["waiting"] += 1
            else:
                ov.data = _mutate(ov.data, ch)
                ch["status"] = "canary"
                week.append(ch)
                res["applied"] += 1
                logger.info("Route change %s: %s %s (%s)", ch["id"], ch["kind"], ch["route"], ch["why"])
            ov.data["changes"] = list(ov.data["changes"]) + [ch]
    ov.data["changes"] = ov.data["changes"][-200:]
    ov.data["last_run"] = {"at": now, "rows": len(rows), "lines": total, "reasons": why[:12], **res}
    ov.save()
    _sync(rt, ov)
    logger.info("Route tuner: %d rows, %d lines; applied %d, waiting %d, reverted %d%s", len(rows), total, res["applied"], res["waiting"], res["reverted"], ("; " + "; ".join(why[:3])) if why else "")
    return res


def _start(rt) -> None:
    rt.__dict__["_tune_at"] = time.time()
    rt.__dict__["_tuning"] = True

    def work():
        try:
            run(rt)
        except Exception:
            logger.exception("Route tuning failed")
        finally:
            rt.__dict__["_tuning"] = False

    threading.Thread(target=work, name="route-tuner", daemon=True).start()


def maybe_tune(rt, now: float) -> None:
    """At least every few hours, on a thread of its own (embedding a few thousand lines takes seconds)."""
    if now - rt.__dict__.get("_tune_at", 0.0) < TUNE_EVERY_S or rt.__dict__.get("_tuning"):
        return
    _start(rt)


def on_row(rt) -> None:
    """After every logged decision: every TUNE_EVERY_ROWS of them -- and once, early, after a start -- a round of tuning begins, whether or not the person is away."""
    n = rt.__dict__.get("_rows_since_tune", 0) + 1
    rt.__dict__["_rows_since_tune"] = n
    if n < (20 if not rt.__dict__.get("_tuned_once") else TUNE_EVERY_ROWS) or rt.__dict__.get("_tuning"):
        return
    rt.__dict__["_rows_since_tune"] = 0
    rt.__dict__["_tuned_once"] = True
    _start(rt)


def announce(rt, ov: Overlay) -> None:
    """One line in the log saying the tuner is loaded and what it works from -- so a daemon running without it, or without an encoder, is seen at once."""
    lp = getattr(rt.cfg, "route_log_path", None)
    try:
        with open(lp, "rb") as fh:
            rows = sum(1 for _ in fh)
    except (OSError, TypeError):
        rows = 0
    logger.info("Route tuner loaded: overlay=%s log=%s (%d rows) encoder=%s; %d changes, %d waiting for a yes", ov.path, lp, rows, "yes" if getattr(rt.cfg, "chooser_embed", None) is not None else "NO",
                len(ov.data["changes"]), sum(1 for c in ov.data["changes"] if c.get("status") == "needs_ok"))


def vetoed(rt, name: str, text: str) -> bool:
    """Lines like ones this route was corrected for are not offered to it (the overlay's veto lines, compared by meaning)."""
    lines = (overlay(rt).data.get("veto") or {}).get(name)
    if not lines or not text:
        return False
    emb = rt.__dict__.setdefault("_veto_emb", {})
    if len(emb) > 2000:
        emb.clear()
    mats = rt.__dict__.setdefault("_veto_mats", {})
    key = (name, tuple(lines))
    mat = mats.get(key)
    if mat is None:
        mat = _vec(rt, list(lines), emb)
        if mat is None:
            return False
        mats[key] = mat
    q = _vec(rt, [text], emb)
    return q is not None and float((q @ mat.T).max()) >= VETO_SIM


def _veto_safe(rt, veto_lines: Sequence[str], ok_lines: Sequence[str], cache) -> bool:
    """The lines to veto must not also describe what the route took and was not corrected for: at most one in five of those may be as close as VETO_SIM."""
    bad = set(veto_lines)
    ok = [l for l in dict.fromkeys(ok_lines) if l not in bad][-60:]
    if not ok:
        return True
    a, b = _vec(rt, list(veto_lines), cache), _vec(rt, ok, cache)
    if a is None or b is None:
        return False
    return float(((b @ a.T).max(axis=1) >= VETO_SIM).mean()) <= 0.2


# ---- review from the command line -------------------------------------------------------------------------------------------------------------------------
def main(argv: Sequence[str]) -> int:
    args = list(argv[1:])
    if not args:
        print(__doc__)
        return 2
    ov = Overlay(args[0])
    act = next((a for a in ("--approve", "--decline") if a in args), None)
    if act:
        cid = args[args.index(act) + 1]
        ch = next((c for c in ov.data["changes"] if c["id"] == cid and c["status"] == "needs_ok"), None)
        if ch is None:
            print(f"no change {cid} is waiting")
            return 1
        if act == "--approve":
            ov.data = _mutate(ov.data, ch)
            ch["status"], ch["at"] = "canary", time.time()
        else:
            ch["status"] = "declined"
        ov.save()
    lr = ov.data.get("last_run") or {}
    if lr:
        print(f"last run {time.strftime('%Y-%m-%d %H:%M', time.localtime(float(lr.get('at', 0))))}: {lr.get('rows', 0)} rows, {lr.get('lines', 0)} lines; applied {lr.get('applied', 0)}, "
              f"waiting {lr.get('waiting', 0)}, reverted {lr.get('reverted', 0)}")
        for why in lr.get("reasons", []):
            print("  -", why)
    else:
        print("the tuner has not run yet")
    for c in ov.data["changes"][-30:]:
        print(f"{c['id']:>16}  {c['status']:<9} {c['kind']:<8} {c['route']:<24} {c.get('why', '')}")
    for g in ov.data.get("unrouted", []):
        print(f"asked {g['n']}x on {g['days']} days, nothing took it: {' | '.join(g['lines'][:3])}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
