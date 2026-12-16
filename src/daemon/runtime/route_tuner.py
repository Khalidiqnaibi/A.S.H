"""
src/daemon/runtime/route_tuner.py

ASH changing which rule hears a line first, from what the decision log (state/routes.jsonl) shows over many days -- as data, never as code.

What it may change lives in an overlay file next to the log (state/routes_overlay.json) and is read by routes.py every time it classifies a line:

    seeds_add   {route: [example lines]}   a route given examples (promote: a rule that keeps catching one kind of line becomes pickable by meaning)
    none_add    [lines]                    ordinary lines that must not be read as a route (what people corrected)
    accept      {route: threshold}         a stricter or looser bar for one route than route_accept
    disabled    [routes]                   a route nobody has reached by meaning for weeks stops being picked by meaning (its rule still runs, in priority order)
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
MIN_LINES = 200
PROMOTE_MIN = 8
MIN_ACC, MAX_ACC = 0.5, 0.85
REPLAY_ROWS = 1500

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
        return {"version": 1, "seeds_add": {}, "none_add": [], "accept": {}, "disabled": [], "changes": [], "unrouted": []}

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
    if taker and now - ts <= 30.0 and _NEG.match(text):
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
        if "text" not in r or r.get("via") == "split":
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
    pinned = {r.name for r in R.ROUTES[:R._HEAD]}
    span = (max(days_all) - min(days_all) + 1) if days_all else 0
    for route, s in per.items():
        if route not in R._BY_NAME or route in pinned:
            continue
        if route not in classifiable:
            if route not in set(ov.data.get("disabled", [])) and len(s["lines"]) >= PROMOTE_MIN and len(s["days"]) >= 3:
                out.append({"kind": "promote", "route": route, "lines": s["lines"]})
            continue
        acc = float(ov.data["accept"].get(route, rt.cfg.route_accept))
        if s["corrected"] >= 3 and s["taken"] >= 8 and s["corrected"] / max(1, s["taken"]) >= 0.25:
            out.append({"kind": "tighten", "route": route, "to": round(min(MAX_ACC, acc + 0.05), 2), "none": list(dict.fromkeys(s["cor_lines"]))[-5:]})
        elif s["taken"] - s["picked"] >= 8 and len(s["days"]) >= 3 and s["corrected"] == 0 and acc > MIN_ACC:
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
    """One round: judge the changes that are on trial, then look for new ones. Writes the overlay; the live chooser is taught as changes are applied."""
    from ..nlu.chooser import NONE
    now = time.time() if now is None else now
    path = getattr(rt.cfg, "route_log_path", None)
    res = {"reverted": 0, "applied": 0, "waiting": 0}
    if not path or getattr(rt.cfg, "chooser_embed", None) is None:
        return res
    ov = overlay(rt)
    rows = load_rows(path)
    per, fell, total, days_all = analyse(rows)
    res["reverted"] = _canaries(rt, ov, rows, now)
    cache: Dict[str, np.ndarray] = {}
    if total >= MIN_LINES:
        ov.data["unrouted"] = _clusters(rt, fell, cache) or ov.data.get("unrouted", [])
        week = [c for c in ov.data["changes"] if c["at"] >= now - 7 * 86400 and c.get("status") in ("canary", "kept")]
        recent = {(c["kind"], c["route"]) for c in ov.data["changes"] if now - c["at"] < (30 if c.get("status") in ("declined", "reverted") else 14) * 86400}
        replay_rows, seen = [], set()
        for r in rows:
            t = str(r.get("text", ""))
            if t and t not in seen and r.get("via") in ("picked", "priority") and not str(r.get("taker", "")).startswith("("):
                seen.add(t)
                replay_rows.append({"text": t, "_t": str(r.get("taker") or "")})
        replay_rows = replay_rows[-REPLAY_ROWS:]
        for p in propose(rt, ov, per, total, days_all):
            if len(week) >= CAP_PER_WEEK or (p["kind"], p["route"]) in recent:
                continue
            s = per.get(p["route"], {"taken": 0, "corrected": 0})
            ch = {"id": f"c{int(now)}-{len(ov.data['changes'])}", "at": now, "kind": p["kind"], "route": p["route"], "status": "", "before": ov.data["accept"].get(p["route"]),
                  "base": {"rate": round(s["corrected"] / max(1, s["taken"]), 3), "n": s["taken"]}}
            if p["kind"] == "promote":
                lines = _cohesive(rt, p["lines"], cache)
                if not lines:
                    continue
                ch["seeds"], held = [l for i, l in enumerate(lines) if i % 3 != 0], [l for i, l in enumerate(lines) if i % 3 == 0]
                ch["why"] = f"{len(p['lines'])} lines on {len(s['days'])} days, one kind of line; {len(held)} kept back to test it"
            else:
                held = []
                ch["to"], ch["none"] = p.get("to"), p.get("none", [])
                ch["why"] = {"tighten": f"{s['corrected']} corrections after {s['taken']} lines it took", "loosen": f"{s['taken'] - s['picked']} lines it took that the classifier did not pick",
                             "retire": "never picked, declined or taken in the whole log"}[p["kind"]]
            if p["kind"] != "retire":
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
    ov.save()
    _sync(rt, ov)
    return res


def maybe_tune(rt, now: float) -> None:
    """Every few hours, on a thread of its own (embedding a few thousand lines takes seconds)."""
    if now - rt.__dict__.get("_tune_at", 0.0) < TUNE_EVERY_S or rt.__dict__.get("_tuning"):
        return
    rt.__dict__["_tune_at"] = now
    rt.__dict__["_tuning"] = True

    def work():
        try:
            run(rt)
        except Exception:
            logger.exception("Route tuning failed")
        finally:
            rt.__dict__["_tuning"] = False

    threading.Thread(target=work, name="route-tuner", daemon=True).start()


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
    for c in ov.data["changes"][-30:]:
        print(f"{c['id']:>16}  {c['status']:<9} {c['kind']:<8} {c['route']:<24} {c.get('why', '')}")
    for g in ov.data.get("unrouted", []):
        print(f"asked {g['n']}x on {g['days']} days, nothing took it: {' | '.join(g['lines'][:3])}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
