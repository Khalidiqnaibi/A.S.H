"""
src/concepts/ledger.py

Two books the concept graph keeps beside its wires (state/concepts/ledgers.json), and the predictor that fills the second.

CONTEXT  pairs of concepts met together in the AMBIENT stream (what ASH sees and hears around it: windows, screens, a video's audio).
         Two things met in the same hour are not for that reason one idea, so such a pair is not wired as it happens: it is counted per day here,
         and wired only after it has come back on `min_days` different days (Plasticity._note_context).

PREDICTIONS  what the graph expected after a concept (a causal wire: after A, B) and what happened next on the same stream.
         Per expectation: how often it was made, how often it came true, and what came instead. Predictor.step scores the last cycle's expectations
         against this cycle, corrects the wire that made each (a miss weakens it, a hit strengthens it), and when the same guess keeps failing
         stops trusting it and moves toward what really followed.

Nothing here stores words: only concept ids and counts.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

from .model import Activation, SynType

logger = logging.getLogger("ash.concepts.ledger")

MAX_CONTEXT = 4000


class ConceptLedger:
    def __init__(self) -> None:
        self.context: Dict[str, Dict[str, Any]] = {}
        self.pred: Dict[str, Dict[str, Any]] = {}

    # -- pairs met together in the ambient stream ---------------------------------------------------------------------------------------------------------
    def note_context(self, a: int, b: int, day: int, now: float, min_n: int, min_days: int) -> bool:
        """Count the pair for today. True once, when it has been met `min_n` times on at least `min_days` different days: wire it."""
        key = f"{a}-{b}" if a < b else f"{b}-{a}"
        e = self.context.get(key)
        if e is None:
            if len(self.context) >= MAX_CONTEXT:
                self._trim()
            e = self.context[key] = {"n": 0, "days": [], "last": now, "done": False}
        e["n"] += 1
        e["last"] = now
        if day not in e["days"]:
            e["days"] = (e["days"] + [day])[-8:]
        if not e["done"] and e["n"] >= min_n and len(e["days"]) >= min_days:
            e["done"] = True
            return True
        return False

    def _trim(self) -> None:
        for k, _v in sorted(self.context.items(), key=lambda kv: kv[1]["last"])[: MAX_CONTEXT // 4]:
            del self.context[k]

    # -- expectations ---------------------------------------------------------------------------------------------------------------------------------------
    def record(self, src: int, dst: int, hit: bool, actual: Optional[int], now: float) -> Dict[str, Any]:
        e = self.pred.setdefault(f"{src}>{dst}", {"p": 0, "h": 0, "m": {}, "last": now, "flag": ""})
        e["p"] += 1
        e["h"] += 1 if hit else 0
        e["last"] = now
        if not hit and actual is not None and actual != dst:
            m = e["m"]
            k = str(actual)
            m[k] = m.get(k, 0) + 1
            if len(m) > 8:
                del m[min(m, key=lambda x: m[x])]
        return e

    def stat(self, src: int, dst: int) -> Optional[Dict[str, Any]]:
        return self.pred.get(f"{src}>{dst}")

    def snapshot(self) -> Dict[str, Any]:
        return {"pred": {k: {"p": v["p"], "h": v["h"], "flag": v.get("flag", ""), "m": dict(v["m"])} for k, v in self.pred.items()}, "context": len(self.context)}

    def status(self) -> Dict[str, Any]:
        made = sum(v["p"] for v in self.pred.values())
        right = sum(v["h"] for v in self.pred.values())
        return {"context_pairs": len(self.context), "expectations": len(self.pred), "scored": made, "accuracy": round(right / made, 3) if made else None}

    # -- disk -----------------------------------------------------------------------------------------------------------------------------------------------
    def save(self, path: str) -> None:
        try:
            os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump({"context": self.context, "pred": self.pred}, fh)
            os.replace(tmp, path)
        except OSError:
            logger.debug("could not save the concept ledger", exc_info=True)

    def load(self, path: str) -> bool:
        try:
            with open(path, "r", encoding="utf-8") as fh:
                d = json.load(fh)
            self.context = dict(d.get("context") or {})
            self.pred = dict(d.get("pred") or {})
            return True
        except (OSError, ValueError):
            return False


class Predictor:
    """After A, the graph expects B (a causal wire). Next cycle on the same stream says whether it was right, and the wire that made the guess learns from it."""

    def __init__(self, net, ledger: ConceptLedger, miss_lr: float = 0.15, hit_lr: float = 0.02, min_w: float = 0.15, keep: int = 6):
        self.net = net
        self.ledger = ledger
        self.miss_lr, self.hit_lr, self.min_w, self.keep = float(miss_lr), float(hit_lr), float(min_w), int(keep)
        self.pending: Dict[str, List[Tuple[int, int, float]]] = {}

    def step(self, act: Activation, stream: str, now: float) -> None:
        prev = self.pending.pop(stream, None)
        matched = {c for c, a in act.initial.items() if a >= 0.3} | {c for c, a in act.spread.items() if a >= 0.5}
        actual = max(act.initial, key=act.initial.get) if act.initial else None
        if prev:
            for src, dst, conf in prev:
                hit = dst in matched
                self.ledger.record(src, dst, hit, actual, now)
                self._correct(src, dst, hit, conf)
        preds: List[Tuple[int, int, float]] = []
        for src, a in sorted(act.initial.items(), key=lambda kv: -kv[1])[:4]:
            for dst, syn in self.net._out.get(src, {}).items():
                if syn.kind != SynType.CAUSAL or syn.frozen or dst in act.initial:
                    continue
                w = syn.weight()
                if w >= self.min_w:
                    preds.append((src, dst, float(w * a)))
        preds.sort(key=lambda p: -p[2])
        self.pending[stream] = preds[: self.keep]

    def _correct(self, src: int, dst: int, hit: bool, conf: float) -> None:
        syn = self.net.synapses.get((src, dst))
        if syn is None or syn.frozen:
            return
        conf = min(1.0, max(0.0, conf))
        if hit:
            syn.w_fast += self.hit_lr * conf
            syn.order_evidence = min(2.0, syn.order_evidence + 0.05)
            return
        syn.w_fast -= self.miss_lr * conf                     # the error is the wire's own: this one said B, and B did not come
        syn.order_evidence = max(-2.0, syn.order_evidence - 0.15)
        e = self.ledger.stat(src, dst)
        if e is None:
            return
        misses = e["p"] - e["h"]
        if e["p"] >= 6 and e["h"] / e["p"] < 0.25:            # the same guess, wrong again and again: stop trusting it
            if syn.kind == SynType.CAUSAL:
                syn.kind = SynType.ASSOC
            syn.w_slow *= 0.7
            e["flag"] = "unreliable"
        if misses >= 3 and misses % 3 == 0 and e["m"]:        # ...and expect what really followed
            actual, n = max(e["m"].items(), key=lambda kv: kv[1])
            if n >= 3 and n >= 0.6 * misses:
                try:
                    other = int(actual)
                except ValueError:
                    return
                if other not in (dst, src) and other in self.net.concepts:
                    s2 = self.net.synapse(src, other)
                    if not s2.frozen:
                        s2.w_fast += 0.05
                        s2.order_evidence = min(2.0, s2.order_evidence + 0.2)