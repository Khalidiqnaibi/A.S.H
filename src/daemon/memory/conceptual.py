"""
src/daemon/memory/conceptual.py

The concepts of every line and every answer, held for each turn. Knowing WHAT happened is not understanding it: for each input ASH handles and each answer it gives, it holds the concepts in it, down to
the part -- which concept each content phrase of the line comes to, what the line as a whole evokes, what the answer as a whole is about -- and can say them ("why did you say that", "what did you understand").

    u = Understanding(rt)                      reads the sentence encoder and the concept graph; nothing is written, taught or counted (the graph's bottom-up response only)
    u.of(text)  -> {"whole": [(name, weight)], "parts": [(phrase, name, weight)]}      [] when there is no encoder or no graph yet
    u.link(said, answer) -> {"in": ..., "out": ..., "shared": [names]}      the concepts the answer shares with the line: what it actually addressed
    describe(turn) -> one sentence

Pure reading; deterministic; no model. A hub, a core-rule sentence and a chatter concept are never named (concepts/hubs.py).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

import numpy as np

from ...concepts import hubs, naming


def _runs(text: str) -> List[str]:
    """The content phrases of a sentence (runs of non-function words), up to four, longest first."""
    out: List[List[str]] = []
    cur: List[str] = []
    for w in naming._words(text):
        k = w.lower().strip(".'-")
        if k in naming._FUNCTION or k in naming._ORDER or len(k) < 2:
            if cur:
                out.append(cur)
                cur = []
        else:
            cur.append(w)
    if cur:
        out.append(cur)
    out.sort(key=lambda r: -sum(len(x) for x in r))
    seen, phrases = set(), []
    for r in out:
        p = " ".join(r[:3])
        if p.lower() not in seen:
            seen.add(p.lower())
            phrases.append(p)
    return phrases[:4]


class Understanding:
    def __init__(self, rt: Any):
        self.rt = rt

    def _net(self):
        return getattr(getattr(self.rt.brain, "concepts", None), "net", None)

    def _embed(self, texts: List[str]):
        fn = getattr(self.rt.cfg, "chooser_embed", None)
        if fn is None or not texts:
            return None
        try:
            return np.asarray(fn(texts), dtype=np.float32)
        except Exception:
            return None

    def _named(self, net, vec: np.ndarray, n: int) -> List[Tuple[str, float]]:
        try:
            vec = vec / (float(np.linalg.norm(vec)) or 1.0)
            act, _best = net._kwta(vec)
        except Exception:
            return []
        out: List[Tuple[str, float]] = []
        seen = set()
        for cid, w in sorted(act.items(), key=lambda kv: -kv[1]):
            if hubs.is_noise(net, cid):
                continue
            nm = hubs.name_of(net, cid)
            if nm and nm.lower() not in seen:
                seen.add(nm.lower())
                out.append((nm, round(float(w), 3)))
            if len(out) >= n:
                break
        return out

    def of(self, text: str) -> Dict[str, Any]:
        res: Dict[str, Any] = {"whole": [], "parts": []}
        try:
            net = self._net()
            t = (text or "").strip()
            if net is None or not t or not net.concepts:
                return res
            phrases = _runs(t)
            vecs = self._embed([t] + phrases)
            if vecs is None or len(vecs) != 1 + len(phrases):
                return res
            res["whole"] = self._named(net, vecs[0], 3)
            for ph, v in zip(phrases, vecs[1:]):
                got = self._named(net, v, 1)
                if got:
                    res["parts"].append((ph, got[0][0], got[0][1]))
        except Exception:
            return {"whole": [], "parts": []}
        return res

    def link(self, said: str, answer: str) -> Dict[str, Any]:
        a, b = self.of(said), self.of(answer)
        names_in = {n.lower() for n, _w in a["whole"]} | {n.lower() for _p, n, _w in a["parts"]}
        names_out = [n for n, _w in b["whole"]] + [n for _p, n, _w in b["parts"]]
        shared = [n for n in dict.fromkeys(names_out) if n.lower() in names_in]
        return {"in": a, "out": b, "shared": shared}


def describe(turn: Dict[str, Any]) -> str:
    """One or two sentences naming the concepts of the line and of the answer, '' when nothing is held yet."""
    if not turn:
        return ""
    inn, out = turn.get("in") or {}, turn.get("out") or {}
    bits: List[str] = []
    if inn.get("whole"):
        bits.append("Your line brought to mind " + ", ".join(n for n, _w in inn["whole"]) + ".")
    if inn.get("parts"):
        bits.append("Part by part: " + "; ".join(f"“{p}” is {n}" for p, n, _w in inn["parts"][:3]) + ".")
    if out.get("whole"):
        bits.append("My answer is about " + ", ".join(n for n, _w in out["whole"]) + ".")
    sh = turn.get("shared") or []
    if inn.get("whole") and out.get("whole"):
        bits.append(("It stays on " + ", ".join(sh[:3]) + ".") if sh else "It shares no concept with your line, which may mean I drifted.")
    return " ".join(bits)
