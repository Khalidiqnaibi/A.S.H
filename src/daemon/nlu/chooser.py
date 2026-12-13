"""
src/daemon/nlu/chooser.py

"What kind of thing was that?" decided by meaning, and learned from being corrected -- not by a list of phrasings somebody has to keep extending.

Several small decisions in ASH were piles of regexes: is "later" a goodbye, is "whats your emotional status" a question about feelings or
about the CPU, is "i mean from your memory" naming a place to look, is "can i have today's trivia" a request for a game. Each worked for the
phrasings its author thought of, and was wrong with the next one (today: "emotional status" read as "status", "whats todays trivia" not
read as a request at all). The classifier ASH already has does this for tools; this is the same idea for these small decisions.

A Chooser holds labelled example sentences (seeds written once, plus whatever it was told since), embeds them with the sentence encoder
ASH already loads, and labels a new sentence by its nearest examples. A "none" label of ordinary sentences keeps it from reading
everything as one of the others. It answers only when it is clear: the best label must be close enough, and clearly ahead of "none" and of
the runner-up -- otherwise the caller falls back to what it did before. `learn()` adds a sentence under the label it should have had and
keeps it, so a correction teaches it for good.

No encoder (a bare runtime, a test without one): it says nothing, and the caller's rules stand.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

NONE = "none"


@dataclass
class Verdict:
    label: Optional[str]              # None: not clear enough to say
    score: float = 0.0                # similarity to the nearest example of the best label
    margin: float = 0.0               # ahead of the next label (or "none")
    scores: Dict[str, float] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.label is not None


def clean(text: str) -> str:
    t = re.sub(r"[^\w\s']", " ", str(text or "").lower().replace("’", "'"))
    t = re.sub(r"^\s*(?:hey\s+)?ash[\s,]+", "", t)
    t = re.sub(r"[\s,]+ash\s*$", "", t)                       # "good night ash" is "good night"
    return re.sub(r"\s+", " ", t).strip()


_VEC_LOCK = threading.Lock()


class Chooser:
    def __init__(self, name: str, embed: Optional[Callable[[Sequence[str]], Any]], seeds: Dict[str, Sequence[str]],
                 path: Optional[str] = None, accept: float = 0.6, margin: float = 0.04, cap: int = 150):
        self.name = name
        self.embed = embed
        self.seeds = {k: list(v) for k, v in seeds.items()}
        self.learned: Dict[str, List[str]] = {}
        self.path = path
        self.accept = accept
        self.margin = margin
        self.cap = cap
        self._lock = threading.RLock()
        self._vecs: Dict[str, np.ndarray] = {}
        self._dirty = True
        self.stats = {"asked": 0, "answered": 0, "learned": 0}
        self._load()

    @property
    def ready(self) -> bool:
        return self.embed is not None

    # -- storage -------------------------------------------------------------------------------------------
    def _load(self) -> None:
        if not self.path or not os.path.exists(self.path):
            return
        try:
            with open(self.path, encoding="utf-8") as fh:
                d = json.load(fh)
            self.learned = {str(k): [str(x) for x in v][-self.cap:] for k, v in (d.get("learned") or {}).items()}
        except Exception:
            pass

    def save(self) -> None:
        if not self.path:
            return
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(self.path)), suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump({"learned": self.learned}, fh, ensure_ascii=False)
            os.replace(tmp, self.path)
        except Exception:
            pass

    # -- embedding ------------------------------------------------------------------------------------------
    def _cache_tag(self) -> Optional[str]:
        """Names the encoder by what it does to a fixed probe, so a different model (or a retrained one) never reads another's vectors."""
        tag = getattr(self, "_tag", 0)
        if tag == 0:
            try:
                probe = np.asarray(self.embed(["the quick brown fox", "open the second video"]), dtype=np.float32)
                tag = hashlib.sha1(np.round(probe, 3).tobytes()).hexdigest()[:12]
            except Exception:
                tag = None
            self._tag = tag
        return tag

    def _encode(self, texts: Sequence[str]) -> Optional[np.ndarray]:
        if self.embed is None or not texts:
            return None
        try:
            if len(texts) > 8 and not os.environ.get("ASH_NO_VEC_CACHE"):
                v = self._encode_cached(list(texts))
            else:
                v = np.asarray(self.embed(list(texts)), dtype=np.float32)
        except Exception:
            return None
        if v.ndim != 2 or v.shape[0] != len(texts):
            return None
        n = np.linalg.norm(v, axis=1, keepdims=True)
        return v / np.maximum(n, 1e-9)

    def _encode_cached(self, texts: List[str]) -> np.ndarray:
        """The seed phrases never change between runs, so their vectors are kept on disk (a temp-folder file per encoder) and only new phrases are encoded:
        the test files and a daemon start no longer re-embed thousands of seeds each time. A bad or missing file just means everything is encoded.
        Several choosers (threads) and several test processes write the same file, so a write first re-reads the file and adds to what is there."""
        tag = self._cache_tag()
        if not tag:
            return np.asarray(self.embed(texts), dtype=np.float32)
        path = os.path.join(tempfile.gettempdir(), f"ash-seedvec-{tag}.npz")

        def load() -> Dict[str, np.ndarray]:
            try:
                z = np.load(path, allow_pickle=False)
                return dict(zip(z["keys"].tolist(), z["vecs"]))
            except Exception:
                return {}
        with _VEC_LOCK:
            have = load()
            miss = [t for t in dict.fromkeys(texts) if t not in have]
            if miss:
                new = np.asarray(self.embed(miss), dtype=np.float32)
                for t, row in zip(miss, new):
                    have[t] = row
                try:
                    merged = load()
                    merged.update(have)
                    keys = list(merged)
                    fd, tmp = tempfile.mkstemp(dir=tempfile.gettempdir(), suffix=".npz")
                    os.close(fd)
                    np.savez(tmp, keys=np.array(keys), vecs=np.stack([merged[k] for k in keys]))
                    os.replace(tmp, path)
                except Exception:
                    pass
            return np.stack([have[t] for t in texts])

    def _build(self) -> bool:
        with self._lock:
            if not self._dirty:
                return bool(self._vecs)
            vecs: Dict[str, np.ndarray] = {}
            per: Dict[str, List[str]] = {}
            for label in set(self.seeds) | set(self.learned):
                texts = [clean(t) for t in self.seeds.get(label, []) + self.learned.get(label, [])]
                per[label] = [t for t in dict.fromkeys(texts) if t]
            # one batch for every label: on disk the vectors are kept per phrase (see _encode_cached), so a start only encodes what is new
            flat = list(dict.fromkeys(t for ts in per.values() for t in ts))
            allv = self._encode(flat) if len(flat) > 8 else None
            if allv is not None:
                row = {t: i for i, t in enumerate(flat)}
                for label, texts in per.items():
                    if texts:
                        vecs[label] = allv[[row[t] for t in texts]]
            else:
                for label, texts in per.items():
                    v = self._encode(texts)
                    if v is not None:
                        vecs[label] = v
            self._vecs = vecs
            self._dirty = bool(self.embed is None) or not vecs
            return bool(vecs)

    # -- deciding -----------------------------------------------------------------------------------------
    def classify(self, text: str) -> Verdict:
        self.stats["asked"] += 1
        t = clean(text)
        if not t or not self._build():
            return Verdict(None)
        q = self._encode([t])
        if q is None:
            return Verdict(None)
        scores = {label: float((m @ q[0]).max()) for label, m in self._vecs.items()}
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        top, top_s = ranked[0]
        second_s = ranked[1][1] if len(ranked) > 1 else 0.0
        v = Verdict(None, top_s, top_s - second_s, scores)
        if top != NONE and top_s >= self.accept and top_s - second_s >= self.margin:
            v.label = top
            self.stats["answered"] += 1
        return v

    def learn(self, text: str, label: str) -> bool:
        """`text` should have been `label` (a correction, or a sentence that was handled well): kept, so it counts from now on."""
        t = str(text or "").strip()
        c = clean(t)
        if not c or len(c) > 160:
            return False
        with self._lock:
            known = {clean(x) for x in self.seeds.get(label, []) + self.learned.get(label, [])}
            if c in known:
                return False
            for other, items in self.learned.items():            # said under another label before: it was wrong, so move it
                if other != label:
                    self.learned[other] = [x for x in items if clean(x) != c]
            self.learned.setdefault(label, []).append(t)
            del self.learned[label][:-self.cap]
            self._dirty = True
            self.stats["learned"] += 1
            self.save()
            return True

    def status(self) -> Dict[str, Any]:
        return {"name": self.name, "ready": self.ready, **self.stats,
                "learned": {k: len(v) for k, v in self.learned.items() if v}}
