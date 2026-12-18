"""
src/concepts/network.py

The network itself: units, edges, activation, and growth.

Four mechanisms, in the order they run on each input.

1. k-WINNERS-TAKE-ALL
   Cosine the input against every prototype, keep the top k above a floor,
   discard the rest. This is lateral inhibition, and it is what makes the
   representation sparse. Sparsity is not an optimization here -- it is what
   makes Hebbian learning tractable (k^2 updates instead of N^2) and what
   stops every concept from weakly associating with every other one.

2. SPREADING ACTIVATION
   Push activation along synapses for a couple of steps, resparsifying after
   each. Two steps is deliberate: one step gives you direct associates, two
   gives you "the thing those have in common", three gives you noise. Every
   spreading-activation system that has ever been built converges on 2-3.

3. RESONANCE GROWTH
   If nothing matches well enough (best cosine below `vigilance`), the input
   is unfamiliar and a new unit is allocated on the spot, centered on it.
   This is adaptive resonance, and the vigilance parameter is the single knob
   controlling how coarse the concept vocabulary ends up. Low vigilance gives
   a few broad concepts; high gives thousands of narrow ones.

4. PRIMING
   Activation does not reset between inputs. A decaying trace carries into
   the next cycle as a baseline, so recent context biases what lights up.
   This is why "and what about tomorrow?" resolves -- `tomorrow` arrives into
   a network where `schedule` is still warm.

Prototype drift
---------------
Concepts move toward the inputs that fire them. Seeds from the intent catalog
therefore stop being wherever the catalog put them and migrate toward how this
particular user actually phrases things. That is most of the practical value:
the flat classifier is stuck with its catalog forever, this isn't.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .candidates import CandidateBuffer, is_episode_like, is_request_like
from .model import (
    Activation, Concept, Origin, PROTECTED_ORIGINS, Synapse, SynType,
)

logger = logging.getLogger("ash.concepts.network")

STATE_DIR = os.environ.get("ASH_CONCEPT_STATE",
                           os.path.join(os.getcwd(), "state", "concepts"))


def _l2(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-9 else v.astype(np.float32)


class ConceptNetwork:
    def __init__(
        self,
        dim: int = 384,
        k: int = 12,                   # winners per input
        activation_floor: float = 0.22,
        vigilance: float = 0.62,       # below this similarity -> grow a unit
        spread_steps: int = 2,
        spread_gain: float = 0.55,     # how much of the signal propagates
        spread_keep: int = 24,         # resparsify to this many after spreading
        inferred_cap: float = 0.85,    # inference can never be as strong as perception
        prime_decay: float = 0.55,     # per-cycle carryover of activation
        max_concepts: int = 4096,
        persist: bool = True,
        conscience: float = 1.0,       # how hard a concept that already takes more than its share is held back
        conscience_cap: float = 0.25,  # the most similarity it can lose to that
        conscience_warmup: int = 300,  # total activations before shares mean anything
        deferred_growth: bool = False,  # a concept is made at sleep from what came back, not on the spot (see candidates.py)
    ):
        self.dim = dim
        self.k = k
        self.activation_floor = activation_floor
        self.vigilance = vigilance
        self.spread_steps = spread_steps
        self.spread_gain = spread_gain
        self.spread_keep = spread_keep
        self.inferred_cap = inferred_cap
        self.prime_decay = prime_decay
        self.max_concepts = max_concepts
        self.persist = persist
        self.conscience = conscience
        self.conscience_cap = conscience_cap
        self.conscience_warmup = conscience_warmup
        self.candidates: Optional[CandidateBuffer] = CandidateBuffer(dim) if deferred_growth else None

        self.concepts: Dict[int, Concept] = {}
        self.synapses: Dict[Tuple[int, int], Synapse] = {}
        self._out: Dict[int, Dict[int, Synapse]] = {}   # adjacency, src -> dst
        # Reverse adjacency, dst -> src. Heterosynaptic plasticity has to find
        # every input onto a neuron, active or not, and scanning the whole
        # synapse table per cycle would not scale.
        self._in: Dict[int, Dict[int, Synapse]] = {}
        self._next_id = 0

        # Prototype matrix, kept in sync with `concepts` so activation is one
        # matmul rather than a Python loop. Rebuilt lazily on structural change.
        self._matrix: Optional[np.ndarray] = None
        self._ids: List[int] = []
        self._dirty = True

        # Priming trace.
        self._prime: Dict[int, float] = {}

        # Co-occurrence statistics for the PMI correction in plasticity.py.
        self.cycles = 0
        self.co_counts: Dict[Tuple[int, int], int] = {}
        self.ledger = None                      # set by ConceptSystem: what the mind page reads beside the wires (ledger.py)

        self.last: Optional[Activation] = None
        self._by_label: Dict[str, int] = {}
        self._by_intent: Dict[str, int] = {}

    # ==================================================================
    # Structure
    # ==================================================================
    def add_concept(self, prototype: np.ndarray, label: Optional[str] = None,
                    origin: Origin = Origin.GROWN, intent: Optional[str] = None,
                    seed_text: str = "", frozen: bool = False) -> Concept:
        if len(self.concepts) >= self.max_concepts:
            victim = self._weakest_prunable()
            if victim is None:
                raise RuntimeError("concept capacity reached and nothing is prunable")
            self.remove_concept(victim)

        c = Concept(
            id=self._next_id, prototype=_l2(np.asarray(prototype, dtype=np.float32)),
            label=label, origin=origin, intent=intent, seed_text=seed_text,
            frozen=frozen,
            # Seeded concepts adapt more slowly than grown ones: they encode
            # something we asserted, and letting them drift fast would erase
            # the catalog within a week of heavy use.
            plasticity=0.02 if origin in PROTECTED_ORIGINS else 0.08,
        )
        self._next_id += 1
        self.concepts[c.id] = c
        if label:
            self._by_label[label] = c.id
        if intent:
            self._by_intent[intent] = c.id
        self._dirty = True
        return c

    def remove_concept(self, cid: int):
        c = self.concepts.pop(cid, None)
        if c is None:
            return
        if c.label:
            self._by_label.pop(c.label, None)
        if c.intent:
            self._by_intent.pop(c.intent, None)
        for (s, d) in [k for k in self.synapses if k[0] == cid or k[1] == cid]:
            self.synapses.pop((s, d), None)
            if s in self._out:
                self._out[s].pop(d, None)
            if d in self._in:
                self._in[d].pop(s, None)
        self._out.pop(cid, None)
        self._in.pop(cid, None)
        self._prime.pop(cid, None)
        self._dirty = True

    def prune_requests(self) -> int:
        """Drop grown concepts (and waiting candidates) that are only a question or an order said to ASH -- "c35<What do you see?>". Returns how many concepts went."""
        gone = []
        for c in list(self.concepts.values()):
            if c.origin in PROTECTED_ORIGINS or c.frozen:
                continue
            name = (c.exemplars[0][1] if c.exemplars else c.seed_text) or ""
            if name and is_request_like(name):
                gone.append(c.id)
        for cid in gone:
            self.remove_concept(cid)
        waiting = getattr(self, "candidates", None)
        if waiting is not None:
            try:
                for cand in [x for x in list(getattr(waiting, "items", []) or []) if x.texts and is_request_like(x.texts[0])]:
                    waiting.remove(cand)
            except Exception:
                pass
        return len(gone)

    def _weakest_prunable(self) -> Optional[int]:
        cands = [c for c in self.concepts.values()
                 if c.origin not in PROTECTED_ORIGINS and not c.frozen]
        if not cands:
            return None
        # Least used, oldest-inactive first.
        return min(cands, key=lambda c: (c.activations, c.last_active)).id

    def synapse(self, src: int, dst: int, create: bool = True) -> Optional[Synapse]:
        s = self.synapses.get((src, dst))
        if s is None and create:
            s = Synapse(src=src, dst=dst)
            self.synapses[(src, dst)] = s
            self._out.setdefault(src, {})[dst] = s
            self._in.setdefault(dst, {})[src] = s
        return s

    def inputs(self, dst: int) -> Dict[int, Synapse]:
        """Every synapse arriving at `dst`, keyed by source."""
        return self._in.get(dst, {})

    def link(self, a: int, b: int, weight: float, bidirectional: bool = True,
             frozen: bool = False, kind=None):
        """Explicit wiring, used for seeding. Frozen links survive every
        plasticity pass untouched."""
        for (s, d) in ((a, b), (b, a)) if bidirectional else ((a, b),):
            syn = self.synapse(s, d)
            syn.w_slow = float(weight)
            syn.frozen = frozen
            if kind is not None:
                syn.kind = kind

    def by_label(self, label: str) -> Optional[Concept]:
        cid = self._by_label.get(label)
        return self.concepts.get(cid) if cid is not None else None

    def by_intent(self, intent: str) -> Optional[Concept]:
        cid = self._by_intent.get(intent)
        return self.concepts.get(cid) if cid is not None else None

    # ==================================================================
    # Activation
    # ==================================================================
    def _rebuild(self):
        if not self._dirty:
            return
        self._ids = sorted(self.concepts)
        if self._ids:
            self._matrix = np.stack([self.concepts[i].prototype for i in self._ids])
        else:
            self._matrix = np.zeros((0, self.dim), dtype=np.float32)
        self._dirty = False

    def _kwta(self, vec: np.ndarray) -> Tuple[Dict[int, float], float]:
        """Bottom-up response. Returns (active, best_similarity)."""
        self._rebuild()
        if self._matrix.shape[0] == 0:
            return {}, 0.0

        sims = self._matrix @ vec                     # cosine; both normalized
        best = float(sims.max()) if sims.size else 0.0

        k = min(self.k, sims.shape[0])
        # Conscience (competitive learning's classic cure for a unit that wins everything): a learned concept that has
        # already taken far more than its share of all activation is ranked lower, so one that matches nearly as well
        # gets in instead. The similarity reported is untouched, and a concept that really is the best match still wins.
        rank = sims - self._conscience_penalty()
        idx = np.argpartition(-rank, k - 1)[:k]
        out: Dict[int, float] = {}
        for i in idx:
            s = float(sims[i])
            if s >= self.activation_floor:
                out[self._ids[int(i)]] = s
        return out, best

    def _conscience_penalty(self) -> np.ndarray:
        """Per-concept amount of similarity to take off when ranking: 0 for a concept at or under three times its fair
        share of all activations so far (and for anything that came with ASH), growing with the excess up to the cap."""
        n = len(self._ids)
        if not self.conscience or n < 8:
            return 0.0
        acts = np.fromiter((self.concepts[i].activations for i in self._ids), dtype=np.float64, count=n)
        direct = np.fromiter((self.concepts[i].fires.get("direct", 0) for i in self._ids), dtype=np.float64, count=n)
        if float(direct.sum()) >= self.conscience_warmup:
            acts = direct                         # a share is what a concept WON, not what a wire or the last cycle lent it
        total = float(acts.sum())
        if total < self.conscience_warmup:
            return 0.0
        grown = np.fromiter((self.concepts[i].origin not in PROTECTED_ORIGINS for i in self._ids), dtype=bool, count=n)
        excess = np.maximum(0.0, acts / total - 3.0 / n)
        return np.where(grown, np.minimum(self.conscience_cap, self.conscience * excess), 0.0).astype(np.float32)

    def _spread(self, seed: Dict[int, float],
                perceived: Optional[Dict[int, float]] = None) -> Dict[int, float]:
        """Propagate along synapses, resparsifying each step.

        A concept reached only by association is capped below the strongest
        bottom-up match. Without that ceiling, two mutually-connected units
        reverberate to saturation in two steps and an inferred concept ends up
        indistinguishable from a perceived one -- which quietly breaks the
        proposer, since it discounts inferred routes by checking exactly that
        distinction. Inference must stay weaker than perception.
        """
        perceived = seed if perceived is None else perceived
        act = dict(seed)
        top = perceived or seed
        ceiling = self.inferred_cap * (max(top.values()) if top else 1.0)
        for _ in range(self.spread_steps):
            delta: Dict[int, float] = {}
            for cid, a in act.items():
                edges = self._out.get(cid)
                if not edges:
                    continue
                for dst, syn in edges.items():
                    w = syn.weight()
                    if w == 0.0:
                        continue
                    # Inhibitory edges propagate their negative sign; a frozen
                    # constraint edge must actively suppress the route it
                    # forbids, not merely fail to support it.
                    gain = self.spread_gain * syn.rules()["spread"]
                    delta[dst] = delta.get(dst, 0.0) + gain * a * w

            if not delta:
                break
            for cid, d in delta.items():
                limit = 1.0 if cid in perceived else ceiling
                act[cid] = max(0.0, min(limit, act.get(cid, 0.0) + d))

            if len(act) > self.spread_keep:
                act = dict(sorted(act.items(), key=lambda kv: -kv[1])[:self.spread_keep])
        return act

    def perceive(self, vec: np.ndarray, text: str = "",
                 allow_growth: bool = True, learn_prototypes: bool = True, count: bool = True, stream: str = "user") -> Activation:
        """Present one input. This is the hot path -- one matmul plus a
        handful of dict operations. `count=False` (sleep replay): the concepts are not counted as seen again -- a trace replayed
        400 times in a night had its concepts "fire" 400 times, and the mind page said 1,232."""
        vec = _l2(np.asarray(vec, dtype=np.float32))
        self.cycles += 1

        initial, best = self._kwta(vec)
        novelty = float(max(0.0, 1.0 - best))

        grown = None
        if allow_growth and best < self.vigilance:
            # Resonance failure: nothing in the vocabulary explains this.
            if self.candidates is None:
                c = self.add_concept(vec, origin=Origin.GROWN, seed_text=text[:200])
                grown = c.id
                initial[c.id] = 1.0
                logger.debug("Grew concept c%d (best match %.2f < vigilance %.2f): %r",
                             c.id, best, self.vigilance, text[:60])
            elif not is_episode_like(text) and not is_request_like(text):
                # Not a concept yet: one unexplained input is an episode. It is only noted, and becomes a concept at sleep if
                # the same kind of thing comes back on separate occasions.
                self.candidates.note(vec, text, time.time())

        # Priming: carry a decayed trace of the previous cycle in as baseline
        # for the spread -- but not into `initial`. `initial` means "this
        # input matched it": the proposer skips its inferred-route discount
        # for anything in it, and only units in it get prototype updates.
        # Merging priming in made last turn's winning intent count as a
        # direct match this turn (confidence 1.00), so it won again, was
        # primed again, and the same tool answered every question.
        seed = dict(initial)
        primed_in = set(self._prime)
        for cid, a in self._prime.items():
            if cid in self.concepts:
                seed[cid] = max(seed.get(cid, 0.0), a)

        spread = self._spread(seed, perceived=initial)

        now = time.time()
        # Adaptive resonance: a prototype only learns from an input it resonates with. When growth is deferred, an input a
        # concept matches only weakly is not something to drag that concept toward (it would be, with nothing grown to take
        # it): only a match at or above vigilance teaches.
        for cid, a in spread.items():
            c = self.concepts.get(cid)
            if c is None:
                continue
            if count:
                c.touch(a, now)
                c.note_fire("direct" if cid in initial else ("prime" if cid in primed_in else "spread"), stream)
            if learn_prototypes and cid in initial and (self.candidates is None or initial[cid] >= self.vigilance):
                c.note_exemplar(text, float(initial[cid]))
                # Only bottom-up winners drift. A concept reached purely by
                # association should not move toward an input it never matched.
                c.adapt(vec, strength=a)
        if any(cid in initial for cid in spread):
            self._dirty = True

        self._prime = {cid: a * self.prime_decay for cid, a in spread.items()
                       if a * self.prime_decay > 0.05}

        act = Activation(initial=initial, spread=spread, novelty=novelty,
                         grown=grown, steps=self.spread_steps)
        act.stream = stream
        self.last = act
        self._record_cooccurrence(act)
        return act

    def promote_candidates(self, now: Optional[float] = None) -> Dict[str, int]:
        """Sleep: what came back often enough, on separate occasions, becomes a concept (its prototype the average of the times
        it came); what never came back is forgotten. Nothing is promoted that a concept now explains well."""
        if self.candidates is None:
            return {"promoted": 0, "forgotten": 0, "waiting": 0}
        now = time.time() if now is None else now
        made = 0
        for cand in self.candidates.ripe():
            self.candidates.remove(cand)
            _, best = self._kwta(cand.vec)
            if best >= self.vigilance:
                continue                      # a concept covers it by now: it was one more way of saying something known
            c = self.add_concept(cand.vec, origin=Origin.GROWN, seed_text=(cand.texts[0] if cand.texts else ""))
            c.activations = cand.n
            c.exemplars = [(1.0, t) for t in cand.texts[:3]]
            made += 1
        gone = self.candidates.forget(now)
        return {"promoted": made, "forgotten": gone, "waiting": len(self.candidates.items)}

    def _record_cooccurrence(self, act: Activation):
        """Counts for the PMI correction. Bounded by capping the table -- an
        always-on process would otherwise accumulate pairs forever."""
        ids = sorted(act.spread)
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                key = (a, b)
                self.co_counts[key] = self.co_counts.get(key, 0) + 1
        if len(self.co_counts) > 200_000:
            keep = sorted(self.co_counts.items(), key=lambda kv: -kv[1])[:100_000]
            self.co_counts = dict(keep)

    # ==================================================================
    # Readouts
    # ==================================================================
    def latent(self, act: Optional[Activation] = None, dim: int = 256) -> np.ndarray:
        """Project the sparse activation into a fixed-size dense vector.

        Given to the predictive model in place of the raw sentence embedding.
        Predicting the next *conceptual* state is both a better-posed problem
        and closer to what a JEPA is supposed to be doing than predicting the
        next raw embedding -- the concept space has already thrown away the
        surface form that makes consecutive utterances look unrelated.

        The projection is a fixed seeded random matrix per concept id, so it
        is stable across restarts and new concepts do not disturb old codes.
        """
        act = act or self.last
        out = np.zeros(dim, dtype=np.float32)
        if act is None:
            return out
        for cid, a in act.spread.items():
            rng = np.random.default_rng(0x5EED + cid)
            out += a * rng.standard_normal(dim).astype(np.float32)
        return _l2(out)

    def intent_activation(self, act: Optional[Activation] = None) -> Dict[str, float]:
        """Activation restricted to units that route to a tool."""
        act = act or self.last
        if act is None:
            return {}
        out: Dict[str, float] = {}
        for cid, a in act.spread.items():
            c = self.concepts.get(cid)
            if c is not None and c.intent:
                out[c.intent] = max(out.get(c.intent, 0.0), a)
        return out

    def route(self, act: Activation, intent: Optional[str], success: Optional[bool],
              rate: float = 0.12, cap: float = 0.8, floor_act: float = 0.3) -> int:
        """Outcome-confirmed route wires: concept -> skill.

        When an input was handled by `intent` and it worked, each learned concept that was matched by the input gets a
        ROUTE wire to that skill's concept, stronger the better it matched; when it did not work, an existing route
        wire is weakened (never created). Route wires are the way perception reaches action that something confirmed,
        as opposed to the associative wires that only mean "these fired together", and the saved graph had none.
        Only learned or entity concepts route: a skill concept is the target, a core rule never is a source.
        Returns how many wires were touched.
        """
        target = self.by_intent(intent) if intent else None
        if target is None or act is None or success is None:
            return 0
        n = 0
        for cid, a in act.initial.items():
            c = self.concepts.get(cid)
            if c is None or cid == target.id or c.intent or c.origin == Origin.CORE or a < floor_act:
                continue
            syn = self.synapses.get((cid, target.id))
            if syn is not None and syn.frozen:
                continue
            if success:
                syn = syn or self.synapse(cid, target.id)
                syn.kind = SynType.ROUTE
                syn.w_slow = min(cap, max(0.0, syn.w_slow) + rate * float(a))
            elif syn is not None and syn.kind == SynType.ROUTE:
                syn.w_slow = max(0.0, syn.w_slow - rate * float(a))
            else:
                continue
            syn.potentiations += 1
            syn.last_potentiated = time.time()
            n += 1
        return n

    def neighbours(self, cid: int, n: int = 8) -> List[Tuple[int, float]]:
        edges = self._out.get(cid, {})
        return sorted(((d, s.weight()) for d, s in edges.items()),
                      key=lambda kv: -kv[1])[:n]

    def describe(self, cid: int) -> str:
        """Human-readable identity of a unit.

        A grown concept has no name, so it is described the way a cortical
        unit is described: by what fires it and what it connects to.
        """
        c = self.concepts.get(cid)
        if c is None:
            return f"<missing c{cid}>"
        if c.label:
            return c.label
        if c.exemplars:                       # named by what it is most typically about
            from .naming import noun_phrase
            return f"c{cid}<{noun_phrase(c.exemplars[0][1])}>"
        nb = [self.concepts[d].name() for d, _ in self.neighbours(cid, 3)
              if d in self.concepts]
        if nb:
            return f"c{cid}<{'/'.join(nb)}>"
        if c.seed_text:
            from .naming import noun_phrase
            return f"c{cid}<{noun_phrase(c.seed_text)}>"
        return f"c{cid}"

    def explain(self, act: Optional[Activation] = None, n: int = 6) -> Dict[str, Any]:
        act = act or self.last
        if act is None:
            return {}
        return {
            "matched": [f"{self.describe(c)}={a:.2f}"
                        for c, a in sorted(act.initial.items(), key=lambda kv: -kv[1])[:n]],
            "inferred": [f"{self.describe(c)}={a:.2f}" for c, a in act.inferred(n)],
            "novelty": round(act.novelty, 3),
            "grew": self.describe(act.grown) if act.grown is not None else None,
        }

    # ==================================================================
    # Persistence
    # ==================================================================
    def save(self, directory: str = STATE_DIR):
        if not self.persist:
            return
        try:
            os.makedirs(directory, exist_ok=True)
            self._rebuild()
            from src.memory.atomic import write_with, write_json
            # One file is the truth: the graph's metadata rides inside prototypes.npz beside the vectors, written in a single atomic swap.
            # It used to be two files (prototypes.npz, then graph.json); a crash between them left the ids and vectors of one generation with
            # the metadata of another (concepts with no label or history, synapses to ids that did not exist). graph.json is still written, as
            # something a person can read, but load() trusts the one inside the npz. Built from copies: the daemon perceives while this runs.
            for attempt in range(3):
                try:
                    concepts, synapses = list(self.concepts.values()), list(self.synapses.values())
                    co = sorted(list(self.co_counts.items()), key=lambda kv: -kv[1])[:20000]
                    break
                except RuntimeError:                       # "dictionary changed size during iteration"
                    if attempt == 2:
                        raise
            ids = np.array(self._ids, dtype=np.int64)
            protos = self._matrix if self._matrix is not None else np.zeros((0, self.dim), dtype=np.float32)
            cand = self.candidates.matrix() if self.candidates is not None else None
            meta = {
                "dim": self.dim, "next_id": self._next_id, "cycles": self.cycles,
                "candidates": self.candidates.meta() if self.candidates is not None else [],
                "concepts": [
                    {**c.as_dict(), "plasticity": c.plasticity}
                    for c in concepts
                ],
                "synapses": [s.as_dict() for s in synapses
                             if abs(s.w_slow) > 1e-4 or s.frozen],
                # The statistics the PMI correction reads (plasticity.py): they started from nothing at every restart.
                "co": [[int(k[0]), int(k[1]), int(v)] for k, v in co],
            }
            blob = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
            arrays = {"ids": ids, "protos": protos, "graph": blob}
            if cand is not None:
                arrays["cand"] = cand
            write_with(os.path.join(directory, "prototypes.npz"), lambda f: np.savez_compressed(f, **arrays), "wb", keep_backup=True)
            write_json(os.path.join(directory, "graph.json"), meta, indent=1)
        except Exception:
            logger.exception("Failed to persist concept network")

    def load(self, directory: str = STATE_DIR) -> bool:
        proto_path = os.path.join(directory, "prototypes.npz")
        meta_path = os.path.join(directory, "graph.json")
        if not (os.path.exists(proto_path) and os.path.exists(meta_path)):
            return False
        try:
            d, meta = None, None
            for cand_path in (proto_path, proto_path + ".bak"):            # the file, else the last good copy of it
                if not os.path.exists(cand_path):
                    continue
                try:
                    d = np.load(cand_path)
                    if "graph" in d.files:                                 # the metadata that was swapped in WITH these vectors
                        meta = json.loads(bytes(d["graph"]).decode("utf-8"))
                    else:                                                  # an older file: the metadata is beside it
                        with open(meta_path, "r", encoding="utf-8") as fh:
                            meta = json.load(fh)
                    break
                except Exception:
                    logger.warning("Could not read %s%s", cand_path, "; trying its backup" if cand_path == proto_path else "", exc_info=True)
                    d, meta = None, None
            if d is None or meta is None:
                return False
            ids = [int(i) for i in d["ids"]]
            protos = d["protos"]
            if int(meta.get("dim", self.dim)) != self.dim:
                logger.warning("Saved concept graph has dim %s, expected %s -- ignoring",
                               meta.get("dim"), self.dim)
                return False

            self.concepts.clear()
            self.synapses.clear()
            self._out.clear()
            self._in.clear()
            self._by_label.clear()
            self._by_intent.clear()

            by_id = {int(c["id"]): c for c in meta.get("concepts", [])}
            for i, cid in enumerate(ids):
                m = by_id.get(cid, {})
                c = Concept(
                    id=cid, prototype=protos[i].astype(np.float32),
                    label=m.get("label"), origin=Origin(m.get("origin", "grown")),
                    intent=m.get("intent"), activations=int(m.get("activations", 0)),
                    seed_text=m.get("seed_text", ""), frozen=bool(m.get("frozen", False)),
                    plasticity=float(m.get("plasticity", 0.05)),
                    rate=float(m.get("rate", 0.0)),
                    rate_cycle=int(m.get("rate_cycle", 0)),
                )
                # Time and running strength (saved since the mind page found they were not). Older files have none:
                # then the creation time stays "now" and the totals start over, as before.
                if m.get("created"):
                    c.created = float(m["created"])
                c.last_active = float(m.get("last_active", 0.0) or 0.0)
                c.activation_sum = float(m.get("activation_sum", 0.0) or 0.0)
                c.exemplars = [(float(e[0]), str(e[1])) for e in (m.get("exemplars") or []) if len(e) == 2][:3]
                c.entities = {str(k): int(v) for k, v in (m.get("entities") or {}).items()}
                c.valence = float(m.get("valence", 0.0) or 0.0)
                c.valence_n = int(m.get("valence_n", 0) or 0)
                c.fires = {str(k): int(v) for k, v in (m.get("fires") or {}).items()}
                self.concepts[cid] = c
                if c.label:
                    self._by_label[c.label] = cid
                if c.intent:
                    self._by_intent[c.intent] = cid

            from .model import SynType
            for s in meta.get("synapses", []):
                syn = self.synapse(int(s["src"]), int(s["dst"]))
                syn.w_slow = float(s.get("slow", s.get("w", 0.0)))
                syn.frozen = bool(s.get("frozen", False))
                syn.potentiations = int(s.get("n", 0))
                syn.order_evidence = float(s.get("order", 0.0))
                if s.get("created"):
                    syn.created = float(s["created"])
                syn.last_potentiated = float(s.get("last", 0.0) or 0.0)
                try:
                    syn.kind = SynType(s.get("kind", "assoc"))
                except ValueError:
                    pass

            if self.candidates is not None:
                self.candidates.restore(d["cand"] if "cand" in d.files else None, meta.get("candidates") or [])
            self._next_id = int(meta.get("next_id", max(ids, default=-1) + 1))
            self.cycles = int(meta.get("cycles", 0))
            try:
                self.co_counts = {(int(a), int(b)): int(n) for a, b, n in (meta.get("co") or [])
                                  if int(a) in self.concepts and int(b) in self.concepts}
            except (TypeError, ValueError):
                self.co_counts = {}
            self._dirty = True
            logger.info("Concept network restored: %d units, %d synapses",
                        len(self.concepts), len(self.synapses))
            return True
        except Exception:
            logger.exception("Failed to restore concept network -- starting fresh")
            return False

    # ==================================================================
    def status(self) -> Dict[str, Any]:
        origins: Dict[str, int] = {}
        for c in self.concepts.values():
            origins[c.origin.value] = origins.get(c.origin.value, 0) + 1
        weights = [s.weight() for s in self.synapses.values()]
        kinds: Dict[str, int] = {}
        for s in self.synapses.values():
            kinds[s.kind.value] = kinds.get(s.kind.value, 0) + 1
        return {
            "concepts": len(self.concepts),
            "by_synapse_type": kinds,
            "by_origin": origins,
            "synapses": len(self.synapses),
            "frozen_synapses": sum(1 for s in self.synapses.values() if s.frozen),
            "mean_weight": round(float(np.mean(weights)), 4) if weights else 0.0,
            "max_weight": round(float(np.max(weights)), 4) if weights else 0.0,
            "cycles": self.cycles,
            "candidates": len(self.candidates.items) if self.candidates is not None else 0,
            "primed": len(self._prime),
            "density": round(len(self.synapses) / max(1, len(self.concepts) ** 2), 5),
        }
