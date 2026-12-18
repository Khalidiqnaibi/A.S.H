"""
src/brain/brain.py

The cognitive cycle. This is where the diagram becomes control flow.

    Homeostatic Modulator (limbic)
              |  latent drives (broadcast down)
              v
    Sensory Extractors -> Executive Core <-> Predictive Model
                              |                    ^
              fast reflexes   |                    | surprise
                              v                    |
         System 1 Policy  <---+--->  Episodic/Semantic Memory Engine
         (Actor-Critic)              System 2 (deliberation) sits behind
                                     the Executive on the slow path.

One turn = one `think()` call. Nine steps:

     1. Settle the previous turn's deferred reward (the critic learns).
     2. REFLEX CHECK -- exact recent repeat? Return the cached answer. Done.
     3. Sense -- fuse modalities, compute salience and novelty.
     4. Predict -- score last cycle's prediction, emit surprise.
     5. Modulate -- run emotion, derive latent drives, broadcast.
     6. Propose -- System 1 reflex arc + VLA (if it has something to say).
     7. Arbitrate + Gate -- Executive Core picks an action AND a pathway.
     8a. FAST  -> execute tool, render from template. No LLM. No deep retrieval.
     8b. SLOW  -> generate candidates, imagine rollouts, re-arbitrate, execute,
                  full memory retrieval, LLM narration.
     9. Commit -- memory write, outcome recorded, prediction staged for next turn.

Post-hoc escalation
-------------------
Step 8a can fail its own bet. If the fast path executes and the tool errors,
or the result contradicts what the predictive model expected, the cycle is
re-run as SLOW and the fast answer is discarded. That is a reflex that
overshot being caught by deliberation -- exactly the behavior the two-system
split exists to produce, and the reason `Pathway.ESCALATED` is tracked
separately in the trace.
"""

from __future__ import annotations

import logging
import os
import re
import time
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Optional

import numpy as np

from src.concepts.telemetry import is_telemetry, observed_is_telemetry
from .salience import remembered_importance
from .executive import ExecutiveCore
from .gist import build_gist, readable as _words
from .homeostasis import HomeostaticModulator
from .memory_engine import NO_REPLY_TEXT, MemoryEngine, is_failure_text
from .planfollow import Decision, PlanFollower
from .predictive import PredictiveModel
from .sensory import SensoryCortex
from .signals import (
    ActionClass, ActionProposal, BrainResponse, BrainTrace, Drives,
    Pathway, PerceptBundle, Prediction, Verdict,
)
from .system1 import System1Policy
from .system2 import System2Deliberator
from .vla import VLAChannel

logger = logging.getLogger("ash.brain")

# Action classes whose results may be served from the reflex cache. Anything
# that changes state is excluded -- a cached "deleted" is a lie the second time.
SAFE_TO_CACHE = {
    ActionClass.CONVERSATION,
    ActionClass.RETRIEVAL,
    ActionClass.COMPUTE,
}

# How much being step 1 of the imagined plan is worth to a candidate. Modest on
# purpose: the plan is a suggestion to the board, not an instruction.
PLAN_FIRST_STEP_BONUS = 0.25
ASSOC_UNSUPPORTED_MAX = 0.25  # most confidence an association gets for an intent the classifier did not pick
GOAL_MIN_MATCH = 0.3        # the reflex's pick must match this well to define a goal
ASK_MIN_CONFIDENCE = 0.3    # an alternative must match at least this well to be offered

CYCLE_COST = {
    Pathway.OBSERVE: 0.02,
    Pathway.REFLEX: 0.05,
    Pathway.FAST: 0.20,
    Pathway.SLOW: 1.00,
    Pathway.ESCALATED: 1.20,
}


# Intents whose tool output is a bare value -- a clock reading, a number --
# and so lands wrong on its own. Everything not listed here is spoken as it
# comes back; a lead-in glued to the front of a sentence that already has one
# reads worse than no lead-in at all.
_FAST_LEADS = {
    "get_time": ("It's", "Right now it's", "It's"),
    "get_date": ("It's", "Today's", "It's"),
    "calculate": ("That's", "Comes to", "That's"),
    "unit_convert": ("That's", "That works out to", "That's"),
    "random_number": ("You got", "That's", "You got"),
}

# A "key: value" dump -- a colon with a space after it. "4:12 PM" is not one,
# which is the whole reason this is not just a test for a colon.
_LABELLED = re.compile(r"\w:\s")
# A bare value: short, one line, and not a sentence or a dump already.
_BARE_VALUE = re.compile(r"^[^\n;]{1,48}$")
_ENDS_SENTENCE = re.compile(r"[.!?]$")


def _is_bare_value(body: str) -> bool:
    text = body.strip()
    return bool(_BARE_VALUE.match(text)) and not _LABELLED.search(text)


def _as_spoken_sentence(body: str) -> str:
    """Capital at the front, a full stop at the back -- the difference
    between a value and someone saying it. A labelled dump keeps its own
    capitalisation, because "Cpu: 31%" is not an improvement on "cpu: 31%".
    """
    text = body.strip()
    if not text or "\n" in text:
        return text
    if text[:1].isalpha() and text[0].islower() and not _LABELLED.search(text):
        text = text[0].upper() + text[1:]
    if not _ENDS_SENTENCE.search(text):
        text += "."
    return text


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "es" if word.endswith("ch") else "s")


def _spoken_dict(out: Dict[str, Any]) -> str:
    """The tools whose result is a record, not a sentence: said as one, so the dump ("operation: list_directory, path: src,
    entries: [{'name': ...") is never read out."""
    try:
        op = out.get("operation")
        if op == "list_directory" and isinstance(out.get("entries"), list):
            names = [str(e.get("name")) for e in out["entries"] if isinstance(e, dict) and e.get("name")]
            n = int(out.get("entry_count") or len(names))
            if not n:
                return "That folder is empty."
            shown = ", ".join(names[:5])
            more = f", and {n - 5} more" if n > 5 else ""
            return f"{_plural(n, 'item')} in there: {shown}{more}."
        if op == "file_info" and "size_bytes" in out:
            size = int(out["size_bytes"])
            what = "a folder" if out.get("is_directory") else "a file"
            amount = f"{size / 1048576:.1f} MB" if size >= 1048576 else f"{size / 1024:.0f} KB" if size >= 1024 else f"{size} bytes"
            return f"It's {what}, {amount}, last changed {str(out.get('modified') or '')[:16].replace('T', ' ')}."
        if op == "search_files" and "match_count" in out:
            n = int(out["match_count"])
            if not n:
                return "I didn't find any matches."
            files = []
            for m in out.get("matches") or []:
                f = os.path.basename(str(m.get("file", ""))) if isinstance(m, dict) else ""
                if f and f not in files:
                    files.append(f)
            return f"{_plural(n, 'match')}, in {', '.join(files[:3])}." if files else f"{_plural(n, 'match')}."
        if op == "read_file" and out.get("preview"):
            return str(out["preview"]).strip()[:400]
        if "words" in out and "characters" in out:
            s = int(out.get("estimated_reading_time_sec") or 0)
            read = f", about {s // 60} min {s % 60} s to read" if s >= 60 else f", about {s} s to read" if s else ""
            return f"{_plural(int(out['words']), 'word')}, {_plural(int(out['characters']), 'character')}{read}."
        if out.get("unit") and isinstance(out.get("result"), (int, float)):
            r = out["result"]
            r = int(r) if float(r).is_integer() else r
            return f"{r} {out['unit']}."          # the fast path adds its own lead-in ("That's ...", "That works out to ...")
    except Exception:
        return ""
    return ""


def _fmt_tool_output(out: Any) -> str:
    """Template renderer for the fast path. Deliberately boring -- the whole
    point of FAST is that no language model is involved."""
    if out is None:
        return ""
    if isinstance(out, dict):
        if out.get("ok") is not False:
            said = _spoken_dict(out)
            if said:
                return said
        for key in ("result", "output", "text", "value", "answer"):
            if key in out and out[key] is not None:
                return str(out[key])
        if out.get("ok") is False:
            err = out.get("error")
            return f"That didn't work: {err}" if err else "That didn't work out."
        if out.get("cpu_percent") is not None and out.get("ram_used_percent") is not None:
            # The machine's numbers, said as a sentence: "how much memory am I using?" was answered on the fast path with
            # "cpu_percent: 27.5, ram_used_percent: 82.7, ram_used_mb: 13391, ram_total_mb: 16202, uptime: 8:56:35, cpu_temp_c: None."
            s = f"CPU at {float(out['cpu_percent']):.0f}%, memory at {float(out['ram_used_percent']):.0f}%"
            if out.get("ram_used_mb") and out.get("ram_total_mb"):
                s += f" ({out['ram_used_mb'] / 1024:.1f} of {out['ram_total_mb'] / 1024:.0f} GB)"
            if out.get("cpu_temp_c") is not None:
                s += f", {float(out['cpu_temp_c']):.0f} degrees"
            if out.get("uptime"):
                h, m = (str(out["uptime"]).split(":") + ["0", "0"])[:2]
                if "day" not in h and h.isdigit() and m.isdigit():
                    s += f"; on for {int(h)} h {int(m)} min" if int(h) else f"; on for {int(m)} min"
            return s + "."
        return ", ".join(f"{k}: {v}" for k, v in out.items() if k != "ok" and v is not None)
    return str(out)


_ABOUT_ACTIVITY = re.compile(r"\b(?:what\s+(?:am|was|have|had|did)\s+i\b|what(?:'s|\s+is)\s+(?:on\s+)?(?:my|the)\s+screen|working\s+on|watching|reading|looking\s+at|doing\b|screen|window|tab|just\s+now|recently|earlier|today|this\s+(?:morning|afternoon|evening)|last\s+(?:night|hour|time)|where\s+did\s+i|how\s+long|been\s+(?:up\s+to|doing|working))\b", re.I)


class Brain:
    """Full cognitive runtime. `ASH` owns one of these."""

    PERSIST_MIN_GAP_S = 60.0                  # system 1 and the predictive model are written at most this often

    def __init__(
        self,
        *,
        name: str = "A.S.H",
        user: str = "user",
        llm=None,
        embedder=None,
        classifier: Callable[[str], Dict[str, Any]],
        candidate_fn: Optional[Callable[[str, int], List[Dict[str, Any]]]] = None,
        registry,
        memory_router,
        core_memory=None,
        emotion_engine,
        sentiment_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
        shapes: Optional[Dict[str, Dict[str, Any]]] = None,
        enable_vision: bool = False,
        latent_dim: int = 384,
        concepts=None,
        concept_latent_dim: int = 256,
    ):
        self.name = name
        self.user = user
        # Which lead-in a reflex answer used last, per intent, so a
        # practised question is not answered word for word every time.
        self._fast_turn: Dict[str, int] = {}

        state_dir = os.environ.get("ASH_BRAIN_STATE", os.path.join(os.getcwd(), "state", "brain"))
        self.sensory = SensoryCortex(embedder=embedder, enable_vision=enable_vision,
                                     latent_dim=latent_dim,
                                     requests_path=os.path.join(state_dir, "requests.npz"))

        # The associative layer. When present, the predictive model runs in
        # concept space rather than raw embedding space -- predicting the next
        # *conceptual* state is better-posed, because the surface form that
        # makes consecutive utterances look unrelated has been discarded.
        self.concepts = concepts
        self.concept_latent_dim = concept_latent_dim
        self.predictive = PredictiveModel(
            dim=concept_latent_dim if concepts is not None else latent_dim)
        self.homeostasis = HomeostaticModulator(emotion_engine)
        self.memory = MemoryEngine(memory_router)
        self.system1 = System1Policy(classifier=classifier, registry=registry, shapes=shapes)
        self.vla = VLAChannel(registry=registry)
        self.executive = ExecutiveCore(core_memory=core_memory, vla=self.vla)
        # The language model is the last resort, not a second opinion on the classifier: asked to nominate a tool from the classifier's own
        # shortlist it could only re-rank it (confidence capped at the match + a margin), and cost a whole round trip -- 21 s on the real
        # machine -- before the answer itself even started. Off unless ASH_LLM_PROPOSALS=1.
        self.system2 = System2Deliberator(
            llm=llm, registry=registry, candidate_fn=candidate_fn, shapes=shapes,
            allow_llm_proposals=os.environ.get("ASH_LLM_PROPOSALS", "") == "1",
        )

        self.registry = registry
        self.sentiment_fn = sentiment_fn
        self.last_sentiment: Optional[Dict[str, Any]] = None
        # Goal-conditioned imagination. Off unless asked for: the outcome
        # prototypes it relies on are always learned, but scoring candidates
        # by them changes live behaviour, so it is opt-in per machine.
        self.goal_rollout = os.environ.get("ASH_PLANNING", "0") == "1"
        # Decide what to say before saying it: plain replies are produced with
        # no model call, and a model's phrasing of the rest is checked against
        # the decision. Opt-in per machine, like planning.
        self.gist_first = os.environ.get("ASH_GIST", "0") == "1"
        # Follows a multi-step plan across cycles. think() takes step 1 and
        # hands the rest over; advance_plan() / run_plan() take the others.
        self.follower = PlanFollower()
        self._last_ctx = None        # (bundle, prediction) of the latest think()
        self._last_cycle_cost = 0.5
        self.last_trace: Optional[BrainTrace] = None
        # Rolling history so a decision is still inspectable after the
        # next ambient tick overwrites last_trace -- which happens
        # within a couple of seconds, since window-switch/idle/system
        # observations run every few seconds regardless of whether
        # anyone just spoke to it. Bounded so a 24h daemon does not grow
        # this unboundedly; each BrainTrace is small (no embeddings).
        self.trace_history: Deque[BrainTrace] = deque(maxlen=500)
        self.answer_history: Deque[BrainTrace] = deque(maxlen=200)   # turns that were not just observed
        self.cycles = 0

        # Counters for introspection / the /brain status endpoint.
        self.pathway_counts: Dict[str, int] = {p.value: 0 for p in Pathway}

    # ==================================================================
    # Associative layer
    # ==================================================================
    def _conceive(self, bundle, learn: bool = True, surprise: float = 0.0, telemetry: bool = False, stream: str = "user"):
        """Present the fused percept to the concept graph.

        Returns (activation, latent). The latent replaces the raw embedding
        as the predictive model's state when the graph is enabled. Failure
        here is non-fatal by design: the graph is an addition to a system
        that already worked without it, and a broken association should
        degrade ASH to its pre-concept behaviour rather than break a turn.
        """
        if self.concepts is None or bundle.fused_embedding is None:
            return None, bundle.fused_embedding
        try:
            d = self.homeostasis.drives
            act = self.concepts.perceive(
                bundle.fused_embedding, text=bundle.text, learn=learn,
                novelty=bundle.novelty, surprise=surprise,
                urgency=d.urgency, fatigue=d.fatigue, telemetry=telemetry, **({} if stream == "user" else {"stream": stream}))
            try:   # the episode this input becomes remembers which concepts it lit (the five strongest)
                top = [cid for cid, _a in act.top(5)]
                self.memory.router.active_concepts = top
                try:
                    from src.concepts import hubs as _hubs
                    self.last_evoked = _hubs.evoke(self.concepts.net, act, 3)
                except Exception:
                    self.last_evoked = []
                # What the conversation is about: the concepts of the last few turns, fading -- working memory, held as concepts.
                # Recall follows it too, so a follow-up ("and his number?") finds what the earlier turns were about.
                wm = {c: w * 0.55 for c, w in getattr(self, "_topic", {}).items() if w * 0.55 > 0.1}
                self.memory.router.context_concepts = [c for c, _w in sorted(wm.items(), key=lambda t: -t[1])[:6] if c not in top]
                for rank, c in enumerate(top):
                    wm[c] = max(wm.get(c, 0.0), 1.0 - 0.1 * rank)
                self._topic = wm
                from src.concepts.gist import entities_of
                self.memory.router.concept_entities = entities_of(self.concepts.net, top)
            except Exception:
                pass
            return act, self.concepts.net.latent(act, dim=self.concept_latent_dim)
        except Exception:
            logger.exception("Concept layer failed; falling back to raw embedding")
            return None, bundle.fused_embedding

    # ==================================================================
    # Public entry
    # ==================================================================
    def think(self, query: str, image: Any = None,
              importance: float = 0.5, context: str = "", fast_only: bool = False) -> BrainResponse:
        # 30 Nov: with the recent activity in every prompt, "Give me an example", "What?" and "Like." were each answered "You've been exploring some interesting YouTube videos ..."
        # (six times). It goes in only when the question is about what the person is doing, or the screen, or the recent past.
        if context and not _ABOUT_ACTIVITY.search(query or ""):
            context = ""
        # `context` (recent ambient activity) is for the narrator only.
        # Routing, the reflex cache, memory and the concept graph all see
        # `query` alone -- window titles and timestamps mixed into the text
        # being classified were steering tool choice (file_info for "remind
        # me to call mom") and getting ingested as entities and concepts.
        t_start = time.perf_counter()
        timings: Dict[str, float] = {}
        trace = BrainTrace(query=query)
        self.cycles += 1

        # A new request outranks whatever was being carried out: the plan was
        # made for a situation the user has just changed.
        if self.follower.active:
            self.follower.drop("superseded by a new request")

        # --- 1. Settle previous turn's reward -------------------------
        sentiment = self._sentiment(query)
        self.system1.settle_reward(query, sentiment.get("sentiment"))

        # --- 2. Reflex check ------------------------------------------
        cached = self.system1.reflex_lookup(query)
        if cached is not None:
            text, tool_out = cached
            trace.pathway = Pathway.REFLEX
            trace.notes.append("reflex cache hit -- no sensing, no retrieval, no LLM")
            trace.timings_ms["total"] = (time.perf_counter() - t_start) * 1000.0
            self.memory.push("user", query, salience=0.3)
            self.memory.push("ash", text, salience=0.3)
            self._finish_cycle(Pathway.REFLEX, trace)
            return BrainResponse(
                text=text, trace=trace, tool_output=tool_out,
                pathway=Pathway.REFLEX,
            )

        # --- 3. Sense --------------------------------------------------
        t0 = time.perf_counter()
        bundle = self.sensory.perceive(text=query, image=image)
        self.vla.note_perception(bundle)
        timings["sense"] = (time.perf_counter() - t0) * 1000.0
        trace.percepts = bundle.as_dict()

        # --- 3b. Conceive ----------------------------------------------
        t0 = time.perf_counter()
        activation, latent = self._conceive(
            bundle, surprise=(self.last_trace.prediction.get("surprise", 0.0)
                              if self.last_trace else 0.0))
        timings["conceive"] = (time.perf_counter() - t0) * 1000.0
        if activation is not None:
            trace.concepts = self.concepts.net.explain(activation)
            from src.daemon.companion import affect as _affect
            self._feel(activation, _affect.gate(query, sentiment))

        # --- 4. Predict ------------------------------------------------
        t0 = time.perf_counter()
        prelim = self.system1.propose(query, bundle, Drives(), Prediction())
        candidate_intents = [prelim.intent] if prelim.intent else []
        if activation is not None:
            candidate_intents += list(self.concepts.net.intent_activation(activation))
        prediction = self.predictive.observe(latent, candidate_intents)
        timings["predict"] = (time.perf_counter() - t0) * 1000.0
        trace.prediction = prediction.as_dict()
        self._last_ctx = (bundle, prediction)

        # --- 5. Modulate (limbic broadcast) ----------------------------
        t0 = time.perf_counter()
        signals = self._telemetry(query, sentiment, prelim, memory_hits=0)
        drives = self.homeostasis.update(signals, cycle_cost=self._last_cycle_cost)
        timings["modulate"] = (time.perf_counter() - t0) * 1000.0
        trace.drives = drives.as_dict()

        # --- 6. Propose ------------------------------------------------
        t0 = time.perf_counter()
        proposals: List[ActionProposal] = [
            self.system1.propose(query, bundle, drives, prediction)
        ]
        vla_p = self.vla.propose(bundle, drives, prediction)
        if vla_p is not None:
            proposals.append(vla_p)
        if activation is not None:
            try:
                cp = self.concepts.proposer.propose(activation, bundle, drives, prediction)
                if cp is not None and cp.intent != prelim.intent:
                    # Activation scores grow past 1.0 as links strengthen, so
                    # a habit would reach full confidence with no evidence
                    # behind it ("check system stats" -> word_count at 1.00
                    # against the classifier's 0.56). An association may lift
                    # an intent the classifier supports, not stand in for it:
                    # capped, and dropped when the classifier never listed it
                    # (unit_convert kept turning up for "ls src/brain").
                    cp.confidence = min(cp.confidence, ASSOC_UNSUPPORTED_MAX)
                    listed = self._classifier_intents(query)
                    if listed is not None and cp.intent not in listed:
                        cp = None
                if cp is not None and not any(
                        p.intent == cp.intent and p.origin == "system1" for p in proposals):
                    proposals.append(cp)
            except Exception:
                logger.exception("Concept proposer failed")
        timings["propose"] = (time.perf_counter() - t0) * 1000.0

        # --- 7. Arbitrate + gate ---------------------------------------
        t0 = time.perf_counter()
        verdict = self.executive.arbitrate(proposals, bundle, drives, prediction)
        timings["arbitrate"] = (time.perf_counter() - t0) * 1000.0
        trace.proposals = [p.as_dict() for p in proposals]
        trace.verdict = verdict.as_dict()
        # The slow path overwrites trace.verdict with its own re-arbitration,
        # so keep the gate's actual fast-vs-slow reasoning here where it
        # won't be clobbered.
        trace.notes.append(
            f"gate -> {verdict.pathway.value}"
            + (f": {'; '.join(verdict.escalation_reasons[:3])}" if verdict.escalation_reasons else "")
        )

        # --- 8. Execute along the chosen pathway ------------------------
        if verdict.pathway == Pathway.FAST:
            response = self._run_fast(query, bundle, drives, prediction, verdict, trace,
                                      timings, latent=latent, activation=activation)
            if response is not None:
                trace.timings_ms = timings
                trace.timings_ms["total"] = (time.perf_counter() - t_start) * 1000.0
                self._finish_cycle(Pathway.FAST, trace)
                return response
            # Fast path bailed -> fall through to slow, marked as escalated.
            trace.escalated_from = Pathway.FAST.value

        if fast_only:
            # Memory is too tight for the model (ambient._defer_for_memory): a line the rules and tools answer is still answered, and only
            # one that would reach the model comes back as None, to be kept for later. 6 Dec: at 94% "what's the date" and "12 times 12" were held.
            trace.notes.append("fast only: the model was not asked")
            return None

        response = self._run_slow(query, bundle, drives, prediction, verdict, trace, timings,
                                  importance=importance, latent=latent, activation=activation,
                                  context=context)
        trace.timings_ms = timings
        trace.timings_ms["total"] = (time.perf_counter() - t_start) * 1000.0
        # Where the seconds went. A model turn took 19-25 s today and the log said only that it was slow; with the stages in the line
        # ("narrate 21.3s" = the model, "retrieve 1.8s" = memory) the next look does not have to guess.
        try:
            stages = ", ".join(f"{k} {v / 1000.0:.1f}s" for k, v in sorted(timings.items(), key=lambda kv: -kv[1]) if k != "total" and v >= 100.0)
            logger.info("Brain: slow turn took %.1fs -- %s", timings["total"] / 1000.0, stages or "no stage over 0.1s")
        except Exception:
            pass
        final_pathway = Pathway.ESCALATED if trace.escalated_from else Pathway.SLOW
        trace.pathway = final_pathway
        response.pathway = final_pathway
        self._finish_cycle(final_pathway, trace)
        return response

    # ==================================================================
    # Fast path
    # ==================================================================
    def _run_fast(self, query, bundle: PerceptBundle, drives: Drives,
                  prediction: Prediction, verdict: Verdict, trace: BrainTrace,
                  timings: Dict[str, float], latent=None,
                  activation=None) -> Optional[BrainResponse]:
        """Execute a reflex. Returns None to signal 'escalate me'."""
        proposal = verdict.chosen
        if proposal is None or proposal.tool_name is None:
            trace.notes.append("fast path had nothing executable")
            return None

        t0 = time.perf_counter()
        out = self.system1.execute(proposal)
        timings["tool"] = (time.perf_counter() - t0) * 1000.0
        ok = bool(out.get("ok"))
        declined = (not ok) and bool(out.get("declined"))

        if declined:
            # The tool did exactly what it should: it was switched off, or the
            # machine has no such sensor. That is an honest answer, not a
            # failure -- it is said as it is, and neither the critic nor the
            # outcome model learns "this request goes wrong" from it.
            trace.notes.append(f"fast tool '{proposal.tool_name}' declined: {out.get('error')}")
            self.system1.stage_reward(proposal, tool_success=None, escalated=False)
            text = str(out.get("error") or "I can't do that right now.")
            trace.pathway = Pathway.FAST
            trace.tool_output = out
            self.memory.commit_turn(query, text, self.user, self.name, pathway=Pathway.FAST, grounded=True)
            return BrainResponse(text=text, trace=trace, tool_output=out, intent=proposal.intent,
                                 tool_used=proposal.tool_name, tool_success=None, pathway=Pathway.FAST)

        self.predictive.record_outcome(proposal.intent, ok)

        if not ok:
            # The reflex misfired. Do not paper over it with a template --
            # hand the whole thing to deliberation.
            trace.notes.append(f"fast tool '{proposal.tool_name}' failed: {out.get('error')}")
            self.system1.stage_reward(proposal, tool_success=False, escalated=True,
                                      bundle=bundle, drives=drives, prediction=prediction)
            return None

        # Shallow memory probe: hard core rules only.
        ctx = self.memory.retrieve(query, Pathway.FAST)
        trace.memory_hits = self.memory.hits(ctx)

        body = _fmt_tool_output(out)
        if not body.strip():
            trace.notes.append("fast tool returned nothing renderable")
            self.system1.stage_reward(proposal, tool_success=False, escalated=True)
            return None

        text = self._template_render(body, drives, proposal.intent)

        trace.pathway = Pathway.FAST
        trace.tool_output = out
        trace.notes.append(
            f"reflex fired: {proposal.tool_name} (value={proposal.value:.2f}, "
            f"surprise={prediction.surprise:.2f}) -- no LLM invoked"
        )

        self.system1.reflex_store(query, text, out)
        self.system1.stage_reward(proposal, tool_success=True, escalated=False)
        self.memory.commit_turn(query, text, self.user, self.name, pathway=Pathway.FAST, grounded=True)
        self.predictive.commit(latent if latent is not None else bundle.fused_embedding,
                               proposal.intent)
        self._concept_feedback(activation, bundle, proposal, tool_success=True)

        return BrainResponse(
            text=text, trace=trace, tool_output=out,
            intent=proposal.intent, tool_used=proposal.tool_name,
            tool_success=True, pathway=Pathway.FAST,
        )

    def _template_render(self, body: str, drives: Drives, intent: str = "") -> str:
        """Tone applied by rule, not by model -- cheap enough to keep the
        fast path fast.

        This used to hand back the tool's output verbatim, which is how a
        practised question ended up answered with a raw string: ask the time
        twice and the second answer was `2026-10-27 16:12:04`, because by
        then the reflex had learned the route and no language model was in
        the loop any more. Getting *better* at a question made ASH worse at
        saying the answer.

        So a reflex answer is now at least a spoken sentence, and for the
        handful of intents whose output is a bare value it gets the lead-in
        a person would put in front of it. The lead rotates per intent, so
        asking the time five times does not play the same recording five
        times -- consistency of character, not of wording.
        """
        body = body.strip()
        if not body:
            return body

        leads = _FAST_LEADS.get(intent or "")
        if leads and _is_bare_value(body):
            n = self._fast_turn.get(intent, 0)
            self._fast_turn[intent] = n + 1
            body = f"{leads[n % len(leads)]} {body}"

        text = _as_spoken_sentence(body)
        if drives.urgency > 0.65 or drives.effort_budget < 0.3:
            # In a hurry, or nearly out of budget: the answer, nothing after it.
            return text
        if drives.social > 0.65:
            return f"{text} Anything else on that?"
        return text

    # ==================================================================
    # Slow path
    # ==================================================================
    def _run_slow(self, query, bundle: PerceptBundle, drives: Drives,
                  prediction: Prediction, verdict: Verdict, trace: BrainTrace,
                  timings: Dict[str, float], importance: float = 0.5,
                  latent=None, activation=None, context: str = "") -> BrainResponse:
        reasons = verdict.escalation_reasons or ["explicit deliberation"]
        logger.info("Brain: SLOW path -- %s", "; ".join(reasons[:3]))

        # --- generate + imagine ----------------------------------------
        t0 = time.perf_counter()
        candidates = self.system2.generate_candidates(query, bundle, drives, prediction)
        # Keep System 1's proposal in contention -- deliberation should be
        # able to conclude the reflex was right all along.
        if verdict.chosen is not None:
            candidates.append(verdict.chosen)
        goal = None
        plan = None
        if (self.goal_rollout and verdict.chosen is not None and verdict.chosen.tool_name
                and verdict.chosen.confidence >= GOAL_MIN_MATCH and self.predictive.reliable):
            # The reflex's pick is the best available statement of what the
            # user is after; every candidate is scored against where THAT
            # intent's past successes ended up. Only when the classifier backs
            # it: a goal built from a 0.12 guess makes imagination reward
            # agreeing with the guess, and "hello" went to read_file.
            goal = self.predictive.goal_for(verdict.chosen.intent)
        candidates = self.system2.imagine(
            candidates, latent if latent is not None else bundle.fused_embedding,
            self.predictive, goal=goal)
        if goal is not None:
            plan = self.system2.plan(
                candidates, latent if latent is not None else bundle.fused_embedding,
                self.predictive, goal, goal_intent=verdict.chosen.intent,
                confidence=prediction.confidence)
            if plan is not None:
                trace.plan = plan.as_dict()
                # The plan nudges its first step; the board still decides.
                first = plan.path[0].intent
                for c in candidates:
                    if c.intent == first:
                        c.value += PLAN_FIRST_STEP_BONUS
                        c.rationale += f" | plan step 1/{len(plan)}"
        timings["deliberate"] = (time.perf_counter() - t0) * 1000.0

        # --- re-arbitrate over the richer candidate set -----------------
        t0 = time.perf_counter()
        verdict2 = self.executive.arbitrate(candidates, bundle, drives, prediction)
        timings["arbitrate2"] = (time.perf_counter() - t0) * 1000.0
        trace.proposals = [c.as_dict() for c in candidates]
        trace.verdict = verdict2.as_dict()

        chosen = verdict2.chosen
        tool_out, tool_ok, tool_name, intent = None, None, None, None

        if chosen is not None and chosen.tool_name:
            t0 = time.perf_counter()
            if chosen.action_class == ActionClass.PHYSICAL and self.vla.actuators:
                tool_out = self.vla.execute(chosen)
            else:
                tool_out = self.system1.execute(chosen)
            timings["tool"] = (time.perf_counter() - t0) * 1000.0
            tool_ok = bool(tool_out.get("ok"))
            tool_name = chosen.tool_name
            intent = chosen.intent
            if not tool_ok and tool_out.get("declined"):
                tool_ok = None            # switched off / not on this machine: neither success nor failure
            else:
                self.predictive.record_outcome(intent, tool_ok)
            trace.tool_output = tool_out

        if verdict2.vetoed_by:
            trace.notes.append(f"vetoed by: {', '.join(verdict2.vetoed_by)}")
        if verdict2.deadlocked:
            trace.notes.append(f"board deadlocked (margin {verdict2.margin:.3f})")

        # --- full retrieval ---------------------------------------------
        t0 = time.perf_counter()
        ctx = self.memory.retrieve(query, Pathway.SLOW)
        trace.memory_hits = self.memory.hits(ctx)
        timings["retrieve"] = (time.perf_counter() - t0) * 1000.0

        # --- re-run the limbic update now that we know the outcome -------
        sentiment = self._sentiment(query)
        signals = self._telemetry(query, sentiment, chosen, trace.memory_hits,
                                  tool_used=tool_name, tool_success=tool_ok)
        drives = self.homeostasis.update(signals, cycle_cost=self._last_cycle_cost)
        trace.drives = drives.as_dict()
        emo_result = self.homeostasis.last_emotion_result
        modulation_block = (
            emo_result.modulation.as_prompt_block() if emo_result else "[EMOTIONAL STATE] neutral"
        )

        # --- narrate ------------------------------------------------------
        facts = {
            "intent": intent,
            "tool_used": tool_name,
            "tool_output": tool_out,
            "action_class": chosen.action_class.value if chosen else None,
            "blocked": verdict2.vetoed_by or None,
        }
        note = ""
        if verdict2.vetoed_by:
            note = (f"An action was blocked by {', '.join(verdict2.vetoed_by)}. Tell the user "
                    "plainly that you did not take it and why, without apologizing excessively.")
        elif verdict2.deadlocked and intent:
            # Only when two ACTIONS tie. With no tool in play (plain conversation) the proposals all score the same, and the note
            # made the model answer everything with "Do you mean ...?" -- "yes" to which was asked again, three times, live.
            note = "Multiple interpretations scored equally. Ask one clarifying question."
        ln = str(getattr(self, "learned_note", "") or "")
        if ln:                                   # what was just learned for this very question (daemon/memory/knowing.py): used once
            note = (note + " " + ln).strip()            # kept for every pass of THIS line (the daemon clears it when the next line arrives): the first pass used it up and the answer said 'I don't have much information about ARM chips' just after learning them
        bn = str(getattr(self, "briefing_note", "") or "")
        if bn:                                   # what the mind holds about the subject, and what it does not (daemon/agenda/briefing.py): for this one line
            note = (note + " " + bn).strip()
            self.briefing_note = ""
        ev = [e[1] for e in (getattr(self, "last_evoked", None) or [])]
        if ev:                                   # what this line evoked, with hubs and rule sentences left out (concepts/hubs.py)
            note = (note + " [This line brings to mind: " + ", ".join(ev) + ".]").strip()
        sn = str(getattr(self, "screen_note", "") or "")
        if sn:                                   # what is on the screen, read by the daemon before the model was asked (daemon/ambient._screen_context): this line only
            note = (note + " " + sn).strip()
            self.screen_note = ""
        tn = str(getattr(self, "tone_note", "") or "")
        if tn:                                   # the humour dial the person set (daemon/voice/personality.py): tone only, for every answer until it is changed
            note = (note + " " + tn).strip()
        rn = str(getattr(self, "repair_note", "") or "")
        if rn:                                   # the person is frustrated (daemon/repair.py): short, no guessing, no questions back
            note = (note + " " + rn).strip()

        gist = None
        if self.gist_first:
            gist = self._decide_gist(candidates, chosen, tool_out, tool_ok, verdict2, drives)
            trace.gist = gist.as_dict()

        t0 = time.perf_counter()
        if isinstance(tool_out, dict) and tool_out.get("verbatim") and tool_out.get("result"):
            # A tool that has already said it in words is not retold. Asked
            # what it could see, ASH ran the screen tool, was handed "You're
            # in VS Code, on brain.py..." and had the model narrate it -- and
            # the model, reading its own earlier episodes, said "I can't
            # capture your screen as I don't have a graphical user interface"
            # in front of the real answer. Nothing a model adds to a
            # deterministic sentence is an improvement.
            text = str(tool_out["result"])
            self.system2.last_narration = {"mode": "verbatim", "calls": 0, "problems": []}
        else:
            text = self.system2.narrate(
                self.name, query, facts, ctx, self.memory.working_block(),
                drives, modulation_block, trace_note=note, context=context,
                gist=gist, embed_fn=(self._embed_text if gist is not None else None),
                user=self.user, about=str(getattr(self, "about_you", "") or ""),
            )
        if gist is not None:
            trace.notes.append(f"narration: {self.system2.last_narration['mode']}"
                               f" ({self.system2.last_narration['calls']} model call(s))")
        timings["narrate"] = (time.perf_counter() - t0) * 1000.0

        if not (text or "").strip():
            # Raw facts are said only where the tool already has words for them ("result", "text", an error); a dict of readings
            # ("sentiment: POSITIVE, confidence: 0.99") is not something to say aloud, and was.
            readable = isinstance(tool_out, dict) and (any(tool_out.get(k) is not None for k in ("result", "output", "text", "value", "answer"))
                                                       or tool_out.get("ok") is False)
            text = (_fmt_tool_output(tool_out) if (readable or isinstance(tool_out, str)) else "") or NO_REPLY_TEXT
            trace.notes.append("narration empty -- fell back to raw facts" if readable else "narration empty -- nothing readable to say")

        # --- commit ---------------------------------------------------------
        if chosen is not None:
            self.system1.stage_reward(
                chosen, tool_success=tool_ok, escalated=bool(trace.escalated_from),
                bundle=bundle, drives=drives, prediction=prediction,
            )
        # Feed the resolved decision back into the board's uncertainty
        # tracker, so influence transfers to whichever member is actually
        # right rather than staying at whatever weights were configured.
        try:
            self.executive.learn_from_outcome(
                verdict2, outcome_good=(tool_ok is not False))
        except Exception:
            logger.exception("Executive outcome feedback failed")

        # Cache the answer even though we thought hard to get it. The reflex
        # cache is about the *result*, not the path -- a deliberated answer to
        # "what time is it" is just as reusable thirty seconds later. Only
        # side-effect-free classes are cached; anything that mutated state or
        # was blocked is deliberately not.
        # A deadlocked turn is still cacheable: the same ambiguous query
        # should get the same clarifying question, not a fresh coin-flip.
        cacheable = (
            chosen is not None
            and not verdict2.vetoed_by
            and chosen.action_class in SAFE_TO_CACHE
            and tool_out is not None        # a tool's result is the same a moment later; small talk's answer depends on what came before
            and tool_ok is not False
            and bool((text or "").strip())
            and not is_failure_text(text)
        )
        if cacheable:
            self.system1.reflex_store(query, text, tool_out)

        self.memory.commit_turn(query, text, self.user, self.name,
                                importance=remembered_importance(importance, prediction.effective_surprise(),
                                                                 getattr(bundle, "novelty", 0.0)),
                                pathway=Pathway.SLOW,
                                grounded=(tool_ok is True))
        self.predictive.commit(latent if latent is not None else bundle.fused_embedding,
                               intent)
        self._adopt_plan(plan, candidates, chosen, tool_ok, tool_out,
                         latent if latent is not None else bundle.fused_embedding)
        self._concept_feedback(activation, bundle, chosen, tool_success=tool_ok,
                               summary=f"{query[:80]} -> {text[:120]}")

        return BrainResponse(
            text=text, trace=trace, tool_output=tool_out, intent=intent,
            tool_used=tool_name, tool_success=tool_ok, pathway=Pathway.SLOW,
        )

    # ==================================================================
    # Deciding what to say
    # ==================================================================
    def _embed_text(self, text: str):
        """Embed text for the meaning check. Goes straight to the encoder:
        perceive() would also log the reply into the novelty history."""
        return self.sensory.text._embed(text)

    def _classifier_intents(self, query: str, k: int = 6):
        """Intents the classifier considers at all for this query, or None if
        there is no classifier to ask."""
        fn = getattr(self.system2, "candidate_fn", None)
        if fn is None:
            return None
        try:
            return {c.get("intent") for c in (fn(query, k) or [])}
        except Exception:
            logger.exception("Classifier candidates unavailable")
            return None

    def _decide_gist(self, candidates, chosen, tool_out, tool_ok, verdict, drives):
        """Commit to what this reply is for, from what actually happened."""
        ranked = sorted((c for c in candidates if c.intent), key=lambda c: -c.confidence)
        attempted = next((c for c in ranked if c.tool_name), None)
        # "Just answer" is one of the options on the board. A tie that includes
        # it is not ambiguity about what the person wants: it is open
        # conversation, and the model should simply reply.
        # Only readings with real support are worth putting to the user as a
        # question; guesses at 0.12 would turn "hello there" into "did you
        # mean search files, or calculate?".
        alternatives = [c.intent for c in ranked if c.confidence >= ASK_MIN_CONFIDENCE]
        deadlocked = bool(verdict.deadlocked)
        if deadlocked and (chosen is None or chosen.intent is None):
            # The board settled on "just answer". Unless two real tool readings
            # are competing with it, that is open conversation, not ambiguity:
            # every "hello" was getting "could you tell me a bit more?".
            deadlocked = len(set(alternatives)) >= 2
        return build_gist(
            chosen=chosen, tool_out=tool_out, tool_ok=tool_ok,
            vetoed_by=verdict.vetoed_by, deadlocked=deadlocked,
            attempted=attempted,
            alternatives=alternatives,
            drives=drives, body=_fmt_tool_output(tool_out), embed_fn=self._embed_text)

    # ==================================================================
    # Following a plan
    # ==================================================================
    @property
    def active_plan(self):
        """The Imagery currently being followed, or None."""
        return self.follower.plan

    def _adopt_plan(self, plan, candidates, chosen, tool_ok, tool_out, latent):
        """Take over a plan after think() has carried out its first step.

        Only if that is what actually happened: if the board chose something
        else, or the tool failed, the plan's picture of the world is already
        wrong and there is nothing to follow.
        """
        if plan is None or len(plan) < 2 or chosen is None:
            return
        if chosen.intent != plan.path[0].intent or tool_ok is not True:
            return
        self.follower.adopt(plan, proposals=candidates, start_latent=latent,
                            completed=1, pending_output=tool_out, pending_ok=True)

    def _observe_step(self, out: Any, ok: bool):
        """Perceive what a step produced and score it against the forward
        model. Returns the Assessment of the step just taken."""
        f = self.follower
        latent, surprise = None, 0.0
        try:
            bundle = self.sensory.perceive(text=_fmt_tool_output(out), image=None, stream="result")
            if bundle.percepts and bundle.fused_embedding is not None:
                _act, latent = self._conceive(bundle, learn=False, stream="result")
        except Exception:
            logger.exception("Could not perceive a plan step's result")
        if latent is not None:
            # effective_surprise, not raw: while the forward model is still
            # cold its errors mean nothing, and the Executive's own gate
            # discounts them the same way.
            surprise = self.predictive.observe(latent, [], stream="result").effective_surprise()
            f.state = latent
        return f.assess(latent, ok, surprise)

    def _apply_assessment(self, a) -> str:
        """Act on an Assessment. Returns the plan's resulting status:
        step | done | replanned | aborted."""
        f = self.follower
        if a.decision == Decision.CONTINUE:
            return "step"
        if a.decision == Decision.DONE:
            f.drop(a.reason)
            return "done"
        if a.decision == Decision.ABORT:
            f.drop(a.reason)
            return "aborted"
        # REPLAN: map a fresh path from where things actually are.
        old = f.plan
        new = None
        if f.state is not None:
            new = self.system2.plan(
                f.proposals, f.state, self.predictive, old.goal,
                goal_intent=old.goal_intent,
                confidence=self._last_ctx[1].confidence if self._last_ctx else 1.0)
        if new is None:
            f.drop(f"{a.reason}; no better path found")
            return "aborted"
        f.adopt(new, f.proposals, start_latent=f.state, completed=0, replans=f.replans + 1)
        return "replanned"

    def _plan_response(self, trace: BrainTrace, status: str, reason: str, text: str,
                       step=None, tool_out=None, ok=None, t0: float = 0.0,
                       steps_done=None, steps_of=None) -> BrainResponse:
        f = self.follower
        trace.plan = {"status": status, "reason": reason,
                      "step": steps_done, "of": steps_of, "replans": f.replans}
        trace.notes.append(f"plan {status}: {reason}")
        trace.timings_ms["total"] = (time.perf_counter() - t0) * 1000.0
        self._finish_cycle(Pathway.FAST, trace)
        return BrainResponse(
            text=text, trace=trace, tool_output=tool_out,
            intent=(step.intent if step else None),
            tool_used=(step.tool_name if step else None),
            tool_success=ok, pathway=Pathway.FAST)

    # Steps a plan may carry out unattended. Anything that changes the world
    # or cannot be undone waits for a person, however good the plan looks.
    AUTONOMOUS_CLASSES = (ActionClass.CONVERSATION, ActionClass.RETRIEVAL, ActionClass.COMPUTE)

    def advance_plan(self) -> Optional[BrainResponse]:
        """Carry out the next step of the active plan, then check the result
        against what the plan imagined. None means there is no plan to follow.

        Each step still goes through the Executive and the Constitution, and
        a step that is physical, irreversible or state-changing is never
        taken unattended -- the plan stops and says so instead.
        """
        f = self.follower
        if not f.active:
            return None
        t0 = time.perf_counter()
        self.cycles += 1
        n = len(f.plan)
        trace = BrainTrace(query=f"<plan step {f.idx + 1}/{n}>")

        # Close out the step think() already took, before taking another.
        if f.pending_output is not None:
            a = self._observe_step(f.pending_output, f.pending_ok)
            f.pending_output = None
            done_before = f.idx
            status = self._apply_assessment(a)
            if status in ("done", "aborted"):
                return self._plan_response(trace, status, a.reason, "", t0=t0,
                                           steps_done=done_before, steps_of=n)
            n = len(f.plan)
        step = f.current()
        if step is None:
            f.drop("plan exhausted")
            return self._plan_response(trace, "done", "plan exhausted", "", t0=t0,
                                       steps_done=n, steps_of=n)

        if step.action_class not in self.AUTONOMOUS_CLASSES or not step.reversible:
            reason = f"'{step.intent}' needs your go-ahead"
            done_before = f.idx
            f.drop(reason)
            return self._plan_response(
                trace, "aborted", reason,
                f"I've paused the plan before {_words(step.intent)} -- it needs your go-ahead.",
                step=step, t0=t0, steps_done=done_before, steps_of=n)

        proposal = ActionProposal(
            intent=step.intent, tool_name=step.tool_name, args=step.args, origin="system2",
            action_class=step.action_class, confidence=step.expected_success,
            expected_success=step.expected_success, reversible=step.reversible,
            rationale=f"plan step {f.idx + 1}/{n}")
        bundle, prediction = self._last_ctx if self._last_ctx else (PerceptBundle(), Prediction())
        verdict = self.executive.arbitrate([proposal], bundle, self.homeostasis.drives, prediction)
        if verdict.chosen is None:
            who = ", ".join(verdict.vetoed_by) or "the board"
            said_who = "the safety check" if not verdict.vetoed_by or any("safety" in str(v) for v in verdict.vetoed_by) \
                else ", ".join(_words(str(v)) for v in verdict.vetoed_by)
            done_before = f.idx
            f.drop(f"'{step.intent}' blocked by {who}")
            return self._plan_response(
                trace, "aborted", f"blocked by {who}",
                f"I stopped the plan: {_words(step.intent)} was blocked by {said_who}.",
                step=step, t0=t0, steps_done=done_before, steps_of=n)

        tool_out = self.system1.execute(proposal)
        ok = bool(tool_out.get("ok"))
        self.predictive.record_outcome(step.intent, ok)
        # State before this step: what we last observed (or where we began).
        before = f.state if f.state is not None else f.start_latent
        self.predictive.commit(before, step.intent, stream="result")
        f.idx += 1
        taken = f.idx
        trace.tool_output = tool_out

        a = self._observe_step(tool_out, ok)
        status = self._apply_assessment(a)
        body = _fmt_tool_output(tool_out)
        text = body if ok else (body or "That step didn't work.")
        if status == "aborted" and not ok:
            text = f"{text} I stopped the plan there."
        if text.strip():
            self.memory.push("ash", text, salience=0.3)
        return self._plan_response(trace, status, a.reason, text, step=step,
                                   tool_out=tool_out, ok=ok, t0=t0,
                                   steps_done=taken, steps_of=n)

    def run_plan(self, max_steps: int = 8) -> List[BrainResponse]:
        """Follow the active plan to its end (or until it stops itself)."""
        out: List[BrainResponse] = []
        for _ in range(max(1, int(max_steps))):
            r = self.advance_plan()
            if r is None:
                break
            out.append(r)
            if not self.follower.active:
                break
        return out

    # ==================================================================
    # Helpers
    # ==================================================================
    _SENTIMENT_VALUE = {"positive": 1.0, "negative": -1.0, "neutral": 0.0}

    def _feel(self, activation, sentiment: Dict[str, Any]):
        """The user's mood as they said this goes to the concepts it lit (the three strongest): their valence."""
        try:
            v = self._SENTIMENT_VALUE.get(str((sentiment or {}).get("sentiment", "")).lower())
            if v is None:
                self._note_mood(None)
                return
            conf = float((sentiment or {}).get("confidence", 0.0) or 0.0)
            self._note_mood(round(v * conf, 3))      # the episode this turn becomes remembers how the person sounded
            for cid, _a in activation.top(3):
                c = self.concepts.net.concepts.get(cid)
                if c is not None and not c.frozen:
                    c.feel(v, weight=conf)
        except Exception:
            logger.debug("valence not updated", exc_info=True)

    def _note_mood(self, value) -> None:
        try:
            self.memory.router.user_mood = value
        except Exception:
            pass

    def topic_valence(self) -> float:
        """How the user has felt about what they are talking about now: the mean valence of the concepts the conversation holds
        (src: `_topic`), weighted by how present each is. 0 when there is no history to go on."""
        try:
            tot = wsum = 0.0
            for cid, w in (getattr(self, "_topic", None) or {}).items():
                c = self.concepts.net.concepts.get(cid)
                if c is not None and c.valence_n >= 3:
                    tot += w * c.valence
                    wsum += w
            return round(tot / wsum, 3) if wsum else 0.0
        except Exception:
            return 0.0

    def _sentiment(self, query: str) -> Dict[str, Any]:
        """The sentiment model's reading of what the user just said. The last
        one is kept (with when) so the daemon can follow the user's mood from
        the queries it already analyses, instead of guessing it again."""
        if self.sentiment_fn is None:
            return {"sentiment": "unknown", "confidence": 0.0}
        # A turn reads the same words at its start and again when it settles the reward: the model (DistilBERT) ran twice on one
        # sentence per slow turn. The last reading is reused for the same words within a minute.
        last = getattr(self, "_sent_last", None)
        if last is not None and last[0] == query and time.time() - last[1] < 60.0:
            self.last_sentiment = {**last[2], "t": time.time()}
            return last[2]
        try:
            r = self.sentiment_fn(query) or {"sentiment": "unknown", "confidence": 0.0}
        except Exception:
            logger.exception("sentiment_fn failed")
            return {"sentiment": "unknown", "confidence": 0.0}
        self.last_sentiment = {**r, "t": time.time()}
        self._sent_last = (query, time.time(), r)
        return r

    def _telemetry(self, query, sentiment, proposal: Optional[ActionProposal],
                   memory_hits: int, tool_used=None, tool_success=None):
        from tools.emo import TelemetrySignals
        return TelemetrySignals(
            query_text=query,
            sentiment_label=sentiment.get("sentiment"),
            sentiment_score=sentiment.get("confidence", 0.0) or 0.0,
            intent=proposal.intent if proposal else None,
            intent_score=proposal.confidence if proposal else 0.0,
            tool_used=tool_used,
            tool_success=tool_success,
            memory_hits=memory_hits,
        )

    # ==================================================================
    # Volunteering -- saying something nobody asked for
    # ==================================================================
    def volunteer(self, situation: str, context: str = "") -> BrainResponse:
        """A remark ASH decided to make, as opposed to an answer to someone.

        The ambient loop used to do this by calling think() with an
        instruction written as though the user had said it -- "[FREE MOMENT
        -- the user did not ask you anything. Fact: ...]". think() cannot tell
        the difference, so for every unprompted remark ASH:

          * stored that instruction in episodic memory as "<user>: [FREE
            MOMENT -- ...", a thing you never said, which the narrator then
            read back to you as your own history;
          * pushed it into working memory as your last turn, so the next real
            question was answered against it -- a bare "mm-hmm" after a
            remark got a recital of every window you had switched between;
          * ran it through intent classification, where a sentence about
            memory at 94% is one keyword away from running a tool;
          * cached it as a reflex, trained the concept graph on it, and
            scored your next message as your *reaction* to it.

        None of that is right for something ASH said on its own initiative.
        This goes straight to the narrator with the situation described as a
        situation, retrieves nothing, routes nothing, learns nothing from it,
        and commits one thing to memory: what ASH said, as ASH.
        """
        trace = BrainTrace(query=situation)
        drives = self.homeostasis.drives
        emo = self.homeostasis.last_emotion_result
        modulation_block = (
            emo.modulation.as_prompt_block() if emo else "[EMOTIONAL STATE] neutral"
        )
        t0 = time.perf_counter()
        text = self.system2.narrate(
            self.name, situation, {}, {}, "", drives, modulation_block,
            context=context, user=self.user,
            query_label="Situation (nobody has asked you anything)")
        text = (text or "").strip()
        trace.timings_ms["total"] = (time.perf_counter() - t0) * 1000.0
        trace.pathway = Pathway.SLOW

        if text and not is_failure_text(text):
            self.memory.push("ash", text, salience=0.3)
            self.memory.commit_utterance(text, source="ash", importance=0.3,
                                         actor=self.name)
        return BrainResponse(text=text, trace=trace, pathway=Pathway.SLOW)

    def _finish_cycle(self, pathway: Pathway, trace: BrainTrace):
        self._last_cycle_cost = CYCLE_COST.get(pathway, 0.5)
        self.pathway_counts[pathway.value] = self.pathway_counts.get(pathway.value, 0) + 1
        trace.pathway = pathway
        self.last_trace = trace
        self.trace_history.append(trace)
        if pathway != Pathway.OBSERVE:
            self.answer_history.append(trace)       # kept apart: observations would push these out
        self.sensory.save_requests()        # small (<=64 vectors), and losing it costs a slow restart
        self._unsaved_cycles = getattr(self, "_unsaved_cycles", 0) + 1
        now = time.monotonic()
        # Every 20 cycles AND at most once a minute: an always-on ASH runs hundreds of ambient cycles an hour, and each save
        # rewrites the whole forward model. A clean stop saves again (ambient._save_learning), so nothing is lost by waiting.
        if self._unsaved_cycles >= 20 and now - getattr(self, "_last_persist", 0.0) >= self.PERSIST_MIN_GAP_S:
            self._unsaved_cycles = 0
            self._last_persist = now
            self.system1.save()
            self.predictive.save()

    # ==================================================================
    # Ambient perception -- the OBSERVE pathway
    # ==================================================================
    def observe(self, text: str = "", image: Any = None,
                source: str = "ambient", salience: float = 0.3) -> BrainTrace:
        """Perceive without responding.

        This is the pathway an always-on ASH spends ~99% of its cycles in. It
        runs the sensory extractors and the predictive model -- so novelty and
        surprise stay calibrated against the *real* stream of the day rather
        than only against the handful of moments someone spoke -- updates the
        limbic state, and drops the observation into working memory.

        It deliberately does NOT: arbitrate, execute a tool, retrieve from the
        memory stores, call the LLM, or write an episode. Persistence of
        ambient events is the journal's job, and consolidation into episodic
        memory happens during sleep. Writing an episode per observation would
        bury the store in noise inside a day.

        Cost is one embedding plus a matrix multiply: sub-millisecond, which
        is what makes running it on every window switch viable.
        """
        t0 = time.perf_counter()
        trace = BrainTrace(query=text or f"<{source}>")
        trace.pathway = Pathway.OBSERVE
        self.cycles += 1

        bundle = self.sensory.perceive(text=text, image=image, stream="ambient")
        if not bundle.percepts:
            trace.notes.append("nothing perceptible")
            return trace
        # Sensor-declared salience is evidence about the world; the extractor's
        # is evidence about the signal. Take the stronger claim.
        bundle.salience = max(bundle.salience, salience)
        self.vla.note_perception(bundle)
        trace.percepts = bundle.as_dict()

        activation, latent = self._conceive(bundle, telemetry=observed_is_telemetry(text, source), stream="ambient")
        if activation is not None:
            trace.concepts = self.concepts.net.explain(activation)

        prediction = self.predictive.observe(latent, [], stream="ambient")
        trace.prediction = prediction.as_dict()

        # Limbic update on a cheap cycle. Ambient observation costs almost
        # nothing, so it accrues almost no fatigue -- but novelty and surprise
        # still move curiosity, which is how a long quiet stretch makes ASH
        # more inclined to speak up when something finally happens.
        signals = self._telemetry(text, {"sentiment": "unknown", "confidence": 0.0},
                                  None, memory_hits=0)
        drives = self.homeostasis.update(signals, cycle_cost=0.03)
        trace.drives = drives.as_dict()

        # Working memory is the prompt's "recent conversation". A machine or sensor reading is not part of a conversation: with the
        # camera on, "camera: motion in camera view (delta 0.031)" arrived every few seconds and filled it, and the model talked about
        # the camera's twitching in answer to anything. What a person said within earshot still goes in.
        if not is_telemetry(text, source):
            self.memory.push(source, text or f"<{source} percept>", salience=bundle.salience)
        self.predictive.commit(latent, None, stream="ambient")

        trace.timings_ms["total"] = (time.perf_counter() - t0) * 1000.0
        self._finish_cycle(Pathway.OBSERVE, trace)
        return trace

    def note_misroute(self, intent: Optional[str]) -> None:
        """The user said the last reply was for the wrong thing. That reading
        failed, as surely as a tool that errored: the outcome model counts it
        and the concept graph is punished for what led to it."""
        if not intent or intent == "conversation":
            return
        try:
            self.predictive.record_outcome(intent, False)
        except Exception:
            logger.exception("Recording a misroute failed")
        if self.concepts is not None:
            try:
                self.concepts.reward(-0.8)
            except Exception:
                logger.exception("Punishing a misroute failed")

    def _concept_feedback(self, activation, bundle, proposal, tool_success=None,
                          summary: str = ""):
        """Close the loop: reward the graph, index the episode, feed the guard.

        The reward is the critic's TD error, which is the same third factor
        the brain's own learning uses -- so the concept graph and the reflex
        critic are consolidating against one signal rather than two
        disagreeing ones.
        """
        if activation is None or self.concepts is None:
            return
        try:
            r = 0.0
            if tool_success is True:
                r += 0.8
            elif tool_success is False:
                r -= 0.8
            if proposal is not None:
                r += 0.4 * float(np.clip(proposal.value, -1.0, 1.0))
            self.concepts.reward(r)
            if proposal is not None and tool_success is not None:
                self.concepts.route(activation, proposal.intent, bool(tool_success))

            if summary:
                self.concepts.index.index(f"ep{self.cycles}", summary, activation)
                # One-shot episodic write. Separate from perception on
                # purpose: not every percept deserves an episode, and the
                # acetylcholine encoding gain decides how strongly this one
                # is laid down.
                self.concepts.encode_episode(
                    bundle.fused_embedding, text=summary, act=activation,
                    intent=(proposal.intent if proposal else None), reward=r)

            if proposal is not None and bundle.fused_embedding is not None:
                self.concepts.evaluator.observe(
                    bundle.fused_embedding, proposal.intent,
                    proposal.confidence, tool_success)
        except Exception:
            logger.exception("Concept feedback failed")

    # ==================================================================
    # Introspection
    # ==================================================================
    def status(self) -> Dict[str, Any]:
        total = max(1, sum(self.pathway_counts.values()))
        return {
            "cycles": self.cycles,
            "pathways": self.pathway_counts,
            "pathway_share": {k: round(v / total, 3) for k, v in self.pathway_counts.items()},
            "drives": self.homeostasis.drives.as_dict(),
            "fatigue": round(self.homeostasis.drives.fatigue, 3),
            "critic_weights": self.system1.critic.explain(),
            "critic_updates": self.system1.critic.updates,
            "forward_model_steps": self.predictive.forward.steps,
            "mean_prediction_error": round(self.predictive._err_mean, 4),
            "board": self.executive.board_summary(),
            "working_memory": len(self.memory.wm),
            "concepts": self.concepts.status() if self.concepts else None,
        }

    def nap(self, min_gap_s: float = 0.0) -> Dict[str, Any]:
        """A light consolidation: replay what has been learned since the last one, write it down, prune nothing. Cheap enough to
        run in any ten quiet minutes and on every clean stop; a full `sleep` is still the night."""
        now = time.time()
        last = max(getattr(self, "_last_nap", 0.0), getattr(self, "_last_consolidation", 0.0))
        if min_gap_s > 0 and last and now - last < min_gap_s:
            return {"skipped": "napped recently", "replay": None}
        from .consolidation import consolidate
        self._last_nap = now
        return consolidate(self, light=True)

    def sleep(self, seconds_idle: float = 1800.0, min_gap_s: float = 0.0) -> Dict[str, Any]:
        """Consolidation pass. Called by the maintenance scheduler and the
        ambient sleep phase. With `min_gap_s`, a pass is skipped if one ran
        that recently -- the two schedulers and every quiet spell would
        otherwise each run a whole night, pruning ~10% of the connections
        each time."""
        now = time.time()
        last = getattr(self, "_last_consolidation", 0.0)
        if min_gap_s > 0 and last and now - last < min_gap_s:
            return {"skipped": f"already consolidated {int((now - last) / 60)} min ago", "replay": None}
        from .consolidation import consolidate
        self._last_consolidation = now
        return consolidate(self, seconds_idle=seconds_idle)
