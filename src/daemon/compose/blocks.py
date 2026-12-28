"""
src/daemon/compose/blocks.py

One interface for everything ASH can do that a task might be built from.

    source   something that can be WATCHED: poll() is asked every tick and returns events -- {"kind", "what", "value"?, "t"?, "data"?}. A numeric source emits kind "value" with a value.
    step     something that can be DONE or SAID: call() returns {"text", "ok"}. effect says what it does: "read" (only looks), "say" (speaks to or messages the person), "act" (changes something).

A block describes itself in words (`does`, `examples`, `phrase`) so a request can be matched to it by meaning, and in types (`params`, `emits`) so a plan that uses it can be checked before it runs.
A plan can only be made of blocks that are registered here: nothing the planner writes is ever run unless it names one.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger("ash.daemon.compose.blocks")

TEMPLATE_VARS = ("what", "value", "time", "kind", "last", "rule")        # what a step's text may refer to: {what} happened at {time}


@dataclass(frozen=True)
class Param:
    name: str
    type: str = "text"           # text | number | choice
    required: bool = True
    help: str = ""
    choices: Tuple[str, ...] = ()
    default: Any = None


@dataclass
class Block:
    name: str
    kind: str                                  # "source" | "step"
    does: str                                  # what it is, in a sentence: matched against the request by meaning
    examples: Tuple[str, ...] = ()
    params: Tuple[Param, ...] = ()
    emits: Tuple[str, ...] = ()                # source: the event kinds it can emit
    effect: str = "read"                       # read | say | act
    sensor: str = ""                           # the ledger's name for the sensor it uses ("camera", "microphone"), when it uses one
    phrase: str = ""                           # how a plan names it. Source: the clause after "when". Step: what ASH will do, with {param} placeholders.
    needs: Optional[Callable[[Any], Optional[str]]] = None
    poll: Optional[Callable[..., List[Dict[str, Any]]]] = None
    call: Optional[Callable[..., Dict[str, Any]]] = None
    close: Optional[Callable[..., None]] = None
    check: Optional[Callable[[Any, Dict[str, Any]], Optional[str]]] = None     # why these parameter values can't be used, or None
    listing: Optional[Callable[[Any], str]] = None                             # what the planner must know that only the runtime does

    requires: Optional[Callable[[Any, Dict[str, Any]], Optional[str]]] = None      # before a step: why it isn't possible now, or None
    verify: Optional[Callable[[Any, Dict[str, Any], Dict[str, Any]], Optional[str]]] = None    # after it: why the expected result isn't there, or None

    def unavailable(self, rt: Any) -> Optional[str]:
        return self.needs(rt) if self.needs else None

    def check_params(self, params: Dict[str, Any], named: Sequence[str] = ()) -> Tuple[Dict[str, Any], List[str]]:
        out: Dict[str, Any] = {}
        errs: List[str] = []
        known = {p.name: p for p in self.params}
        for k in params:
            if k not in known:
                errs.append(f"{self.name}: unknown parameter {k!r}")
        for p in self.params:
            v = params.get(p.name, p.default)
            if v is None or v == "":
                if p.required:
                    errs.append(f"{self.name}: missing parameter {p.name!r}")
                continue
            if p.type == "number":
                try:
                    v = float(v)
                except (TypeError, ValueError):
                    errs.append(f"{self.name}: {p.name} must be a number")
                    continue
            elif p.type == "choice":
                v = str(v).strip().lower()
                if v not in p.choices:
                    errs.append(f"{self.name}: {p.name} must be one of {', '.join(p.choices)}")
                    continue
            else:
                v = str(v).strip()
                if len(v) > 300:
                    errs.append(f"{self.name}: {p.name} is too long")
                    continue
                for tok in re.findall(r"\{(\w*)\}", v):
                    if tok not in TEMPLATE_VARS and tok not in named:
                        errs.append(f"{self.name}: unknown placeholder {{{tok}}} (allowed: {', '.join(TEMPLATE_VARS)})")
            out[p.name] = v
        return out, errs

    def describe(self) -> str:
        ps = ", ".join(f"{p.name}:{p.type}{'' if p.required else '?'}" + (f"[{'|'.join(p.choices)}]" if p.choices else "") for p in self.params) or "none"
        emits = f"; emits {'/'.join(self.emits)}" if self.emits else ""
        ex = f" e.g. {self.examples[0]}" if self.examples else ""
        return f"- {self.name} ({self.kind}, {self.effect}): {self.does} params: {ps}{emits}.{ex}"


class Registry:
    def __init__(self) -> None:
        self._b: Dict[str, Block] = {}
        self._vec: Optional[np.ndarray] = None
        self._vec_names: List[str] = []

    def add(self, b: Block) -> None:
        self._b[b.name] = b
        self._vec = None

    def get(self, name: Any) -> Optional[Block]:
        return self._b.get(str(name))

    def all(self) -> List[Block]:
        return list(self._b.values())

    def catalog(self, blocks: Optional[Sequence[Block]] = None) -> str:
        return "\n".join(b.describe() for b in (blocks if blocks is not None else self.all()))

    def retrieve(self, embed: Optional[Callable], text: str, k: int = 12, core: Sequence[str] = ("say", "notify_phone", "ledger_report")) -> List[Block]:
        """The blocks that fit this request by meaning (plus the ones nearly every plan ends with); all of them when there are few or no encoder."""
        blocks = self.all()
        if embed is None or len(blocks) <= k:
            return blocks
        try:
            names = [b.name for b in blocks]
            if self._vec is None or self._vec_names != names:
                docs = [b.does + " " + " ".join(b.examples) for b in blocks]
                v = np.asarray(embed(docs), dtype=np.float32)
                self._vec = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
                self._vec_names = names
            q = np.asarray(embed([text]), dtype=np.float32)
            q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)
            order = np.argsort(-(self._vec @ q[0]))
            chosen = [blocks[i] for i in order[:k]]
        except Exception:
            logger.debug("block retrieval failed", exc_info=True)
            return blocks
        have = {b.name for b in chosen}
        for c in core:
            b = self.get(c)
            if b is not None and c not in have:
                chosen.append(b)
        return chosen


_DEFAULT: Optional[Registry] = None


def default() -> Registry:
    global _DEFAULT
    if _DEFAULT is None:
        from . import builtin
        _DEFAULT = Registry()
        builtin.register(_DEFAULT)
    return _DEFAULT


class Ctx:
    """What a block reaches for: the runtime, the ledger, the machine probe. Tests hand in their own."""

    def __init__(self, rt: Any, obs: Any, probe: Any = None, start: float = 0.0):
        self.rt, self.obs, self.start = rt, obs, start
        self._facts: Any = None
        if probe is None:
            from .builtin import probe_of
            probe = probe_of(rt)
        self.probe = probe

    def facts(self):
        """The one fact list of this run (companion/reasoner.py): sensors fill it, the person's rules read it, step results are added to it."""
        if self._facts is None:
            make = getattr(self.rt, "_reasoner", None)
            if callable(make):
                self._facts = make()
            else:
                from ..companion.reasoner import Reasoner
                self._facts = Reasoner(clock=self.clock)
        return self._facts

    def clock(self) -> float:
        return self.rt.clock()

    def say(self, text: str) -> bool:
        try:
            self.rt.response_sink(text, {"addressed": False, "source": "compose", "attention": None, "pathway": "wonder", "outcome": "compose"})
            return True
        except Exception:
            logger.exception("say failed")
            return False

    def phone(self, text: str) -> bool:
        ph = getattr(self.rt, "phone", None)
        try:
            return bool(ph is not None and ph.can_alert() and ph.notify(text, alert=True))
        except Exception:
            logger.debug("phone failed", exc_info=True)
            return False

    def _pipe(self):
        return self.rt._pipeline_ctx()

    def route(self, name: str, text: str) -> str:
        try:
            return str(self._pipe().route(name, text) or "")
        except Exception:
            logger.debug("route failed", exc_info=True)
            return ""

    def act(self, text: str) -> str:
        try:
            return str(self._pipe().act(text) or "")
        except Exception:                                   # including a Pause: nobody is there to answer a question
            logger.debug("act failed", exc_info=True)
            return ""

    def ask(self, text: str) -> str:
        try:
            return str(self._pipe().ask(text) or "")
        except Exception:
            logger.debug("ask failed", exc_info=True)
            return ""
