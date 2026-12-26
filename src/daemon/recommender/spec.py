"""
src/daemon/recommender/spec.py

A kind of recommendation, as data. `validate()` is how a new kind is checked before the engine will run it, the way a block is checked before the planner may use it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

ITEM_FIELDS = ("title", "why", "evidence", "effort", "risk")      # what the model fills for every candidate; `evidence` is a list of evidence ids it was given


@dataclass(frozen=True)
class Kind:
    name: str
    noun: str                                   # "feature", "step": how a result is introduced
    aim: str                                    # one sentence to the model: what is being recommended and what a good one is
    goal_required: bool = False                 # the person must say what they are after (steps); additions can start from what ASH already holds
    goal_question: str = "What is the goal?"    # asked, once, when a goal is required and was not given
    shown: int = 3                              # at most this many are said
    needs_web: bool = False                     # a kind that CAN use the web must still work without it: it only adds sources when a connection exists
    unsourced_ok: bool = False                  # a model guess may be shown, marked as a guess, when the evidence supports nothing


def validate(k: Kind) -> List[str]:
    errs: List[str] = []
    if not k.name or not k.name.isidentifier():
        errs.append("name must be a plain identifier")
    if not k.noun or not k.aim:
        errs.append("noun and aim are required")
    if not 1 <= k.shown <= 5:
        errs.append("shown must be between 1 and 5")
    if k.goal_required and not k.goal_question.strip():
        errs.append("a kind that needs a goal needs a question to ask for it")
    return errs


def registry(kinds: Tuple[Kind, ...]) -> Dict[str, Kind]:
    out: Dict[str, Kind] = {}
    for k in kinds:
        bad = validate(k)
        if bad:
            raise ValueError(f"recommender kind {k.name!r}: " + "; ".join(bad))
        out[k.name] = k
    return out
