"""
src/daemon/nlu/routing.py

M6 of documentation/design-2026-12-01-mind-as-the-driver.md: routing by what the line IS, decided by EVIDENCE, not by taste. The replay corpus (state/corpus.jsonl) records for every real line the Reading's act and how it
was answered. Two things follow from the numbers and nothing else:

    rule_acts(rows)    the acts the rules answer reliably (20 lines or more, 90% by a rule): the Reading may be trusted to keep them away from the model
    model_acts(rows)   the acts that mostly go to the model (10 lines or more, 60% or more): for those the model is ALWAYS given the mind's briefing -- what is held, what is not -- even for a plain question

so an act earns the front when the numbers say so, and loses nothing when they do not. (bindings.py: the concept route competes with the habit path; it does not replace it -- here the evidence says where it is worth more.)
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List


def _by_act(rows: Iterable[Dict[str, Any]]) -> Dict[str, List[int]]:
    out: Dict[str, List[int]] = {}
    for r in rows:
        a, v = str(r.get("act") or ""), r.get("via")
        if a and v in ("rule", "model"):
            n = int(r.get("n", 1) or 1)
            out.setdefault(a, [0, 0])[0 if v == "rule" else 1] += n
    return out


def rule_acts(rows: Iterable[Dict[str, Any]], min_lines: int = 20, min_pct: float = 90.0) -> List[str]:
    return sorted(a for a, (r, m) in _by_act(rows).items() if r + m >= min_lines and 100.0 * r / (r + m) >= min_pct)


def model_acts(rows: Iterable[Dict[str, Any]], min_lines: int = 10, min_pct: float = 60.0) -> List[str]:
    return sorted(a for a, (r, m) in _by_act(rows).items() if r + m >= min_lines and 100.0 * m / (r + m) >= min_pct)
