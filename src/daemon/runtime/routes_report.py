"""
src/daemon/runtime/routes_report.py

Reads state/routes.jsonl (written by routes.DecisionLog) and says how good the classifier's choices were, and what route_accept should be.

    python -m src.daemon.runtime.routes_report state/routes.jsonl

Each line the classifier looked at has: what every seeded route scored (and "none", the ordinary-line floor), what was picked, which picked routes declined,
and which route in fact took the line. From that:

  * "by route": how often a route was picked and took the line (so the pick was right), how often it was picked and declined (wrong, or its own rules
    said no), and how often a rule took a line for it that the classifier had not picked (a miss).
  * "by threshold": for each accept value, of the lines where the best route scored at least that, how many that route then took (precision), and of the lines
    a seeded route took, how many the classifier would have caught (recall). Raise accept until precision is where you want it; lower it while recall is cheap.
  * "latest wrong picks" and "latest misses": the lines to read. Each one is already kept by the teach loop, so the next score for it is better.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List

THRESHOLDS = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85)


def load(lines: Iterable[str]) -> List[Dict[str, Any]]:
    entries = []
    for line in lines:
        line = line.strip()
        if line:
            try:
                entries.append(json.loads(line))
            except ValueError:
                continue
    return entries


def _best(entry: Dict[str, Any]):
    """The best seeded route and its score, when it beat the ordinary-line floor; (None, 0) otherwise."""
    scores = entry.get("scores") or {}
    floor = scores.get("none", 0.0)
    routes = [(v, k) for k, v in scores.items() if k != "none"]
    if not routes:
        return None, 0.0
    score, name = max(routes)
    return (name, score) if score > floor else (None, 0.0)


def summarize(entries: List[Dict[str, Any]], seeded: Iterable[str], examples: int = 8) -> Dict[str, Any]:
    seeded = set(seeded)
    scored = [e for e in entries if e.get("scores") and e.get("via") != "split"]
    by_route: Dict[str, Counter] = defaultdict(Counter)
    for e in scored:
        for name in e.get("picked", []):
            by_route[name]["picked"] += 1
        for name in e.get("declined", []):
            by_route[name]["declined"] += 1
        taker = e.get("taker", "")
        if taker in seeded:
            by_route[taker]["took"] += 1
            if taker not in e.get("picked", []):
                by_route[taker]["missed"] += 1
    table = []
    for accept in THRESHOLDS:
        tp = fp = fn = 0
        for e in scored:
            name, score = _best(e)
            predicted = name if name and score >= accept else None
            taker = e.get("taker", "")
            if predicted and taker == predicted:
                tp += 1
            elif predicted:
                fp += 1
            if taker in seeded and predicted != taker:
                fn += 1
        table.append({"accept": accept, "precision": round(tp / (tp + fp), 3) if tp + fp else None, "recall": round(tp / (tp + fn), 3) if tp + fn else None,
                      "picked": tp + fp})
    wrong = [{"text": e["text"], "picked": e.get("picked"), "taker": e.get("taker") or "(the model)"} for e in scored if e.get("declined")]
    missed = [{"text": e["text"], "taker": e["taker"], "best": _best(e)} for e in scored if e.get("taker") in seeded and e["taker"] not in e.get("picked", [])]
    return {"lines": len(entries), "classified": len(scored), "split": sum(1 for e in entries if e.get("via") == "split"),
            "by_route": {k: dict(v) for k, v in by_route.items()}, "by_threshold": table, "wrong": wrong[-examples:], "missed": missed[-examples:],
            "to_the_model": sum(1 for e in scored if not e.get("taker"))}


def render(summary: Dict[str, Any]) -> str:
    out = [f"{summary['lines']} lines logged: {summary['classified']} classified, {summary['split']} split into parts, {summary['to_the_model']} reached no route"]
    out.append("\nby route:            picked  took  declined  missed")
    for name, c in sorted(summary["by_route"].items(), key=lambda kv: -kv[1].get("picked", 0)):
        out.append(f"  {name:<20} {c.get('picked', 0):>5} {c.get('took', 0):>5} {c.get('declined', 0):>8} {c.get('missed', 0):>7}")
    if not summary["by_route"]:
        out.append("  (nothing yet)")
    out.append("\nby threshold:   accept  precision  recall  lines it would pick")
    for row in summary["by_threshold"]:
        p = "   -  " if row["precision"] is None else f"{row['precision']:.2f}"
        r = "  -  " if row["recall"] is None else f"{row['recall']:.2f}"
        out.append(f"                  {row['accept']:.2f}     {p:>6}   {r:>5}   {row['picked']}")
    out.append("\nlatest wrong picks (a route was picked and declined):")
    for item in summary["wrong"] or []:
        out.append(f"  {item['text']!r}: picked {item['picked']}, taken by {item['taker']}")
    if not summary["wrong"]:
        out.append("  (none)")
    out.append("\nlatest misses (a rule took it for a seeded route the classifier had not picked):")
    for item in summary["missed"] or []:
        out.append(f"  {item['text']!r}: {item['taker']}  (best score {item['best'][1]:.2f} for {item['best'][0]})")
    if not summary["missed"]:
        out.append("  (none)")
    return "\n".join(out)


def main(argv: List[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    from .routes import SEEDS
    with open(argv[1], encoding="utf-8") as handle:
        print(render(summarize(load(handle), SEEDS)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
