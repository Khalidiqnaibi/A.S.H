"""
tests/replay_day.py -- a day's real transcript replayed through the runtime, with fake executors and a fake model, so a dissection becomes a regression test.

    python tests/replay_day.py logs/ashd.log --day 2026-12-08 --from 19:00 --to 21:33            a table: heard -> what ASH says now, and which handler took it
    python tests/replay_day.py logs/ashd.log --day 2026-12-08 --expect tests/replay/0812.json     and checks it: [{"heard": "...", "says": "...", "not": "..."}]

Reads the "Mic transcript (...): '...'" lines (what ASH really heard, mishearings included) and the console lines ("Console: '...'") in the window. Nothing on
this machine is touched: the runtime is the test rig (tst_modellast.rig), whose executors are fakes and whose model answers "MODEL". The live log is only read.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
import tempfile
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

_LINE = re.compile(r"^(?P<day>\d{4}-\d{2}-\d{2}) (?P<hm>\d{2}:\d{2}):\d{2}[,.]\d+ .*?(?:Mic transcript \([^)]*\)|Console(?: line)?): (?P<q>'.*'|\".*\")\s*$")


def heard_lines(path: str, day: Optional[str] = None, start: str = "00:00", end: str = "23:59") -> List[Tuple[str, str]]:
    """[(hh:mm, text)] of what was heard in the window, in order."""
    out = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            m = _LINE.match(raw.rstrip("\n"))
            if not m or (day and m.group("day") != day) or not (start <= m.group("hm") <= end):
                continue
            try:
                text = ast.literal_eval(m.group("q"))
            except Exception:
                continue
            if str(text).strip():
                out.append((m.group("hm"), str(text).strip()))
    return out


def replay(lines: List[Tuple[str, str]], rig=None) -> List[Dict[str, str]]:
    """Each line said to a fresh runtime in order: [{"at", "heard", "says", "handler", "model"}]."""
    if rig is None:
        import tst_modellast as tm
        rig = tm.rig
    rt = rig()
    rows = []
    for at, text in lines:
        try:
            used, said = rt.say(text)
        except Exception as e:                     # a crash is a finding, not the end of the replay
            used, said = False, [f"<crash: {type(e).__name__}: {e}>"]
        r = getattr(rt, "_route_now", None) or {}
        rows.append({"at": at, "heard": text, "says": " | ".join(str(s) for s in said) if said else "(nothing)",
                     "handler": "model" if used else (r.get("handler", "") if r.get("text") == text else ""), "model": "yes" if used else ""})
    try:
        rt.stop()
    except Exception:
        pass
    return rows


def check(rows: List[Dict[str, str]], expect: List[Dict[str, str]]) -> List[str]:
    """What the expectations say that the replay does not do: one line each."""
    bad = []
    for e in expect:
        hits = [r for r in rows if r["heard"].strip().lower() == str(e.get("heard", "")).strip().lower()]
        if not hits:
            bad.append(f"never heard: {e.get('heard')!r}")
            continue
        for r in hits:
            if e.get("says") and str(e["says"]).lower() not in r["says"].lower():
                bad.append(f"{r['heard']!r}: expected {e['says']!r}, said {r['says'][:120]!r}")
            if e.get("not") and str(e["not"]).lower() in r["says"].lower():
                bad.append(f"{r['heard']!r}: must not say {e['not']!r}, said {r['says'][:120]!r}")
    return bad


def table(rows: List[Dict[str, str]]) -> str:
    out = ["| at | heard | ASH says now | handler |", "|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['at']} | {r['heard'][:60]} | {r['says'][:100]} | {r['handler'] or ('model' if r['model'] else '')} |")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--day")
    ap.add_argument("--from", dest="start", default="00:00")
    ap.add_argument("--to", dest="end", default="23:59")
    ap.add_argument("--expect")
    ap.add_argument("--limit", type=int, default=400)
    a = ap.parse_args(argv)
    lines = heard_lines(a.log, a.day, a.start, a.end)[: a.limit]
    rows = replay(lines)
    print(table(rows))
    if a.expect:
        with open(a.expect, encoding="utf-8") as f:
            bad = check(rows, json.load(f))
        print("\n" + ("\n".join("FAIL " + b for b in bad) if bad else "ALL PASS"))
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
