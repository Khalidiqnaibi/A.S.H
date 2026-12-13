"""tools/tem_replay.py -- step 47 of documentation/design-2026-12-08-hippocampus-tem.md: replay what ASH really saw through the
where-engine and report how well each family predicts, before any of it is allowed to speak.

Reads (never writes) a copy of ASH's state: the journal's window switches, the user's lines, and the people it was told about.
Everything the engine learns goes to a temporary folder that is thrown away.

    python tools/tem_replay.py --root C:/path/to/A.S.H [--days 14] [--json]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
import tempfile
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.daemon.learn import temlink  # noqa: E402


class _KB:
    def __init__(self, people):
        self.people = people


def replay(root: str, days: int = 14) -> dict:
    files = sorted(glob.glob(os.path.join(root, "state", "journal", "*.jsonl")))[-days:]
    tmp = tempfile.mkdtemp(prefix="tem-replay-")
    t = [0.0]
    lk = temlink.Link(tmp, clock=lambda: t[0])
    n_windows = 0
    nodes_seen, first_cross = set(), Counter()
    curve = []                           # (share of apps seen, share of links crossed, hit) on links never taken before
    try:
        for f in files:
            with open(f, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    try:
                        ev = json.loads(line)
                    except ValueError:
                        continue
                    if ev.get("source") != "active_window":
                        continue
                    m = ev.get("meta") or {}
                    if m.get("blocked") or m.get("private"):
                        continue
                    t[0] = float(ev.get("ts") or t[0])
                    r = lk.window(str(m.get("process") or ""), str(m.get("project") or ""))
                    n_windows += 1
                    if r and r.get("predicted") is not None:
                        curve.append(r["hit"])
        people = {}
        kp = os.path.join(root, "state", "wonder", "knowledge.json")
        if os.path.exists(kp):
            with open(kp, encoding="utf-8") as fh:
                people = (json.load(fh) or {}).get("people") or {}
        told = lk.sync_people(_KB(people))
        guesses = [(p.obs, rel, lk.why_line(p)) for rel, p in lk.guesses()]
        st = lk.engine.status()["families"]
        env = lk.engine.envs.get("pc:general")
        habits = []
        if env is not None:
            outs = Counter()
            for (u, a, _w), c in env.count.items():
                outs[u] += c
            for (u, a, w), c in sorted(env.count.items(), key=lambda kv: -kv[1])[:8]:
                habits.append(f"{u} -> {w}: {c} of {outs[u]}")
        hits = sum(1 for h in curve if h)
        return {"journal_files": [os.path.basename(f) for f in files], "window_switches": n_windows,
                "next_app_predictions": len(curve), "next_app_right": hits, "next_app_accuracy": round(hits / len(curve), 3) if curve else None,
                "would_speak": {f: lk.may_speak(f) for f in st}, "families": st, "top_habits": habits,
                "people_facts": told, "people_guesses": guesses}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="the A.S.H folder whose state/ is read (read-only)")
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    r = replay(a.root, a.days)
    if a.json:
        print(json.dumps(r, indent=2))
        return
    print(f"Replayed {len(r['journal_files'])} days, {r['window_switches']} window switches.")
    if r["next_app_predictions"]:
        print(f"Next app: {r['next_app_right']} of {r['next_app_predictions']} right ({round(100 * r['next_app_accuracy'])}%).")
    for f, s in sorted(r["families"].items()):
        print(f"  {f}: {s}  {'(would speak)' if r['would_speak'].get(f) else ''}")
    for h in r["top_habits"]:
        print("  habit:", h)
    for name, rel, why in r["people_guesses"]:
        print(f"  guess: {name} is your {rel} -- {why}")


if __name__ == "__main__":
    main()
