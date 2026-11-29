"""replay_corpus.py -- the lines really said to ASH (state/corpus.jsonl, kept by the daemon as you use it) replayed on a REAL isolated ASH (tests/live_ash.py: real encoder, rules and model; nothing acting on
this machine), and compared with how each was answered when it was said:

    a line a RULE answered that now reaches the language model       REGRESSION   (exit 1)
    a line that must reach a feature ("that should have been X")     still reaches the model   FAILS
    a line the model answered that a rule answers now                improved

    PYTHONIOENCODING=utf-8 python tests/replay_corpus.py [state/corpus.jsonl] [--limit 80]
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

USAGE = "PYTHONIOENCODING=utf-8 python tests/replay_corpus.py [state/corpus.jsonl] [--limit 80]"


def load(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    return rows


def judge(row, reached_model):
    """'regression' | 'unmet' | 'improved' | 'same' for one replayed row."""
    if row.get("via") == "rule" and reached_model:
        return "regression"
    if row.get("expect") and reached_model:
        return "unmet"
    if row.get("via") == "model" and not reached_model:
        return "improved"
    return "same"


def replay(rows, say, used_model, limit=80):
    """say(text) -> reply dict. Returns [(row, verdict)], newest rows first, at most `limit`."""
    picked = sorted(rows, key=lambda r: -float(r.get("at", 0)))[:limit]
    return [(r, judge(r, used_model(say(r["text"])))) for r in picked]


def main(argv):
    path = next((a for a in argv if not a.startswith("--") and os.path.exists(a)), os.path.join(ROOT, "state", "corpus.jsonl"))
    limit = int(argv[argv.index("--limit") + 1]) if "--limit" in argv else 80
    if not os.path.exists(path):
        print("no corpus yet at", path, "-- it grows as ASH is used.\n" + USAGE)
        return 2
    import live_ash as la
    live = la.Live()
    try:
        print("starting a real ASH ...", flush=True)
        live.start()
        res = replay(load(path), live.say, la.used_model, limit)
    finally:
        live.stop()
    bad = 0
    for r, v in res:
        if v in ("regression", "unmet"):
            bad += 1
            print(f"{v.upper():10} {r['text']!r}" + (f"  (must reach {r['expect']})" if r.get("expect") else ""))
        elif v == "improved":
            print(f"improved   {r['text']!r}")
    print(f"\n{len(res)} lines replayed; {bad} regressions or unmet.")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
