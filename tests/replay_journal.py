"""replay_journal.py -- a day's journal, replayed: every line that was said to ASH goes through the real rules with the model stubbed, and the ones that would still reach the language
model are listed. Run it on any journal (yours, from state/journal/) to see what a change would leave to the model:

    PYTHONIOENCODING=utf-8 python tests/replay_journal.py state/journal/2026-11-28.jsonl [--max-rate 0.4] [--show 30]

Everything acting on the machine is a fake (the test rig's): nothing is opened, pressed, written or sent, and your memory files are never touched.
Exit 1 when --max-rate is given and the share of lines that reached the model is higher than it.
"""
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

SAID_TO_ASH = ("console", "microphone", "mic", "voice")


def lines(path: str, limit: int = 0):
    """The distinct lines said to ASH in a journal, in order: typed, or spoken and addressed to it."""
    out, seen = [], set()
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            try:
                r = json.loads(raw)
            except ValueError:
                continue
            t = str(r.get("text") or "").strip()
            src = str(r.get("source") or "").lower().removeprefix("sim:")
            if src not in SAID_TO_ASH or not (3 <= len(t) <= 160):
                continue
            if src != "console" and not r.get("addressed"):
                continue
            if t.lower() in seen:
                continue
            seen.add(t.lower())
            out.append(t)
            if limit and len(out) >= limit:
                break
    return out


def replay(texts, rig=None):
    """[(text, reached_model, what_was_said)] for each line, through one runtime in order (a short conversation, as it was)."""
    if rig is None:
        import tst_modellast as tm
        rig = tm.rig
    rt = rig()
    res = []
    for t in texts:
        try:
            used, said = rt.say(t)
        except Exception as e:                                   # a line that breaks the rules is reported, not fatal
            used, said = False, [f"(raised {type(e).__name__})"]
        res.append((t, bool(used), said[-1] if said else ""))
    return res


def report(res, show: int = 30) -> str:
    n = len(res)
    model = [r for r in res if r[1]]
    rate = len(model) / n if n else 0.0
    out = [f"{n} lines said to ASH; {len(model)} would reach the language model ({rate:.0%})."]
    for t, _u, _s in model[:show]:
        out.append(f"  model <- {t}")
    return "\n".join(out)


def main(argv):
    paths = [a for a in argv if not a.startswith("--") and os.path.exists(a)]
    max_rate = float(argv[argv.index("--max-rate") + 1]) if "--max-rate" in argv else None
    show = int(argv[argv.index("--show") + 1]) if "--show" in argv else 30
    if not paths:
        print(__doc__)
        return 2
    texts = []
    for p in paths:
        texts += lines(p)
    res = replay(texts)
    print(report(res, show))
    rate = (sum(1 for r in res if r[1]) / len(res)) if res else 0.0
    return 1 if max_rate is not None and rate > max_rate else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
