"""replay_day.py -- say a day's real lines to ASH again and read what comes back.

The unit tests pass on the sentences each feature was written for; the person says other ones (typos, a pasted path, an angry word, a request with a condition). This takes the lines actually said in a
journal (read only: the file is never changed) and runs them, in order, through the real runtime with the real sentence encoder, real rules and services, fake actuators and a stand-in for the language
model, in a fresh temporary memory. It prints, for each line, which rule took it (or MODEL), and the reply, and then a report: how many a rule answered, which went to the model (the gaps), which started a
web lookup, which got a canned or empty answer. Nothing acts on the machine; nothing is written to your memory.

    PYTHONIOENCODING=utf-8 python tests/replay_day.py state/journal/2026-12-03.jsonl
    PYTHONIOENCODING=utf-8 python tests/replay_day.py <journal> --from 10:20 --to 12:45 --quiet     (the report only)
    PYTHONIOENCODING=utf-8 python tests/replay_day.py --cases state/misslog/cases.json               (regression cases from repeated misses: synthetic lines, kinds and topics only)
    PYTHONIOENCODING=utf-8 python tests/replay_day.py <journal> --quiet --save routes.json         (keep which rule took each line)
    PYTHONIOENCODING=utf-8 python tests/replay_day.py <journal> --quiet --diff routes.json         (after a change: every line whose route changed; WORSE = now goes to the model)

The language model's own words are not judged here: tests/live_ash.py and tests/live_mind.py run the real model. This finds, in seconds, the lines no rule understood.
"""
import datetime
import json
import os
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

SKIP = re.compile(r"^\W*(?:yes|no|nope|ok(?:ay)?|stop|nevermind|never mind|shutdown|shut down)\W*$", re.I)
CANNED = re.compile(r"(?:Say .from Google, learn how to|I'm not sure I can explain|I only caught part of that|Still working on it|I haven't stored that|Hit you with what\?)", re.I)


def lines_of(path, t_from=None, t_to=None):
    out = []
    for raw in open(path, encoding="utf-8"):
        try:
            r = json.loads(raw)
        except ValueError:
            continue
        # typed lines, and spoken ones that were meant for ASH (5 Dec: a whole session was spoken, and replaying only the console found 0 lines)
        if not (r.get("source") == "console" or (r.get("source") == "microphone" and r.get("addressed"))) or not (r.get("text") or "").strip():
            continue
        t = datetime.datetime.fromtimestamp(r["ts"]).strftime("%H:%M")
        if (t_from and t < t_from) or (t_to and t > t_to):
            continue
        # replayed as it came: a spoken line as spoken, with how sure the recogniser was, so the microphone's own handling (a cut-off line, an unsure one) runs too
        m = {k: v for k, v in (r.get("meta") or {}).items() if k in ("asr_conf",)}
        out.append((t, r["text"].strip(), r.get("source") or "console", m))
    return out


def main(argv):
    if not argv or (argv[0].startswith("-") and argv[0] != "--cases"):
        print(__doc__)
        return 2
    if argv[0] == "--cases":                                     # regression cases made from repeated misses (missdrive.py): kinds and topics, never the person's words
        if len(argv) < 2:
            print(__doc__)
            return 2
        lines = [("case", c["line"], "console", {}) for c in json.load(open(argv[1], encoding="utf-8")).get("cases", []) if c.get("line")]
        path, t_from, t_to = argv[1], None, None
    else:
        path = argv[0]
        t_from = argv[argv.index("--from") + 1] if "--from" in argv else None
        t_to = argv[argv.index("--to") + 1] if "--to" in argv else None
        lines = lines_of(path, t_from, t_to)
    quiet = "--quiet" in argv
    import tst_realclassifier as trc
    rt, took = trc.rig_with_encoder()
    lookups = []
    orig = rt._learn_fetch
    rt._learn_fetch = lambda: (lookups.append(1) or orig())
    rows = []
    for t, text, src, meta in lines:
        took.clear()
        n0 = len(lookups)
        try:
            used, out = rt.say(text, source=src, meta=meta)
        except Exception as e:                                   # a line that crashes the runtime is the worst finding
            rows.append({"t": t, "text": text, "model": False, "took": ["CRASH"], "reply": f"{type(e).__name__}: {e}"[:160], "crash": True, "lookup": False})
            continue
        reply = (out[-1] if out else "") or ""
        rows.append({"t": t, "text": text, "model": bool(used), "took": list(took)[:2], "reply": reply, "crash": False, "lookup": len(lookups) > n0 or "looking it up" in reply})
    if not quiet:
        for r in rows:
            print(f"{r['t']} > {r['text'][:90]}\n      [{'MODEL' if r['model'] else ','.join(r['took']) or 'rule'}] {r['reply'][:150]}")
    real = [r for r in rows if not SKIP.match(r["text"])]
    by_model = [r for r in real if r["model"]]
    by_web = [r for r in real if r["lookup"]]
    canned = [r for r in real if CANNED.search(r["reply"])]
    empty = [r for r in real if not r["reply"] and not r["model"]]
    crashed = [r for r in rows if r["crash"]]
    leaky = [r for r in real if re.search(r"Traceback|\bNone\b|<built-in|0x[0-9a-f]{6,}|\{'", r["reply"])]          # an internal value spoken aloud
    wordy = [r for r in real if len(r["reply"]) > 700]
    repeats = [b for a, b in zip(real, real[1:]) if a["reply"] and a["reply"] == b["reply"] and a["text"].lower() != b["text"].lower() and len(a["reply"]) > 25]
    print("\n=== report ===")
    print(f"{len(real)} lines; a rule answered {len(real) - len(by_model)} ({100 * (len(real) - len(by_model)) // max(1, len(real))}%); the model got {len(by_model)}")
    for title, group in (("CRASHED", crashed), ("started a web lookup", by_web), ("canned / helpless answer", canned), ("no answer at all", empty), ("an internal value in the words", leaky), ("a reply over 700 characters", wordy), ("the same reply to two different lines", repeats), ("went to the model (no rule understood)", by_model)):
        if group:
            print(f"\n{title} ({len(group)}):")
            for r in group[:25]:
                print(f"  {r['t']}  {r['text'][:100]!r}" + (f"  -> {r['reply'][:70]!r}" if title != "went to the model (no rule understood)" else ""))
    try:
        print(chr(10) + "where I would have missed (the ledger, from this replay): " + rt.misslog.report())
    except Exception:
        pass
    routes = {f"{r['t']} {r['text']}": ("MODEL" if r["model"] else ",".join(r["took"]) or "rule") for r in rows}
    if "--diff" in argv:
        # What a change did to real lines: every line whose route is not what it was in the saved run (a rule that stopped taking it, or started to).
        try:
            old = json.load(open(argv[argv.index("--diff") + 1], encoding="utf-8"))
        except (OSError, ValueError, IndexError) as e:
            print(f"\ncould not read the saved routes: {e}")
            old = {}
        changed = [(k, old[k], v) for k, v in routes.items() if k in old and old[k] != v]
        print(f"\n=== routes changed since the saved run: {len(changed)} of {len(routes)} ===")
        for k, was, now_ in changed:
            worse = now_ == "MODEL" and was != "MODEL"
            print(f"  {'WORSE ' if worse else ''}{k[:90]!r}: {was} -> {now_}")
    if "--save" in argv:
        path = argv[argv.index("--save") + 1]
        json.dump(routes, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
        print(f"\nroutes saved to {path}")
    return 1 if (crashed or leaky) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
