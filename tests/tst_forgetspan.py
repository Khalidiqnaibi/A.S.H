"""tst_forgetspan.py -- "forget the last 10 minutes" removes that span from every store that keeps times, after saying what will go and asking.
6 Dec: it was read as forgetting a subject called "last 10 minutes" and found nothing. Temporary stores only.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_forgetspan.py"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_modellast as tm  # noqa: E402
from src.daemon.memory import forgetspan  # noqa: E402
from src.daemon.memory.notes import Note, Notes  # noqa: E402

check = tw.check


def main():
    print("\n=== F1. What is asked ===")
    check("minutes", forgetspan.parse("forget the last 10 minutes") == 600.0)
    check("an hour", forgetspan.parse("forget the past hour") == 3600.0)
    check("words", forgetspan.parse("delete the last two hours") == 7200.0)
    for t in ("forget the last thing", "forget my brother", "forget that", "the last 10 minutes were fun"):
        check(f"{t!r} is not", forgetspan.parse(t) is None)

    print("\n=== F2. Asked, then removed ===")
    rt = tm.rig()
    now = rt.clock()
    d = tempfile.mkdtemp()
    rt.notes = Notes(os.path.join(d, "notes.json"), clock=lambda: rt.clock())
    rt.notes.items = [Note(id=1, said="I parked on level 3", back="you parked on level 3", at=now - 3600), Note(id=2, said="my pin is 4321", back="your pin is 4321", at=now - 120)]
    jdir = getattr(rt.journal, "dir", None)
    day = __import__("datetime").datetime.fromtimestamp(now).strftime("%Y-%m-%d")
    with open(os.path.join(jdir, f"{day}.jsonl"), "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"ts": now - 3600, "source": "microphone", "text": "an hour ago"}) + "\n")
        fh.write(json.dumps({"ts": now - 60, "source": "microphone", "text": "my pin is 4321"}) + "\n")
    rt._recent_user.append("my pin is 4321")
    used, said = rt.say("forget the last 10 minutes")
    check("what would go is said, and it asks; nothing is gone yet", not used and said and "Forget all of it?" in said[-1] and "1 note" in said[-1] and len(rt.notes.items) == 2, f"{said[-1:]}")
    used, said = rt.say("yes")
    check("a yes removes it", not used and said and said[-1].startswith("Done. I've forgotten"), f"{said[-1:]}")
    check("the recent note is gone, the old one kept", [n.id for n in rt.notes.items] == [1], str([n.id for n in rt.notes.items]))
    rows = [json.loads(x) for x in open(os.path.join(jdir, f"{day}.jsonl"), encoding="utf-8")]
    check("the journal lost the last minutes and kept the hour before", not any("4321" in r.get("text", "") for r in rows) and any(r.get("text") == "an hour ago" for r in rows), str(rows)[:200])
    check("what was said lately is gone from memory too", "my pin is 4321" not in list(rt._recent_user))
    rt2 = tm.rig()
    used, said = rt2.say("forget the last 10 minutes")
    check("nothing from then: said, nothing asked", said and "nothing from then" in said[-1], str(said))
    rt3 = tm.rig()
    rt3.notes = Notes(None, clock=lambda: rt3.clock())
    rt3.notes.items = [Note(id=1, said="x", back="x", at=rt3.clock() - 30)]
    rt3.say("forget the last 10 minutes")
    used, said = rt3.say("no")
    check("a no keeps everything", said and "kept everything" in said[-1] and len(rt3.notes.items) == 1, str(said))
    check("one of a kind is said as one", forgetspan.say_counts({"notes": 1}) == "1 note")
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
