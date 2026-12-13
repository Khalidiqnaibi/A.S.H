"""
tst_corrected.py -- what is written is what is said. When ASH corrects the language model's answer (a claim it cannot back, an action it did not do), the correction is logged, the corrected line is the
one shown, spoken and kept in the remark log, and a short note says what was corrected. Before this the remark log held the model's raw words while the speaker got the corrected ones.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_corrected.py
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402

check = tw.check


def c1():
    print(chr(10) + "=== C1. One final text, a note of what changed, a log of the original ===")
    import tst_modellast as tm
    from src.daemon.companion.remarks import RemarkLog
    rt = tm.rig()
    d = tempfile.mkdtemp()
    rt.remarks = RemarkLog(d)
    said = []
    rt._sink = lambda t, m=None: said.append((t, m))
    rt._recent_user.append("I work nights at the hospital")
    raw = "If you called me that back in December, you were joking. The sky is blue."
    rt.response_sink(raw, {"addressed": True, "pathway": "slow", "source": "console"})
    shown = said[-1][0]
    check("the corrected line is what goes out", "December" not in shown and "sky is blue" in shown, shown)
    check("a short note says what was corrected", "(Corrected: I " in shown, shown)
    recs = [json.loads(x) for f in os.listdir(d) for x in open(os.path.join(d, f), encoding="utf-8")]
    kinds = [r["kind"] for r in recs]
    check("the log holds the correction with the model's own words", any(r["kind"] == "correction" and "December" in r["raw"] and "December" not in r["final"] for r in recs), str(kinds))
    last = [r for r in recs if r["kind"] != "correction"][-1]
    check("the line logged as said is the corrected one, the same as shown and spoken", last["text"] == shown, f"{last['text']!r} vs {shown!r}")
    check("it can say what it corrected", rt._last_correction and "December" in rt._last_correction["raw"], str(getattr(rt, "_last_correction", None)))


def c2():
    print(chr(10) + "=== C2. A clean answer is left alone, no note, no log ===")
    import tst_modellast as tm
    from src.daemon.companion.remarks import RemarkLog
    rt = tm.rig()
    d = tempfile.mkdtemp()
    rt.remarks = RemarkLog(d)
    said = []
    rt._sink = lambda t, m=None: said.append(t)
    rt._recent_user.append("what is a stack")
    rt.response_sink("A stack is a last in, first out list.", {"addressed": True, "pathway": "slow", "source": "console"})
    recs = [json.loads(x) for f in os.listdir(d) for x in open(os.path.join(d, f), encoding="utf-8")]
    check("no note on a clean answer", said and "Corrected" not in said[-1], str(said))
    check("nothing logged as a correction", not any(r["kind"] == "correction" for r in recs), str(recs))


def c3():
    print(chr(10) + "=== C3. With the console window attached, the SCREEN shows the corrected line too (4 Dec: it showed the raw model text while the voice said the corrected one) ===")
    import tst_remarks as trm
    from src.ui import UIBus, attach_ui
    h = trm.rt_rig()
    rt = h.rt
    bus = UIBus()
    attach_ui(rt, bus, opener=None, status_every_s=10 ** 9)
    h.out.clear()
    rt._recent_user.append("I work nights at the hospital")
    raw = "If you called me that back in December, you were joking. The sky is blue."
    rt.response_sink(raw, {"addressed": True, "pathway": "slow", "source": "console"})
    spoken = [t for _c, t, _m in h.out]
    shown = [r.get("text") for r in bus.history() if r.get("kind") == "ash"]
    check("the window got one line", len(shown) == 1, str(shown))
    check("what the window shows is what is spoken", shown and spoken and shown[-1] == spoken[-1], f"{shown[-1:]} vs {spoken[-1:]}")
    check("and it is the corrected one", shown and "December" not in shown[-1] and "sky is blue" in shown[-1], str(shown[-1:]))


def c4():
    print(chr(10) + "=== C4. A true answer built from a sensor line is not thrown away as an echo ===")
    from src.daemon.voice import groundcheck as gc
    given = "Screen capture is on. The camera sees a person. Nothing legible on the screen right now."
    ok = "Screen capture is on and I see the person, but I can't read the screen right now. The sensor isn't picking up anything legible. Try moving closer."
    check("a paraphrase with its own words is an answer", not gc.is_echo(ok, given, "why not"))
    parrot = "Screen capture is on. The camera sees a person. Nothing legible on the screen right now."
    check("a reply that is the handed text itself is still an echo", gc.is_echo(parrot, given, "what year is it"))


def c5():
    print(chr(10) + "=== C5. 'Why do you keep correcting yourself?' from the record, never the model (4 Dec 20:25 it made one up) ===")
    import tst_modellast as tm
    rt = tm.rig()
    used, said = rt.say("why do you keep correcting yourself?")
    check("nothing corrected: said so", not used and said and "haven't corrected" in said[-1], f"{used} {said}")
    rt._recent_user.append("I work nights at the hospital")
    rt.response_sink("If you called me that back in December, you were joking. The sky is blue.", {"addressed": True, "pathway": "slow", "source": "console"})
    for q in ("Why do you keep correcting yourself in voice but not in chat?", "what did you correct", "why did you correct yourself"):
        used, said = rt.say(q)
        check(f"{q!r}: the real count, the reason and the model's own words", not used and said and "Today that was 1 answer" in said[-1] and "December" in said[-1], f"{used} {said[-1:]}")


if __name__ == "__main__":
    c5()
    c1()
    c2()
    c3()
    c4()
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
