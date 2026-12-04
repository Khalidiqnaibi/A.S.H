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
    from src.daemon.remarks import RemarkLog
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
    from src.daemon.remarks import RemarkLog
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


if __name__ == "__main__":
    c1()
    c2()
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
