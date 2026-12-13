"""tst_fragments.py -- T1: a thought said in two breaths is one line. (1) hanging(): what cannot be the end of a thought. (2) The joiner with batches of events. (3) The real runtime: two microphone lines
("so tell me about the" ... "roman empire") reach the model as ONE query; a hanging line nobody follows goes through on its own once the hold has passed; complete lines and typed lines are never held.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_fragments.py"""
import os
import sys
import tempfile
import time
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_MEMORY_DIR", tempfile.mkdtemp())
import tst_modellast as tm  # noqa: E402
import tst_wondering as tw  # noqa: E402
from src.daemon.nlu import fragments  # noqa: E402
from src.senses.base import Modality, SensorEvent  # noqa: E402

check = tw.check


def main():
    print("\n=== F1. What is hanging ===")
    for t, want in [("so I was wondering whether the", True), ("open chrome and", True), ("I think,", True), ("stop", False), ("what time is it", False), ("yes", False), ("tell me about rome.", False), ("is it on?", False)]:
        check(f"hanging({t!r}) is {want}", fragments.hanging(t) == want)
    print("\n=== F2. The joiner ===")
    j = fragments.Joiner(hold_s=3.0)
    mic = lambda e: e.source == "mic"  # noqa: E731
    a, b = NS(source="mic", text="so tell me about the", meta={}), NS(source="mic", text="roman empire", meta={})
    check("a hanging last line is held", j.feed([a], 0.0, mic) == [] and j.held is a)
    out = j.feed([b], 1.0, mic)
    check("the next one in time makes one line", len(out) == 1 and out[0].text == "so tell me about the roman empire" and out[0].meta.get("joined"), str([o.text for o in out]))
    c = NS(source="mic", text="and then", meta={})
    j.feed([c], 10.0, mic)
    out = j.feed([], 14.0, mic)
    check("nothing came in time: the held line goes through as it was", len(out) == 1 and out[0].text == "and then", str([o.text for o in out]))
    d = NS(source="console", text="so tell me about the", meta={})
    check("a typed line is never held", j.feed([d], 20.0, mic) == [d])
    print("\n=== F3. The real runtime ===")
    rt = tm.rig()
    rt._frag.hold_s = 60.0   # long enough that a slow first tick (the router warming up) cannot release the held half before the second arrives
    calls = rt.calls

    def mic_line(text):
        rt.submit(SensorEvent(source="mic", modality=Modality.TEXT, text=text, addressed=True, salience=0.9, urgency=0.6))
        rt._tick()
    n = len(calls)
    mic_line("so tell me about the")
    check("the first half is held: the model is not asked", len(calls) == n, str(calls[n:]))
    mic_line("roman empire")
    check("the two halves are asked as one question", len(calls) == n + 1 and "roman empire" in calls[-1] and "about the roman" in calls[-1], str(calls[n:]))
    n = len(calls)
    rt._frag.hold_s = 0.4
    mic_line("and I was just thinking that")
    time.sleep(0.6)
    rt._tick()
    check("a hanging line nobody follows goes through alone after the hold", len(calls) == n + 1 and "thinking" in calls[-1], str(calls[n:]))
    n = len(rt.stats)
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
