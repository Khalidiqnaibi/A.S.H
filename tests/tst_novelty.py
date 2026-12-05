"""tst_novelty.py -- the brain's own reading of how new the last thing was reaches the attention gate (it was computed after every observation and never used: every decision got 0.5).
Run:  PYTHONIOENCODING=utf-8 python tests/tst_novelty.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_modellast as tm  # noqa: E402

check = tw.check


def main():
    print("\n=== N1. The gate is given the brain's novelty ===")
    rt = tm.rig()
    seen = []
    real = rt.gate.decide

    def spy(ev, drives, novelty=0.5, **kw):
        seen.append(novelty)
        return real(ev, drives, novelty=novelty, **kw)
    rt.gate.decide = spy
    rt._last_novelty = 0.9
    rt.say("what is a pushdown automaton")
    rt.say("hello there my friend how are you doing today")
    check("a typed line is given the brain's value too", bool(seen) and all(abs(v - 0.9) < 1e-6 for v in seen), str(seen))
    seen.clear()
    rt._last_novelty = 0.9
    from src.senses.base import Modality, SensorEvent
    rt.submit(SensorEvent(source="active_window", modality=Modality.TEXT, text="switched to Notes", salience=0.3))
    rt._tick()
    check("the gate saw 0.9, not the 0.5 placeholder", seen and abs(seen[-1] - 0.9) < 1e-6, str(seen))
    seen.clear()
    rt._last_novelty = 7.0
    rt.submit(SensorEvent(source="active_window", modality=Modality.TEXT, text="switched to Mail", salience=0.3))
    rt._tick()
    check("a wild value is held to 0..1", seen and 0.0 <= seen[-1] <= 1.0, str(seen))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
