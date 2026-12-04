"""tst_screenplan.py -- a question about the SCREEN is answered from the screen (take it, read it, say it), never from the camera.
4 Dec 19:05-19:14: 'what do you see on my screen' / 'what about now' got 'I see a person'.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_screenplan.py"""
import os
import sys
import tempfile
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_modellast as tm  # noqa: E402
from src.daemon.ambient import AmbientRuntime  # noqa: E402

check = tw.check


def with_sensor(v):
    rt = tm.rig()
    calls = []
    sc = types.SimpleNamespace(look_now=lambda: (calls.append(1), dict(v))[1])
    real = rt.periphery.sensors

    class Sensors(dict):
        def get(self, k, d=None):
            return sc if k == "screenshot" else real.get(k, d)
    rt.periphery.sensors = Sensors(real)
    return rt, calls


def main():
    print("\n=== S1. What is asked ===")
    Q = AmbientRuntime._SCREEN_Q
    for t in ("what do you see on my screen", "What do you see on my screen?", "what's on my screen", "Ash, what is on the screen now",
              "look at my screen", "can you take a look at my screen please"):
        check(f"{t!r} is the screen's", bool(Q.match(t)))
    for t in ("what do you see", "look at me", "what do you see in my hand", "what is on my desk", "look at the code"):
        check(f"{t!r} is not", not Q.match(t))

    print("\n=== S2. Planned: take it, read it, say it ===")
    view = {"ok": True, "title": "Gemini - Opera", "subject": "Gemini", "withheld": None, "reader": True, "text": "A relational database diagram."}
    rt, calls = with_sensor(view)
    used, said = rt.say("what do you see on my screen")
    check("the screen was read, no model, no camera", calls and not used and said and "relational database diagram" in said[-1], f"{calls} {used} {said}")
    n = len(calls)
    used, said = rt.say("what about now")
    check("'what about now' right after is the screen again", len(calls) == n + 1 and said and "relational database diagram" in said[-1], f"{calls} {said}")

    print("\n=== S3. Each step that fails is named ===")
    for v, want in ((dict(view, ok=False), "can't read the screen"), (dict(view, text=""), "couldn't make out any text"),
                    (dict(view, withheld="private"), "private or blocked"), (dict(view, reader=False, text=""), "screen reader installed")):
        rt, _c = with_sensor(v)
        used, said = rt.say("what is on my screen")
        check(f"{want}", not used and said and want in said[-1] and "person" not in said[-1], f"{used} {said}")

    print("\n=== S4. A bare 'what about now' with no screen question before it is not the screen's ===")
    rt, calls = with_sensor(view)
    rt.say("what about now")
    check("screen not read", not calls, str(calls))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
