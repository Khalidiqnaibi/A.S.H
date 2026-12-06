"""tst_screenctx.py -- a writing request about what is on the screen ("what do you think of the diagram in front of me?") is answered by the model, but only
after ASH has read the screen and handed it what is there. 4 Dec 19:14, 19:37, 19:53: the model answered without seeing anything. Fake screen reader only.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_screenctx.py"""
import os
import sys
import tempfile
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_modellast as tm  # noqa: E402

check = tw.check


def rig(view):
    rt = tm.rig()
    calls = []
    sc = types.SimpleNamespace(look_now=lambda: (calls.append(1), dict(view))[1])
    real = rt.periphery.sensors

    class Sensors(dict):
        def get(self, k, d=None):
            return sc if k == "screenshot" else real.get(k, d)
    rt.periphery.sensors = Sensors(real)
    return rt, calls


def main():
    view = {"ok": True, "title": "NoSQL schema.drawio - draw.io", "subject": "NoSQL schema.drawio", "withheld": None, "text": "users collection  orders collection  embedded items"}
    rt, calls = rig(view)
    used, said = rt.say("What do you think of the diagram in front of me?")
    note = str(getattr(rt.brain, "screen_note", "") or "")
    check("the screen was read before the model was asked", calls == [1], str(calls))
    check("the model goes on to write the answer (it is a writing request)", used, str(said))
    check("and it is handed what was read, with where", "users collection" in note and "NoSQL schema.drawio" in note, note[:200])
    rt, calls = rig(dict(view, withheld="private", text=""))
    rt.say("what do you think of the page on my screen")
    note = str(getattr(rt.brain, "screen_note", "") or "")
    check("a private window: the model is told it could not be read, and to say so", "private or blocked" in note and "do not describe" in note, note)
    rt, calls = rig(view)
    rt.say("what do you think of my brother")
    check("a line not about the screen does not read it", calls == [] and not getattr(rt.brain, "screen_note", ""), str(calls))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
