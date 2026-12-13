"""tst_humor.py -- the humour dial: "be more serious" / "no jokes" / "be funnier" / "what's your humour level", set by the person; tone only, never facts.
Both went to the model (6 Dec).
Run:  PYTHONIOENCODING=utf-8 python tests/tst_humor.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_modellast as tm  # noqa: E402
from src.daemon.voice.personality import Persona  # noqa: E402

check = tw.check


def main():
    print("\n=== H1. The dial in the persona ===")
    p = Persona(every=1)
    check("normal: a mood remark can be added", p.flavor("Done.", mood="happy") != "Done.")
    p.set_humor(0)
    check("no jokes: never a remark", all(p.flavor("Done.", mood="happy") == "Done." for _ in range(10)))
    print("\n=== H2. By voice ===")
    rt = tm.rig()
    used, said = rt.say("be more serious")
    check("serious: said, no model, the model is told the tone", not used and said and "serious" in said[-1] and "No jokes" in str(getattr(rt.brain, "tone_note", "")), f"{used} {said}")
    used, said = rt.say("what's your humour level")
    check("asked: the level, in words", not used and said and "0 of 3" in said[-1], f"{said}")
    used, said = rt.say("be funnier")
    check("funnier: up one", not used and said and "1 of 3" in said[-1], f"{said}")
    rt.say("lighten up")
    used, said = rt.say("joke more")
    check("at most 3", said and "3 of 3" in said[-1] and "playful" in str(getattr(rt.brain, "tone_note", "")), f"{said}")
    for t in ("are you serious", "that was a funny joke", "tell me a joke"):
        u, s = rt.say(t)
        check(f"{t!r} does not change the dial", not (s and "of 3.)" in s[-1]), str(s))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
