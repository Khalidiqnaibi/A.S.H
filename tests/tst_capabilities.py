"""tst_capabilities.py -- a question about what ASH can do is answered from its own list (capabilities.py), by meaning and in any wording, with no model; a model answer that
says ASH can't do what it can ("You can't teach me new concepts") is replaced. Fakes only, offline.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_capabilities.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
from src.daemon.selfaware import capabilities as cap  # noqa: E402

check = tw.check


def main():
    print("\n=== C1. Any wording of the same question ===")
    for t, want in [("How to teach you a new concept.", "teach"), ("can you learn new things", "teach"), ("how do i teach you", "teach"), ("is it possible to train you on something new", "teach"),
                    ("What can you do with concepts?", "teach"), ("can you chain commands together", "pipes"), ("could you combine several tools in one go", "pipes"),
                    ("can you try a mix of faces", "faces"), ("are you able to switch apps", "apps"), ("what do you remember", None), ("what do you know about me", None), ("do you use a model", None),
                    ("can you set timers", "reminders"), ("can you learn by watching me", "watch"), ("can I demonstrate a task to you", "watch"),
                    ("teach me spanish", None), ("open chrome", None), ("what is the capital of peru", None), ("can you see the problem here", None), ("learn how to bake", None),
                    ("hey Ash, can you please pause the music for me", None), ("Ash, can you open notepad for me please", None), ("can you pause the music", None), ("can you set a timer for five minutes", None)]:
        m = cap.match(t)
        check(f"{t!r} -> {want}", (m.name if m else None) == want, str(m and m.name))
    print("\n=== C2. A denial of something ASH can do ===")
    check("'You can't teach me new concepts' is caught", cap.denies("You can't teach me new concepts; I don't learn or get new tools.") is not None)
    check("an ordinary 'can't' is left alone", cap.denies("I can't find the weather right now.") is None and cap.denies("Sure, I'll remember that.") is None)
    print("\n=== C3. In the runtime ===")
    import tst_modellast as tm
    for t in ["How to teach you a new concept.", "can you chain commands together", "what can you do with concepts"]:
        rt = tm.rig()
        used, said = rt.say(t)
        check(f"{t!r} answered by rule, no model", not used and said and len(said[-1]) > 40, f"{used} {said}")
    rt = tm.rig()
    used, said = rt.say("How to teach you a new concept.")
    check("and it says how", said and "from Google" in said[-1], str(said))
    print("\n=== C4. A mix of faces (28 Nov: 'try a mix of faces' got one face and 'Like this.' three times) ===")
    for t in ["try a mix of faces", "try multiple of faces", "show me a few different expressions", "do several faces in a row"]:
        rt = tm.rig()
        used, said = rt.say(t)
        check(f"{t!r} plays several faces, no model", not used and said and said[-1].startswith("Here goes: "), f"{used} {said}")
    rt = tm.rig()
    used, said = rt.say("show me your faces")
    check("'show me your faces' is still the list", not used and said and not said[-1].startswith("Here goes"), f"{said}")
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
