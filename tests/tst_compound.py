"""tst_compound.py -- 'switch to Claude, then shut down': each part is run by its own rule, in order; nothing goes to the model.
5 Dec 23:43 the whole line went to the model (80 s): it promised both, did neither, and its prompt scaffolding leaked.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_compound.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_modellast as tm  # noqa: E402

check = tw.check


def main():
    print("\n=== K1. Two commands, in order ===")
    rt = tm.rig()
    used, said = rt.say("Ash, mute the microphone, then shut down.")
    check("the model is not asked", not used, f"{used} {said}")
    check("both parts ran: the mic first, then the shutdown asks to confirm", said and any("microphone" in x.lower() or "mic" in x.lower() for x in said) and "Shut ASH down" in said[-1], str(said))

    print("\n=== K2. A first part nobody owns: the line goes on as it was said ===")
    rt = tm.rig()
    used, said = rt.say("Ash, I parked on level three and then went home.")
    check("an ordinary statement with 'then' is not split into steps", not any("didn't understand" in x or "haven't done" in x for x in (said or [])), str(said))
    rt = tm.rig()
    used, said = rt.say("Remember that I parked on level 3 and then went home")
    check("a note with 'and then' is kept whole, not two steps", not any("didn't understand" in x for x in (said or [])), str(said))

    print("\n=== K3. The second part not understood: said, not dropped silently ===")
    rt = tm.rig()
    used, said = rt.say("Ash, mute the microphone, then skip the zorblax.")
    check("it says which part it did not understand", said and any("didn't understand" in x and "zorblax" in x for x in said), str(said))
    print("\n=== K4. 'switch to X write \"...\"' (2 Dec 21:39: to the model) ===")
    from src.daemon.ambient import AmbientRuntime
    m = AmbientRuntime._WRITE_IN.match('switch to claude write "pull the latest, then tell me what youd change"')
    check("the app and the words, the quote kept whole (its own 'then' is not a step)", m and m.group("app") == "claude" and "then tell me" in m.group("w"), str(m and m.groupdict()))
    check("'open notepad and type hello world' too", bool(AmbientRuntime._WRITE_IN.match("open notepad and type hello world")))
    rt = tm.rig()
    used, said = rt.say('switch to claude write "pull the latest, then tell me what youd change"')
    check("switching could not be done: the typing is not done on top of it, and nothing is said as done",
          not used and said and "haven't done the rest" in said[-1] and "type pull the latest" in said[-1], str(said))
    rt = tm.rig()
    used, said = rt.say("Ash, mute the microphone, then shut down.")
    check("a step that does not depend on the first still runs", "Shut ASH down" in said[-1], str(said))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
