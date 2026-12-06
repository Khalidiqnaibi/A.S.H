"""tst_undoall.py -- "undo all of that" reverses every step of the last few minutes, newest first, and names them (176 in ideas-2026-12-06-more.md). 6 Dec probe:
it went to the model, which undid nothing.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_undoall.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_modellast as tm  # noqa: E402

check = tw.check


def main():
    rt = tm.rig()
    done = []
    t0 = rt.clock()
    rt.undo.push("the note about the dentist", lambda: done.append("old"), t0 - 900)
    rt.undo.push("opening notepad", lambda: done.append("notepad"), t0 - 60)
    rt.undo.push("setting the volume to 40", lambda: done.append("volume"), t0 - 10)
    used, said = rt.say("Ash, undo all of that")
    check("the steps of the last few minutes are undone, newest first, and named; no model", not used and done == ["volume", "notepad"]
          and said and said[-1] == "Undid 2 things: setting the volume to 40; opening notepad.", f"{used} {said} {done}")
    check("an older step is left", "old" not in done)
    used, said = rt.say("undo everything you just did")
    check("nothing recent left: said so", said and said[-1] == "There's nothing from the last few minutes to undo.", str(said))
    for t in ("undo that", "undo all my notes from last week", "can you undo"):
        check(f"{t!r} is not this", not rt._UNDO_ALL.match(t))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
