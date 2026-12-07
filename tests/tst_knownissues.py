"""tst_knownissues.py -- "any known issues?" is answered from the newest status note's "Not built" list and ASH's own code, never the model (230 in ideas-2026-12-06-more.md).
Run:  PYTHONIOENCODING=utf-8 python tests/tst_knownissues.py"""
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
    for line in ("any known issues?", "Ash, do you have any known bugs", "what are your known issues", "what's still broken in you"):
        used, said = rt.say(line)
        check(f"{line!r}: from the status note, by rule", not used and said and "not built" in said[-1], f"{used} {said}")
    used, said = rt.say("any known issues with my car")
    check("about something else: not this", not (said and "status note" in said[-1]), str(said))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
