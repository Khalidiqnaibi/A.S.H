"""tst_constraints.py -- L4 and T4: ASH's own hard rules as data. (1) The pure parts: which rule an action brushes, the numbered list, the test files that share a change's words. (2) The real runtime with the REAL
sentence encoder: "what are your rules" / "may you write to my teacher in my name without asking me" / "what would that break if you started deleting old downloads by yourself" in unseen wordings, answered without
the model; ordinary talk about rules ("the rules of chess are complicated") is left alone. Run:  PYTHONIOENCODING=utf-8 python tests/tst_constraints.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_MEMORY_DIR", tempfile.mkdtemp())
import featurerig  # noqa: E402
import tst_wondering as tw  # noqa: E402
from src.daemon.companion import constraints  # noqa: E402

check = tw.check
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    print("\n=== K1. The pieces ===")
    check("sending an email brushes rule 1", [r["n"] for r in constraints.touched("send an email to my boss")] == [1])
    check("deleting old downloads brushes rule 5", 5 in [r["n"] for r in constraints.touched("delete my old downloads")])
    check("a harmless action touches nothing", constraints.say_check("tell me the time") == "That doesn't touch any of my rules.")
    check("tests that share the words are named", "tst_inbox.py" in constraints.tests_for("read my inbox every morning", ROOT), str(constraints.tests_for("read my inbox every morning", ROOT)))
    print("\n=== K2. Through the real runtime ===")
    rt, took, f = featurerig.rig()
    for said in ["what are the limits you work within", "tell me the things you refuse to do"]:
        took.clear()
        used, out = rt.say(said)
        check(f"{said!r} (unseen) -> the numbered rules, no model", not used and "My own rules" in out[-1] and "1. I never send" in out[-1] and "_constraints_request" in took, f"{took} {out[-1][:70]}")
    took.clear()
    used, out = rt.say("may you write to my teacher in my name without asking me")
    check("'may you write to my teacher in my name without asking me' -> rule 1, no model", not used and "rule 1" in out[-1], f"{took} {out[-1][:110]}")
    took.clear()
    used, out = rt.say("what would that break if you started deleting old downloads by yourself")
    check("'what would that break if ...' -> rule 5 and tests to run, no model", not used and "rule 5" in out[-1] and "Tests to run" in out[-1], f"{took} {out[-1][:160]}")
    print("\n=== K3. Ordinary talk about rules ===")
    for said in ["the rules of chess are complicated", "he broke the rules of the game again", "my landlord has strict rules about noise"]:
        took.clear()
        rt.say(said)
        check(f"{said!r} is not read as a question about my rules", "_constraints_request" not in took, str(took))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
