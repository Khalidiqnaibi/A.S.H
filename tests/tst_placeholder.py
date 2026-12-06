"""tst_placeholder.py -- with no name set the person is "User" (identity.default_user): a placeholder, never said to them as their name.
6 Dec live run: "Hello, User.", "Good night, User.", "A stack, User, is like ...", "You're User.", "your name is User".
Run:  PYTHONIOENCODING=utf-8 python tests/tst_placeholder.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_modellast as tm  # noqa: E402
from src.daemon.ambient import AmbientRuntime  # noqa: E402

check = tw.check


def main():
    print("\n=== N1. The placeholder is taken out of what is said ===")
    f = AmbientRuntime._no_placeholder_name
    for said, want in (("Hello, User.", "Hello."), ("Good night, User. Sleep well.", "Good night. Sleep well."), ("A stack, User, is like a pile of dishes.", "A stack is like a pile of dishes."),
                       ("That sounds like a great idea, User!", "That sounds like a great idea!"), ("User, you should rest.", "You should rest."),
                       ("The User Guide is open.", "The User Guide is open."), ("Sure thing.", "Sure thing.")):
        check(f"{said!r} -> {want!r}", f(said) == want, f(said))

    print("\n=== N2. In the runtime ===")
    rt = tm.rig()
    rt.brain.user = "User"
    used, said = rt.say("hello")
    check("a greeting does not call them User", said and "User" not in said[-1], str(said))
    used, said = rt.say("what do you know about me")
    check("'what do you know about me' does not say their name is User", said and "User" not in said[-1], str(said))
    rt = tm.rig()
    rt.brain.user = "Khalid"
    used, said = rt.say("what do you know about me")
    check("a real name is still said", said and "Khalid" in said[-1], str(said))
    print("\n=== N3. A real name at most once every ten minutes (207 in ideas-2026-12-06-more.md) ===")
    rt = tm.rig()
    rt.brain.user = "Khalid"
    model = rt.ash.think

    def think(query, image=None, context=""):
        r = model(query, image, context)
        r.text = "Sure thing, Khalid. That works."
        return r
    rt.ash.think = think
    said = [rt.say(t)[1][-1] for t in ("can you think about my plan", "and the second part of it")]
    check("the first reply keeps the name, the next one within ten minutes does not", said[0] == "Sure thing, Khalid. That works." and said[1] == "Sure thing. That works.", str(said))
    rt.clock = (lambda c=rt.clock: c() + 700.0)
    said = rt.say("and the third part")[1][-1]
    check("after ten minutes it may be said again", said == "Sure thing, Khalid. That works.", said)
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
