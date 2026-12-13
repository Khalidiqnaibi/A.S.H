"""tst_userstate.py -- the engagement dial (userstate.py): up when the person takes up what ASH offered, down when they let it go, set by "talk more" / "talk less".
Run:  PYTHONIOENCODING=utf-8 python tests/tst_userstate.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
from src.daemon.companion.userstate import UserState  # noqa: E402

check = tw.check


def main():
    print("\n=== U1. The dial moves with the person ===")
    t = [1000.0]
    s = UserState(clock=lambda: t[0])
    check("starts at normal", s.tier() == "normal")
    for _ in range(3):
        s.tail_offered()
        t[0] += 10
        s.heard("oh that's really interesting, tell me more about how it boots")
        t[0] += 10
    check("taking up what was offered makes it chatty", s.tier() == "chatty", str(s.engagement))
    check("busy is always quiet", s.tier(busy=True) == "quiet")
    t[0] += 7200
    check("it drifts back to the middle", s.tier() == "normal", str(s.engagement))
    for _ in range(4):
        s.tail_offered()
        t[0] += 5
        s.heard("ok")
        t[0] += 5
    check("'ok' to every offer quietens it", s.engagement < 0.3 and s.tier() == "quiet", str(s.engagement))
    print("\n=== U2. Set by the person ===")
    s = UserState(clock=lambda: t[0])
    check("'talk more' is answered", "talk more" in (s.set_dial("Ash, talk more") or ""))
    check("and holds for a while", s.tier() == "chatty" and (t.__setitem__(0, t[0] + 1800) or s.tier() == "chatty"))
    check("'talk less' quietens it", s.set_dial("talk less") and s.tier() == "quiet")
    check("other lines are not about the dial", s.set_dial("what time is it") is None)
    print("\n=== U3. Through the runtime ===")
    import tst_modellast as tm
    rt = tm.rig()
    used, said = rt.say("ash, talk more")
    check("answered by rule, no model", not used and said and "talk more" in said[-1], f"{used} {said}")
    check("the runtime's dial is chatty", rt._ustate().tier() == "chatty")
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
