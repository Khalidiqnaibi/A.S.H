"""tst_mindstate.py -- what was learned survives a restart (the dial, the tails taken up, held-back handlers), and "brain scan" says ASH's own state.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_mindstate.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402

check = tw.check


def main():
    import tst_modellast as tm
    d = tempfile.mkdtemp()
    print("\n=== M1. Kept across a restart ===")
    rt = tm.rig()
    rt.cfg.life_dir = d
    rt.say("ash, talk more")
    rt._handler_reward("check your setup", "doctor", True)
    rt._handler_reward("check your setup", "doctor", True)
    rt._mind_state_save()
    check("written to disk", os.path.exists(os.path.join(d, "mind_state.json")))
    rt2 = tm.rig()
    rt2.cfg.life_dir = d
    check("the dial comes back", rt2._ustate().tier() == "chatty", str(rt2._ustate().engagement))
    check("the held-back handler comes back", rt2._inhibited("check your setup") == ["_doctor_request"], str(getattr(rt2, "_rewards", None)))
    print("\n=== M2. Brain scan ===")
    used, said = rt2.say("brain scan")
    check("answered by rule with the dial, modulators and memory", not used and said and said[-1].startswith("Dial: chatty") and "patience" in said[-1] and "episodes" in said[-1], str(said))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
