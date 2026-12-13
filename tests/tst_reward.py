"""tst_reward.py -- the next turn is the reward: a handler that went badly twice on the same line is held back for that line, and only that line.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_reward.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402

check = tw.check


def main():
    import tst_modellast as tm
    from src.daemon.devices import doctor
    print("\n=== W1. Held back after two bad turns ===")
    rt = tm.rig()
    rt._doctor_checks = doctor.run({"module": lambda m: m != "spacy", "spacy_model": lambda: True, "ollama": lambda u: ["mistral:latest"], "python": lambda: (3, 11, 0)})
    used, said = rt.say("check your setup")
    check("the doctor answers at first", not used and said and "Missing" in said[-1], str(said))
    rt._handler_reward("check your setup", "doctor", True)
    check("one bad turn is not enough", rt._inhibited("check your setup") == [])
    rt._handler_reward("Check your setup!", "doctor", True)
    check("two are, for the same line in any case or punctuation", rt._inhibited("check your setup") == ["_doctor_request"])
    used, said = rt.say("check your setup")
    check("the held-back handler does not take it", used, str(said))
    check("other lines still reach it", rt._inhibited("is everything installed") == [])
    used, said = rt.say("is everything installed")
    check("and it answers them", not used and said and "Missing" in said[-1], str(said))
    rt._handler_reward("check your setup", "doctor", False)
    check("a good turn lifts it again", rt._inhibited("check your setup") == [])
    check("the model is never held back", (rt._handler_reward("x y z", "model", True), rt._handler_reward("x y z", "model", True), rt._inhibited("x y z"))[2] == [])
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
