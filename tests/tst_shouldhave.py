"""tst_shouldhave.py -- the line that reached the language model is on record with the feature it was nearest to, and "that should have been <feature>" teaches it: the meaning chooser keeps
the wording under that feature and the feature runs now. Stubs only. Run:  PYTHONIOENCODING=utf-8 python tests/tst_shouldhave.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_modellast as tm  # noqa: E402
from src.daemon.nlu import meaning  # noqa: E402
from src.daemon.nlu.unrouted import Unrouted  # noqa: E402

check = tw.check


class Chooser:
    def __init__(self):
        self.learned = []

    def learn(self, text, label):
        self.learned.append((text, label))
        return True


def main():
    print("\n=== N1. The ledger keeps the nearest feature ===")
    u = Unrouted(None)
    u.model_turn("whats hogging the ram", "conversation", 3.0, near="memory", near_score=0.41)
    check("the row says what it was nearest to", u.rows[-1].get("near") == "memory" and u.rows[-1].get("near_score") == 0.41, str(u.rows[-1]))
    u.model_turn("hello there", "conversation", 1.0)
    check("and a line with no reading has none", "near" not in u.rows[-1])

    print("\n=== N2. 'That should have been ...' ===")
    rt = tm.rig()
    rt._choosers = {"meaning": Chooser()}
    rt._meaning_route = lambda text: meaning.Route("memory", "what's using my memory", 0.8, 0.3, None, None, sure=True) if "memory" in text else None
    used, said = rt.say("that should have been what's using my memory")
    check("with nothing sent to the model, there is nothing to correct", said and "nothing to correct" in said[-1], str(said))
    rt._last_model_prompt = ("whats hogging the ram", rt.clock())
    used, said = rt.say("that should have been what's using my memory")
    check("the wording is taught under that feature", rt._choosers["meaning"].learned == [("whats hogging the ram", "memory")], str(rt._choosers["meaning"].learned))
    check("and the feature runs now, no model", not used and said, f"{used} {said}")
    rt = tm.rig()
    rt._choosers = {"meaning": Chooser()}
    rt._meaning_route = lambda text: None
    rt._last_model_prompt = ("whats hogging the ram", rt.clock())
    used, said = rt.say("that should have been the zorp thing")
    check("an unknown feature is said, nothing is taught", rt._choosers["meaning"].learned == [] and said and "can't tell which" in said[-1], str(said))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
