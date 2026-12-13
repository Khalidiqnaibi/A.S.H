"""
tst_confirmkeep.py -- 2 Dec 13:30-13:34, replayed: a "Forget them?" that nobody answered was still open four minutes later, and "Keep what you learned." deleted the two lessons just learned.
KEEP is never FORGET; a pending question expires; "It is, yes." and "Keep them." answer "is that right?"; a short yes or keep is the answer even when the microphone thought it was the room.

Run:  PYTHONIOENCODING=utf-8 python tests/tst_confirmkeep.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
import tst_effects as te  # noqa: E402
from src.daemon.nlu import yesno
from src.daemon.memory import kept  # noqa: E402

check = tw.check


def k1_words():
    print("\n=== K1. The words ===")
    for t in ["Keep them.", "Ash, keep them.", "Ask, keep them.", "Keep what you learned.", "keep it", "yes keep them", "Keep all of them", "keep everything you learned please"]:
        check(f"keep: {t!r}", yesno.is_keep(t))
    for t in ["Forget what you learned.", "forget them", "keep the volume down", "keep going", "don't keep them", "what did you learn"]:
        check(f"not keep: {t!r}", not yesno.is_keep(t))
    for t in ["It is, yes.", "That is right", "It is correct", "it's right"]:
        check(f"a yes: {t!r}", yesno.is_yes(t), t)
    check("'it is not' is not a yes", not yesno.is_yes("It is not right"))


def k2_session():
    print("\n=== K2. 13:30-13:34 in the runtime ===")
    rt = te.rig()
    st = rt._learn_store()
    st.items["what an ARM chip is"] = {"summary": "ARM is a family of RISC instruction set architectures.", "source": "the web", "at": 1}
    st.items["what a CPU is"] = {"summary": "A central processing unit is the main processor.", "source": "the web", "at": 1}
    t0 = rt.clock()
    rt._forget_pending = ([kept.Cand("lesson", "what an old thing is", "google")], t0 - 250.0)      # the 13:30 "Forget them?", four minutes old
    rt._learn_pending = (["what an ARM chip is", "what a CPU is"], t0)                            # "I learned ..." just now
    rt._last_lesson = ("what a CPU is", t0)
    rt.say("It is, yes.", addressed=False)
    check("'It is, yes.' (heard as the room) answers 'is that right?': the lessons stay", "what an ARM chip is" in st.items and "what a CPU is" in st.items and rt.out and "forgot" not in rt.out[-1].lower(), str(rt.out[-2:]))
    rt._learn_pending = (["what an ARM chip is", "what a CPU is"], rt.clock())
    rt.say("Keep what you learned.")
    check("'Keep what you learned.' keeps: both lessons are still there", "what an ARM chip is" in st.items and "what a CPU is" in st.items, str(list(st.items)))
    check("and it says it is keeping them, never 'Forgot'", rt.out and "forgot" not in rt.out[-1].lower() and "keep" in rt.out[-1].lower(), str(rt.out[-1:]))
    check("the stale 'Forget them?' is gone", getattr(rt, "_forget_pending", None) is None)
    rt._learn_pending = (["what an ARM chip is", "what a CPU is"], rt.clock())
    rt.say("Ash, keep them.", addressed=False)
    check("'Ash, keep them.' unaddressed with a keep question open: kept, no 'I haven't suggested anything lately'", "suggest" not in (rt.out[-1] if rt.out else "") and "keep" in (rt.out[-1] if rt.out else "").lower(), str(rt.out[-1:]))
    rt.say("Keep what you learned.")
    check("with nothing pending, keep is still not forget", "what an ARM chip is" in st.items and "forgot" not in rt.out[-1].lower(), str(rt.out[-1:]))


def k3_expiry():
    print("\n=== K3. A forget question expires, and keep answers it ===")
    rt = te.rig()
    st = rt._learn_store()
    st.items["old one"] = {"summary": "x", "source": "google", "at": 1}
    rt._forget_pending = ([kept.Cand("lesson", "old one", "google")], rt.clock() - 90.0)
    rt.say("yes")
    check("a yes to a 90-second-old 'Forget them?' forgets nothing", "old one" in st.items, str(rt.out[-1:]))
    rt._forget_pending = ([kept.Cand("lesson", "old one", "google")], rt.clock())
    rt.say("keep them")
    check("keep answers a fresh 'Forget them?' as no", "old one" in st.items and "leave" in rt.out[-1].lower(), str(rt.out[-1:]))
    rt._forget_pending = ([kept.Cand("lesson", "old one", "google")], rt.clock())
    rt.say("yes")
    check("a fresh yes still forgets", "old one" not in st.items, str(rt.out[-1:]))


if __name__ == "__main__":
    k1_words()
    k2_session()
    k3_expiry()
    print("\n" + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
