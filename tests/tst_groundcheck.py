"""
tst_groundcheck.py -- every claim a reply makes is traced to what ASH holds: statements about the person must trace to something they said, machine figures to a number ASH was given, a sentence against something
held keeps its place and gets one line naming what is held, general knowledge is kept and labelled. Then in the runtime: a model reply with an invented memory is cleaned before it is spoken.

Run:  PYTHONIOENCODING=utf-8 python tests/tst_groundcheck.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
from src.daemon.voice import groundcheck as gc  # noqa: E402

check = tw.check


def g1_person():
    print(chr(10) + "=== G1. What is said about the person must trace to something they said ===")
    ev = gc.Evidence(said=["I work nights at the hospital", "my brother Omar has a dog called Rex"])
    r = gc.check("If you called me that back in December, you were probably joking. The garden needs water.", ev)
    check("an invented memory is left out, the rest stays", "December" not in r.text and "garden needs water" in r.text and r.dropped and "nothing you said backs it" in r.dropped[0][1], str(r.text))
    r = gc.check("You told me you work nights at the hospital. That must be tiring.", ev)
    check("a statement that traces to what was said is kept", "work nights" in r.text and not r.dropped, r.text)
    r = gc.check("Your brother Omar has a dog called Rex, right?", ev)
    check("a question about them is never dropped", r.text.endswith("right?") and not r.dropped)
    r = gc.check("As you mentioned, your wife is a pilot.", ev)
    check("a wife nobody mentioned is left out, and an honest line replaces an empty reply", "pilot" not in r.text and r.text == "I don't have anything on record about that.", r.text)
    ev2 = gc.Evidence(said=[], memory_has=lambda ws: "pilot" in ws)
    check("the record can back it too", "pilot" in gc.check("As you mentioned, your wife is a pilot.", ev2).text)
    # 4 Dec 20:13: what they had said was dropped, because ASH's own half of the sentence was counted against it
    ev3 = gc.Evidence(said=["Ash, I'm working on this diagram for my relational database."])
    t = ("You mentioned earlier you're working on a relational database diagram in Drawio, but without seeing the actual connections or structure, "
         "I can't really tell if it makes sense. Did you show me how things link together?")
    r = gc.check(t, ev3)
    check("a sentence whose part about them is backed is kept, whatever ASH adds after it", "relational database diagram" in r.text and not r.dropped, str(r.dropped))
    r = gc.check(t, gc.Evidence(said=["what time is it"]))
    check("...and dropped when they never said it", "relational" not in r.text, r.text)


def g2_machine():
    print(chr(10) + "=== G2. A machine figure must be one ASH was given ===")
    ev = gc.Evidence(given="Memory is at 62% and the battery is at 40%.")
    r = gc.check("Your memory is at 62% right now. The battery is at 85% too.", ev)
    check("the figure it was given stays; one it was not given goes", "62%" in r.text and "85%" not in r.text and r.dropped[0][1] == "a figure I was not given", r.text)
    check("a number that is not about the machine is left alone", "42 minutes" in gc.check("The film runs about 42 minutes in the short cut.", ev).text)


def g3_holds():
    print(chr(10) + "=== G3. Against something held ===")
    ev = gc.Evidence(holds=["Pipes pass text between two programs"])
    r = gc.check("Pipes never pass text between two programs in the shell.", ev)
    check("a sentence against what is held stays, with one line naming what is held", r.flagged and "goes against something I hold" in r.text and "Pipes pass text" in r.text, r.text)
    r = gc.check("Pipes pass text between programs in the shell. Python is a language.", ev)
    check("an agreeing sentence is not flagged; general knowledge is labelled general", not r.flagged and all(lab == "general" for _, lab in r.kept), str(r.kept))
    check("the trace says where each sentence stands", "said from general" in r.trace())


def g4_runtime():
    print(chr(10) + "=== G4. In the runtime: a model reply is cleaned before it is spoken ===")
    import tst_modellast as tm
    rt = tm.rig()
    said = []
    rt._sink = lambda t, m=None: said.append(t)
    rt._recent_user.append("I work nights at the hospital")
    rt.response_sink("If you called me that back in December, you were joking. The sky is blue.", {"addressed": True, "pathway": "slow", "source": "console"})
    check("the invented memory never reaches the speaker", said and "December" not in said[-1] and "sky is blue" in said[-1], str(said[-1:]))
    check("what was left out is in the trace, for 'why did you say that'", "nothing you said backs it" in (getattr(rt, "_last_ground", "") or ""), str(getattr(rt, "_last_ground", "")))


if __name__ == "__main__":
    g1_person()
    g2_machine()
    g3_holds()
    g4_runtime()
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
