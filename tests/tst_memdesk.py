"""tst_memdesk.py -- the memory front desk (ideas-2026-12-01 items 1-4), with the real lines of 1 Dec: "what do you know" with no topic asks which store, a number or a name answers; "what do you know /
remember about X" goes through one gather and says where the answer came from; "what do you think about X" gives the model what is held as a note (and does not answer itself); "what did you learn"
and the forget/tidy lines are not taken. Real sentence encoder, real runtime, no model. Run:  PYTHONIOENCODING=utf-8 python tests/tst_memdesk.py"""
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_MEMORY_DIR", tempfile.mkdtemp())
import featurerig  # noqa: E402
import tst_wondering as tw  # noqa: E402
from src.daemon.memory import memdesk  # noqa: E402

check = tw.check


def main():
    print("\n=== M1. Parsing ===")
    P = memdesk.parse
    check("know / remember / hold / have-got with a topic", [P(t) for t in ["what do you know about pipes", "what do you remember about my conspiracy theory", "what do you hold on logic gates", "what have you got on FPGAs"]]
          == [("know", "pipes"), ("know", "my conspiracy theory"), ("know", "logic gates"), ("know", "FPGAs")], str([P(t) for t in ["what do you know about pipes", "what have you got on FPGAs"]]))
    check("no topic", P("what do you know") == ("know", "") and P("what do you remember?") == ("know", ""))
    check("think", P("what do you think about my idea") == ("think", "my idea") and P("what do you think about it") is None)
    check("about me / yourself and ordinary talk are not the front desk", all(P(t) is None for t in ["what do you know about me", "what do you know about yourself", "what did you learn", "I know a lot about cars", "forget linux pipes"]))
    rt, took, f = featurerig.rig()
    rt.cfg.corpus_path = os.path.join(tempfile.mkdtemp(), "corpus.jsonl")
    st = rt._learn_store()
    for k, s in [("logic gates", "Logic gates combine binary inputs into one output."), ("fpgas", "An FPGA is a chip you can rewire."), ("pipes", "A pipe passes one program's output to another.")]:
        st.items[k] = {"summary": s, "source": "Wikipedia", "at": time.time() - 3600}
    rt.notes.keep_note("my conspiracy theory: the moon landing was staged", time.time())
    rt.notes.keep_note("buy flour", time.time())
    print("\n=== M2. The topic-less question asks which store ===")
    used, out = rt.say("what do you know")
    check("counts per store and 'which', no model", not used and "I hold" in out[-1] and "things you taught me" in out[-1] and "notes" in out[-1] and "Which" in out[-1], out[-1])
    used, out = rt.say("2")
    check("a number answers it: the notes, with the source", not used and out[-1].startswith("From your notes") and "conspiracy" in out[-1], out[-1])
    rt.say("what do you remember")
    used, out = rt.say("the lessons")
    check("a name answers it too", not used and out[-1].startswith("From what you taught me") and "logic gates" in out[-1], out[-1])
    print("\n=== M3. One resolver, whatever the wording, with the source ===")
    for said in ["what do you remember about my conspiracy theory", "what do you know about conspiracy theory", "what have you got on conspiracy theory"]:
        took.clear()
        used, out = rt.say(said)
        check(f"{said!r} -> the note, 'from: your notes', no model", not used and "moon landing" in out[-1] and "(from: your notes)" in out[-1] and "_memdesk_request" in took, f"{took} {out[-1]}")
    used, out = rt.say("what do you know about logic gates")
    check("a lesson is said with where it was learned", "from Wikipedia" in out[-1] and "(from: learned)" in out[-1], out[-1])
    print("\n=== M4. 'what do you think about X' hands the model what is held ===")
    rt.brain.learned_note = ""
    took.clear()
    used, out = rt.say("what do you think about the conspiracy theory")
    check("the front desk does not answer it itself", not out or "(from:" not in out[-1], str(out[-1:]))
    note = str(getattr(rt.brain, "learned_note", "")) or ""
    check("and its note holds the gathered parts (or was used by the model call)", "moon landing" in note, f"used={used} note={note[:80]!r}")
    print("\n=== M5. Not taken ===")
    for said in ["what did you learn", "forget linux pipes", "clean up what you learned", "do you know where my keys are"]:
        took.clear()
        rt.say(said)
        check(f"{said!r} is not the front desk's", "_memdesk_request" not in took, str(took))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
