"""tst_mindread.py -- the mind read back (mindread.py): questions about what ASH holds are answered from the world model with their sources before the model is asked: the profile of the person,
the notes (or the plain fact there are none), an example / an explanation / a 'how' from what was learned, and the provenance structure of a reply. Real encoder, real runtime, no model.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_mindread.py"""
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_MEMORY_DIR", tempfile.mkdtemp())
import featurerig  # noqa: E402
import tst_wondering as tw  # noqa: E402
from src.daemon.memory import mindread  # noqa: E402

check = tw.check


def main():
    print("\n=== R1. Parsing ===")
    P = mindread.parse
    check("profile wordings", all(P(t) == ("profile", "") for t in ["whats your profile on me", "what's your profile on me?", "what is my profile", "describe me", "what do you think of me"]), str([P(t) for t in ["whats your profile on me", "describe me"]]))
    check("notes wordings", all(P(t) == ("notes", "") for t in ["what notes do i have", "list my notes", "show me my notes", "how many notes do i have"]))
    check("example / explain / how", P("give me an exaple of pipes") == ("example", "pipes") and P("give me an example") == ("example", "") and P("explain linux pipes") == ("explain", "linux pipes")
          and P("how does a pipe work") == ("howdo", "a pipe"))
    check("ordinary talk is not taken", all(P(t) is None for t in ["what is it", "what is the time", "how do you feel", "explain yourself", "what do you know about pipes", "hello there"]), str([P(t) for t in ["what is it", "how do you feel"]]))
    check("provenance kinds", [p["kind"] for p in mindread.provenance([("learned, from Wikipedia", "x"), ("your notes", "y")])] == ["held", "told"] and mindread.provenance([])[0]["kind"] == "general")

    print("\n=== R2. In the runtime ===")
    rt, took, f = featurerig.rig()
    rt.cfg.corpus_path = os.path.join(tempfile.mkdtemp(), "corpus.jsonl")
    used, out = rt.say("what notes do i have")
    check("no notes: said plainly, no model", not used and "no notes" in out[-1].lower(), out[-1])
    used, out = rt.say("whats your profile on me")
    check("a thin profile says it is thin, not 'Yes.'", not used and "nothing" in out[-1].lower() and out[-1] != "Yes.", out[-1])
    rt.notes.keep_note("buy flour", time.time())
    rt.notes.keep_note("my conspiracy theory: the moon landing was staged", time.time())
    used, out = rt.say("what notes do i have")
    check("notes listed", not used and "2 notes" in out[-1] and "flour" in out[-1], out[-1])
    used, out = rt.say("what is my profile")
    check("profile carries the notes", not used and "2 notes" in out[-1] and "only from what you told me" in out[-1], out[-1])
    st = rt._learn_store()
    st.items["linux pipes"] = {"summary": "A pipe passes one program's output to another. For example, ls | wc -l counts the files.", "source": "Wikipedia", "at": time.time() - 3600}
    used, out = rt.say("explain linux pipes")
    check("explain from what is learned, with its source", not used and "passes one program" in out[-1] and "Wikipedia" in out[-1], out[-1])
    used, out = rt.say("give me an example of linux pipes")
    check("an example from the held text", not used and "wc -l" in out[-1], out[-1])
    why = getattr(rt, "_last_why", {})
    check("the reply carries a sources structure", isinstance(why.get("sources_struct"), list) and why["sources_struct"][0]["kind"] == "held", str(why))
    used, out = rt.say("explain quantum chromodynamics")
    check("nothing held: the model answers", used, out[-1])
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    return 0 if tw.OK else 1


if __name__ == "__main__":
    sys.exit(main())
