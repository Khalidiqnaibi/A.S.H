"""tst_wishes.py -- T3: idea capture. "I want you to be able to ..." is kept as a request (a wish list in state), unless a feature of ASH's already does it (then it says which phrase to use); "what have I asked you
to add" lists them; "forget wish 2" drops one. Reached by meaning (unseen wordings) with the REAL sentence encoder through the real runtime, no model. Commands and ordinary wishes ("I want you to open notepad",
"I wish I could fly") are not captured. Run:  PYTHONIOENCODING=utf-8 python tests/tst_wishes.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_MEMORY_DIR", tempfile.mkdtemp())
import featurerig  # noqa: E402
import tst_wondering as tw  # noqa: E402
from src.daemon.memory import wishes  # noqa: E402

check = tw.check


def main():
    print("\n=== W1. The frames ===")
    check("'I want you to be able to X' / 'you should also be able to X' / 'I wish you could X' give X", wishes.capture("I want you to be able to read my emails aloud") == "read my emails aloud"
          and wishes.capture("you should also be able to track my gym days") == "track my gym days" and wishes.capture("I wish you could translate what I say") == "translate what I say")
    check("a command or a wish about oneself is not one", wishes.capture("I want you to open chrome") is None and wishes.capture("I wish I could fly") is None)
    rt, took, f = featurerig.rig()
    d = tempfile.mkdtemp()
    rt.cfg.corpus_path = os.path.join(d, "corpus.jsonl")
    print("\n=== W2. Through the real runtime ===")
    used, out = rt.say("I want you to be able to keep track of my gym days")
    check("kept as request 1, no model", not used and out[-1].startswith("Noted as request 1: keep track of my gym days"), out[-1])
    took.clear()
    used, out = rt.say("it would be handy if you could sort my holiday photos by place")
    check("an unseen wording is kept too (request 2)", not used and "Noted as request 2" in out[-1] and "_wish_request" in took, f"{took} {out[-1][:90]}")
    used, out = rt.say("I want you to be able to keep track of my gym days")
    check("the same wish said again is counted, not listed twice", "asked 2 times" in out[-1] and len(rt.wishes.items) == 2, out[-1])
    used, out = rt.say("I want you to be able to pause the music")
    check("something ASH already does is said so, with the phrase", not used and "I can already do that" in out[-1] and len(rt.wishes.items) == 2, out[-1])
    for said in ["what did I ask you to learn", "show me everything I've requested so far"]:
        took.clear()
        used, out = rt.say(said)
        check(f"{said!r} -> the list, no model", not used and "1. keep track of my gym days" in out[-1], f"{took} {out[-1][:80]}")
    used, out = rt.say("forget wish 1")
    check("a wish is dropped", out[-1].startswith("Dropped wish 1") and len(rt.wishes.items) == 1, out[-1])
    rt2, took2, f2 = featurerig.rig()
    rt2.cfg.corpus_path = os.path.join(d, "corpus.jsonl")
    rt2.say("I wish you could dim the lights when it gets dark")
    check("kept on disk across restarts", len(wishes.Wishes(os.path.join(d, "wishes.json")).items) >= 2)
    print("\n=== W3. Not wishes ===")
    for said in ["I wish I could fly like a bird", "she should be able to swim by summer", "I want you to open notepad", "it would be great if it stopped raining"]:
        n = len(rt.wishes.items)
        rt.say(said)
        check(f"{said!r} is not kept", len(rt.wishes.items) == n, str(rt.wishes.items[-1:]))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
