"""tst_memrecall.py -- episodes and one recall over every store (memrecall.py): a partial cue finds the whole exchange, people and notes come with their source.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_memrecall.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
from src.daemon.memory.memrecall import Episodes  # noqa: E402

check = tw.check


def main():
    print("\n=== E1. Episodes ===")
    t = [1000.0]
    d = tempfile.mkdtemp()
    p = os.path.join(d, "ep.jsonl")
    eps = Episodes(p, clock=lambda: t[0])
    eps.add("I'm setting up my Raspberry Pi camera", "Nice -- which camera module?", "raspberry pi", "Code.exe", "model")
    t[0] += 60
    eps.add("what time is it", "It's 9.", "", "", "time")
    hits = eps.search("the pi camera thing")
    check("a partial cue finds the whole exchange", hits and "Raspberry Pi camera" in hits[0].text, str(hits))
    check("kept on disk and read back", Episodes(p).items and Episodes(p).items[0]["topic"] == "raspberry pi")
    eps.outcome(True)
    check("the outcome is kept on the last one", eps.items[-1].get("bad") is True)
    print("\n=== E2. Through the runtime ===")
    import tst_modellast as tm
    rt = tm.rig()
    rt.say("Linda is my sister.")
    rt.say("I'm building a weather station with my raspberry pi")
    used, said = rt.say("what do you remember about raspberry pi?")
    check("answered from memory, not the model", not used and said and "raspberry pi" in said[-1].lower() and "you said" in said[-1], str(said))
    used, said = rt.say("do you remember Linda")
    check("people come with what they are to you", said and "Linda is your sister" in said[-1], str(said))
    used, said = rt.say("what do you remember about quasars")
    check("nothing held: said plainly", said and "don't remember anything about quasars" in said[-1], str(said))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
