"""
tst_claims.py -- M4: what the person says is kept as a claim by topic. 2 Dec 13:30 -> 13:35: 'I have a CBU on the working motherboard for an ARM chip for a phone' was said and five minutes later
'what did I tell you about my ARM chips and CPU' got 'You haven't told me anything'. 1 Dec 15:15: 'what do you remember about my conspiracy theory' returned a quote.

Run:  PYTHONIOENCODING=utf-8 python tests/tst_claims.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
import tst_effects as te  # noqa: E402
from src.daemon.memory.claims import Claims, sentences  # noqa: E402

check = tw.check


def c1_unit():
    print("\n=== C1. The store ===")
    check("a line's statements, without its questions", sentences("I have a CBU on the working motherboard for an ARM chip. How can I use it?") == ["I have a CBU on the working motherboard for an ARM chip."])
    path = os.path.join(tempfile.mkdtemp(), "claims.json")
    c = Claims(path, clock=lambda: 100.0)
    a = c.add("I have a CBU on the working motherboard for an ARM chip for a phone.", "arm chip")
    check("kept, found by topic with plurals ('arm chips')", a and len(c.for_topic("arm chips")) == 1 and c.for_topic("fpga") == [])
    check("the same sentence again strengthens, never duplicates", c.add("I have a CBU on the working motherboard for an ARM chip for a phone.", "arm chip") == a and c.items[a]["n"] == 2 and len(c.all()) == 1)
    check("too short to be a claim: nothing", c.add("hello there", "x") is None)
    check("it survives a restart", len(Claims(path).for_topic("arm chip")) == 1)
    check("a correction rewrites the claim it corrects", c.replace("I have a CBU on the working motherboard for an ARM chip for a phone.", "I have a CPU on the working motherboard for an ARM chip for a phone.")
          and "CPU" in c.for_topic("arm chip")[0]["text"] and len(c.all()) == 1)
    c.set_status(a, "challenged")
    check("a status shows in the description", "[challenged]" in Claims.describe(c.for_topic("arm chip")[0]))
    c.drop(a)
    check("a dropped claim is not found", c.for_topic("arm chip") == [])


def c2_runtime():
    print("\n=== C2. In the runtime ===")
    rt = te.rig()
    rt.cfg.life_dir = tempfile.mkdtemp()
    rt._claims_obj = None

    def say(t, addressed=True):
        rt.say(t, addressed=addressed)
        for _ in range(3):
            rt._tick()
    say("Ash, what do you think of this board?")           # ASH has spoken: what follows is part of that conversation even if the mic doubts it
    say("I have a CBU on the working motherboard for an ARM chip for a phone. How can I use this motherboard as a circuit and extend on it?", addressed=False)
    check("the statement was kept as a claim (not the question)", any("ARM chip" in c["text"] and "How can" not in c["text"] for c in rt._claims().all()), str(rt._claims().all()))
    say("I meant CPU.")
    check("'I meant CPU' rewrote the claim", any("CPU" in c["text"] for c in rt._claims().all()) and not any("CBU" in c["text"] for c in rt._claims().all()), str(rt._claims().all()))
    say("What did I tell you about my ARM chips and CPU?")
    check("asked five minutes later: the claim, not 'You haven't told me anything'", "haven't told me" not in rt.out[-1] and "ARM chip" in rt.out[-1] and rt.out[-1].startswith("You told me"), rt.out[-1])
    say("I believe that neural networks are the most inefficient way to solve a problem ever, my idea is a simulation of human neurons.")
    check("a belief is kept as a belief", any(c["kind"] == "belief" for c in rt._claims().all()), str(rt._claims().all()))
    say("What do you remember about my neural networks idea?")
    check("'what do you remember about my idea' gives the claim with who holds it", "You believe" in rt.out[-1] or "what you told me" in rt.out[-1], rt.out[-1][:200])


def c3_contradiction():
    print(chr(10) + "=== C3. A line that says the opposite of an older one challenges it ===")
    from src.daemon.memory.claims import Claims, contradicts
    check("negation flips it", contradicts("neural networks are inefficient for most things", "neural networks are not inefficient for most things"))
    check("a different number for the same words", contradicts("my dad is 50 years old", "my dad is 60 years old"))
    check("the same thing said again, or different things, is not a contradiction", not contradicts("neural networks are efficient", "neural networks are efficient") and not contradicts("my dad is 50 years old", "my sister is 30 years old") and not contradicts("I like tea in the morning", "I do not like coffee at night"))
    cl = Claims()
    a = cl.add("neural networks are inefficient for most tasks", topic="neural networks")
    b = cl.add("neural networks are not inefficient for most tasks", topic="neural networks")
    check("both are kept, the older is challenged and points at the newer", cl.items[a]["status"] == "challenged" and cl.items[b]["status"] == "open" and cl.items[b]["against"] == [a] and cl.opposed(a)[0]["id"] == b)
    check("the words say so", "you later said the opposite" in Claims.describe(dict(cl.items[a], id=a)) and "goes against something you said before" in Claims.describe(dict(cl.items[b], id=b)))


if __name__ == "__main__":
    c1_unit()
    c2_runtime()
    c3_contradiction()
    print("\n" + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
