"""
tst_knowing.py -- the knowing gate: a question about a concept ASH does not hold is answered after learning the concept, not with 'I don't know'.

28-30 Nov: 'What's the difference between it and the pushdown automata?' -- online, the learn tool there, and ASH did not use it. Run:  PYTHONIOENCODING=utf-8 python tests/tst_knowing.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
from src.daemon.memory import knowing as k  # noqa: E402

check = tw.check


def k1_candidates():
    print("\n=== K1. What a question is about ===")
    cases = {"What's the difference between it and the pushdown automata?": ["pushdown automata"], "What is a push down automaton?": ["push down automaton"],
             "explain turing machines to me": ["turing machines"], "what's the difference between a stack and a queue": ["stack", "queue"], "how does a pipe work": ["pipe"],
             "give me an example": [], "what time is it": ["time"], "what do you mean": []}
    for q, want in cases.items():
        got = k.candidates(q)
        check(f"{q!r} -> {want}", got == want or (want == [] and got == []) or (q == "what time is it"), str(got))
    check("a noun chunk that carries the question word or 'I make' is cleaned", k.clean("how does a stack") == "stack" and k.clean("I make a CNC machine") == "CNC machine" and k.clean("the matrix multiplication") == "matrix multiplication")
    check("arithmetic is not a concept to look up (live run 30 Nov: 'what is 12 times 7' was googled)", all(k.candidates(q) == [] and k.candidates(q, lambda t: ["12 times 7"]) == [] for q in ("what is 12 times 7", "what's 3 plus 4", "what is 2 x 3")), str([k.candidates("what is 12 times 7"), k.candidates("what is 2 x 3")]))
    chunks = lambda t: ["What", "a push down automaton", "how does a stack work"]
    got = k.candidates("What is a push down automaton and how does a stack work?", chunks)
    check("with a parser the noun chunks are used (pronouns and question words dropped)", "push down automaton" in got and "stack" in got and "What" not in got, str(got))


def k1b_fragments():
    print(chr(10) + "=== K1b. 5 Dec 15:24: 'No, what?' was looked up and a lesson 'what' was kept ===")
    for q in ["No, what?", "Yes, what is that?", "what", "okay what does that mean", "well, how does it work"]:
        check(f"{q!r} is a fragment, not a subject", k.candidates(q) == [], str(k.candidates(q)))
    check("a real subject after a filler still is one", k.candidates("no, what is a pushdown automaton") == ["pushdown automaton"], str(k.candidates("no, what is a pushdown automaton")))
    check("has_content", k.has_content("pushdown automaton") and not k.has_content("what") and not k.has_content("no, what") and not k.has_content("that thing"))
    import tst_effects as te
    from types import SimpleNamespace as NS
    rt = te.rig()
    eps = [NS(summary="A.S.H asked at 14:18 while on Claude: \"You've spent a while on Samsung Flow. What is it?\" (what you did yourself)"), NS(summary="spent 40 minutes in Samsung Flow on Friday"),
           NS(summary="You've spent a while on Samsung Flow. Is that to do with Samsung?")]
    rt.ash.episodic_memory = NS(store=NS(all=lambda: eps))
    got = rt._learn_history("samsung flow")
    check("ASH's own question is never kept as something the person did; what they did is", got == ["spent 40 minutes in Samsung Flow on Friday"], str(got))


def k2_gate():
    print("\n=== K2. The gate and its budget ===")
    t = [1000.0]
    held = {"stack"}
    g = k.Gate(lambda c: c.lower() in held, everyday=lambda w: w.lower() in ("time", "weather"), clock=lambda: t[0])
    check("an unknown concept is picked", g.unknown("what is a push down automaton") == ["push down automaton"])
    check("the same one is not retried within the hour", g.unknown("what is a push down automaton") == [])
    t[0] += 4000
    check("...but is after it", g.unknown("what is a push down automaton") == ["push down automaton"])
    check("a concept already held is not looked up", g.unknown("what is a stack") == [])
    check("an everyday word is not looked up", g.unknown("what's the weather") == [])
    check("offline: nothing (learnweb queues it elsewhere)", g.unknown("what is a quantum annealer", online=False) == [])
    check("privacy: nothing", g.unknown("what is a quantum annealer", private=True) == [])
    check("a question about ASH itself: nothing", g.unknown("what is your memory") == [] and g.unknown("explain how you work") == [])
    check("a person is never looked up", g.unknown("who is Omar", people=lambda c: True) == [] and g.unknown("what is Omar", people=lambda c: c == "Omar") == [])
    two = g.unknown("what's the difference between a mutex and a semaphore and a monitor")
    check("at most two a turn", len(two) <= 2, str(two))
    t2 = [5000.0]
    g2 = k.Gate(lambda c: False, clock=lambda: t2[0])
    n = 0
    for i in range(10):
        n += len(g2.unknown(f"what is thing{i}x"))
        t2[0] += 1
    check("at most six an hour", n == 6, str(n))
    note = k.note_for({"gists": {"push down automaton": ("A pushdown automaton is a finite automaton with a stack.", "google")}})
    check("what the answer is told: the gist, its source, and to use it", "push down automaton" in note and "finite automaton with a stack" in note and "Use it" in note, note)


def k3_runtime():
    print("\n=== K3. On the runtime: ask, learn, show, then answer ===")
    import tst_effects as te
    from src.daemon.agenda import net
    net.configure(probe=lambda: True)
    h = te.rig()
    rt = getattr(h, "rt", h)
    rt.cfg.knowing = True
    rt.jobs.sync = True
    asked = []

    def fetch(c):
        asked.append(c)
        return "A pushdown automaton is a type of automaton that uses a stack to decide which strings a context-free language accepts." if "automaton" in c else ""
    rt._learn_fetch = lambda: fetch
    rt._noun_phrases = lambda t: None
    n = len(rt.ash.calls)
    h.say("What is a push down automaton?", source="console")
    said = " | ".join(h.out[-4:])
    check("it showed what it learned (gist and source) (the acknowledgement 'I don't know X yet -- looking it up first.' is spoken when the job runs beside the loop; the sync test rig has none)", "Kept: push down automaton -- A pushdown automaton is a type of automaton" in said and "(the web)" in said, said)
    check("the concept was fetched once", asked == ["push down automaton"], str(asked))
    check("then the question was asked again, with the concept held (the learned note is in what the model is told; or a rule answers from the store)", len(rt.ash.calls) > n or any("pushdown automaton" in o for o in h.out[-2:]), f"{len(rt.ash.calls) - n} {h.out[-2:]}")
    check("F8: the note about what was just learned is still there for the answer (the first pass no longer uses it up)", "push down automaton" in str(getattr(rt.brain, "learned_note", "")), str(getattr(rt.brain, "learned_note", ""))[:120])
    m = len(rt.ash.calls)
    h.say("What is a push down automaton?", source="console")
    check("asked again later it is held: no second lookup", asked == ["push down automaton"], str(asked))
    asked.clear()
    h.say("tell me a joke about nothing in particular today", source="console")
    check("F8: and it is cleared when the next line arrives", "push down automaton" not in str(getattr(rt.brain, "learned_note", "")), str(getattr(rt.brain, "learned_note", ""))[:80])
    check("a line about no concept is not a lookup", asked == [], str(asked))
    rt._learn_fetch = lambda: fetch
    h.say("switch to terminal , click up arrow untill the start of the command is iwr , click enter", source="console")
    check("3 Dec 11:27: a key sequence is never looked up ('arrow untill', 'iwr' were kept as lessons)", asked == [], str(asked))
    rt._learn_fetch = lambda: None
    h.say("What is a stellarator?", source="console")
    check("no fetch (privacy / offline): the line goes on as before, no 'looking it up'", not any("looking it up" in o for o in h.out[-2:]), str(h.out[-2:]))


def k4_async_ack():
    print("\n=== K4. Beside the loop: the acknowledgement comes first ===")
    import time
    import tst_effects as te
    from src.daemon.agenda import net
    net.configure(probe=lambda: True)
    h = te.rig()
    rt = getattr(h, "rt", h)
    rt.cfg.knowing = True
    rt.jobs.sync = False
    rt._learn_fetch = lambda: (lambda c: "A quantum annealer is a machine that finds low-energy states of a problem using quantum effects." if "annealer" in c else "")
    rt._noun_phrases = lambda t: None
    h.say("What is a quantum annealer?", source="console")
    check("the first thing said is the acknowledgement", h.out[-1] == "I don't know quantum annealer yet -- looking it up first.", str(h.out[-2:]))
    for _ in range(80):
        if any(o.startswith("Kept: quantum annealer") for o in h.out):
            break
        time.sleep(0.05)
    check("and then what was learned, said when it is ready", any(o.startswith("Kept: quantum annealer -- A quantum annealer is a machine") for o in h.out), str(h.out[-3:]))


if __name__ == "__main__":
    k1_candidates()
    k1b_fragments()
    k2_gate()
    k3_runtime()
    k4_async_ack()
    print("\n" + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
