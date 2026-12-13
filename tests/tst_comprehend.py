"""tst_comprehend.py -- M1 of the Mind design: a line is READ before anything is chosen from it. The lines are the real ones of 28 Nov - 1 Dec (the 14:54-15:17 hypothesis conversation, the stray ones of 1 Dec). (1) the pure reading: the act, the
topics (claim words like 'idea' and 'way' are not topics), the stance of a belief, the focus carried from the conversation, the gaps. (2) on the runtime: a belief or a remark is never looked up (the 14:54 'really the idea' mistake), a question
about an unknown concept still is. No model, real sentence encoder for the runtime part. Run:  PYTHONIOENCODING=utf-8 python tests/tst_comprehend.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_MEMORY_DIR", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
from src.daemon.nlu import comprehend  # noqa: E402

check = tw.check
NN = ("neural network",)
BELIEF = "I believe ... my conspiracy theory, that LMs, or really the idea of a neural network, is the most inefficient way to solve a problem ever."
IDEA = "My idea is that we need a better neural network that is a simulation of the human neurons"


def main():
    print("\n=== R1. The act ===")
    for text, want in [(BELIEF, "hypothesis"), (IDEA, "hypothesis"), ("What do you think?", "opinion"), ("What do you think about my idea and my conspiracy theory?", "opinion"),
                       ("What do you remember about my conspiracy theory about the neural network?", "question"), ("What can you tell me about your memory structure?", "question"),
                       ("Give me an example", "command"), ("You're so smart yet so fucking dumb", "feeling"), ("No, you didn't go back", "correction"), ("what time is it", "question"),
                       ("how do I teach you a concept", "question"), ("maybe it would be cheaper to buy the board locally", "hypothesis"), ("the meeting went well today", "statement")]:
        r = comprehend.read(text, stack=NN)
        check(f"{text[:55]!r} is {want}", r.act == want, f"{r.act} {r.about}")
    check("chatter said to the room", comprehend.read("Good luck.", addressed=False).act == "chatter")
    check("a short answer to what ASH asked", comprehend.read("the second one", pending=True).act == "answer")
    print("\n=== R2. What it is about ===")
    r = comprehend.read(BELIEF)
    check("the belief is about the neural network, not about 'idea', 'theory' or 'way'", "neural network" in r.about and not any(w in " ".join(r.about).split() for w in ("idea", "theory", "way", "conspiracy")), str(r.about))
    check("the belief has a stance: the user's, fairly strong, positive", r.stance.get("holder") == "user" and r.stance.get("strength", 0) >= 0.65 and r.stance.get("polarity") == 1 and "inefficient" in r.stance.get("claim", ""), str(r.stance))
    check("the maybe is weaker", comprehend.read("maybe I think a neural network might be the wrong tool for this", stack=NN).stance.get("strength", 1) < 0.65 or comprehend.read("maybe I think a neural network might be the wrong tool for this").act != "hypothesis")
    r = comprehend.read(IDEA, knows=lambda t: "neuron" not in t and "simulation" not in t)
    check("what ASH holds nothing on is a gap it may offer to look up: the human neurons", r.gaps == ["human neurons"], f"{r.about} {r.gaps}")
    r = comprehend.read("What can you tell me about your memory structure?")
    check("'your memory structure' is about ASH's own memory, not the machine's RAM", r.about_self and "memory structure" in r.about, f"{r.about} {r.about_self}")
    print("\n=== R3. The focus is carried from the conversation ===")
    for text, stack, want in [("What do you think?", NN, "neural network"), ("What do you think about my idea and my conspiracy theory?", NN, "neural network"),
                              ("What do you remember about my conspiracy theory about the neural network?", NN, "neural network"), ("Give me an example", ("matrix multiplication",), "matrix multiplication"),
                              ("why", ("pushdown automaton",), "pushdown automaton"), ("what is a pushdown automaton", NN, "pushdown automaton")]:
        r = comprehend.read(text, stack=stack)
        check(f"{text[:48]!r} -> focus {want!r}", r.focus == want, f"{r.focus} {r.about}")
    r = comprehend.read("What do you think?")
    check("with nothing before it, 'What do you think?' asks about what", r.ask == "About what?", r.ask)
    print("\n=== R4. On the runtime: a belief is never looked up, a question about an unknown concept still is ===")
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
        return "A pushdown automaton is a type of automaton that uses a stack." if "automaton" in c else "Something."
    rt._learn_fetch = lambda: fetch
    rt._noun_phrases = lambda t: None
    for said in [BELIEF, IDEA, "Good luck.", "You're so smart yet so fucking dumb"]:
        asked.clear()
        h.say(said, source="console")
        check(f"{said[:50]!r}: nothing is looked up", asked == [], str(asked))
    asked.clear()
    h.say("What is a push down automaton?", source="console")
    check("a question about an unknown concept still is", asked == ["push down automaton"], str(asked))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
