"""tst_topicstack.py -- M2 of the Mind design: the conversation's working memory. (1) the stack: most recent first, a mentioned subject is promoted not duplicated, five at most, fading after ten minutes, the latest belief kept. (2) on the
runtime with the real encoder: the 14:54 conversation -- after the belief about neural networks, 'What do you think?' and 'my conspiracy theory' are read against it; after a different subject the stack moves on; a feeling or a bit of
chatter does not push anything. Run:  PYTHONIOENCODING=utf-8 python tests/tst_topicstack.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_MEMORY_DIR", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
from src.daemon.nlu import topicstack  # noqa: E402

check = tw.check
BELIEF = "I believe ... my conspiracy theory, that LMs, or really the idea of a neural network, is the most inefficient way to solve a problem ever."


def main():
    print("\n=== T1. The stack ===")
    t = [0.0]
    s = topicstack.Stack(clock=lambda: t[0])
    s.push("neural network", "hypothesis", "is the most inefficient way")
    s.push("matrix multiplication")
    check("most recent first", s.topics() == ["matrix multiplication", "neural network"], str(s.topics()))
    s.push("neural network")
    check("a mentioned subject is promoted, not duplicated", s.topics() == ["neural network", "matrix multiplication"], str(s.topics()))
    check("the latest belief is kept", (s.claim() or {}).get("topic") == "neural network" and "inefficient" in (s.claim() or {}).get("claim", ""), str(s.claim()))
    for x in ["a", "b", "c", "d", "e", "f"]:
        s.push(x + x)
    check("five at most", len(s.topics()) == 5 and s.top() == "ff", str(s.topics()))
    t[0] = 601.0
    check("it fades after ten minutes", s.topics() == [] and s.claim() is None, str(s.topics()))
    print("\n=== T2. On the runtime: the 14:54 conversation ===")
    import featurerig
    rt, took, f = featurerig.rig()
    rt.cfg.corpus_path = os.path.join(tempfile.mkdtemp(), "corpus.jsonl")
    rt.say(BELIEF)
    check("after the belief the conversation is about the neural network", "neural network" in rt._topic_stack[:1], str(rt._topic_stack))
    rt.say("What do you think?")
    check("'What do you think?' is read against it", rt._last_reading.act == "opinion" and rt._last_reading.focus == "neural network", rt._last_reading.brief())
    rt.say("What do you think about my idea and my conspiracy theory?")
    check("'my idea and my conspiracy theory' is the same claim", rt._last_reading.focus == "neural network" and rt._last_reading.refers_to_claim, rt._last_reading.brief())
    check("the belief is still on the stack, with its claim", (rt._tstack.claim() or {}).get("topic") == "neural network", str(rt._tstack.claim()))
    rt.say("how does a diesel engine work")
    check("a new subject goes on top, the old one stays below", rt._topic_stack[0] != "neural network" and "neural network" in rt._topic_stack, str(rt._topic_stack))
    before = list(rt._topic_stack)
    rt.say("You're so smart yet so fucking dumb")
    check("a feeling pushes nothing", rt._topic_stack == before, str(rt._topic_stack))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
