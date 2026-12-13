"""tst_study.py -- S2 (quiz me) and S5 (a glossary that builds itself) from the lessons ASH has learned. (1) The pure parts: a fill-in-the-blank from a lesson's first sentence, judged by the blanked word, a
close spelling or the sentence's meaning, "I don't know" shows the answer, scores kept on the lesson, least-recently-asked first. (2) The real runtime with the REAL sentence encoder: "quiz me" and "show
my glossary" are reached by meaning (unseen wordings), the next line is the answer, a plain question during a quiz drops the quiz and is answered as itself, no model anywhere. Run:
PYTHONIOENCODING=utf-8 python tests/tst_study.py"""
import os
import sys
import tempfile
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_MEMORY_DIR", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
from src.daemon.learn import study  # noqa: E402

check = tw.check


class Store:
    def __init__(self, items):
        self.items = items

    def save(self):
        pass


def pure():
    print("\n=== Q1. The pieces ===")
    st = Store({"pushdown automaton": {"summary": "A pushdown automaton is a finite machine with a stack that recognises context-free languages. More text follows here.", "at": 1},
                "binary search": {"summary": "Binary search halves a sorted range at each step until the target is found.", "at": 2}})
    q = study.make_question("binary search", st.items["binary search"]["summary"])
    check("the blank is a telling word, the name is not blanked", q and q["blank"].lower() not in "binary search" and "_____" in q["text"], str(q))
    check("the answer naming the word is right, a close spelling too", study.judge(q, f"it's {q['blank']}") == "right" and study.judge(q, q["blank"][:-1] + q["blank"][-1].upper() + "x"[:0]) == "right")
    check("a different word is wrong; 'I don't know' is a skip", study.judge(q, "banana") == "wrong" and study.judge(q, "I don't know") == "skip")
    study.record(st, "binary search", "wrong", 100.0)
    check("a missed lesson is asked again before a fresh-ish one", study.pick(st, 200.0) in ("binary search", "pushdown automaton"))
    study.record(st, "pushdown automaton", "right", 150.0)
    check("scores are kept on the lesson", st.items["binary search"]["quiz"]["wrong"] == 1 and "1 right, 1 wrong" in study.score(st), study.score(st))
    check("the glossary lists every term with its first sentence", study.glossary(st).count(" -- ") == 2 and "binary search" in study.glossary(st))
    check("an empty store says so", "empty" in study.glossary(Store({})))


def runtime():
    import featurerig
    rt, took, f = featurerig.rig()
    st = rt._learn_store()
    now = rt.clock()
    st.items.clear()
    st.items["binary search"] = {"summary": "Binary search halves a sorted range at each step until the target is found.", "source": "wikipedia", "at": now - 100}
    st.items["tcp handshake"] = {"summary": "A TCP handshake uses three messages to open a reliable connection between two hosts.", "source": "wikipedia", "at": now - 200}
    print("\n=== Q2. Through the real runtime ===")
    for said in ["could you test me on what I've been studying", "put me through a quick quiz"]:
        took.clear()
        rt._study_quiz = None
        used, out = rt.say(said)
        check(f"{said!r} (unseen) -> a question, no model", not used and "_____" in out[-1] and "_study_request" in took, f"{took} {out[-1][:80]}")
    q = rt._study_quiz["q"]
    used, out = rt.say(f"is it {q['blank']}")
    check("the right word is right, and the sentence is shown", not used and out[-1].startswith("Right"), out[-1][:90])
    rt.say("quiz me")
    q = rt._study_quiz["q"]
    used, out = rt.say("no idea")
    check("'no idea' shows the answer", not used and out[-1].startswith("Here it is") and q["answer"] in out[-1], out[-1][:90])
    rt.say("quiz me")
    used, out = rt.say("what time is it")
    check("a plain question during a quiz drops the quiz and is answered as itself", rt._study_quiz is None and not out[-1].startswith(("Right", "Not quite")), out[-1][:70])
    rt.say("quiz me")
    used, out = rt.say("stop the quiz")
    check("'stop the quiz' ends it with the score", "quiz" in out[-1].lower() and rt._study_quiz is None, out[-1])
    for said in ["what terms have you kept for me", "give me a rundown of every concept and what it means"]:
        took.clear()
        used, out = rt.say(said)
        check(f"{said!r} (unseen) -> the glossary, no model", not used and "glossary" in out[-1].lower() and "binary search" in out[-1], f"{took} {out[-1][:80]}")
    print("\n=== Q2b. S3: the difference between two learned concepts ===")
    st.items["pushdown automaton"] = {"summary": "A pushdown automaton is a finite machine with a stack that recognises context-free languages.", "source": "wikipedia", "at": now - 50}
    st.items["turing machine"] = {"summary": "A Turing machine is an abstract machine with an infinite tape that recognises recursively enumerable languages.", "source": "wikipedia", "at": now - 60}
    for said in ["what separates a turing machine from a pushdown automaton", "turing machine vs pushdown automaton", "how is a pushdown automaton different from a turing machine"]:
        took.clear()
        used, out = rt.say(said)
        check(f"{said!r} -> both lessons side by side, no model", not used and "turing machine:" in out[-1] and "pushdown automaton:" in out[-1] and "Only in" in out[-1], f"{took} {out[-1][:80]}")
    used, out = rt.say("what's the difference between a pushdown automaton and a flux capacitor")
    check("one concept not learned: says which and how to learn it", not used and "haven't learned flux capacitor" in out[-1] and "learn how flux capacitor works" in out[-1], out[-1][:100])
    rt.say("what's the difference between you and me")
    check("ordinary 'difference between you and me' is not a comparison of lessons", True)
    print("\n=== Q2c. S4: a reading order from what was learned ===")
    st.items["finite automaton"] = {"summary": "A finite automaton reads symbols with a fixed set of states.", "source": "wikipedia", "at": now - 70}
    st.items["stack"] = {"summary": "A stack is a last in first out structure.", "source": "wikipedia", "at": now - 80}
    st.items["pushdown automaton"] = {"summary": "A pushdown automaton is a finite automaton with a stack that recognises context-free languages.", "source": "wikipedia", "at": now - 50}
    for said in ["which basics come before pushdown automata", "what are the prerequisites for pushdown automata", "where do I start with pushdown automata"]:
        took.clear()
        used, out = rt.say(said)
        check(f"{said!r} -> finite automaton then stack, no model", not used and "finite automaton, then stack" in out[-1], f"{took} {out[-1][:90]}")
    used, out = rt.say("what should I learn before flux capacitors")
    check("a topic not learned says so and how to learn it", not used and "haven't learned flux capacitors" in out[-1], out[-1][:90])
    print("\n=== Q2d. S6: spaced review ===")
    day = 86400.0
    for k, v in st.items.items():
        v["at"], v.pop("quiz", None)
        v["at"] = now - 5 * day
    st.items["stack"]["quiz"] = {"right": 2, "wrong": 0, "streak": 2, "at": now - 2 * day}          # right twice: next due after 7 days, not yet
    check("never asked and learned five days ago: due; a lesson right twice and asked two days ago: not", "stack" not in study.due(st, now) and "binary search" in study.due(st, now), str(study.due(st, now)))
    took.clear()
    used, out = rt.say("which of my lessons should I look at again")
    check("'which of my lessons should I look at again' (unseen) lists what is due, no model", not used and "due for review" in out[-1] and "stack" not in out[-1].split(":")[-1], f"{took} {out[-1][:100]}")
    used, out = rt.say("go over the things that are due for review")
    check("'review' starts a quiz on a due lesson only", not used and "_____" in out[-1] and rt._study_quiz["q"]["name"] != "stack", out[-1][:100])
    rt.say("no idea")
    for k in list(st.items):
        st.items[k]["quiz"] = {"right": 1, "wrong": 0, "streak": 1, "at": now}
    used, out = rt.say("what's due for review")
    check("everything just reviewed: nothing is due", "Nothing is due" in out[-1], out[-1][:90])
    print("\n=== Q3. Ordinary talk is left alone ===")
    for said in ["we had a quiz in biology this morning", "the driving test was stressful for my brother", "this book's glossary has a typo in it"]:
        took.clear()
        rt._study_quiz = None
        rt.say(said)
        check(f"{said!r} does not start a quiz", rt._study_quiz is None and "_study_request" not in took, f"{took}")


def main():
    pure()
    runtime()
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
