"""tst_thinking.py -- T2: thinking out loud. (1) The pure parts: the points that carry the most, in the order said; the open questions. (2) The real runtime with the REAL sentence encoder: "let me think out loud"
starts it (an unseen wording), what is said afterwards is kept and NOT answered (no model, nothing said), "summarise what I just said" gives the points and the open questions, "note that as an idea" keeps the last
stretch, "I'm done thinking" ends it and ASH answers again; a line that starts with ASH's name is still a request; outside the mode nothing is captured and ordinary talk about thinking is left alone.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_thinking.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_MEMORY_DIR", tempfile.mkdtemp())
import featurerig  # noqa: E402
import tst_wondering as tw  # noqa: E402
from src.daemon.companion import thinking  # noqa: E402

check = tw.check
SPEECH = ["I think the pushdown automaton needs a stack because the stack remembers the opening brackets.",
          "The stack is the whole point of the pushdown automaton, without the stack it is just a finite automaton.",
          "Maybe the turing machine is the next step, I'm not sure how the tape changes things.",
          "What if I build a small parser for brackets to see the stack working?",
          "Anyway my coffee is cold."]


def main():
    print("\n=== Y1. The pieces ===")
    pts = thinking.points(SPEECH, 2)
    check("the points are sentences about the recurring subject, in the order said", len(pts) == 2 and all("stack" in p.lower() for p in pts) and SPEECH.index(pts[0]) < SPEECH.index(pts[1]), str(pts))
    qs = thinking.open_questions(SPEECH)
    check("the open questions are the doubts and the 'what if'", any("not sure" in q for q in qs) and any("What if" in q for q in qs) and not any("coffee" in q for q in qs), str(qs))
    rt, took, f = featurerig.rig()
    d = tempfile.mkdtemp()
    rt.cfg.corpus_path = os.path.join(d, "corpus.jsonl")
    print("\n=== Y2. Through the real runtime ===")
    took.clear()
    used, out = rt.say("give me a few minutes to reason this through out loud")
    check("started (unseen wording), no model", not used and "keeping quiet" in out[-1] and rt._think.active, f"{took} {out[-1][:70]}")
    before = len(out)
    n_calls = len(rt.ash.calls)
    for s in SPEECH:
        rt.say(s)
    check("what is said is kept and nothing is said back, the model is not asked", len(rt.ash.calls) == n_calls and len(rt._think.lines) == len(SPEECH) and len(out) == before, f"{len(rt._think.lines)} {len(out) - before} {len(rt.ash.calls) - n_calls}")
    used, out = rt.say("ash, what time is it")
    check("a line that starts with ASH's name is still answered", len(rt._think.lines) == len(SPEECH) and bool(out) and out[-1] != "", out[-1][:60] if out else "")
    used, out = rt.say("what did my ramble boil down to")
    check("the summary (unseen wording): points and what is still open", not used and out[-1].startswith("The main points:") and "stack" in out[-1] and "Still open" in out[-1], out[-1][:200])
    used, out = rt.say("please file that away as an idea")
    check("'note that as an idea' keeps it", not used and out[-1].startswith("Noted as idea 1") and len(rt._ideas.items) == 1, out[-1])
    used, out = rt.say("that's everything, carry on as normal")
    check("ended: says how much was kept", not used and "I kept" in out[-1] and not rt._think.active, out[-1])
    n = len(rt._think.lines)
    rt.say("the sky is quite grey today")
    check("after it ended nothing is captured", len(rt._think.lines) == n)
    print("\n=== Y3. Outside the mode, and ordinary talk ===")
    for said in ["I was thinking about the exam all day", "she is thinking out loud again in the meeting", "my summary of the book was one page"]:
        n = len(rt._think.lines)
        rt.say(said)
        check(f"{said!r} does not start it", not rt._think.active and len(rt._think.lines) == n)
    used, out = rt.say("summarise that")
    check("a summary with no session says so or goes on, and does not invent points", not (out and out[-1].startswith("The main points")), out[-1][:60] if out else "")
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
