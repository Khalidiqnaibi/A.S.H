"""tst_lessons.py -- learning made useful (ideas-2026-12-01 items 16-19): a long lesson is said as three useful things then 'more?'; 'learn ... and list me ideas for projects' is learn then a list (also a
pipe stage, using the maker profile); 'teach me X' = learn + first quiz question at the next free moment + spaced review; a memory status one-liner. Real sentence encoder, no model, no network. Run:
PYTHONIOENCODING=utf-8 python tests/tst_lessons.py"""
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_MEMORY_DIR", tempfile.mkdtemp())
import featurerig  # noqa: E402
import tst_wondering as tw  # noqa: E402
from src.daemon.learn import lessons, learnweb, maker
from src.daemon.nlu import pipeline  # noqa: E402

check = tw.check
FPGA = ("An FPGA is a chip whose logic can be rewired after it is made. It is programmed with a hardware description language. For example, you can turn one into a small CPU. "
        "It needs a clock and a power supply to run. Designs are loaded from a flash chip at start. They are faster than a microcontroller for parallel work.")


def main():
    print("\n=== N1. Three useful things, then more ===")
    lines, rest = lessons.three(FPGA)
    check("what it is, an example, a prerequisite", len(lines) == 3 and lines[0].startswith("What it is: An FPGA") and lines[1].startswith("Example:") and lines[2].startswith("Needs:"), str(lines))
    check("the rest is kept for 'more'", "flash chip" in rest and "faster" in rest and "rewired" not in rest)
    check("a short lesson is left as it was", lessons.three("A stack is a pile. It is last in first out.") == ([], ""))
    said = learnweb.gist_line("fpgas", FPGA, "google")
    check("the gist line says the three and offers more", "Example:" in said and "Needs:" in said and said.endswith("Say “more” for the rest"), said)
    check("'more' wordings", all(lessons.asks_more(t) for t in ["more", "tell me more", "go on", "okay, the rest"]) and not lessons.asks_more("more tea please"))
    print("\n=== N2. Learn, then list ideas ===")
    check("the ideas clause is split off", lessons.strip_ideas("how to use FPGAs and list me ideas for projects") == ("how to use FPGAs", True) and lessons.strip_ideas("how a stack works") == ("how a stack works", False))
    mk = maker.Maker(None)
    mk.have(["servo", "old phone"])
    mk.cant_get("imported modules")
    mk.budget(20)
    out = lessons.ideas(FPGA, mk)
    check("ideas use the lesson's topic, the parts on hand, the budget and what cannot be got", "FPGA" in out and "servo" in out and "budget of 20" in out and "imported modules" in out, out)
    st = pipeline.match_stage("list me ideas for projects")
    check("and it is a pipe stage taking text", st is not None and st.name == "list_ideas" and st.takes == "text" and st.gives == "text", str(st))
    print("\n=== N3. Teach me X ===")
    check("parse", lessons.teach_topic("teach me about logic gates") == "logic gates" and lessons.teach_topic("teach me how to use pipes") == "use pipes" and lessons.teach_topic("teach me") is None)
    rt, took, f = featurerig.rig()
    rt.cfg.corpus_path = os.path.join(tempfile.mkdtemp(), "corpus.jsonl")
    sub = []
    orig_submit, orig_sink = rt.submit, rt.response_sink
    rt.submit = lambda e: (sub.append(e), orig_submit(e))[1]
    used, out = rt.say("teach me about logic gates")
    check("it starts the lesson as a learn line and says a first question will follow", any(e.text == "learn about logic gates" for e in sub) and "first question" in out[-1], f"{[e.text for e in sub]} {out[-1:]}")
    st = rt._learn_store()
    st.items["logic gates"] = {"summary": "A logic gate is a device that combines binary inputs into a single output signal.", "source": "google", "at": time.time()}
    rt._teach_due = (["logic gates"], time.time())
    sent = []
    rt.response_sink = lambda text, meta=None: sent.append(text)
    rt._is_free_moment = lambda now: False
    rt._teach_step(time.time())
    check("not asked while the user is busy", not sent)
    rt._is_free_moment = lambda now: True
    rt._teach_step(time.time())
    check("the first question at the next free moment, and the quiz is open for the answer", sent and sent[0].startswith("Ready for the first question?") and rt._study_quiz is not None, str(sent))
    print("\n=== N4. Memory status ===")
    rt.response_sink = orig_sink
    rt._tips_on = False
    rt._learn_more = ("They are faster for parallel work.", time.time())
    used, out = rt.say("more")
    check("'more' says the rest of the lesson", out and out[-1] == "They are faster for parallel work.", str(out[-1:]))
    rt.notes.keep_note("buy flour", time.time())
    used, out = rt.say("memory status")
    check("one line: lessons, notes, people, rules, unreviewed", not used and out[-1].startswith("I hold ") and "lesson" in out[-1] and "note" in out[-1] and "unreviewed" in out[-1], out[-1])
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
