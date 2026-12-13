"""
tst_lecture.py -- JARVIS 18: lecture and meeting notes, only when asked, only what the microphone heard that was not said to ASH, in memory until the end, one note at the end with the action items and the questions.

Run:  PYTHONIOENCODING=utf-8 python tests/tst_lecture.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
from src.daemon.learn import lecture  # noqa: E402

check = tw.check


def heard(rt, text):
    """A line the microphone heard that was NOT said to ASH."""
    from src.senses.base import Modality, SensorEvent
    rt.submit(SensorEvent(source="microphone", modality=Modality.TEXT, text=text, addressed=False, salience=0.6, urgency=0.2))
    rt._tick()


def l1_unit():
    print(chr(10) + "=== L1. The session ===")
    s = lecture.Session(0.0)
    for t in ["Today we cover pushdown automata and stacks.", "A stack is last in first out.", "The homework is due on Friday, chapter 4 exercises.", "Why does a stack help here?", "um", "ok",
              "Don't forget the quiz next week.", "A stack is last in first out."]:
        s.add(t, 10.0)
    check("noise and a repeated line are not kept", s.count == 6, str(s.lines))
    check("action items: homework, due dates, quizzes, don't forget", len(s.items()) == 2 and any("due on Friday" in i for i in s.items()) and any("quiz next week" in i for i in s.items()), str(s.items()))
    check("questions are kept apart from the action items", s.questions() == ["Why does a stack help here?"], str(s.questions()))
    check("one body: count, action items, questions, the notes", s.body("Lecture notes").startswith("Lecture notes (6 lines). Action items:") and "Questions: Why does a stack help here?" in s.body() and "Notes: Today we cover" in s.body())
    check("it ends by itself after three hours", s.expired(3 * 3600.0 + 1) and not s.add("another line of the lecture", 3 * 3600.0 + 5))


def l2_runtime():
    print(chr(10) + "=== L2. By meaning, in the runtime ===")
    import tst_realclassifier as trc
    rt, took = trc.rig_with_encoder()
    rt.cfg.life_dir = tempfile.mkdtemp()
    check("nothing is kept before it is asked for", getattr(rt, "_lecture", None) is None)
    heard(rt, "The homework is due on Friday please read chapter four")
    check("a line heard before the mode is on is not kept anywhere", getattr(rt, "_lecture", None) is None)
    for said in ["take notes while I listen to this lecture", "start lecture notes"]:
        rt._lecture = None
        took.clear()
        used, out = rt.say(said)
        check(f"{said!r} starts it, says what is and is not kept, no model", not used and out and out[-1].startswith("Taking lecture notes") and "nothing leaves this machine" in out[-1] and rt._lecture is not None, f"model={used} took={took} {out[-1:]}")
    from src.daemon.nlu import dialogue
    check("the conversation card shows it is on", dialogue.card(rt)["lecture"]["on"] is True)
    for t in ["Today we cover pushdown automata and stacks and how they relate", "The homework is due on Friday, chapter four exercises", "Why does a stack help with nested parentheses?", "ok"]:
        heard(rt, t)
    rt.say("Ash, what time is it")
    check("what is said to ASH is not lecture", rt._lecture.count == 3 and not any("what time" in l for l in rt._lecture.lines), str(rt._lecture.lines))
    n = len(rt.notes.items) if hasattr(rt.notes, "items") else 0
    used, out = rt.say("that's the end of the lecture, give me the notes")
    check("stopped: one note kept, the action items and the question said, no model", rt._lecture is None and "Kept 3 lines as one note." in out[-1] and "Action items:" in out[-1] and "due on Friday" in out[-1] and "Questions that came up" in out[-1], f"{out[-1:]}")
    check("the note is in the notes", any("Lecture notes (3 lines)" in str(getattr(x, "said", x)) for x in (rt.notes.items if hasattr(rt.notes, "items") else [])), str(getattr(rt.notes, "items", "")[-1:]))
    used, out = rt.say("stop the lecture notes")
    check("stopping when it was not on says so", out[-1] == "I wasn't taking lecture notes.", out[-1])
    rt.say("start lecture notes")
    rt.privacy.pause("test")
    heard(rt, "a line said while privacy is on must never be kept")
    check("privacy on: nothing is kept and the mode ends", getattr(rt, "_lecture", None) is None)
    rt.privacy.resume()
    for said in ["I have a lecture tomorrow", "the lecture was boring", "stop the music"]:
        used, out = rt.say(said)
        check(f"{said!r} does not start it", getattr(rt, "_lecture", None) is None, str(out[-1:]))


if __name__ == "__main__":
    l1_unit()
    l2_runtime()
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
