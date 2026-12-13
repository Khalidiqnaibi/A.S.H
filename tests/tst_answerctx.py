"""
tst_answerctx.py -- the context every answer reads: the person's mood, ASH's own, the room, the forecast from the past, and the needs; and what follows from them by rule (brief, ask first). The same state always
gives the same behaviour; the model is told in a line, and a frustrated person gets two plain sentences. Then in the runtime with the real encoder.

Run:  PYTHONIOENCODING=utf-8 python tests/tst_answerctx.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
from src.daemon.nlu import answerctx as cx  # noqa: E402
from src.daemon.learn import misslog as ml  # noqa: E402

check = tw.check


class Fl:
    def __init__(self, lab):
        self.lab = lab

    def label(self, now=None):
        return self.lab


def c1_pure():
    print(chr(10) + "=== C1. The state, and what follows from it ===")
    check("mood from the line and from how the last answers landed", cx.user_mood("you are so useless", []) == "frustrated" and cx.user_mood("ok", ["corrected", "repeated", "continued"]) == "frustrated"
          and cx.user_mood("I'm so tired today", []) == "tired" and cx.user_mood("this is broken again", []) == "low" and cx.user_mood("thanks that's perfect", []) == "upbeat" and cx.user_mood("what time is it", []) == "ok")
    check("the room: tense when the lines are mostly negative, upbeat when positive, else calm", cx.room_tone(["this is awful", "so slow and broken", "ok"]) == "tense" and cx.room_tone(["great", "thanks, awesome"]) == "upbeat"
          and cx.room_tone(["open the file", "what is a pipe"]) == "calm")
    log = ml.MissLog(clock=lambda: 1000.0)
    for i in range(6):
        log.open("question", ["files"], 1000.0 + i)
        log.route("model", 1001.0 + i)
        log.settle("no that's wrong", "correction", 1002.0 + i)
    c = cx.build("what is in my files", ["files"], [], log, Fl("sleepy"), 1000.0, "question", ["files"])
    check("a kind of line that keeps going badly through the model: ask first, and the model is told", c.ask_first and "ask one short question" in c.note() and c.forecast["route"] == "model", c.trace())
    cs = cx.build("what is in my files", [], [], None, Fl("sleepy"), 1000.0, "question", [])
    check("ASH's own mood is part of it", cs.ash == "sleepy" and "sleepy" in cs.note() and "never in the facts" in cs.note())
    check("the subject it keeps getting wrong is a need", "files" in c.needs, str(c.needs))
    c2 = cx.build("you are useless", [], [], log, Fl("fine"), 1000.0, "feeling", [])
    check("a frustrated person: brief, and two sentences at most", c2.brief and "at most two short plain sentences" in c2.note() and c2.trim("One. Two. Three. Four.") == "One. Two." and c2.trim("One only.") == "One only.")
    c3 = cx.build("what time is it", [], [], None, None, 1000.0, "question", [])
    check("an ordinary line in an ordinary state says nothing to the model", c3.note() == "" and not c3.brief and not c3.ask_first and c3.trace().startswith("user ok"))
    again = cx.build("you are useless", [], [], log, Fl("fine"), 1000.0, "feeling", [])
    check("the same state gives the same behaviour", again.note() == c2.note() and again.trace() == c2.trace())


def c2_runtime():
    print(chr(10) + "=== C2. In the runtime (real encoder) ===")
    import tst_realclassifier as trc
    rt, took = trc.rig_with_encoder()
    rt.say("what is a pipe in linux")
    ctx = getattr(rt, "_ctx", None)
    check("every line meant for ASH builds a context", ctx is not None and ctx.user in ("ok", "low", "upbeat"), str(getattr(ctx, "trace", lambda: "none")()))
    rt.say("ugh you are so useless")
    check("an angry line makes it brief", rt._ctx.brief and rt._ctx.user == "frustrated", rt._ctx.trace())
    check("and the briefing the model reads says so", "two short plain sentences" in str(rt.brain.briefing_note or ""), str(rt.brain.briefing_note)[:200])
    said = []
    rt._sink = lambda t, m=None: said.append(t)
    rt.response_sink("First sentence here. Second sentence here. Third sentence here. Fourth one too.", {"addressed": True, "pathway": "slow", "source": "console"})
    check("a long model reply to a frustrated person is cut to two sentences", said and said[-1] == "First sentence here. Second sentence here.", str(said[-1:]))


if __name__ == "__main__":
    c1_pure()
    c2_runtime()
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
