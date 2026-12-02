"""
tst_repair.py -- frustration changes how ASH behaves.

25 Nov: "Bruh." x5, "Never mind." x6, "That's wrong, you do have that information", "You are really frustrating me today Ash." -- and ASH went on as before:
a filler, 20 s, a confident wrong answer, "How else might I assist?".

Run:  PYTHONIOENCODING=utf-8 python tests/tst_repair.py
"""

import json
import os
import sys
import tempfile
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
from src.daemon import repair  # noqa: E402

check = tw.check


def r1_signals():
    print("\n=== R1. What counts ===")
    r = repair.Repair(clock=lambda: 0.0)
    for t in ["Bruh.", "never mind", "You are really frustrating me today Ash.", "That's wrong, Ash, you do have that information.",
              "Again, that's unrelated to what I ask.", "stop making stuff up", "you're not listening"]:
        check(f"a signal: {t!r}", r.score(t)[0] > 0, str(r.score(t)))
    for t in ["what time is it", "thanks", "remind me to call mom", "that's wrong, I meant Tuesday"[:0] or "open Chrome", "play some music", "who is Linda"]:
        check(f"not one: {t!r}", r.score(t)[0] == 0.0)
    check("the same question twice is one", r.score("what is the weather like today", "what is the weather like today")[0] == 1.0)


def r1b_shorten():
    print("\n=== R1b. The reply is cut to one sentence ===")
    check("feelings talk and the offer go, the answer stays",
          repair.shorten("You seem frustrated, let's try a different approach. The model is qwen2.5:3b. How about we look up something fun together?") == "The model is qwen2.5:3b.")
    check("an answer that is only a question back is 'I don't know'", repair.shorten("Could you tell me more? How can I help?") == repair.NOTHING)
    check("only the first answer sentence is kept", repair.shorten("It is ten past two. It was ten past one an hour ago.") == "It is ten past two.")
    check("empty is 'I don't know'", repair.shorten("") == repair.NOTHING)


def r2b_slow_cancel():
    print("\n=== R2b. A cancel of a slow answer is not anger ===")
    t = [0.0]
    r = repair.Repair(clock=lambda: t[0])
    for _ in range(8):
        r.hear("Nevermind.", slow_s=20.0)
        t[0] += 10
    check("eight 'nevermind's during slow answers do not start repair mode", not r.active() and r.stats["slow_cancels"] == 8, str(r.stats))
    r2 = repair.Repair(clock=lambda: t[0])
    r2.hear("Nevermind.", slow_s=1.0)
    r2.hear("Nevermind.", slow_s=2.0)
    r2.hear("Nevermind.", slow_s=2.0)
    check("quick 'nevermind's (nothing slow) still count", r2.active())
    r3 = repair.Repair(clock=lambda: t[0])
    r3.hear("You are really frustrating me.", slow_s=30.0)
    check("an actual complaint during a slow answer still counts", r3.active())


def r2_threshold():
    print("\n=== R2. Enough of them, in time ===")
    t = [0.0]
    r = repair.Repair(clock=lambda: t[0])
    check("one 'bruh' is nothing", r.hear("Bruh.") is None and not r.active())
    t[0] += 10
    check("a second 'never mind' is not yet", r.hear("never mind") is None and not r.active())
    t[0] += 10
    a = r.hear("Bruh.")
    check("the third crosses it: one apology, mode on", a == repair.APOLOGY and r.active())
    t[0] += 5
    check("and only one", r.hear("you are really frustrating me") is None and r.active())
    check("the model is told", "one short sentence" in r.note() and "I don't know" in r.note() and "frustrated with you" not in r.note())
    t[0] += 30
    check("a thanks ends it", r.hear("thanks") is None and not r.active() and r.note() == "")
    t[0] += 1000
    r2 = repair.Repair(clock=lambda: t[0])
    r2.hear("Bruh.")
    t[0] += 400
    r2.hear("never mind")
    t[0] += 400
    r2.hear("Bruh.")
    check("signals older than five minutes do not add up", not r2.active())
    r3 = repair.Repair(clock=lambda: t[0])
    check("a single strong one ('frustrating me') is enough with one more", r3.hear("You are really frustrating me today Ash.") == repair.APOLOGY)
    t[0] += 700
    check("ten quiet minutes end it", not r3.active())


def r3_log():
    print("\n=== R3. What went wrong is kept ===")
    p = os.path.join(tempfile.mkdtemp(), "failures.jsonl")
    t = [1000.0]
    r = repair.Repair(clock=lambda: t[0], path=p)
    r.hear("what is the model")
    r.hear("That's wrong, you do have that information.")
    r.hear("You are really frustrating me today.")
    rows = [json.loads(x) for x in open(p, encoding="utf-8")]
    check("one row, with the lines that led to it", len(rows) == 1 and any("frustrating" in x for x in rows[0]["lines"]) and "what is the model" in rows[0]["said"], str(rows))


def r4_runtime():
    print("\n=== R4. On the runtime ===")
    import tst_effects as te
    rt = te.rig(think_cue_s=0.05)
    check("on by default", rt.repair is not None)
    n = len(rt.out)
    rt.say("Bruh.", source="console")
    rt.say("never mind", source="console")
    rt.say("You are really frustrating me today Ash", source="console")
    sorry = [o for o in rt.out[n:] if o == repair.APOLOGY]
    check("one apology was said", len(sorry) == 1, str(rt.out[n:]))
    check("repair mode is on and the brain carries the note", rt.repair.active(rt.clock()) and "one short sentence" in str(getattr(rt.brain, "repair_note", "")))
    m0 = len(rt.ash.calls) if hasattr(rt, "ash") and hasattr(rt.ash, "calls") else 0
    o0 = len(rt.out)
    rt.say("Ugh.", source="console")
    rt.say("hmm", source="console")
    check("a backchannel sound gets no answer and no model turn", len(rt.out) == o0 and (not hasattr(rt, "ash") or not hasattr(rt.ash, "calls") or len(rt.ash.calls) == m0), str(rt.out[o0:]))
    seen = []
    rt.face = NS(on_feeling=lambda a: seen.append(a))
    rt._repair_shown = False
    rt._repair_face(True)
    rt._repair_face(True)
    check("the face looks sorry while it is on, once", seen == ["sad"], str(seen))
    rt._repair_face(False)
    check("and goes back when it ends", seen == ["sad", ""], str(seen))
    rt.face = None
    check("no thinking filler while it is on", rt._thinking_cue(True) is None)
    rt.say("thanks", source="console")
    check("a thanks ends it and clears the note", not rt.repair.active(rt.clock()) and getattr(rt.brain, "repair_note", "x") == "")
    t = rt._thinking_cue(True)
    check("fillers are back", t is not None)
    if t is not None:
        t.cancel()
    # a turn that gave nothing, while it is on
    rt.say("bruh", source="console")
    rt.say("you are really frustrating me", source="console")
    rt._last_no_reply_notice = -1e12
    out0 = len(rt.out)
    rt._model_unavailable(NS(addressed=True, source="console", text="x", meta={}), NS(likely=False, as_dict=lambda: {}))
    check("an empty turn says 'I don't know that one' (not 'My brain's not answering')", any(o.startswith("I don't know that one.") for o in rt.out[out0:]), str(rt.out[out0:]))


def r5_prompt():
    print("\n=== R5. The model is told ===")
    src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "brain", "brain.py"), encoding="utf-8").read()
    check("the slow path adds the repair note to the trace note", 'rn = str(getattr(self, "repair_note", "") or "")' in src and "note = (note + \" \" + rn).strip()" in src)


def r6_session_1202():
    print("\n=== R6. 2 Dec 13:16-13:39: praise is not anger, and no answer is an emotion sentence ===")
    r = repair.Repair(clock=lambda: 0.0)
    for t in ["Nice, good shit.", "No, I meant you did well.", "Well done.", "That's great, thank you"]:
        check(f"praise scores nothing: {t!r}", r.score(t)[0] == 0.0, str(r.score(t)))
    check("anger still counts", r.score("Bruh.")[0] > 0 and r.score("You are really frustrating me today Ash.")[0] > 0)
    now = [0.0]
    rr = repair.Repair(clock=lambda: now[0])
    for i in range(4):
        rr.hear("Bruh.", float(i))
    check("repair mode is on after the signals", rr.active(5.0))
    rr.hear("Nice, good shit.", 6.0)
    check("praise with a swearword ends it", not rr.active(7.0))
    for said in ["I understand you're frustrated, let's try a different approach.", "I understand, let's start fresh.", "I'm sorry you feel that way, let's focus on something more positive.",
                 "I understand you're feeling frustrated. Let's try a different approach then.", "I understand, let's try this again."]:
        check(f"never said: {said!r}", repair.strip_feelings(said) == repair.NOTHING, repair.strip_feelings(said))
    check("a real answer keeps its sentence, the feelings sentence goes", repair.strip_feelings("I understand you're frustrated. The model is mistral.") == "The model is mistral.")
    check("a plain answer is untouched", repair.strip_feelings("It is ten past two.") == "It is ten past two.")
    check("the note to the model no longer says the person is frustrated", "frustrated with you" not in repair.NOTE and "never mention feelings" in repair.NOTE)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
    import emo
    check("the mood label handed to the model is never a negative feeling", emo._steady("focused but visibly frustrated") == "steady and focused"
          and emo._steady("a little short-tempered, trying to stay professional") == "steady and focused" and emo._steady("warm and upbeat") == "warm and upbeat")


if __name__ == "__main__":
    r6_session_1202()
    r1_signals()
    r1b_shorten()
    r2_threshold()
    r2b_slow_cancel()
    r3_log()
    r4_runtime()
    r5_prompt()
    print("\n" + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
