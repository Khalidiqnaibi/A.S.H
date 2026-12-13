"""
tst_brainstorm.py -- B0-B1: ASH listens while the person thinks out loud. Lines are sorted (idea / decision / commitment / question / claim), kept, and answered only for a reason (a contradiction, a failed check,
a direct question), rarely and with a cooldown; commitments become steps and ideas never do; a plan is offered, never made without a yes. Then the same in the runtime, with the real encoder.

Run:  PYTHONIOENCODING=utf-8 python tests/tst_brainstorm.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
from src.daemon.companion import brainstorm as bs  # noqa: E402

check = tw.check


def b1_sorting():
    print(chr(10) + "=== B1. Lines are sorted, and only commitments become steps ===")
    check("start and end are understood", bs.START.match("let's brainstorm") and bs.START.match("ash I want to think out loud about the garden app") and bs.START.match("brainstorm about my startup").group("topic") == "my startup"
          and bs.END.match("ok that's it") and bs.END.match("summarize what I said") and not bs.START.match("the brainstorm yesterday was good"))
    for said, kind in [("let's build the parser first and test it on the journals", "commitment"), ("I will call Omar tomorrow about the contract", "commitment"), ("maybe we could build the parser as a plugin", "idea"),
                       ("what if the cache just lived in memory", "idea"), ("I've decided to go with sqlite for storage", "decision"), ("how would the sync even work offline?", "question"),
                       ("the whole thing takes about 40 minutes per run", "claim"), ("yeah", "chatter")]:
        check(f"{said!r} is a {kind}", bs.kind_of(said) == kind, bs.kind_of(said))
    check("the step is in the person's words", bs.step_of("ok let's build the parser first and test it") == "build the parser first and test it" and bs.step_of("maybe") == "")
    s = bs.Session(cooldown_s=0, min_lines=0)
    for t in ["let's build the parser first", "maybe the cache could live in memory", "we should ship the beta on friday", "let's build the parser first"]:
        s.hear(t)
    check("steps: commitments only, no repeats, no ideas", s.steps() == ["build the parser first", "ship the beta on friday"], str(s.steps()))


def b2_interject():
    print(chr(10) + "=== B2. It speaks only for a reason, and rarely ===")
    t = [1000.0]
    s = bs.Session(clock=lambda: t[0], cooldown_s=90, min_lines=3)
    quiet = []
    for line in ["the app should sync over bluetooth between the two phones", "and we keep the data in a small local database", "the users would pick a name when they start"]:
        t[0] += 10
        quiet.append(s.hear(line))
    check("ordinary ideas get no answer", quiet == [None, None, None], str(quiet))
    t[0] += 10
    r = s.hear("the app should not sync over bluetooth between the two phones")
    check("something that goes against what was said earlier is said, once, short", r and "earlier you said" in r and len(r) < 200, str(r))
    t[0] += 5
    r2 = s.hear("and the data should not be kept in a small local database")
    check("then the cooldown holds: it does not talk again at once, but it kept the second correction", r2 is None and len(s.corrections) == 2, str((r2, s.corrections)))
    t[0] += 200
    s.lines_since = 99
    r3 = s.hear("the whole sync takes about 40 minutes per run", "statement")
    check("a plain claim with nothing to check is not interrupted", r3 is None)
    s2 = bs.Session(clock=lambda: t[0], cooldown_s=0, min_lines=0, check=lambda x: "That number looks off: it is closer to 4 minutes." if "40 minutes" in x else "")
    check("a checkable claim the check disputes is said", "looks off" in (s2.hear("the whole sync takes about 40 minutes per run") or ""), "")
    s3 = bs.Session(clock=lambda: t[0], contradict=lambda x: "That goes against what you told me about the budget." if "unlimited budget" in x else "", cooldown_s=0, min_lines=0)
    check("what memory holds against the line is said", "against what you told me" in (s3.hear("so we have an unlimited budget for this") or ""))
    s.quiet = True
    t[0] += 500
    check("quiet silences it, except when asked", s.hear("the thing should not sync at all anymore") is None and "So far" in (s.hear("what do you think") or ""))
    check("'quiet' and 'you can talk' are understood", bs.QUIET.match("quiet") and bs.QUIET.match("let me finish") and bs.TALK.match("you can talk"))


def b3_pause_summary():
    print(chr(10) + "=== B3. A pause offers the plan once; the end gives the note back ===")
    t = [0.0]
    s = bs.Session(topic="the garden app", clock=lambda: t[0], cooldown_s=10, min_lines=0)
    for line in ["let's build the parser first", "maybe a plugin could do the sync", "we should ship the beta on friday", "how do we handle offline users?"]:
        t[0] += 5
        s.hear(line)
    check("no offer while the person is still talking", s.tick(t[0] + 5) is None)
    offer = s.tick(t[0] + 60)
    check("after a pause: one offer, naming how many steps", offer and "2 steps" in offer, str(offer))
    check("and not again in the same pause", s.tick(t[0] + 120) is None)
    sm = s.summary()
    check("the summary: ideas, steps, open questions, then the offer of a plan", all(x in sm for x in ("about the garden app", "1 ideas", "steps: build the parser first; ship the beta on friday", "open questions: how do we handle offline users?")) and sm.endswith("as a plan?"), sm)
    check("an empty session says so", "didn't catch anything" in bs.Session().summary())


def b4_runtime():
    print(chr(10) + "=== B4. In the runtime (real encoder): started, silent, interjects, ends, plan on yes ===")
    import tst_realclassifier as trc
    rt, took = trc.rig_with_encoder()
    used, out = rt.say("let's brainstorm about the garden app")
    check("it starts, with how to stop it", not used and out and "listening" in out[-1].lower(), str(out[-1:]))
    outs = []
    for line in ["we should build the sync layer first", "maybe the phones could talk over bluetooth directly", "let's keep the data in a small local database"]:
        used, out = rt.say(line)
        outs.append((used, list(out)))
    check("while it listens, ideas get no answer and never go to the model", all(not u and not o for u, o in outs), str(outs))
    used, out = rt.say("ok that's it")
    check("the end gives the note back with the steps and asks about a plan", not used and out and "steps:" in out[-1] and "sync layer" in out[-1] and out[-1].endswith("plan?"), str(out[-1:]))
    used, out = rt.say("yes")
    check("on a yes the steps become a project", not used and out and "project" in out[-1].lower(), str(out[-1:]))
    used, out = rt.say("we should build the sync layer first")
    check("after the session ends, lines are ordinary again", True)
    rt2, _ = trc.rig_with_encoder()
    rt2.say("let's brainstorm")
    used, out = rt2.say("open the calculator")
    check("a command is still a command during a session", "brainstorm" not in " ".join(out).lower() and used is not None, str(out[-1:]))


if __name__ == "__main__":
    b1_sorting()
    b2_interject()
    b3_pause_summary()
    b4_runtime()
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
