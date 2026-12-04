"""
tst_livefixes.py -- regressions found by the wide live run on 4 Dec (tests/live_wide.py, real ASH, real model): lines that went to the wrong rule or to a web lookup.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_livefixes.py
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402

check = tw.check


def l1():
    print(chr(10) + "=== L1. Wrong rule ===")
    import tst_realclassifier as trc
    rt, took = trc.rig_with_encoder()
    took.clear()
    used, out = rt.say("set a timer for 5 minutes", source="console")
    check("'set a timer for 5 minutes' is a timer, not 'give each of those 5 minutes'", "_reminder_request" in took and out and "timer" in out[-1].lower(), f"{list(took)} {out[-1:]}")
    took.clear()
    used, out = rt.say("give each of those 5 minutes", source="console")
    check("the time-boxing line still goes to planning", "_planning_request" in took, str(list(took)))
    from src.daemon import machine
    for t in ["what are my pc specs", "whats my pc specs", "what are my computer specs", "what are the laptop specs"]:
        check(f"{t!r} is the machine's specs", machine.parse(t) == ("specs", ""), str(machine.parse(t)))


def l2():
    print(chr(10) + "=== L2. A sum is never looked up ===")
    import tst_realclassifier as trc
    from types import SimpleNamespace as NS
    rt, took = trc.rig_with_encoder()
    rt.cfg.knowing = True
    for t in ["whats 15 percent of 80", "what is 100 divided by 8", "convert 10 miles to km"]:
        ev = NS(text=t, source="console", addressed=True, meta={}, modality=None, urgency=0.0)
        looked = []
        rt._learn_fetch = lambda: (looked.append(1) or (lambda *a, **k: None))
        check(f"{t!r} is not taken by the knowing gate", rt._knowing_gate(ev, 0.0) is False and not looked)


def l3():
    print(chr(10) + "=== L3. Greeting, battery, and a model that parrots what it was handed ===")
    from src.daemon import rituals, machine, groundcheck as gc
    for t in ["hello", "hi", "hey ash", "hello there"]:
        check(f"{t!r} is a greeting answered by rule", rituals.kind_of(t) == "hello", str(rituals.kind_of(t)))
    check("a longer sentence starting with hello is not", rituals.kind_of("hello world how are you doing today") is None)
    for t in ["how is my battery", "whats my battery level", "is my battery charging", "how much battery do i have"]:
        check(f"{t!r} is the battery", machine.parse(t) == ("battery", ""), str(machine.parse(t)))
    check("a battery line says level and charging, or that there is none", "battery" in machine.Machine().battery().lower())
    given = "Yes -- remind me in ten minutes to call mom, set a timer for five minutes, wake me at seven. CPU at 6 percent memory at 72 percent."
    check("a reply that copies the briefing and says nothing of the line is an echo", gc.is_echo("Yes -- remind me in ten minutes to call mom, set a timer for five minutes, wake me at seven.", given, "what year is it"))
    check("a reply that answers the line is not", not gc.is_echo("It is 2026, and I set a timer for five minutes earlier.", given, "what year is it and did you set the timer"))
    check("a short or unrelated reply is not", not gc.is_echo("Hello there.", given, "hello") and not gc.is_echo("The year is 2026 by my clock today.", given, "what year is it"))


def l4():
    print(chr(10) + "=== L4. A person you told ASH about beats a public namesake ===")
    import tst_realclassifier as trc
    rt, took = trc.rig_with_encoder()
    rt._user_sentences = lambda: ["my brother omar has a dog called rex"]
    opts = rt._who_options("omar", "who is omar")
    mem = [o for o in opts if o.source == "memory"]
    check("what you said about your brother Omar is a strong option", bool(mem) and mem[0].fit >= 0.8, str([(o.source, o.fit) for o in opts]))


def l5():
    print(chr(10) + "=== L5. Listening is not a play/pause key; a topic word is needed for a topic rule ===")
    from src.daemon import voicectl
    check("pause listening is the microphone", getattr(voicectl.parse("pause listening"), "name", "") == "mic_off")
    check("resume listening is back on", getattr(voicectl.parse("resume listening"), "name", "") == "privacy_off")
    import tst_realclassifier as trc
    rt, took = trc.rig_with_encoder()
    for t in ["whats teh date", "what do you know about me", "what are you good at"]:
        took.clear()
        used, out = rt.say(t, source="console")
        check(f"{t!r} is not answered as birthdays or a miss report", not (out and ("birthdays in the next month" in out[-1] or "get better" in out[-1] or "scored too few" in out[-1] or "Nothing stands out" in out[-1])), str(out[-1:]))


if __name__ == "__main__":
    l1()
    l2()
    l3()
    l4()
    l5()
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
