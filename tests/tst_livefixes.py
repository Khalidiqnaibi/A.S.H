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
    from src.daemon.devices import machine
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
    from src.daemon.voice import rituals, groundcheck as gc
    from src.daemon.devices import machine
    for t in ["hello", "hi", "hey ash", "hello there"]:
        check(f"{t!r} is a greeting answered by rule", rituals.kind_of(t) == "hello", str(rituals.kind_of(t)))
    check("a longer sentence starting with hello is not", rituals.kind_of("hello world how are you doing today") is None)
    for t in ["how is my battery", "whats my battery level", "is my battery charging", "how much battery do i have", "what is my battery at", "is my laptop charging", "what percent is my battery"]:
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
    from src.daemon.voice import voicectl
    check("pause listening is the microphone", getattr(voicectl.parse("pause listening"), "name", "") == "mic_off")
    check("resume listening is back on", getattr(voicectl.parse("resume listening"), "name", "") == "privacy_off")
    import tst_realclassifier as trc
    rt, took = trc.rig_with_encoder()
    for t in ["whats teh date", "what do you know about me", "what are you good at"]:
        took.clear()
        used, out = rt.say(t, source="console")
        check(f"{t!r} is not answered as birthdays or a miss report", not (out and ("birthdays in the next month" in out[-1] or "get better" in out[-1] or "scored too few" in out[-1] or "Nothing stands out" in out[-1])), str(out[-1:]))


def l6():
    print(chr(10) + "=== L6. A shutdown with its reason is still a shutdown (4 Dec 16:46: the model said 'Shutting down' and did nothing) ===")
    from src.daemon.voice import voicectl
    for t in ["shut down need to fix you up", "shut down because i need to fix you", "ash shut down so I can update you"]:
        c = voicectl.parse(t)
        check(f"{t!r} asks to confirm a shutdown", c is not None and c.name == "shutdown", str(c))
    for t in ["shut down the computer", "shut down the music"]:
        check(f"{t!r} is not ASH's shutdown", voicectl.parse(t) is None, str(voicectl.parse(t)))


def l7():
    print(chr(10) + "=== L7. The machine's own questions are answered from the machine (4 Dec 12:52: 'what is taking so much memory' returned a core-rule sentence; 'what processes are running' went to Wikipedia) ===")
    from src.daemon.devices import machine
    for t, k in [("what's the top consumption of memory I have on my PC?", "memory"), ("which program uses the most memory", "memory"), ("what is my cpu usage", "cpu"), ("what is using my cpu", "cpu"),
                 ("what background processes are running?", "procs"), ("what's running in the background", "procs")]:
        check(f"{t!r} is the machine's {k}", machine.parse(t) == (k, ""), str(machine.parse(t)))
    m = machine.Machine(procs=lambda: [("chrome.exe", 3 * 1024 ** 3, 10), ("python.exe", 1024 ** 3, 11), ("svchost.exe", 2 * 1024 ** 3, 12)], mem=lambda: (80.0, 13 * 1024 ** 3, 16 * 1024 ** 3), own_pid=11)
    check("the running list names the biggest and counts them", "3 programs" in m.running() and "Chrome 3.0 GB" in m.running(), m.running())
    import tst_realclassifier as trc
    rt, took = trc.rig_with_encoder()
    used, out = rt.say("what is the top consumption of memory I have on my PC", source="console")
    check("by meaning it no longer becomes the generic status line", out and "The most:" in out[-1], str(out[-1:]))


def l8():
    print(chr(10) + "=== L8. A question about the person's own plan is advice, not a lookup (4 Dec 13:05: 'broken phones' was kept from Wikipedia as a song) ===")
    import tst_realclassifier as trc
    from types import SimpleNamespace as NS
    rt, took = trc.rig_with_encoder()
    rt.cfg.knowing = True
    for t, expect in [("How can I use broken phones, motherboard?", False), ("do you think I should build a robot", False), ("im trying to finish my project with a broken phone", False), ("what is a pushdown automaton", True)]:
        ev = NS(text=t, source="console", addressed=True, meta={}, modality=None, urgency=0.0)
        looked = []
        rt._learn_fetch = lambda: (looked.append(1) or (lambda *a, **k: None))
        got = rt._knowing_gate(ev, 0.0)
        check(f"{t!r} {'is' if expect else 'is not'} looked up", got is expect, str((got, len(looked))))


def l9():
    print(chr(10) + "=== L9. 'Summarize what you just said' is about ASH's own last answer (4 Dec 12:55: 'Sorry?', then the model asked what to summarize) ===")
    from src.daemon.voice import speech
    for t in ["Summarize.", "Summarize what you just said.", "summarize your last answer", "sum that up"]:
        check(f"{t!r} asks for the short version of the last answer", speech.wants_short(t))
    check("'summarize this page' is still the page summary, not the last answer", not speech.wants_short("summarize this page"))


def l10():
    print(chr(10) + "=== L10. 'Why are you frustrated?' is answered from ASH's own feelings (4 Dec 12:52: an apology, then the model saying it felt nothing, while the engine said frustration was strong) ===")
    from types import SimpleNamespace as N
    from src.daemon.companion import feelings as fe
    for t, want in [("Why are you frustrated?", ("frustration", True)), ("are you frustrated", ("frustration", False)), ("you seem sad", ("sad", False)), ("how are you", None), ("are you ready", None)]:
        check(f"{t!r} is read as {want}", fe.emotion_question(t) == want, str(fe.emotion_question(t)))
    res = N(emotions={"happy": 6.0, "frustration": 4.0, "calm": 1.0}, reasons=["three corrections today"])
    a = fe.about_emotion(res, "frustration", True)
    check("a strong feeling is owned, with the engine's own reason", a.startswith("Some, yes") and "three corrections today" in a, a)
    b = fe.about_emotion(res, "sad", True)
    check("a low one is not claimed, and no reason is invented", b.startswith("Not really") and "won't make one up" in b and "happy" in b, b)
    check("with no reading it says so", "don't have a reading" in fe.about_emotion(N(emotions={}, reasons=[]), "sad", False))
    import tst_realclassifier as trc
    rt, took = trc.rig_with_encoder()
    used, out = rt.say("why are you frustrated", source="console")
    check("in the runtime it is a rule, not an apology or the model", out and out[-1] != "MODEL" and "Sorry" not in out[-1], str(out[-1:]))


if __name__ == "__main__":
    l1()
    l2()
    l3()
    l4()
    l5()
    l6()
    l7()
    l8()
    l9()
    l10()
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
