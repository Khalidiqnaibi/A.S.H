"""
tst_session1202.py -- the 2 Dec session (13:13-13:39) replayed line by line through the runtime. Every line is one that was really said; each check says what KIND of reply it must get (an action, an answer, a
correction taken, a question) and what it must never get (an emotion sentence, a stale question's answer, a CPU reading for a correction). A fix is not done until this replays clean.

Run:  PYTHONIOENCODING=utf-8 python tests/tst_session1202.py
"""

import os
import re
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
import tst_effects as te  # noqa: E402
from src.daemon.nlu import front  # noqa: E402

check = tw.check
FEELING = re.compile(r"I understand|you(?:'re| are) (?:feeling )?frustrated|let'?s (?:start fresh|try a different)|sorry you feel|something more positive", re.I)


def say(rt, text, addressed=True):
    """One line said; the front may put a corrected or resolved line back on the queue, so the runtime is ticked until it settles."""
    rt.say(text, addressed=addressed)
    for _ in range(3):
        rt._tick()


def s1_front_units():
    print("\n=== S1. The front, in pieces ===")
    check("'how to use them' with FPGAs in front is about FPGAs", front.resolve("How to use them?", "fpgas") == "How to use fpgas?")
    check("'learn how to use them' too", front.resolve("From Google, learn how to use them.", "fpgas") == "From Google, learn how to use fpgas.")
    check("'turn it off' is not a topic line", front.resolve("turn it off", "fpgas") is None and front.resolve("what does that mean", "fpgas") is None)
    check("'I meant CPU' fixes the word that sounds like it", front.correction("I have a CBU on the working motherboard for an ARM chip.", "I meant CPU.") == "I have a CPU on the working motherboard for an ARM chip.")
    check("'I meant you did well' is not a substitution", front.correction("open Opera", "No, I meant you did well.") is None)
    # 6 Dec: like for like before sound-alike -- "no I meant chrome" replaced "me", giving "remind chrome about the deadline"
    _apps = {"chrome", "drawio", "opera", "notepad"}
    _k = lambda w: "app" if w.lower() in _apps else ""  # noqa: E731
    check("an app replaces the app", front.correction("when I open drawio remind me about the deadline", "no I meant chrome", _k) == "when I open chrome remind me about the deadline")
    check("a time replaces the time", front.correction("remind me to call mom at 5pm", "no, I meant 6pm", _k) == "remind me to call mom at 6pm")
    check("a misheard word still goes by sound", front.correction("what is the CBU usage", "I meant CPU", _k) == "what is the CPU usage")
    from src.daemon.selfaware import explain
    check("the written-vs-said complaint, in the four wordings of 13:36-13:38", all(explain.asks_mismatch(t) for t in ("You keep saying stuff that is not on the screen and you write something that is completely different than you say. Why is that?",
          "What are, why are you saying something that you didn't write on the screen?", "why do you say something different than what you write", "you write something different from what you say")) and not explain.asks_mismatch("what did you say"))
    check("4 Dec: 'other than what you are writing' and 'not written on your screen' are the same complaint",
          explain.asks_mismatch("Why do you keep saying something other than what you are writing?")
          and explain.asks_mismatch("Why are you keeping saying things that are not written on your screen? We fixed this already, I think."))
    check("...and 'what other than this can you do' is not", not explain.asks_mismatch("what other than this can you do"))
    check("a feeling after a command is dropped", front.command_tail("Ash, shut down, this is awful.") == "Ash, shut down." and front.command_tail("Ash, shut down.") is None)
    check("'what did I tell you about my ARM chips and CPU'", front.told_about("What did I tell you about my ARM chips and CPU?") == ["arm chips", "cpu"])


    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    check("'How do you use your mind?' is answered about the mind", (front.self_page("How do you use your mind?", root, 98) or "").startswith("My mind is 98 named concepts"))
    check("'What do you know about your code, Ash?' and the misheard 'core dash' are answered from the files", all((front.self_page(t, root) or "").startswith("I'm written in Python") for t in ("What do you know about your code, Ash?", "What do you know about your core dash?")))
    check("'What do you know about your memory?' is left to the memory desk", front.self_page("What do you know about your memory?", root) is None)
    sound = {t: [(w + t[m.end():]) if m.groups() else w for rx, w in front._SOUND_ALIKE for m in [rx.match(t)] if m] for t in ("Boss.", "Blay my video.", "boss man")}
    check("heard by sound: Boss = pause, Blay my video = play my video, 'boss man' is nothing (Brush up stays the control layer's)", sound == {"Boss.": ["pause"], "Blay my video.": ["play my video."], "boss man": []}, str(sound))


def s2_replay():
    print("\n=== S2. 13:14-13:39 in the runtime ===")
    rt = te.rig()
    st = rt._learn_store()
    st.items["fpgas"] = {"summary": "A field-programmable gate array is a chip you can rewire in software. To use one you describe a circuit in Verilog or VHDL and load it onto the board.", "source": "the web", "at": 1}
    rt._sound_lessons = lambda: st                 # no encoder in this rig: every lesson counts as sound
    n0 = len(rt.ash.calls)
    # 13:28-13:29 "Tell me more about fpgas." then "How to use them?"
    say(rt, "Tell me more about fpgas.")
    say(rt, "How to use them?", addressed=False)
    check("'How to use them?' is answered from the FPGA lesson (no model, no 30 s)", len(rt.ash.calls) == n0 and "fpga" in rt.out[-1].lower() or "gate array" in rt.out[-1].lower(), str(rt.out[-2:]))
    # 13:30-13:31 the CBU line, then "I meant CPU."
    say(rt, "I have a CBU on the working motherboard for an ARM chip for a phone. How can I use this motherboard as a circuit and extend on it?", addressed=False)
    say(rt, "I meant CPU.", addressed=False)
    check("'I meant CPU.' is taken as a correction of the last line, never a CPU reading", not any(re.search(r"CPU at \d+%", o) for o in rt.out[-4:]) and any("Taking that as" in o and "CPU" in o for o in rt.out[-4:]), str(rt.out[-4:]))
    # 13:35 "What did I tell you about my ARM chips and CPU?"
    say(rt, "What did I tell you about my ARM chips and CPU?")
    check("what you said five minutes ago is found, not 'You haven't told me anything'", "haven't told me" not in rt.out[-1] and "ARM chip" in rt.out[-1], rt.out[-1])
    # 13:31 "Why did you say that?" -- nothing was suggested
    say(rt, "Why did you say that?")
    check("'Why did you say that?' is not about suggestions", "suggested anything" not in rt.out[-1], rt.out[-1])
    # 13:36-13:37 the complaints
    for line in ["What are, why are you saying something that you didn't write on the screen?", "You keep saying stuff that is not on the screen and you write something that is completely different than you say. Why is that?"]:
        say(rt, line)
        check(f"a complaint about the screen is not a request to read it: {line[:40]!r}", "can't read anything on the screen" not in rt.out[-1] and not FEELING.search(rt.out[-1]), rt.out[-1])
    rt._last_said_pair = ("The lesson on FPGAs: a field-programmable gate array is a chip you can rewire.", "A field-programmable gate array is a chip you can rewire.")
    say(rt, "You keep saying stuff that is not on the screen and you write something that is completely different than you say. Why is that?")
    check("13:37 the written-vs-said complaint is answered with both texts", rt.out[-1].startswith("Out loud I said:") and "On the screen it says" in rt.out[-1], rt.out[-1][:160])
    rt._last_said_pair = ("Same text.", "Same text.")
    say(rt, "Why do you write something different than you say?")
    check("and when they were the same it says so, with the text", rt.out[-1].startswith("The last thing I said was the same"), rt.out[-1][:120])
    # 13:16-13:17 praise
    for line in ["Nice, good shit.", "No, I meant you did well."]:
        say(rt, line, addressed=False)
        check(f"praise is never answered with a feeling: {line!r}", not FEELING.search(rt.out[-1]), rt.out[-1])
    say(rt, "How do you use your mind?")
    check("13:14 'How do you use your mind?' is answered, not 'On it.'", rt.out[-1].startswith("My mind is"), rt.out[-1][:80])
    say(rt, "What do you know about your code, Ash?")
    check("15:07 / 13:38 'What do you know about your code' is answered, not 'let's start fresh'", rt.out[-1].startswith("I'm written in Python"), rt.out[-1][:80])
    # 13:39 shut down
    say(rt, "Ash, shut down, this is awful.")
    check("'Ash, shut down, this is awful.' is the command: the confirmation is asked", "Shut ASH down" in rt.out[-1] or "shut" in rt.out[-1].lower(), rt.out[-1])
    check("no reply of the whole replay was an emotion sentence", not any(FEELING.search(o) for o in rt.out), str([o for o in rt.out if FEELING.search(o)]))


def s3_game_correction():
    print(chr(10) + "=== S3. 5 Dec 15:24: 'I said to bro' inside trivia ===")
    rt = te.rig()
    say(rt, "Ash, tell me something")
    say(rt, "Tool.", addressed=False)
    rt.play = type("P", (), {"playing": True, "hear": lambda self, *a, **k: None, "enabled": False})()
    n = len(rt.out)
    say(rt, "I said to bro.", addressed=False)
    check("inside a game, 'I said X' is not rewritten into a new line ('Taking that as: to bro.')", not any("Taking that as" in o for o in rt.out[n:]), str(rt.out[n:]))
    rt.play.playing = False
    n = len(rt.out)
    say(rt, "Tool.", addressed=False)
    say(rt, "I said to bro.", addressed=False)
    check("and a two-word result is never a line to run", not any("Taking that as: to bro" in o for o in rt.out[n:]), str(rt.out[n:]))


if __name__ == "__main__":
    s3_game_correction()
    s1_front_units()
    s2_replay()
    print("\n" + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
