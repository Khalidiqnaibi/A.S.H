"""
tst_dictation.py -- "start dictating": what is said is typed into the window in front, with spoken punctuation, until "stop dictating".

Run:  PYTHONIOENCODING=utf-8 python tests/tst_dictation.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
import tst_control as tc  # noqa: E402
from src.daemon.devices import control, dictation as dic  # noqa: E402

check = tw.check


def d1_format():
    print("\n=== D1. Spoken punctuation and layout ===")
    f = dic.format_phrase
    check("a phrase gets its capital", f("hello world", True) == ("Hello world", False))
    check("comma and period stick to the word before; the next word is a capital after a period", f("this is a test comma with a comma period", True) == ("This is a test, with a,.", True))
    check("question and exclamation marks", f("is it working question mark yes it is exclamation mark", True) == ("Is it working? Yes it is!", True))
    check("new line and new paragraph", f("first line new line second line", True)[0] == "First line" + chr(10) + "Second line" and f("one new paragraph two", False)[0] == "one" + chr(10) * 2 + "Two")
    check("quotes open with a space and close without", f("he said quote hello unquote and left", False)[0] == 'He said "hello" and left'.replace("He", "he"))
    check("brackets", f("open bracket aside close bracket then more", True)[0] == "(Aside) then more")
    check("a dash", f("a dash b", False)[0] == "a - b")
    check("a sentence that ended carries the capital into the next phrase", f("yes full stop", False)[1] is True and f("and then", True)[0] == "And then")
    check("start / stop are recognised", dic.asks_start("start dictating") and dic.asks_start("Ash, dictation mode") and dic.asks_stop("stop dictating") and not dic.asks_stop("that's it")
          and not dic.asks_start("dictate") and not dic.asks_stop("stop"))


def d2_control():
    print("\n=== D2. Through the keyboard layer ===")
    c, ex = tc.mk()
    check("starts, and says how to stop", c.hear("start dictating").startswith("Dictating.") and c.dictation.on)
    n = len(ex.log)
    check("a phrase is typed, nothing is said", c.hear("hello there comma how are you question mark") == "" and ex.log[-1] == ("type", "Hello there, how are you? "), str(ex.log[-1]))
    c.hear("i am fine")
    check("the next phrase starts with a capital after a question mark... and is typed", ex.log[-1] == ("type", "I am fine "), str(ex.log[-1]))
    check("'read that back' says the last phrase", c.hear("read that back") == "You said: I am fine", c.hear("read that back"))
    before = len(ex.log)
    check("'scratch that' removes the last phrase with as many backspaces as it typed", c.hear("scratch that") == "Scratched." and [x for x in ex.log[before:] if x == ("keys", ("backspace",))] == [("keys", ("backspace",))] * len("I am fine "))
    check("a line that looks like a command is typed, not run, while dictating", c.hear("open chrome") == "" and ex.log[-1] == ("type", "Open chrome "), str(ex.log[-1]))
    check("stopping", c.hear("stop dictating") == "Stopped dictating." and not c.dictation.on)
    check("after that a command is a command again", c.hear("press space") == "Pressed space.")
    c.hear("start dictating")
    check("a blocklisted window ends it and types nothing", "privacy blocklist" in c.hear("some words", blocked=True) and not c.dictation.on and ex.log[-1] != ("type", "Some words "))
    c.hear("start dictating")
    check("privacy paused ends it", "paused for privacy" in c.hear("more words", privacy_paused=True) and not c.dictation.on)
    check("it will not start in a blocked window or while paused", "blocklist" in c.hear("start dictating", blocked=True) and "paused" in c.hear("start dictating", privacy_paused=True) and not c.dictation.on)
    c.hear("start dictating")
    c.t[0] += 700
    check("ten quiet minutes end it", "quiet for a while" in c.hear("late words") and not c.dictation.on)
    r, rex = tc.mk(max_per_minute=3)
    r.hear("start dictating")
    for _ in range(3):
        r.hear("words")
    check("the rate limit holds here too", "a lot of typing" in r.hear("more words"))


def d3_runtime():
    print("\n=== D3. On the runtime: before any rule can take the sentence ===")
    import tst_effects as te
    h = te.rig(media=True)
    rt = getattr(h, "rt", h)
    ex = tc.Ex()
    rt.control.ex = ex
    n = len(rt.ash.calls)
    h.say("start dictating", source="console")
    check("started", h.out[-1].startswith("Dictating."))
    k = len(h.out)
    h.say("thank you for coming to the meeting full stop", source="console")
    h.say("what time is it", source="console")
    check("sentences that look like thanks or a question are typed, not answered", ex.log[-2:] == [("type", "Thank you for coming to the meeting. "), ("type", "What time is it ")] and len(h.out) == k and len(rt.ash.calls) == n, f"{ex.log[-2:]} {h.out[k:]}")
    h.say("stop dictating", source="console")
    check("stopped", not rt.control.dictation.on)


if __name__ == "__main__":
    d1_format()
    d2_control()
    d3_runtime()
    print("\n" + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
