# -*- coding: utf-8 -*-
"""
tst_askme.py -- 5 Dec 13:54-13:56, 15:19, 15:24: "ask" / "ask me ash" went to the model and the capability list, "what do you want to ask me" got "You haven't asked me to add anything yet..." (the wish list), and "Nothing." after "I only
caught part of that -- say the rest?" got the wish list too. "Ask me" (and the wondering wording) is the question queue's; "Nothing." after a question of ASH's is an answer.

Run:  PYTHONIOENCODING=utf-8 python tests/tst_askme.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
import tst_freemoment as tf  # noqa: E402
from src.daemon.nlu import front  # noqa: E402
from src.daemon.ambient import AmbientRuntime as R  # noqa: E402

check = tw.check


def a1_words():
    print(chr(10) + "=== A1. The words ===")
    for t in ["Ask me, Ash.", "ask me ash", "ask", "ask me", "go ahead and ask me", "ask me something"]:
        check(f"{t!r} is an invitation to ask", bool(R._FREE_BARE.match(t)), t)
    for t in ["ask him", "ask the bank", "I asked you something"]:
        check(f"{t!r} is not", not R._FREE_BARE.match(t), t)
    for t in ["Nothing.", "never mind", "oh nothing", "no worries"]:
        check(f"{t!r} is a 'nothing'", bool(front._NOTHING.match(t)), t)
    check("'nothing happened yesterday at all' is not", not front._NOTHING.match("nothing happened yesterday at all"))


def a2_runtime():
    print(chr(10) + "=== A2. In the runtime ===")
    h = tf.rt_rig()
    h.say("I told Omar something about work")
    for said in ["ask me", "ask me ash", "what do you want to ask me"]:
        h = tf.rt_rig()
        h.say("I told Omar something about work")
        n = len(h.ash.calls)
        h.say(said)
        h.step(5, 5.0)
        h.step(5, 5.0)
        saved = h.said()[-3:]
        check(f"{said!r} asks the question it was saving ('Who is Omar to you?'), not the wish list, the capability list or a mood check", any(x == "Who is Omar to you?" or x.endswith("Who is Omar to you?") for x in saved)
              and not any("haven't asked me to add" in x or "I can set reminders" in x for x in saved), f"{[x[:80] for x in saved]} calls={len(h.ash.calls) - n}")
    h = tf.rt_rig()
    h.rt._last_out, h.rt._last_out_at = "I only caught part of that -- say the rest?", h.rt.clock()
    n = len(h.ash.calls)
    h.say("Nothing.")
    check("'Nothing.' right after a question of ASH's is answered 'Okay.', no model, no wish list", h.said()[-1] == "Okay." and len(h.ash.calls) == n, h.said()[-1])
    h.rt._last_out = "The time is ten past three."
    k = len(h.said())
    h.say("Nothing.")
    check("after a statement (not a question) it is not taken as an answer", "Okay." not in h.said()[k:], str(h.said()[k:]))


def a3_like_what():
    print(chr(10) + "=== A3. 'Like what?' after ASH said how many things it saved (5 Dec 10:41 -> the model: 'You like what?') ===")
    h = tf.rt_rig()
    h.say("I told Omar something about work")
    h.rt._last_out, h.rt._last_out_at = "I saved 1 more for a good moment and noticed 32 things on the computer and kept the ones worth keeping.", h.rt.clock()
    n = len(h.ash.calls)
    h.say("Like what?")
    last = h.said()[-1]
    check("'Like what?' lists what was saved, no model", len(h.ash.calls) == n and last.startswith("The questions I saved:") and "Who is Omar to you?" in last and "Say “ask me”" in last, last[:200])
    check("and says what 'noticed' means", "windows and apps you used" in last, last[:300])
    h.rt._last_out = "The time is ten past three."
    k = len(h.said())
    h.say("Like what?")
    check("after a line that counted nothing it is not taken here", not any(x.startswith("The questions I saved:") for x in h.said()[k:]), str(h.said()[k:]))


if __name__ == "__main__":
    a3_like_what()
    a1_words()
    a2_runtime()
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
