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
from src.daemon import front  # noqa: E402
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


if __name__ == "__main__":
    a1_words()
    a2_runtime()
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
