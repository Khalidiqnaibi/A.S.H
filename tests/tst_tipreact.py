# -*- coding: utf-8 -*-
"""
tst_tipreact.py -- 5 Dec 11:00: after "Did you know? control: click, scroll and press keys..." the person said "i know these and have used them often" and the line went to the model ("One sec." ... "You go ahead, we can continue.").
A reaction to a tip marks that feature known, says so, and the tip never comes back.

Run:  PYTHONIOENCODING=utf-8 python tests/tst_tipreact.py
"""

import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
import tst_effects as te  # noqa: E402

check = tw.check


def t1_reaction():
    print(chr(10) + "=== T1. A reaction to a tip ===")
    rt = te.rig()
    sent = []
    orig = rt.response_sink
    rt.response_sink = lambda text, meta=None: sent.append(text)
    rt._is_free_moment = lambda now: True
    rt._tip_context_words = lambda: ["notes", "remind", "music", "browser", "screen", "files", "video", "learn"]      # a tip has to fit what is in front of them now
    rt._tip_at = 0.0
    rt.started_at = time.time() - 3600.0
    rt.stats["responded"] = max(rt.stats.get("responded", 0), 10)
    rt._tip_step(time.time())
    check("a tip is shown and remembered as the last one", sent and sent[0].startswith("Did you know?") and getattr(rt, "_tip_shown", None) is not None, str(sent))
    h, section = rt._tip_shown[1], rt._tip_shown[2]
    rt.response_sink = orig
    n = len(rt.ash.calls)
    rt._tip_shown = (rt.clock(), h, section)
    rt.say("i know these and have used them often")
    check("the reaction is answered, no model", len(rt.ash.calls) == n and rt.out[-1] == f"Okay -- no more tips about {section}.", f"{rt.out[-1:]}")
    check("that feature is now known, and the tip cannot come back", rt._used_features.get(h) is True and rt._tip_shown is None)
    rt.response_sink = lambda text, meta=None: sent.append(text)
    sent.clear()
    rt._tip_at = 0.0
    rt._tip_step(time.time() + 1)
    check("the next tip is about something else", not sent or h not in sent[0] and not sent[0].count(section + ":") > 1, str(sent))
    rt.response_sink = orig
    rt._tip_shown = (rt.clock() - 600.0, h, section)
    rt.say("i know these and have used them often")
    check("long after the tip it is not a reaction to it (the old rules take it)", not rt.out[-1].startswith("Okay -- no more tips"), rt.out[-1])
    rt.say("I know the answer to this question")
    check("'I know the answer' is not a reaction either", not rt.out[-1].startswith("Okay -- no more tips"), rt.out[-1])


if __name__ == "__main__":
    t1_reaction()
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
