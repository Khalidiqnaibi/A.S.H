# -*- coding: utf-8 -*-
"""
tst_notifrecent.py -- 5 Dec: "what was the latest notification I received" was asked four times; each time ASH looked "latest notification" up on the web, kept junk or said "I can't retrieve that, it's not something I store" while
the same session's digest listed them. Now any wording of it is answered from what the notification reader kept (the app and who from, never the message), by meaning, and the person's own data is never looked up on the web.

Run:  PYTHONIOENCODING=utf-8 python tests/tst_notifrecent.py
"""

import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
from src.daemon.memory import knowing
from src.daemon import toasts  # noqa: E402

check = tw.check
NOW = time.mktime((2026, 12, 5, 12, 40, 0, 0, 0, -1))


def mk(enabled=True):
    t = toasts.Toasts(enabled=enabled, reader=lambda after: [], clock=lambda: NOW)
    t.recent.extend([(NOW - 3600 * 3, "WhatsApp", "Linda"), (NOW - 3600, "Samsung Flow", "Epstein-Trump Leaked chat"), (NOW - 600, "WhatsApp", "Omar"), (NOW - 60, "Skyrim Launcher", "")])
    return t


def n1_reply():
    print(chr(10) + "=== N1. The answers ===")
    t = mk()
    r = t.reply("what was the latest notification i received", NOW)
    check("the latest: app (and who), at what time", r.startswith("The last one was Skyrim Launcher, at 12:39."), r)
    r = t.reply("any new messages from Linda", NOW)
    check("from a person: how many, in which app, the last time", r.startswith("1 from Linda in the last day (WhatsApp); the last at 09:40."), r)
    r = t.reply("who messaged me", NOW)
    check("who: the count, the line, the senders", r.startswith("4 in the last day.") and "Omar" in r and "Linda" in r, r)
    r = t.reply("what did that notification say", NOW)
    check("the message itself is never read, and it says so", "I only see which app and who it's from, never what the message says." in r, r)
    check("off: it says how to turn it on", "Reading Windows notifications is off" in mk(False).reply("any messages", NOW))
    check("nothing in the last day: it says so", toasts.Toasts(enabled=True, reader=lambda a: [], clock=lambda: NOW).reply("latest notification", NOW) == "I haven't seen any notifications in the last day.")


def n2_gate():
    print(chr(10) + "=== N2. Own data is never looked up ===")
    for q in ["what was the latest notification i received", "what's the latest notification?", "what does youtube.py do", "what are my messages", "who emailed me"]:
        check(f"{q!r} is nothing for the web", knowing.candidates(q) == [] and knowing.candidates(q, lambda t: ["the latest notification", "youtube.py"]) == [], str(knowing.candidates(q)))
    check("a real concept still is", knowing.candidates("what is a pushdown automaton") == ["pushdown automaton"])


def n3_runtime():
    print(chr(10) + "=== N3. By meaning, in the runtime ===")
    import tst_realclassifier as trc
    rt, took = trc.rig_with_encoder()
    rt.toasts = mk()
    rt.toasts.clock = lambda: rt.clock()
    rt.toasts.recent.clear()
    base = rt.clock()
    rt.toasts.recent.extend([(base - 3600, "WhatsApp", "Linda"), (base - 120, "WhatsApp", "Omar")])
    for said in ["what was the latest notification i received", "what was the latets notification i received", "what's the latest notification?", "what was that notification"]:
        took.clear()
        used, out = rt.say(said)
        check(f"{said!r} is answered from the notifications, no web, no model", not used and out and out[-1].startswith("The last one was WhatsApp from Omar") and "_jarvis_request" in took and not any("looking it up" in o for o in out), f"model={used} took={took} {out[-2:]}")
    used, out = rt.say("any messages from Linda today")
    check("by person", out and out[-1].startswith("1 from Linda"), str(out[-1:]))
    for said in ["mute all notifications", "I hate notifications", "send a message to Omar"]:
        used, out = rt.say(said)
        check(f"{said!r} is not the notification report", not any(o.startswith("The last one was") or "in the last day" in o for o in out[-1:]), str(out[-1:]))


if __name__ == "__main__":
    n1_reply()
    n2_gate()
    n3_runtime()
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
