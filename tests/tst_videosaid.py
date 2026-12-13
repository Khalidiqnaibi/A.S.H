"""
tst_videosaid.py -- S1: 'what did he just say' in a YouTube video: the captions of the last half minute before where the player is (read from its time display on screen) or before the time said ('at 12:30'); online only;
said where it came from. Reached by meaning (real encoder).

Run:  PYTHONIOENCODING=utf-8 python tests/tst_videosaid.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
from src.daemon.learn import youtube as y  # noqa: E402
from src.daemon.agenda import net as net_mod  # noqa: E402

check = tw.check

PAGE = ('<title>Lecture 5 - Stacks - YouTube</title><script>var x={"captionTracks":[{"baseUrl":"https://www.youtube.com/api/timedtext?v=abcdefghijk\u0026lang=en","languageCode":"en"}],"audioTracks":[]};</script>')
XML = ('<transcript><text start="702.5" dur="3">So a stack is last in first out.</text><text start="706" dur="4">That means the newest item leaves first.</text>'
       '<text start="720" dur="4">Now consider parentheses.</text><text start="900" dur="3">A different topic entirely.</text></transcript>')
URL = "https://www.youtube.com/watch?v=abcdefghijk"


def v1_unit():
    print(chr(10) + "=== V1. The pieces ===")
    cues = y.parse_timed(XML)
    check("timed captions keep their start", cues[0] == (702.5, "So a stack is last in first out.") and len(cues) == 4, str(cues))
    check("the last 30 seconds before a position", y.said_between(cues, 735, 30) == "That means the newest item leaves first. Now consider parentheses.", y.said_between(cues, 735, 30))
    check("the player's time display gives the position; so does 'at 12:30'", y.position_from(["Play", "12:15 / 45:10"]) == 735 and y.position_from(["1:02:03 / 2:00:00"]) == 3723 and y.position_said("what did he say at 12:30") == 750
          and y.position_said("what did he just say") is None)
    check("clock", y.clock(735) == "12:15" and y.clock(3725) == "1:02:05")


def v2_runtime():
    print(chr(10) + "=== V2. By meaning, in the runtime ===")
    import tst_realclassifier as trc
    rt, took = trc.rig_with_encoder()
    rt.cfg.life_dir = tempfile.mkdtemp()
    asked = []

    class R:
        ok, status = True, 200

        def __init__(self, text):
            self.text = text

    def fake_fetch(u, why, timeout=10.0, **k):
        asked.append(why)
        return R(XML if "timedtext" in u else PAGE)
    net_mod.fetch, net_mod.online = fake_fetch, (lambda *a, **k: True)
    rt._front_url = lambda: URL
    screen = [["Settings", "12:15 / 45:10"]]
    rt._screen_texts = lambda n=40: screen[0]
    for said in ["what did he just say", "what did the speaker say a moment ago", "I missed what the presenter said"]:
        asked.clear()
        took.clear()
        used, out = rt.say(said)
        check(f"{said!r} answers from the captions before 12:15, no model, on the record", not used and out and out[-1].startswith("From the captions, 11:45 to 12:15:") and "newest item leaves first" in out[-1] and len(asked) == 2 and "_jarvis_request" in took,
              f"model={used} took={took} asked={asked} {out[-1:]}")
    used, out = rt.say("what did he say at 15:10")
    check("at a time said aloud: the 30 seconds before it", not used and "14:40 to 15:10" in out[-1] and "A different topic entirely." in out[-1], f"{used} {out[-1:]}")
    screen[0] = ["Settings"]
    used, out = rt.say("what did he just say")
    check("no time display and no time said: it asks for the time", not used and "I can't tell where you are" in out[-1], f"{used} {out[-1:]}")
    net_mod.online = lambda *a, **k: False
    used, out = rt.say("what did he just say")
    check("offline it says so", "offline" in out[-1], out[-1])
    net_mod.online = lambda *a, **k: True
    rt._front_url = lambda: ""
    for said in ["what did you just say", "what did she say to you yesterday"]:
        used, out = rt.say(said)
        check(f"{said!r} is not about the video", not any(o.startswith("From the captions") or "can't tell where you are" in o for o in out[-1:]), str(out[-1:]))


if __name__ == "__main__":
    v1_unit()
    v2_runtime()
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
