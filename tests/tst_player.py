"""tst_player.py -- V1/V2: the video in front as a remote. Wordings written after the seeds reach the control layer by MEANING and press the player's own keys (a fake executor logs them; nothing is
pressed): like and subscribe find the word on the screen and click it, speed, captions, theater and "back ten seconds / skip ahead a minute" use the keys. Only when a video page is in front; ordinary
sentences with the same words are left alone. Real sentence encoder, real runtime. Run:  PYTHONIOENCODING=utf-8 python tests/tst_player.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_MEMORY_DIR", tempfile.mkdtemp())
import tst_meaning4 as m4  # noqa: E402
import tst_wondering as tw  # noqa: E402
from src.daemon import control, player  # noqa: E402

check = tw.check

LINES = [("could you thumbs-up this one", "click", "Like"), ("I'd love it if you subscribed me to this guy", "click", "Subscribe"),
         ("this lecturer is so slow, make it quicker", "keys", ("shift", ".")), ("a bit slower please, I'm taking notes", "keys", ("shift", ",")),
         ("put the subtitles on, I can't make out the accent", "keys", ("c",)), ("hide the captions", "keys", ("c",)),
         ("take me back twenty seconds", "keys", ("j", "j")), ("move on forty seconds", "keys", ("l", "l", "l", "l")), ("rewind a little, I missed it", "keys", ("j",)),
         ("let's have it in theater view", "keys", ("t",))]
ORDINARY = ["I like this video a lot honestly", "my brother subscribed to every channel on earth", "the subtitles on that dvd were awful", "we should go back to the hotel", "he skipped ahead of me in the line",
            "the cinema near my house is closing next month"]


def main():
    rt, took = m4.build()
    ex = rt.control.ex if hasattr(rt.control, "ex") else rt.control.executor
    print("\n=== V0. The pure parts ===")
    check("canon: seconds and minutes", player.canon("go back ten seconds") == "go back 10 seconds" and player.canon("skip ahead a minute") == "skip ahead 60 seconds" and player.canon("jump forward half a minute") == "skip ahead 30 seconds")
    check("a video must be in front", player.action("play faster", "Report - Word") is None and player.action("play faster", "Lecture - YouTube").keys == ("shift", "."))
    check("'dislike' and 'I like' are not a like", player.canon("I dislike this video") is None and player.canon("I like pizza") is None)
    print("\n=== V1. Unseen wordings -> the player's keys ===")
    ok = 0
    for said, kind, want in LINES:
        ex.log.clear()
        took.clear()
        used, out = rt.say(said)
        log = list(ex.log)
        if kind == "keys":
            good = not used and [x[1] for x in log if x[0] == "keys"] == [tuple(want)] * 1 or (not used and [x[1] for x in log if x[0] == "keys"] == [(k,) for k in want] and len(want) > 1) or (not used and any(x[0] == "keys" and x[1] == tuple(want) for x in log))
        else:
            good = not used and "_control_request" in took
        ok += bool(good)
        print(f"  {'ok  ' if good else 'MISS'} {said!r}   keys/log={log[:3]} model={bool(used)} {out[-1][:50] if out else ''!r}")
    check(f"at least 7 of {len(LINES)} unseen wordings did the right thing, none by the model ({ok})", ok >= 7)
    print("\n=== V2. Not in front of a video: nothing is pressed ===")
    rt._front_title = lambda: "Report - Word"
    ex.log.clear()
    rt.say("play faster")
    check("a Word window gets no player keys", not any(x[0] == "keys" and x[1] in (("shift", "."), ("j",), ("l",), ("c",)) for x in ex.log), str(ex.log))
    rt._front_title = lambda: "Lecture 5 - YouTube - Opera"
    print("\n=== V3. Ordinary sentences are left alone ===")
    for said in ORDINARY:
        ex.log.clear()
        rt.say(said)
        check(f"{said!r} presses nothing", not ex.log, str(ex.log))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
