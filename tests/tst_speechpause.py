"""
tst_speechpause.py -- V3: while ASH speaks an answer, whatever is playing is paused and resumed after. Opt-in (pause_on_speech), only when the now-playing sensor says something is on, never with privacy on, and the one
press back is made only when the sensor CONFIRMED the pause (a second toggle must never pause what is playing).

Run:  PYTHONIOENCODING=utf-8 python tests/tst_speechpause.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
import tst_effects as te  # noqa: E402

check = tw.check


class Ev:
    def __init__(self, meta):
        self.meta = meta
        self.ts = 0


def rigged(on=True):
    keys = []
    rt = te.rig(pause_on_speech=on, media=True)
    rt.media.ex = type("Ex", (), {"key": lambda self, name: keys.append(name) or True})()
    return rt, keys


def p1_flow():
    print(chr(10) + "=== P1. Pause, confirm, resume ===")
    rt, keys = rigged()
    now = rt.clock()
    rt._playing = {"item": "x", "title": "Lecture", "artist": "", "kind": "video", "player": "opera", "at": now}
    rt._speech_pause("Here is a ten word answer about the lecture you asked me about.", now)
    check("an answer while something plays pauses it once", keys == ["play_pause"] and rt._speech_paused["until"] > now, str(keys))
    rt._speech_pause("And a second answer straight after it.", now + 1)
    check("a second answer extends the pause, no second press", keys == ["play_pause"], str(keys))
    rt._track_playing(Ev({"event": "stopped"}))
    check("the sensor confirmed the pause", rt._playing is None and rt._speech_paused["stopped_seen"] is True)
    rt._speech_pause_step(now + 1)
    check("not before the answer is over", keys == ["play_pause"] and rt._speech_paused is not None)
    rt._speech_pause_step(now + 30)
    check("after it: exactly one press back", keys == ["play_pause", "play_pause"] and rt._speech_paused is None, str(keys))


def p2_safety():
    print(chr(10) + "=== P2. When it must NOT press ===")
    rt, keys = rigged(on=False)
    rt._playing = {"item": "x"}
    rt._speech_pause("an answer", rt.clock())
    check("off by default: nothing pressed", keys == [])
    rt, keys = rigged()
    rt._speech_pause("an answer", rt.clock())
    check("nothing playing: nothing pressed", keys == [])
    rt._playing = {"item": "x"}
    rt.privacy.pause("test")
    rt._speech_pause("an answer", rt.clock())
    check("privacy on: nothing pressed", keys == [])
    rt.privacy.resume()
    rt._speech_pause("an answer", rt.clock())
    rt._playing = {"item": "x"}                                      # the person pressed play themselves
    rt._speech_pause_step(rt.clock() + 60)
    check("the person resumed it themselves: no second press (it would pause it again)", keys == ["play_pause"], str(keys))
    rt2, keys2 = rigged()
    rt2._playing = {"item": "x"}
    rt2._speech_pause("an answer", rt2.clock())
    rt2._playing = None                                              # it stopped, but the sensor never said 'stopped' to us: not confirmed
    rt2._speech_pause_step(rt2.clock() + 60)
    check("the sensor never confirmed the pause: no press back (it could pause what is playing)", keys2 == ["play_pause"] and rt2.stats.get("speech_pause_not_resumed") == 1, f"{keys2} {rt2.stats}")


def p3_wired():
    print(chr(10) + "=== P3. Wired in ===")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    check("ashd reads pause_on_speech, default off", 'pause_on_speech=bool(cfg.get("pause_on_speech", False))' in open(os.path.join(root, "ashd.py"), encoding="utf-8").read())
    src = open(os.path.join(root, "src", "daemon", "ambient.py"), encoding="utf-8").read()
    check("the answer path and the tick call it", "self._speech_pause(str(meta.get(\"spoken\") or text), self.clock())" in src and 'self._step("speech pause", self._speech_pause_step, now)' in src)
    check("the default is off", te.rig().cfg.pause_on_speech is False)


if __name__ == "__main__":
    p1_flow()
    p2_safety()
    p3_wired()
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
