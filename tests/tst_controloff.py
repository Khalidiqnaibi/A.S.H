"""tst_controloff.py -- with computer or app control switched off, a command line is said to be off; it is not handed to the language model.
Live test (real model, actuators off): 'close chrome' -> 'Close Chrome for you, User.', 'press enter' -> 'Press enter to continue.' -- both sounded as if something had been done.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_controloff.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
from src.daemon.devices.control import Control, ControlConfig  # noqa: E402
from src.daemon.devices.desktop import Desktop, DesktopConfig  # noqa: E402

check = tw.check


class Ex:
    def __init__(self):
        self.did = []

    def open(self, t):
        self.did.append(("open", t))
        return True

    def close(self, p):
        self.did.append(("close", p))
        return True

    def keys(self, k):
        self.did.append(("keys", k))
        return True

    def running(self, *a, **k):
        return []


def main():
    print("\n=== O1. Desktop (apps) off ===")
    ex = Ex()
    d = Desktop(DesktopConfig(enabled=False), executor=ex)
    for t in ("close chrome", "open spotify", "Please open the notepad", "quit discord"):
        say = d.hear(t)
        check(f"{t!r}: said to be off, nothing done", bool(say) and "switched off" in say and not ex.did, f"{say} {ex.did}")
    for t in ("open the pod bay doors", "what time is it", "start over", "close"):
        check(f"{t!r}: not an app line, left alone", d.hear(t) is None)
    d2 = Desktop(DesktopConfig(enabled=True), executor=Ex())
    check("on: still works", "chrome" in (d2.hear("open chrome") or "").lower())

    print("\n=== O2. Keyboard control off ===")
    try:
        c = Control(ControlConfig(enabled=False), executor=Ex())
    except TypeError:
        c = Control(ControlConfig(enabled=False))
    for t in ("press enter", "new tab", "scroll down"):
        say = c.hear(t)
        check(f"{t!r}: said to be off", bool(say) and "switched off" in say, str(say))
    for t in ("what time is it", "hello there", "tell me a joke"):
        check(f"{t!r}: left alone", c.hear(t) is None)

    print("\n=== O3. No app control on this machine at all: said, not the model ===")
    import tst_modellast as tm
    rt = tm.rig()
    rt.desktop = None
    for t in ("Open Claude.", "switch to spotify", "close discord"):
        used, said = rt.say(t)
        check(f"{t!r}: can't here, no model", not used and said and "app control isn't set up" in said[-1], f"{used} {said}")
    used, said = rt.say("Ash, switch to Claude, then shut down.")
    check("the compound: both parts answered, the second asks to confirm", not used and len(said) >= 2 and "Shut ASH down" in said[-1], str(said))
    for t in ("open a new tab", "open the pod bay doors", "close it"):
        used, said = rt.say(t)
        check(f"{t!r} is not an app line", not (said and "app control" in said[-1]), str(said))

    print("\n=== O4. No keyboard control on this machine at all (6 Dec live run: 'new tab' to the model, 'scroll down' asked back) ===")
    rt = tm.rig()
    rt.control = None
    for t in ("new tab", "press enter", "scroll down", "Ash, close the tab."):
        used, said = rt.say(t)
        check(f"{t!r}: can't here, no model, no question back", not used and said and "control isn't set up" in said[-1], f"{used} {said}")
    for t in ("what's connected to my computer", "tell me a joke"):
        used, said = rt.say(t)
        check(f"{t!r} is not a keyboard line", not (said and "control isn't set up" in said[-1]), str(said))

    print("\n=== O5. No media control on this machine at all (6 Dec live run: 'pause the music' -> 'Alright, I'll pause the music for you.') ===")
    rt = tm.rig()
    rt.media, rt.control = None, None
    for t in ("play some music", "pause the music", "next song", "turn the volume up"):
        used, said = rt.say(t)
        check(f"{t!r}: can't here, no model", not used and said and "Media control isn't set up" in said[-1], f"{used} {said}")
    for t in ("pause listening", "do you like music", "what is playing"):
        used, said = rt.say(t)
        check(f"{t!r} is not a media key", not (said and "Media control" in said[-1]), str(said))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
