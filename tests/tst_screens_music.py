"""tst_screens_music.py -- monitors (ideas 2026-12-01b items 36, 37, 43, 44) and music by position / what's playing (33, 34) with fake machines: no window is moved, nothing is clicked. Real encoder runtime.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_screens_music.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_MEMORY_DIR", tempfile.mkdtemp())
import tst_control as tc  # noqa: E402
import tst_meaning4 as m4  # noqa: E402
import tst_wondering as tw  # noqa: E402
from src.daemon.devices import control, monitors, musicctl  # noqa: E402

check = tw.check


class FakeMachine:
    def __init__(self):
        self.moved = []
        self.mons = [monitors.Monitor(1, 0, 0, 1920, 1080, True), monitors.Monitor(2, 1920, 0, 1920, 1080)]
        self.wins = [monitors.Win("Lecture - YouTube - Opera", (100, 100, 900, 700), True), monitors.Win("Spotify Premium", (2000, 100, 2800, 700)), monitors.Win("Notes", (2100, 200, 2500, 500))]

    def monitors(self):
        return self.mons

    def windows(self):
        return self.wins

    def move(self, title, mon, maximise):
        self.moved.append((title, mon.idx, maximise))
        return True


class MusicEx(tc.ExN):
    ITEMS = [("Liked Songs", 50, 50), ("Blinding Lights", 300, 200), ("Levitating", 300, 260), ("Save Your Tears", 300, 320)]

    def screen_items(self, limit=12):
        return list(self.ITEMS)


def main():
    print("\n=== S1. Monitors ===")
    fm = FakeMachine()
    mo = monitors.Monitors(fm)
    check("full screen on screen 2 moves the front window there and maximises", mo.hear("full screen on screen 2") == "Moved it to screen 2 and made it full screen." and fm.moved[-1] == ("Lecture - YouTube - Opera", 2, True), str(fm.moved))
    check("which screen is this on", mo.hear("which screen is this on") == "This is on screen 1 of 2.")
    check("move this to my other screen", mo.hear("move this to my other screen").startswith("Moved it to screen 2") and fm.moved[-1][2] is False)
    check("put Spotify on the left display", mo.hear("put Spotify on the left display") == "Moved it to screen 1." and fm.moved[-1][0] == "Spotify Premium")
    check("what's on my other screen lists the windows there", "Spotify Premium" in mo.hear("what's on my other screen"))
    check("don't look at screen 2 excludes it, and 'what's on' then refuses", "won't look at screen 2" in mo.hear("don't look at screen 2") and 2 in mo.excluded and "asked me not to" in mo.hear("what's on screen 2"))
    check("an ordinary sentence is not a monitor line", monitors.parse("the screen in the cinema was huge") is None and monitors.parse("I moved to another city") is None)
    check("the recogniser's comma does not hide the command", (monitors.parse("Move, Stremio to the other screen.") or ("",))[0] == "move")
    check("the other screen is the one the named window is not on", mo.hear("Move, Spotify to the other screen.") == "Moved it to screen 1." and fm.moved[-1][0] == "Spotify Premium", str(fm.moved[-1:]))
    one = monitors.Monitors(type("M", (FakeMachine,), {"__init__": lambda s: FakeMachine.__init__(s) or setattr(s, "mons", s.mons[:1])})())
    check("one screen only: says so", one.hear("move this to my other screen") == "I only see one screen.")
    print("\n=== S2. Music ===")
    ex = MusicEx()
    mu = musicctl.Music(ex, lambda: [("Blinding Lights - The Weeknd", "spotify.exe")])
    check("what's playing from the window title", mu.hear("what's playing") == "Blinding Lights, by The Weeknd, on Spotify.")
    check("play the first song double-clicks the first title", mu.hear("play the first song", "Spotify") == "Playing Liked Songs." and ("click", "doubleclick", (50, 50)) in ex.log, str(ex.log))
    ex.log.clear()
    check("play the last one", mu.hear("play the last one", "Spotify").startswith("Playing Save Your Tears"))
    mu.hear("like this song", "Spotify")
    check("like uses Alt+Shift+B", ("keys", ("alt", "shift", "b")) in ex.log, str(ex.log))
    mu2 = musicctl.Music(ex, lambda: [])
    check("no music app: the line is left to others", mu2.hear("play the first song", "Report - Word") is None)
    check("ordinary talk is not music", musicctl.parse("I like this song a lot yesterday") is None and musicctl.parse("the first song at the wedding was awful") is None)
    print("\n=== S3. Through the runtime (fakes) ===")
    rt, took = m4.build()
    rt.monitors = monitors.Monitors(FakeMachine())
    rt.music = musicctl.Music(MusicEx(), lambda: [("Levitating - Dua Lipa", "spotify.exe")])
    used, out = rt.say("full screen on screen 2")
    check("'full screen on screen 2' is answered by rule, no model", not used and "screen 2" in out[-1], f"{used} {out[-1:]}")
    used, out = rt.say("what's playing")
    check("'what's playing' is a rule, not the model", not used and "Levitating" in out[-1], f"{used} {out[-1:]}")
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
