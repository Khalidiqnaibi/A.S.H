"""tst_actlook.py -- act, then look (actlook.py): after a key press, a click or typing, ASH reads the title and the screen again and says what it saw, or that it cannot tell it worked. Fake executor, fake
screen: nothing is pressed or read on this machine. Run:  PYTHONIOENCODING=utf-8 python tests/tst_actlook.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_control as tc  # noqa: E402
import tst_wondering as tw  # noqa: E402
from src.daemon.devices import actlook, control  # noqa: E402

check = tw.check


class World:
    """A fake desktop: a title and the lines on the screen; `react` is what a press/click does to it."""
    def __init__(self):
        self.title, self.lines, self.blocked, self.paused = "Docs - Chrome", ["Welcome", "Search", "Sign in", "Results", "More", "Footer", "About"], False, False
        self.react = None

    def looker(self):
        return actlook.Looker(lambda: self.title, lambda: list(self.lines), lambda t: self.blocked and "bank" in t.lower(), lambda: self.paused)


class Ex(tc.ExN):
    def __init__(self, world):
        super().__init__()
        self.w = world

    def _go(self):
        if self.w.react:
            self.w.react()

    def keys(self, combo):
        self._go()
        return super().keys(combo)

    def type_text(self, t):
        self._go()
        return super().type_text(t)

    def click(self, kind="click", at=None):
        self._go()
        return super().click(kind, at)

    def scroll(self, n):
        self._go()
        self.log.append(("scroll", n))
        return True


def mk():
    w = World()
    ex = Ex(w)
    c = control.Control(control.ControlConfig(), ex, clock=lambda: 1000.0)
    c.looker = w.looker()
    return w, ex, c


def main():
    print("=== L1. The title is the effect of a new tab / back ===")
    w, ex, c = mk()
    w.react = lambda: setattr(w, "title", "New Tab - Chrome")
    s = c.hear("new tab")
    check("a new tab that changed the title is confirmed from it", s.startswith("New tab.") and "New Tab - Chrome" in s and c.last["verified"] is True, s)
    w, ex, c = mk()
    s = c.hear("go back")
    check("a Back that changed nothing says it cannot tell it worked, never 'Back.' alone", "can't tell it worked" in s and s.startswith("Back, but the window title") and c.last["verified"] is False, s)
    w, ex, c = mk()
    w.title = "Windows PowerShell"
    s = c.hear("go back")
    check("8 Dec: in a terminal the title does not follow tabs, so no false doubt is added", "can't tell it worked" not in s, s)
    print("\n=== L2. Typing is looked for on the screen ===")
    w, ex, c = mk()
    w.react = lambda: w.lines.append("hello world")
    s = c.hear("type hello world")
    check("typed text that shows is confirmed", "I can see it on the screen" in s and c.last["verified"] is True, s)
    w, ex, c = mk()
    s = c.hear("type hello world")
    check("typed text that is not there is not claimed", "Typed it, but I can't see it on the screen" in s and "can't confirm" in s and c.last["verified"] is False, s)
    w, ex, c = mk()
    w.lines = []
    s = c.hear("type hello world")
    check("an unreadable screen says it could not check", "can't read the screen" in s and c.last["verified"] is None, s)
    print("\n=== L3. Clicks and scrolls ===")
    w, ex, c = mk()
    c.hear("number the screen")
    w.react = lambda: setattr(w, "lines", ["Other", "Page", "Entirely", "New", "Content", "Here"])
    s = c.hear("click 2")
    check("a click that changed the page is confirmed", "The screen changed" in s, s)
    w, ex, c = mk()
    c.hear("number the screen")
    s = c.hear("click 2")
    check("a click that changed nothing is not called a success", "looks the same" in s and s.startswith("Clicked Join,"), s)
    w, ex, c = mk()
    s = c.hear("scroll down")
    check("a scroll is answered at once, with no look", s == "Scrolling down.", s)
    check("a jittering clock line is not a change", not actlook._changed(["12:01", "a", "b", "c", "d"], ["12:02", "a", "b", "c", "d"]))
    print("\n=== L4. Privacy ===")
    w, ex, c = mk()
    w.paused = True
    w.react = lambda: setattr(w, "title", "x")
    check("paused: no look at all, the plain reply", c.hear("new tab", privacy_paused=True).startswith("I'm paused"), "")
    w, ex, c = mk()
    w.react = lambda: (setattr(w, "title", "My Bank - Chrome"), setattr(w, "blocked", True))
    s = c.hear("new tab")
    check("a window that became blocklisted is not read", "privacy blocklist" in s and "Bank" not in s, s)
    w, ex, c = mk()
    w.paused = True
    check("the looker itself does nothing while paused", w.looker().before(control.parse("new tab")) is None)
    print("\n=== L5. Actions with no checkable effect are untouched ===")
    w, ex, c = mk()
    check("'press space' is just 'Pressed space.'", c.hear("press space") == "Pressed space.", c.hear("press space"))
    c2 = control.Control(control.ControlConfig(), Ex(World()), clock=lambda: 1000.0)
    check("no looker, no change in behaviour", c2.hear("new tab") == "New tab.")
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
