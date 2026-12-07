"""7 Dec: bare numbers after the numbered list, 'to' for two, 'right arrow three times', nearest labels for a misheard target."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.daemon import control as c


class Ex:
    def __init__(self):
        self.clicks, self.pressed = [], []
    def keys(self, k): self.pressed.append(k); return True
    def click(self, kind="click", at=None): self.clicks.append(at); return True
    def find_all(self, p): return []
    def find_text(self, p): return None
    def screen_items(self, limit=12): return [("Subscribe", 10, 10), ("Share", 20, 20), ("Shorts", 30, 30)]
    def type_text(self, t): return True


def main():
    assert c.pick_number("one") == 1 and c.pick_number("to") == 2 and c.pick_number("click too") == 2 and c.pick_number("banana") is None
    a = c.parse("Right arrow three times")
    assert a and a.kind == "keys" and a.repeat == 3, a
    ex = Ex()
    ctl = c.Control(c.ControlConfig(enabled=True), ex, clock=lambda: 100.0)
    say = ctl.hear("click subcribe", 100.0)
    assert "Closest" in say and "Subscribe" in say, say
    say = ctl.hear("one", 101.0)
    assert ex.clicks == [(10, 10)], (say, ex.clicks)
    print("ctlpick ok")


if __name__ == "__main__":
    main()
