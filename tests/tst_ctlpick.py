"""7 Dec: bare numbers after the numbered list, 'to' for two, 'right arrow three times', nearest labels for a misheard target."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.daemon.devices import control as c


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
    assert c.parse("put milk in my list") is None
    ex2 = Ex(); ex2.find_all = lambda p: [("Search", 5, 5)]; ex2.typed = []; ex2.type_text = lambda t: ex2.typed.append(t) or True
    ctl2 = c.Control(c.ControlConfig(enabled=True), ex2, clock=lambda: 100.0)
    say = ctl2.hear("type cats in the search box", 100.0)
    assert ex2.typed == ["cats"] and ex2.clicks == [(5, 5)], (say, ex2.typed)
    ex3 = Ex(); ex3.find_all = lambda p: [("Search a", 1, 1), ("Search b", 2, 2)]; ex3.typed = []; ex3.type_text = lambda t: ex3.typed.append(t) or True
    ctl3 = c.Control(c.ControlConfig(enabled=True), ex3, clock=lambda: 100.0)
    say = ctl3.hear("write cats into the search field", 100.0)
    assert "2 times" in say and not ex3.typed, say
    ctl3.hear("two", 101.0)
    assert ex3.typed == ["cats"] and ex3.clicks == [(2, 2)], ex3.clicks
    a = c.parse("scroll down in the comments")
    assert a and a.kind == "scroll_at" and a.arg == ("comments", -4), a
    assert c.parse("scroll down").kind == "scroll"
    ex4 = Ex(); ex4.find_all = lambda p: [("Comments", 7, 9)]; ex4.moved = []; ex4.scrolled = []
    ex4.move = lambda a: ex4.moved.append(a) or True; ex4.scroll = lambda n: ex4.scrolled.append(n) or True
    ctl4 = c.Control(c.ControlConfig(enabled=True), ex4, clock=lambda: 100.0)
    ctl4.hear("scroll down in the comments", 100.0)
    assert ex4.moved == [("to", 7, 9)] and ex4.scrolled == [-4], (ex4.moved, ex4.scrolled)
    print("ctlpick ok")


if __name__ == "__main__":
    main()
