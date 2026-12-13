"""Click and type by the page's own structure (HTML) when the screen has no text for it."""
import os, sys, threading
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.daemon.devices import control as c
from src.senses.browsertabs import BrowserTabSensor


class Ex:
    def keys(self, k): return True
    def click(self, kind="click", at=None): return True
    def find_all(self, p): return []
    def find_text(self, p): return None
    def screen_items(self, limit=12): return []
    def type_text(self, t): return True


def fake_extension(s, items, log):
    def run():
        for _ in range(8):
            cmd = s.wait_page_command(5.0)
            if cmd is None:
                continue
            if cmd.get("outline"):
                s.submit_page({"url": "https://shop.example.com/", "title": "Shop", "items": items})
            else:
                log.append(cmd["act"])
                s.submit_page({"ok": True})
    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t


def main():
    s = BrowserTabSensor(enabled=False)
    s.wait_page_command(0.01)                      # the extension has connected
    log = []
    items = [{"n": 0, "kind": "link", "label": "Sign in"}, {"n": 1, "kind": "field", "label": "Search"}, {"n": 2, "kind": "button", "label": "Add to cart"}]
    fake_extension(s, items, log)
    assert s.page_click("sign in") is True and log[-1] == {"n": 0, "do": "click"}, log
    assert s.page_type("search", "cats") is True and log[-1] == {"n": 1, "do": "type", "text": "cats"}, log
    # a sensitive site is blocked on our side
    s2 = BrowserTabSensor(enabled=False)
    s2.wait_page_command(0.01)
    def ext2():
        s2.wait_page_command(5.0); s2.submit_page({"url": "https://mybank.com/", "title": "Bank", "items": items})
    threading.Thread(target=ext2, daemon=True).start()
    assert s2.page_click("sign in") is None
    # not connected: use the screen
    assert BrowserTabSensor(enabled=False).page_click("x") is None
    # Control falls back to the page when the screen has no such text
    class Web:
        def page_click(self, l): return l == "sign in"
        def page_type(self, f, t): return f == "search"
    ctl = c.Control(c.ControlConfig(enabled=True), Ex(), clock=lambda: 100.0)
    ctl.web = Web()
    assert "on the page" in ctl.hear("click sign in", 100.0)
    assert "on the page" in ctl.hear("type cats in the search box", 101.0)
    print("pagenav ok")


if __name__ == "__main__":
    main()
