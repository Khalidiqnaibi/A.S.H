"""Shortcuts are atomic skills: one action, one chord."""
import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.daemon.learn import shortcuts, learnweb as lw


def main():
    assert shortcuts.known("copy") == "ctrl+c" and shortcuts.known("how to paste") == "ctrl+v"
    assert shortcuts.known("reload") == "f5" and shortcuts.known("banana") is None
    st = shortcuts.step_for("ctrl+c")
    assert st and st["do"] == "press", st
    assert "Control plus C" in shortcuts.how_answer("copy"), shortcuts.how_answer("copy")
    page = "Ctrl+C: copy\nCtrl+V: paste\nundo - Ctrl+Z\nSome other sentence."
    assert shortcuts.atoms(page) == [("copy", "ctrl+c"), ("paste", "ctrl+v"), ("undo", "ctrl+z")], shortcuts.atoms(page)
    taught = []
    store = lw.Store(os.path.join(tempfile.mkdtemp(), "l.json")) if True else None
    out = lw.learn("copy and paste", store, None, lambda c: [], teach=taught.append)
    names = sorted(t["phrase"] for t in taught)
    assert names == ["copy", "copy and paste", "paste"] and all(t["steps"][0]["do"] == "press" for t in taught if t["phrase"] != "copy and paste"), (names, out)
    comb = [t for t in taught if t["phrase"] == "copy and paste"]
    assert comb and [x["text"] for x in comb[0]["steps"]] == ["copy", "paste"], taught
    assert shortcuts.parse("How to copy?") == ("how", "copy")
    assert shortcuts.parse("Ash, remember, copy is Ctrl plus C.") == ("teach", "copy", "ctrl+c")
    assert shortcuts.parse("how do I banana") is None
    from src.daemon.selfaware import capabilities
    from src.daemon.learn import skills
    assert capabilities.match("Can I teach you by doing something on my PC?").name == "watch"
    it = iter([({0x41}, (False, 0, 0)), (set(), (False, 0, 0)), (set(), (True, 100, 200)), (set(), (False, 0, 0))])
    r = skills.KeyRecorder(lambda: next(it, (set(), (False, 0, 0))))
    r.anchor = lambda x, y: "Subscribe"
    for _ in range(4):
        r.tick()
    import time; time.sleep(0.2)
    assert r.steps()[-1].get("label") == "Subscribe", r.steps()
    print("shortcuts ok")


if __name__ == "__main__":
    main()
