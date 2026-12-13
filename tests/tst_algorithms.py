"""tst_algorithms.py -- a folder of algorithms (step-by-step text files) is read by rule and every file ASH FULLY understands becomes a skill it can run by name:
inputs ({topic}), if / otherwise on what the screen shows, repeat N times or until, wait until, say, stop, and any step a taught skill can do. A file with a line it
cannot do is not half-learned: ASH names the file, the line number and the line. Ordinary documents in the same folder are still read as documents. Fake hands only.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_algorithms.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_modellast as tm  # noqa: E402
import tst_skills as ts  # noqa: E402
from src.daemon.learn import algorithms as A, skills  # noqa: E402

check = tw.check
SEARCH = """# Search YouTube for {topic}
1. Open youtube.com
2. Click Search
3. Type {topic} and press Enter
4. Wait until the screen shows "views"
5. If the screen shows "Sign in":
       Say "You need to sign in first."
       Stop
   Otherwise:
       Click the first result
6. Repeat 3 times:
       Press down
7. Say "Playing the first video about {topic}."
"""
UNCLEAR = """To water the plants:
1. Open the garden app
2. Fly to the balcony
3. Press Enter
"""
SCROLL = """Algorithm: read to the end
- Repeat until the screen shows "The End":
    - Press page down
    - Wait 1 second
- Read the screen
- Keep it as a note
"""
DOC = "Meeting notes. We agreed the budget is fine and the launch moves to March. Everyone liked the new logo."


class Screen(ts.Fake):
    def __init__(self, screens):
        super().__init__()
        self.screens = list(screens)
        self.notes = []

    def read_screen(self):
        return self.screens.pop(0) if len(self.screens) > 1 else (self.screens[0] if self.screens else "")

    def note(self, text):
        self.notes.append(text)
        return True


def main():
    print("\n=== L1. Read by rule ===")
    a = A.parse(SEARCH, "x")[0]
    check("name, input, no unclear line", a["phrase"] == "search youtube for topic" and a["slots"] == ["topic"] and a["errors"] == [], str(a))
    kinds = [s["do"] for s in a["steps"]]
    check("every line is a step ASH has, blocks kept as blocks", kinds == ["open_url", "click_text", "type", "press", "wait_until", "if", "repeat", "tell"], str(kinds))
    check("the input is the slot", a["steps"][2] == {"do": "type", "text": "$topic"})
    check("if / otherwise", a["steps"][5]["body"][-1] == {"do": "halt"} and a["steps"][5]["else"] == [{"do": "click_first_result"}], str(a["steps"][5]))
    u = A.parse(UNCLEAR, "x")[0]
    check("a line it can't do is named, with its line number", u["errors"] == [(3, "Fly to the balcony")], str(u["errors"]))
    check("a document is not an algorithm", not A.looks_like(DOC) and A.looks_like(SEARCH))

    print("\n=== L2. Run ===")
    s = skills.Skills(None)
    s.pause = lambda x: None
    s.teach({"phrase": a["phrase"], "slots": a["slots"], "steps": a["steps"]})
    said = []
    h = Screen(["", "120K views", "120K views"])
    r = s.run(h, "search youtube for topic", {"topic": "lofi"}, said.append)
    check("typed the input, waited for the page, took the 'otherwise' branch, pressed down 3 times, said the line with the input",
          r["ok"] and ("type", "lofi") in h.log and ("first",) in h.log and h.log.count(("keys", ("down",))) == 3 and said[-1] == "Playing the first video about lofi.", f"{r} {h.log} {said}")
    said.clear()
    h = Screen(["", "views -- Sign in to like videos"])
    r = s.run(h, "search youtube for topic", {"topic": "lofi"}, said.append)
    check("'if the screen shows Sign in': said, and stopped there as written", r["ok"] and r.get("halted") and said == ["You need to sign in first."] and ("first",) not in h.log, f"{r} {h.log} {said}")
    b = A.parse(SCROLL, "x")[0]
    s.teach({"phrase": b["phrase"], "slots": [], "steps": b["steps"]})
    h = Screen(["chapter 1", "chapter 2", "chapter 3 The End", "chapter 3 The End"])
    r = s.run(h, "read to the end", {}, said.append)
    check("repeat until the screen shows it, then read and keep a note", r["ok"] and h.log.count(("keys", ("pagedown",))) == 2 and h.notes and "The End" in h.notes[0], f"{r} {h.log} {h.notes}")
    h = Screen(["chapter 1"])
    r = s.run(h, "read to the end", {}, said.append)
    check("never shows: stops after the limit and says why", not r["ok"] and "never showed" in r["why"], str(r))
    check("read back in words", "if the screen shows “Sign in”: say “You need to sign in first”, stop -- otherwise: click the first result"
          in "; ".join(skills.say_step(x) for x in a["steps"]))

    print("\n=== L3. 'Learn from <folder>' in the runtime ===")
    d = tempfile.mkdtemp()
    for nm, body in (("search_youtube.txt", SEARCH), ("water plants.md", UNCLEAR), ("read to the end.algo", SCROLL), ("meeting.txt", DOC)):
        open(os.path.join(d, nm), "w", encoding="utf-8").write(body)
    rt = tm.rig()
    rt.cfg.life_dir = tempfile.mkdtemp()
    rt.cfg.skills_path = os.path.join(tempfile.mkdtemp(), "skills.json")
    rt._skills_sync = True
    rt.jobs.sync = True                         # the folder is read in this thread: the answer is in this turn, however long the reading takes
    rt._hands = Screen(["", "views", "views"])
    rt._skills_obj().pause = lambda x: None
    used, said = rt.say("learn from the folder " + d)
    out = " ".join(said)
    check("the algorithms it fully understood are skills, named", not used and "I can now do 2 things" in out and "“search youtube for <topic>”" in out and "“read to the end”" in out, f"{used} {said}")
    check("the one it didn't: file, line number and line", "I didn't learn “water the plants” (water plants.md): I don't know how to do line 3, “Fly to the balcony”" in out, out)
    check("the document is still read as a document", "meeting" in rt._learn_store().items, str(list(rt._learn_store().items)))
    check("not half-learned", "water the plants" not in rt._skills_obj().skills)
    used, said = rt.say("search youtube for lofi beats")
    check("then it is used by name, with the input: read back first", not used and said and said[-1].startswith("search youtube for lofi beats:") and said[-1].endswith("Go ahead?"), f"{used} {said}")
    rt.say("yes")
    check("and a yes runs it", ("type", "lofi beats") in rt._hands.log, str(rt._hands.log))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
