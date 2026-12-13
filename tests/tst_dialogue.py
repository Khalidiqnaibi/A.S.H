"""
tst_dialogue.py -- M5: the conversation as one thing you can see (dialogue.card / pending) and two rules (ask at most one question, never twice in a row).
2 Dec 13:34: 'Keep what you learned' answered a four-minute-old 'Forget them?' because nothing showed what was waiting.

Run:  PYTHONIOENCODING=utf-8 python tests/tst_dialogue.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
import tst_effects as te  # noqa: E402
from src.daemon.nlu import dialogue
from src.daemon.memory import kept  # noqa: E402

check = tw.check


def d1_pending():
    print("\n=== D1. Every waiting question, as one list ===")
    rt = type("RT", (), {})()
    now = 1000.0
    rt._learn_pending = (["an ARM chip", "a CPU"], now - 30)
    rt._forget_pending = ([kept.Cand("lesson", "old", "google")], now - 250)       # expired: 60 s
    rt._dym = ("pause the video", now - 10)
    rt._plan_pending = ("a day plan", ["a", "b"], now - 200)                        # expired: 180 s
    p = dialogue.pending(rt, now)
    check("the live ones, soonest to expire first; the expired are left out", [q["kind"] for q in p] == ["did you mean", "keep"], str(p))
    check("each says what a yes does", p[1]["ask"].startswith("Keep an ARM chip, a CPU?") and p[1]["options"] == ["yes", "no"] and p[0]["ask"] == "Did you mean “pause the video”?", str(p))
    check("and how long is left", 45 <= p[0]["left_s"] <= 50 and 148 <= p[1]["left_s"] <= 150, str(p))
    check("nothing waiting: an empty list", dialogue.pending(type("E", (), {})(), now) == [])


def d2_asker():
    print("\n=== D2. At most one question, never twice in a row ===")
    t = [0.0]
    a = dialogue.Asker(clock=lambda: t[0])
    check("the first question is fine", a.ok("dym:pause"))
    a.asked("dym:pause")
    t[0] = 5
    check("another question five seconds later is not", not a.ok("dym:play"))
    t[0] = 30
    check("a different one after the gap is", a.ok("dym:play"))
    check("the same question within two minutes is not", not a.ok("dym:pause"))
    t[0] = 200
    check("and after two minutes it may be asked again", a.ok("dym:pause"))


def d3_runtime():
    print("\n=== D3. In the runtime ===")
    rt = te.rig()
    rt.cfg.life_dir = tempfile.mkdtemp()
    rt._claims_obj = None
    now = rt.clock()
    rt._learn_pending = (["an ARM chip"], now)
    rt.say("what's waiting for me")
    for _ in range(3):
        rt._tick()
    check("'what's waiting' says the question and the time left", "Keep an ARM chip" in rt.out[-1] and "s left" in rt.out[-1], rt.out[-1])
    rt._learn_pending = None
    rt.say("what are we talking about")
    for _ in range(3):
        rt._tick()
    check("with nothing waiting it says so", "Nothing is waiting" in rt.out[-1], rt.out[-1])
    for line in ("what have we been talking about", "where were we", "what was I saying"):     # 6 Dec probe: these went to the model (201 in ideas-2026-12-06-more.md)
        n = len(rt.out)
        rt.say(line)
        for _ in range(3):
            rt._tick()
        check(f"{line!r} is the same card", len(rt.out) > n and "Nothing is waiting" in rt.out[-1], rt.out[-1])
    import tst_modellast as tm
    r2 = tm.rig()
    r2.say("i think postgres is better than mongo for my class project")
    r2.say("tell me a joke")
    used, said = r2.say("anyway, back to the class project")
    check("'back to X': picked up with where it was left, no model (200)", not used and said and said[-1].startswith("Back to class project. Where we left it: your view was")
          and "postgres is better than mongo" in said[-1], f"{used} {said}")
    check("and X is on top again", r2._tstack.topics()[0] == "class project", str(r2._tstack.topics()))
    used, said = r2.say("back to work")
    check("'back to work' (never talked about) is an ordinary line", not (said and said[-1].startswith("Back to")), str(said))
    card = dialogue.card(rt)
    check("the card has the shape the page reads", set(card) >= {"topics", "reading", "claim", "pending", "last_said", "route", "claims"}, str(sorted(card)))
    st = rt._learn_store()
    st.items["use fpgas"] = {"summary": "An FPGA is a chip you can rewire in software.", "source": "the web", "at": rt.clock()}
    st.items["old one"] = {"summary": "An old lesson from long ago that is still kept.", "source": "google", "at": rt.clock() - 5 * 86400}
    card = dialogue.card(rt)
    check("UX: the card carries what was learned (today's marked) and the day's summary", [x["name"] for x in card["lessons"]][:2] == ["old one", "use fpgas"] and {x["name"]: x["today"] for x in card["lessons"]} == {"old one": False, "use fpgas": True}
          and "use fpgas" in card["today"], str((card["lessons"], card["today"])))
    check("the ask guard is on the runtime", rt._ask_ok("x") is True and (rt._asked("x") or True) and rt._ask_ok("y") is False)


def d4_page():
    print("\n=== D4. The page and its route ===")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    html = open(os.path.join(root, "src", "ui", "static", "thread.html"), encoding="utf-8").read()
    check("the page reads /api/thread, posts yes/no to /api/say with the token, and has the theme slot", "/api/thread" in html and "/api/say" in html and "{{TOKEN}}" in html and "/*{{THEMES}}*/" in html)
    srv = open(os.path.join(root, "src", "ui", "server.py"), encoding="utf-8").read()
    hooks = open(os.path.join(root, "src", "ui", "hooks.py"), encoding="utf-8").read()
    check("UX: one-tap buttons -- Forget on each lesson, 'Not what I meant', 'That was wrong', Undo -- each bound once (no double sends)", 'data-say="forget ' in html and "Not what I meant" in html and "That was wrong" in html and 'data-say="undo"' in html
          and html.count("addEventListener") == 0 and html.count("b.onclick") == 1)
    check("server routes /thread and /api/thread; the hook answers thread_info", '"/thread"' in srv and '"/api/thread"' in srv and 'cmd == "thread_info"' in hooks)


if __name__ == "__main__":
    d1_pending()
    d2_asker()
    d3_runtime()
    d4_page()
    print("=== D9. A yes answers the newest question, and closes the older ones ===")
    from src.daemon.nlu import dialogue as _d
    class R: pass
    r = R()
    r._install_offer = {"names": ["webrtcvad"], "at": 1000.0}
    r._role_offer = {"n": "Linda", "r": "sister", "at": 1090.0}
    keep = _d.newest_only(r, "Yes.", 1095.0)
    check("the newest question is the one answered", keep and keep["kind"] == "relation", str(keep))
    check("the older offer is closed", r._install_offer is None and r._role_offer is not None)
    r._install_offer = {"names": ["webrtcvad"], "at": 1000.0}
    check("a line that is not yes or no closes nothing", _d.newest_only(r, "what time is it", 1095.0) is None and r._install_offer is not None)

    print("\n" + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
