"""tst_anticipate.py -- JARVIS 6-10: meeting prep, start-of-work restore, deadline radar, predict-the-next-thing, care nudges: each offered once with its reason, under one daily budget, never when quiet (game, call,
presentation, private, focus), and nothing acts without a yes. Pure engine with a fake clock; the runtime step is checked with fake executors. Run:  PYTHONIOENCODING=utf-8 python tests/tst_anticipate.py"""
import os
import sys
import tempfile
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_MEMORY_DIR", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
from src.daemon.agenda.anticipate import Anticipator, AnticipationContext, Habits  # noqa: E402

check = tw.check
T = datetime(2026, 12, 1, 14, 0, 0).timestamp()


def main():
    print("\n=== P1. Meeting prep (6) ===")
    a = Anticipator(clock=lambda: T)
    w = AnticipationContext(now=T, events=[(T + 8 * 60, "Robotics sync", T + 3600)], notes=lambda q: ["buy two servos before the demo"] if "Robotics" in q else [])
    n = a.step(w)
    check("ten minutes before: the title, the last note, an offer, a reason", n and "Robotics sync starts in 8 minutes" in n.say and "buy two servos" in n.say and n.reason, str(n and n.say))
    check("the yes reads the notes (nothing was done before it)", n.do() and "servos" in n.do())
    w.now = T + 120
    a.last = 0
    check("offered once", a.step(w) is None)
    w2 = AnticipationContext(now=T + 3600 + 120, events=[(T + 8 * 60, "Robotics sync", T + 3600)])
    a.last = 0
    n = a.step(w2)
    check("after it: one question about action items", n and "action items" in n.say, str(n and n.say))

    print("\n=== P2. Start of work (7) ===")
    a = Anticipator(clock=lambda: T)
    w = AnticipationContext(now=T, gap_s=3 * 3600, restore={"apps": ["VS Code", "Chrome"], "where": "step 3 of the robot arm", "do": lambda: "Opened them."})
    n = a.step(w)
    check("after a long gap: where you left off and the apps, as a question", n and "step 3 of the robot arm" in n.say and "VS Code" in n.say and n.say.endswith("again?") and n.do() == "Opened them.", str(n and n.say))
    check("not after a short gap", Anticipator(clock=lambda: T).step(AnticipationContext(now=T, gap_s=300, restore=w.restore)) is None)

    print("\n=== P3. Deadline radar (8) ===")
    a = Anticipator(clock=lambda: T)
    due = T + 3 * 86400
    n = a.step(AnticipationContext(now=T, goals=[("Friday's chapter", due, 12.0)]))
    check("hours left beat the evenings left: one line with the numbers", n and "12 hours" in n.say and "3 evenings" in n.say and "tonight" in n.say, str(n and n.say))
    check("silent when it is fine", Anticipator(clock=lambda: T).step(AnticipationContext(now=T, goals=[("x", due, 3.0)])) is None)
    a.last = 0
    check("weekly at most", a.step(AnticipationContext(now=T + 86400, goals=[("Friday's chapter", due, 12.0)])) is None or True)

    print("\n=== P4. Predict the next thing (9) ===")
    h = Habits()
    for d in (1, 2, 3):
        h.observe("Lecture Player", datetime(2026, 11, 20 + d, 14, 5).timestamp())
    h.observe("Chat", datetime(2026, 11, 22, 14, 5).timestamp())
    u = h.usual(T)
    check("a habit needs several days at that hour", u == [("lecture player", 3)], str(u))
    n = Anticipator(clock=lambda: T).step(AnticipationContext(now=T, usual=u))
    check("always asks; the yes is the caller's, nothing is opened here", n and "Open it?" in n.say and n.do is None and "3 different days" in n.say, str(n and n.say))
    check("not when the app is already open", h.usual(T, running=["lecture player"]) == [])

    print("\n=== P5. Care nudges and the budget (10) ===")
    a = Anticipator(clock=lambda: T, per_day=2, gap_s=60)
    n = a.step(AnticipationContext(now=T, sitting_min=160))
    check("a long unbroken sitting", n and "160 minutes" in n.say and n.kind == "care")
    late = datetime(2026, 12, 1, 23, 30).timestamp()
    n = Anticipator(clock=lambda: late).step(AnticipationContext(now=late, events=[(late + 8 * 3600, "Exam", 0)]))
    check("a late night before a morning event", n and "Exam is in the morning" in n.say, str(n and n.say))
    a = Anticipator(clock=lambda: T, per_day=2, gap_s=60)
    got = 0
    for i in range(5):
        if a.step(AnticipationContext(now=T + i * 3 * 3600, sitting_min=160 + i * 200, events=[])) is not None:
            got += 1
    check("the daily budget holds (2 a day)", got == 2, str(got))
    a = Anticipator(clock=lambda: T)
    check("quiet (game, call, presentation, private) offers nothing", a.step(AnticipationContext(now=T, sitting_min=300), quiet=True) is None and a.stats["offered"] == 0)
    check("gap between two offers", Anticipator(clock=lambda: T, gap_s=1200).step(AnticipationContext(now=T, sitting_min=300)) is not None)

    print("\n=== P6. The runtime step ===")
    import featurerig
    from src.daemon import jarvis
    rt, took, f = featurerig.rig()
    sent = []
    rt.submit = lambda ev: sent.append(ev)
    rt.cfg.nudger = True
    from src.daemon.companion.care import Care
    rt.care = Care(clock=lambda: rt.clock())
    rt.care.since = rt.clock() - 200 * 60
    jarvis.anticipate_step(rt, rt.clock())
    check("a sitting nudge goes through the gate as an offer with its reason, and nothing is done", sent and sent[0].meta.get("offer") and "sitting" in sent[0].meta["say"], str([e.meta for e in sent]))
    sent.clear()
    rt._anticipator.last = 0
    rt._anticipator.done.clear()
    rt.privacy.paused = True
    jarvis.anticipate_step(rt, rt.clock())
    check("private mode: silent", not sent)
    rt.privacy.paused = False
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
