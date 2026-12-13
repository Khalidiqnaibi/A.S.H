"""tst_tasksplan.py -- planning and separating tasks (ideas-2026-12-01 items 9-12). 'Break this down' (3-7 ordered steps from a learned plan, else the model once in a strict list format, kept in a
project only on a yes), 'what's next', 'what's blocking me' (order and the logic engine's implies rules), tick off by voice, time boxes into the timetable, 'how long will this take'. The model is a
fake. Real sentence encoder, real runtime. Run:  PYTHONIOENCODING=utf-8 python tests/tst_tasksplan.py"""
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_MEMORY_DIR", tempfile.mkdtemp())
import featurerig  # noqa: E402
import tst_wondering as tw  # noqa: E402
from src.daemon.agenda import planning  # noqa: E402
from src.daemon.agenda.timetable import Timetable  # noqa: E402

check = tw.check


def main():
    print("\n=== K1. Parsing ===")
    P = planning.parse
    check("break down", P("break this down") == ("breakdown", "") and P("break down building a weather station into steps")[0] == "breakdown" and P("chunk this into smaller tasks")[0] == "breakdown")
    check("next / blocking / tick / box / how long", [P(t)[0] for t in ["what's next", "what's blocking me", "I'm done with the first one", "give each of those 25 minutes", "how long will this take"]]
          == ["next", "blocking", "tick", "timebox", "howlong"])
    check("ordinary talk is not planning", all(P(t) is None for t in ["I broke my phone", "the next bus is at five", "what's the weather", "we split the bill"]))
    check("the model's list is read strictly", planning.parse_list("Sure!\n1. Buy the board\n2) Wire the sensor\n- Write the code\nthanks") == ["Buy the board", "Wire the sensor", "Write the code"])
    rt, took, f = featurerig.rig()
    rt.cfg.corpus_path = os.path.join(tempfile.mkdtemp(), "corpus.jsonl")
    rt.timetable = Timetable(None, clock=time.time)
    asked = []
    rt._plan_llm = lambda prompt: asked.append(prompt) or "Here you go:\n1. Pick the sensors\n2. Order the parts\n3. Wire the board\n4. Write the code\n5. Test outside"
    print("\n=== K2. Break down: the model once, kept only on a yes ===")
    used, out = rt.say("break down building a weather station into steps")
    check("five ordered steps are proposed, the model asked once with a strict format", len(asked) == 1 and "ONLY as a numbered list" in asked[0] and "1. Pick the sensors" in out[-1] and "Keep them" in out[-1], out[-1])
    check("nothing is kept yet", "building a weather station" not in rt.projects.items)
    used, out = rt.say("yes")
    check("a yes keeps them as a project with the to-dos in order", "building a weather station" in rt.projects.items and [t["text"] for t in rt.projects.items["building a weather station"]["todo"]][:2] == ["Pick the sensors", "Order the parts"], out[-1])
    print("\n=== K3. Break down from a learned plan: no model ===")
    asked.clear()
    rt._learn_store().items["pcb design"] = {"summary": "1. Draw the schematic 2. Choose the footprints 3. Route the board 4. Run the checks", "source": "Wikipedia", "at": time.time()}
    used, out = rt.say("break down pcb design into steps")
    check("the learned plan is used and the model is not asked", not asked and "Draw the schematic" in out[-1] and "from what I learned" in out[-1], out[-1])
    rt.say("no")
    check("a no keeps nothing", "pcb design" not in rt.projects.items)
    print("\n=== K4. Next, blocking, tick off ===")
    used, out = rt.say("what's next")
    check("the first open step", "Pick the sensors" in out[-1], out[-1])
    used, out = rt.say("what's blocking me")
    check("the step the most others wait on", "Pick the sensors blocks the most" in out[-1] and "4 other steps" in out[-1], out[-1])
    used, out = rt.say("I'm done with the first one")
    check("tick by voice, and the next one is said", "Ticked off: Pick the sensors" in out[-1] and "Next: Order the parts" in out[-1], out[-1])
    pj = rt.projects.items["building a weather station"]
    rt.logic.add_rule("order the parts implies wire the board") if getattr(rt, "logic", None) is not None else None
    used, out = rt.say("what's next")
    check("and what is next moves on", "Order the parts" in out[-1], out[-1])
    print("\n=== K5. Time boxes and how long ===")
    used, out = rt.say("how long will this take")
    check("a sum with breaks", "minutes for 4 steps" in out[-1], out[-1])
    n = len(rt.timetable.classes)
    used, out = rt.say("give each of those 25 minutes")
    check("boxes go into the timetable as one-off slots", len(rt.timetable.classes) == n + 4 and all(c.get("once") for c in rt.timetable.classes[n:]) and any("in your timetable" in o for o in out[-3:]), str(out[-3:]))
    check("a one-off slot is not weekly", sum(1 for s, e, c in rt.timetable.occurrences(time.time(), days=8) if c.get("once")) <= 4)
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
