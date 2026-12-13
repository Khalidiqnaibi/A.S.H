"""tst_projectsaid.py -- "I'm working on X for my Y" keeps Y as a project with X in it, and "it's for Z actually" right after renames it.
4 Dec 19:17 / 19:44 / 20:16: only "diagram" and "project" were kept; "relational database", "NoSQL class" and the correction were lost.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_projectsaid.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_modellast as tm  # noqa: E402
from src.daemon.memory import projects  # noqa: E402

check = tw.check


def main():
    print("\n=== P1. Reading it ===")
    check("thing and project", projects.working_on("I'm working on this diagram for my relational database.") == {"item": "diagram", "project": "relational database"})
    check("with 'just'", projects.working_on("I'm just working on this project for my NoSQL class.") == {"item": "project", "project": "NoSQL class"})
    for t in ("I'm making a cake for my mom", "I'm working on it for fun", "I'm working for my dad", "what are you working on"):
        check(f"{t!r} is not a project", projects.working_on(t) is None, str(projects.working_on(t)))
    check("the correction", projects.corrected_for("It's for non relational database class actually.") == "non relational database class")
    check("a correction to a person is not one", projects.corrected_for("it's for my mom") is None)

    print("\n=== P2. In the runtime ===")
    rt = tm.rig()
    rt.projects = projects.Projects(None, clock=lambda: rt.clock())
    used, said = rt.say("I'm working on this diagram for my relational database.")
    check("kept as a project, said back, no model", not used and said and "relational database" in said[-1] and rt.projects.find("relational database"), f"{used} {said}")
    check("with what is being worked on in it", any("diagram" in n["text"] for n in rt.projects.items[rt.projects.find("relational database")]["note"]))
    used, said = rt.say("It's for non relational database class actually.")
    check("corrected: the project is renamed, said back", not used and said and "non relational database class" in said[-1]
          and rt.projects.find("non relational database class") and "relational database" not in rt.projects.items, f"{used} {said} {list(rt.projects.items)}")
    check("and what was in it moved with it", any("diagram" in n["text"] for n in rt.projects.items["non relational database class"]["note"]))
    rt2 = tm.rig()
    used, said = rt2.say("It's for non relational database class actually.")
    check("a correction with nothing said before it is not taken as one", not (said and "changed the project" in said[-1]), f"{used} {said}")
    print("\n=== P3. The model is told, when it answers next ===")
    rt = tm.rig()
    rt.projects = projects.Projects(None, clock=lambda: rt.clock())
    rt.say("I'm working on this diagram for my relational database.")
    rt.say("It's for non relational database class actually.")
    note = rt._project_note(rt.clock())
    check("the note names the thing and what it is for", "diagram" in note and "non relational database class" in note, note)
    rt.say("what do you think of the diagram in front of me")
    check("and it is in what the model is handed for that line", "non relational database class" in str(getattr(rt.brain, "briefing_note", "") or ""),
          str(getattr(rt.brain, "briefing_note", ""))[:200])
    check("three hours later it is not", rt._project_note(rt.clock() + 4 * 3600) == "")
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
