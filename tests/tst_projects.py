"""tst_projects.py -- C5: a project space. Plain sentences create a project, add to-dos, notes and the video in front to it, show it, tick things off and list all projects ("show my projects" is reached by
meaning, an unseen wording); a name that is not a project is not claimed ("remember for tomorrow: call mom" goes on to the notes). Real sentence encoder, real runtime, no model. Run:
PYTHONIOENCODING=utf-8 python tests/tst_projects.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_MEMORY_DIR", tempfile.mkdtemp())
import featurerig  # noqa: E402
import tst_wondering as tw  # noqa: E402
from src.daemon.memory import projects  # noqa: E402

check = tw.check


def main():
    print("\n=== P1. The parsing ===")
    check("create / add / note / video / show / done / list", [projects.parse(t)["op"] for t in ["start a project called robot arm", "add to the robot arm project: buy two servos", "note for robot arm: torque is 5 kg",
          "add this video to the robot arm project", "what's in the robot arm project", "mark buy two servos done in robot arm", "show my projects"]] == ["create", "add", "add", "add", "show", "done", "list"])
    check("ordinary sentences are not projects", projects.parse("I have a project at work") is None and projects.parse("the weather is nice") is None)
    rt, took, f = featurerig.rig()
    rt.cfg.corpus_path = os.path.join(tempfile.mkdtemp(), "corpus.jsonl")
    rt._front_title = lambda: "Servo basics - YouTube - Opera"
    rt._front_url = lambda: "https://www.youtube.com/watch?v=abcdefghijk"
    print("\n=== P2. Through the real runtime ===")
    for said, want in [("start a project called robot arm", "Started the project robot arm"), ("add to the robot arm project: buy two servos", "Added to robot arm: buy two servos"),
                       ("add to the robot arm project: print the base plate", "Added to robot arm: print the base plate"), ("note for robot arm: servo torque is 5 kg", "Added to robot arm: servo torque is 5 kg"),
                       ("add this video to the robot arm project", "Added it to robot arm")]:
        used, out = rt.say(said)
        check(f"{said!r} -> {want!r}, no model", not used and out[-1].startswith(want), out[-1])
    used, out = rt.say("what's in the robot arm project")
    check("the project is shown with to-dos, notes and the video", not used and "buy two servos" in out[-1] and "torque" in out[-1] and "Servo basics" in out[-1], out[-1])
    used, out = rt.say("mark buy two servos done in robot arm")
    check("a to-do is ticked off", "Ticked off: buy two servos" in out[-1], out[-1])
    used, out = rt.say("what's in the robot arm project")
    check("and it is no longer open", "to do: print the base plate" in out[-1] and "done: 1" in out[-1], out[-1])
    rt.say("start a project called garden lights")
    for said in ["which projects am I working on", "show my projects"]:
        took.clear()
        used, out = rt.say(said)
        check(f"{said!r} -> the list, no model", not used and "robot arm" in out[-1] and "garden lights" in out[-1], f"{took} {out[-1][:80]}")
    print("\n=== P3. Not claimed ===")
    n = len(rt.projects.items["robot arm"]["note"])
    used, out = rt.say("remember for tomorrow: call mom")
    check("a note for a name that is not a project goes on to the notes", len(rt.projects.items["robot arm"]["note"]) == n and "garden lights" not in str(rt.projects.items.get("tomorrow", "")) and "tomorrow" not in rt.projects.items)
    used, out = rt.say("add to the espresso machine project: descale it")
    check("adding to a project that does not exist is not invented", "espresso machine" not in rt.projects.items)
    for said in ["the project at work is a mess", "my group project is due friday"]:
        took.clear()
        rt.say(said)
        check(f"{said!r} is left alone", "_projects_request" not in took, str(took))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
