"""
tst_scenetrig.py -- JARVIS 20: a scene begun by something that happened (a lecture started), not only by a phrase. Off unless the person tied a scene to the event (scene_triggers); says what really happened; ends with the lecture;
never replaces a scene already on.

Run:  PYTHONIOENCODING=utf-8 python tests/tst_scenetrig.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
import tst_effects as te  # noqa: E402

check = tw.check


def s1_trigger():
    print(chr(10) + "=== S1. Event-started scenes ===")
    rt = te.rig(notes=True, notes_path=os.path.join(tempfile.mkdtemp(), 'n.json'), scenes=True, scenes_cfg={"work": {"apps": [], "quiet_min": 60, "say": "Work mode."}}, scene_triggers={"lecture_start": "work"})
    rt.cfg.life_dir = tempfile.mkdtemp()
    now = rt.clock()
    check("nothing is on to begin with", rt.scenes.current is None)
    from src.daemon import jarvis
    line = jarvis._lecture_start(rt, "start lecture notes", now)
    check("a lecture starting switches the tied scene on, and says what happened", rt.scenes.current == "work" and "Work mode is on too -- quiet for 60 minutes" in line and "Say “end work mode” to stop it." in line, line)
    check("it is quiet (volunteered remarks muted) while it lasts", getattr(rt, "_quiet_until", None) is not None)
    rt._lecture.add("The homework is due on Friday please read chapter four", now)
    out = jarvis._lecture_stop(rt, "that's the end of the lecture", now + 60)
    check("the lecture ending ends that scene with it", rt.scenes.current is None and out.endswith("Work mode is off again."), out)
    check("and the quiet is lifted", getattr(rt, "_quiet_until", None) is None)


def s2_off_by_default():
    print(chr(10) + "=== S2. Off unless asked for ===")
    rt = te.rig(notes=True, notes_path=os.path.join(tempfile.mkdtemp(), 'n.json'), scenes=True, scenes_cfg={"work": {"apps": [], "quiet_min": 60}})
    rt.cfg.life_dir = tempfile.mkdtemp()
    from src.daemon import jarvis
    line = jarvis._lecture_start(rt, "start lecture notes", rt.clock())
    check("no trigger configured: no scene, nothing added to the reply", rt.scenes.current is None and "mode is on" not in line, line)
    jarvis._lecture_stop(rt, "stop", rt.clock())
    rt2 = te.rig(notes=True, notes_path=os.path.join(tempfile.mkdtemp(), 'n.json'), scenes=True, scenes_cfg={"work": {"apps": [], "quiet_min": 60}}, scene_triggers={"lecture_start": "work"})
    rt2.cfg.life_dir = tempfile.mkdtemp()
    rt2.scenes.current = "movie"
    line = jarvis._lecture_start(rt2, "start lecture notes", rt2.clock())
    check("a scene already on is never replaced", rt2.scenes.current == "movie" and "mode is on" not in line, line)
    rt3 = te.rig(notes=True, notes_path=os.path.join(tempfile.mkdtemp(), 'n.json'), scenes=True, scene_triggers={"lecture_start": "no such scene"})
    rt3.cfg.life_dir = tempfile.mkdtemp()
    line = jarvis._lecture_start(rt3, "start lecture notes", rt3.clock())
    check("a trigger naming a scene that does not exist does nothing", rt3.scenes.current is None and "mode is on" not in line, line)
    check("ashd reads scene_triggers from daemon.json", "scene_triggers=dict(cfg.get(\"scene_triggers\") or {})" in open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ashd.py"), encoding="utf-8").read())


if __name__ == "__main__":
    s1_trigger()
    s2_off_by_default()
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
