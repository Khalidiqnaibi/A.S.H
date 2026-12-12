"""
tst_moment.py -- ASH at one moment, in one object (src/daemon/moment.py).

  M1  capabilities come from the sensor registry, not a constant; privacy takes the private ones away; a dead sensor is named with its reason
  M2  one answer to "may ASH volunteer now?", with the first reason
  M3  a layer that fails is named in .missing and the rest is still built
  M4  every NEEDS path exists in the schema, and every schema field has a consumer (no dead fields, no unknown reads)
  M5  the world (calendar, battery, memory) is read once per tick, not once per nudge engine

Run:  PYTHONIOENCODING=utf-8 python tests/tst_moment.py
"""
import dataclasses
import os
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tst_wondering as tw  # noqa: E402
from src.daemon.moment import Moment, NEEDS, SelfLayer, BodyLayer, SceneLayer, PersonLayer, TurnLayer, SpeakLayer  # noqa: E402

check = tw.check


def sensor(state, why=""):
    return NS(state=NS(value=state), unavailable_reason=why)


def rt(paused=False, muted=False, focus=False, activity="", sensors=None, actuators=None):
    return NS(clock=lambda: 1000.0, privacy=NS(paused=paused), gate=NS(muted=muted),
              focus=NS(active=lambda now=None: focus), occasion=NS(now=lambda: activity, context=lambda: activity),
              periphery=NS(sensors=sensors or {}, actuators=actuators or {}), _user_busy=0.6, _idle_now=12.0, _last_title="x")


def m1_capabilities():
    print("\n=== M1. Capabilities are real ===")
    r = rt(sensors={"screenshot": sensor("active"), "camera": sensor("unavailable", "no camera found"), "idle": sensor("active")},
           actuators={"speak": sensor("active")})
    m = Moment.capture(r, None, 1000.0)
    check("screen is there", m.can("screen"))
    check("camera is NOT there: nothing is plugged in", not m.can("camera"))
    check("the speaker is there", m.can("speaker"))
    check("the dead sensor is named with its reason", ("camera", "no camera found") in m.self_.degraded, str(m.self_.degraded))
    p = Moment.capture(rt(paused=True, sensors={"screenshot": sensor("active")}), None, 1000.0)
    check("privacy paused takes the screen away", not p.can("screen"))
    check("... and keeps memory", p.can("memory"))


def m2_speak():
    print("\n=== M2. May ASH speak? ===")
    check("free", Moment.capture(rt(), None, 1000.0).speak.ok)
    for kw, why in (({"paused": True}, "privacy paused"), ({"muted": True}, "muted"), ({"focus": True}, "focus"), ({"activity": "gaming"}, "busy: gaming")):
        s = Moment.capture(rt(**kw), None, 1000.0).speak
        check(f"held: {why}", (not s.ok) and s.why == why, s.why)
    s = Moment.capture(rt(paused=True, muted=True), None, 1000.0).speak
    check("two reasons: the first one named", s.why == "privacy paused", s.why)


def m3_missing():
    print("\n=== M3. A broken layer is named, not hidden ===")
    r = rt()
    r.occasion = NS(now=lambda: 1 / 0, context=lambda: "")
    m = Moment.capture(r, None, 1000.0)
    check("scene failed and says so", any(n == "scene" for n, _e in m.missing), str(m.missing))
    check("person still built", m.person.busy == 0.6)


def m4_schema():
    print("\n=== M4. Schema and consumers agree ===")
    probe = Moment()
    bad = [(c, p) for c, ps in NEEDS.items() for p in ps if probe.get(p, "<<none>>") == "<<none>>"]
    check("every declared need is a real field", not bad, str(bad))
    declared = {p for ps in NEEDS.values() for p in ps}
    every = []
    for lname in ("self_", "body", "scene", "person", "turn", "speak"):
        for f in dataclasses.fields(getattr(probe, lname)):
            every.append(("self" if lname == "self_" else lname) + "." + f.name)
    # fields held for the people reading a Moment in a trace, not for a part of the brain yet
    trace_only = {"turn.text", "turn.source", "turn.expects", "turn.meant", "turn.heard_conf", "turn.act", "turn.open_questions", "person.engagement", "scene.activity_ctx"} & set(every)
    dead = [p for p in every if p not in declared and p not in trace_only]
    check("no field without a consumer", not dead, str(dead))
    check("view() returns exactly what was declared", set(Moment().view("gate")) == set(NEEDS["gate"]))


def m5_one_world():
    print("\n=== M5. One world read per tick ===")
    from src.daemon.ambient import AmbientRuntime
    calls = []
    host = NS(_world_memo=None)
    host._read_situation_world = lambda now, idle: (calls.append(now), object())[1]
    f = AmbientRuntime._situation_world
    a = f(host, 50.0, 3.0)
    b = f(host, 50.0, 3.0)
    check("same tick, same world, one read", a is b and calls == [50.0], str(calls))
    c = f(host, 80.0, 3.0)
    check("next tick reads again", c is not a and calls == [50.0, 80.0], str(calls))


if __name__ == "__main__":
    m1_capabilities()
    m2_speak()
    m3_missing()
    m4_schema()
    m5_one_world()
    tw.summary() if hasattr(tw, "summary") else None
