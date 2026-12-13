"""
tst_moment.py -- ASH at one moment, in one object (src/daemon/companion/moment.py).

  M1  capabilities come from the sensor registry, not a constant; privacy takes the private ones away; a dead sensor is named with its reason
  M2  one answer to "may ASH volunteer now?", with the first reason
  M3  a layer that fails is named in .not_available and the rest is still built
  M4  every NEEDS path exists in the schema, and every schema field has a consumer (no dead fields, no unknown reads)
  M5  the machine and calendar are read once per tick, not once per nudge engine
  M6  the turn layer is staged: capture() never carries the PREVIOUS line's reading; refresh_turn() carries this one's
  R1  the REAL PrivacyPolicy, Focus, KidsMode and Frame are read correctly (a fake with the wrong attribute name would pass and hide a broken read)
  G1  the gate decides focus and the first minutes itself, from the moment, before a held remark costs budget
  G2  through the real runtime: a remark during focus is held and recorded, an answer is still given

Run:  PYTHONIOENCODING=utf-8 python tests/tst_moment.py
"""
import dataclasses
import os
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tst_wondering as tw  # noqa: E402
from src.daemon.companion.moment import Moment, NEEDS, SelfLayer  # noqa: E402

check = tw.check


def sensor(state, why=""):
    return NS(state=NS(value=state), unavailable_reason=why)


def fake_runtime(paused=False, muted=False, focus=False, activity="", sensors=None, actuators=None):
    return NS(clock=lambda: 1000.0, privacy=NS(paused=paused), gate=NS(muted=muted),
              focus=NS(active=lambda now=None: focus), occasion=NS(now=lambda: activity, context=lambda: activity),
              periphery=NS(sensors=sensors or {}, actuators=actuators or {}), _user_busy=0.6, _idle_now=12.0, _last_title="x")


def test_capabilities_are_real():
    print("\n=== M1. Capabilities are real ===")
    runtime = fake_runtime(sensors={"screenshot": sensor("active"), "camera": sensor("unavailable", "no camera found"), "idle": sensor("active")},
                           actuators={"speak": sensor("active")})
    moment = Moment.capture(runtime, None, 1000.0)
    check("screen is there", moment.is_available("screen"))
    check("camera is NOT there: nothing is plugged in", not moment.is_available("camera"))
    check("the speaker is there", moment.is_available("speaker"))
    check("the dead sensor is named with its reason", ("camera", "no camera found") in moment.self_.degraded, str(moment.self_.degraded))
    private = Moment.capture(fake_runtime(paused=True, sensors={"screenshot": sensor("active")}), None, 1000.0)
    check("privacy paused takes the screen away", not private.is_available("screen"))
    check("... and keeps memory", private.is_available("memory"))


def test_may_ash_volunteer():
    print("\n=== M2. May ASH speak? ===")
    check("free", Moment.capture(fake_runtime(), None, 1000.0).speak.ok)
    for options, reason in (({"paused": True}, "privacy mode on"), ({"muted": True}, "muted"), ({"focus": True}, "focus mode on"),
                            ({"activity": "gaming"}, "busy: gaming")):
        speak = Moment.capture(fake_runtime(**options), None, 1000.0).speak
        check(f"held: {reason}", (not speak.ok) and speak.why == reason, speak.why)
    speak = Moment.capture(fake_runtime(paused=True, muted=True), None, 1000.0).speak
    check("two reasons: the first one named", speak.why == "privacy mode on", speak.why)


def test_a_broken_layer_is_named():
    print("\n=== M3. A broken layer is named, not hidden ===")
    runtime = fake_runtime()
    runtime.occasion = NS(now=lambda: 1 / 0, context=lambda: "")
    moment = Moment.capture(runtime, None, 1000.0)
    check("scene failed and says so", any(layer == "scene" for layer, _error in moment.not_available), str(moment.not_available))
    check("person still built", moment.person.busy == 0.6)


def test_schema_and_consumers_agree():
    print("\n=== M4. Schema and consumers agree ===")
    probe = Moment()
    unknown = [(consumer, path) for consumer, paths in NEEDS.items() for path in paths if probe.get(path, "<<none>>") == "<<none>>"]
    check("every declared need is a real field", not unknown, str(unknown))
    declared = {path for paths in NEEDS.values() for path in paths}
    every_field = []
    for layer_name in ("self_", "body", "scene", "person", "turn", "speak"):
        for layer_field in dataclasses.fields(getattr(probe, layer_name)):
            every_field.append(("self" if layer_name == "self_" else layer_name) + "." + layer_field.name)
    # fields kept for the people reading a Moment in a trace, not for a part of the brain yet
    trace_only = {"turn.text", "turn.source", "turn.expects", "turn.meant", "turn.heard_conf", "turn.act", "turn.open_questions", "person.engagement"} & set(every_field)
    dead = [path for path in every_field if path not in declared and path not in trace_only]
    check("no field without a consumer", not dead, str(dead))
    check("view() returns exactly what was declared", set(Moment().view("gate")) == set(NEEDS["gate"]))


def test_one_machine_read_per_tick():
    print("\n=== M5. One machine read per tick ===")
    from src.daemon.ambient import AmbientRuntime
    reads_at = []
    fake_host = NS(_tick_nudge_context_cache=None)
    fake_host._read_nudge_context = lambda now, idle_seconds: (reads_at.append(now), object())[1]
    nudge_context = AmbientRuntime._nudge_context
    first = nudge_context(fake_host, 50.0, 3.0)
    second = nudge_context(fake_host, 50.0, 3.0)
    check("same tick, same context, one read", first is second and reads_at == [50.0], str(reads_at))
    next_tick = nudge_context(fake_host, 80.0, 3.0)
    check("next tick reads again", next_tick is not first and reads_at == [50.0, 80.0], str(reads_at))


def test_turn_layer_is_staged():
    print("\n=== M6. The turn layer is staged ===")
    runtime = fake_runtime()
    runtime._last_reading = NS(act="question", focus="old topic")           # left over from the line before
    runtime._classified_input = NS(kind="said_to_ash", meant=True, expects="answer")
    event = NS(text="what time is it", source="keyboard", meta={})
    moment = Moment.capture(runtime, event, 1000.0)
    check("capture: the line itself", moment.turn.text == "what time is it" and moment.turn.kind == "said_to_ash" and moment.turn.meant)
    check("capture: the previous line's reading is NOT taken for this one's", moment.turn.act == "" and moment.turn.focus == "", f"{moment.turn.act!r}/{moment.turn.focus!r}")
    runtime._last_reading = NS(act="question", focus="time")                # comprehended now
    refreshed = moment.refresh_turn(runtime, event, 1000.0)
    check("refresh_turn: this line's reading", refreshed.turn.act == "question" and refreshed.turn.focus == "time")
    check("refresh_turn: the rest of the moment is the same", refreshed.self_ is moment.self_ and refreshed.person is moment.person and refreshed.at == moment.at)


def test_real_objects_are_read_correctly():
    print("\n=== R1. The real objects, not fakes ===")
    from src.daemon.nlu import frame
    from src.daemon.nlu.classified_input import ClassifiedInput
    from src.daemon.agenda.focus import Focus
    from src.daemon.companion.kids import KidsMode
    from src.daemon.privacy import PrivacyPolicy

    clock = lambda: 1000.0  # noqa: E731
    privacy = PrivacyPolicy()
    focus = Focus(clock=clock)
    kids = KidsMode(clock=clock)
    runtime = NS(clock=clock, privacy=privacy, gate=NS(muted=False), focus=focus, kids=kids, occasion=NS(now=lambda: "", context=lambda: ""),
                 periphery=NS(sensors={"screenshot": sensor("active")}, actuators={}))
    quiet = Moment.capture(runtime, None, 1000.0)
    check("nothing on: all three are off and ASH may speak", not (quiet.self_.privacy_mode or quiet.self_.focus_mode or quiet.self_.kids_mode) and quiet.speak.ok)

    privacy.paused = True
    paused = Moment.capture(runtime, None, 1000.0)
    check("PrivacyPolicy.paused is seen", paused.self_.privacy_mode and paused.speak.why == "privacy mode on", paused.speak.why)
    check("...and takes the screen away", not paused.is_available("screen"))
    privacy.paused = False

    focus.until = 1000.0 + 600.0
    focusing = Moment.capture(runtime, None, 1000.0)
    check("Focus.active() is seen", focusing.self_.focus_mode and focusing.speak.why == "focus mode on", focusing.speak.why)
    focus.until = 0.0

    kids.start("start kids mode", 1000.0)
    check("KidsMode.active is seen", Moment.capture(runtime, None, 1000.0).self_.kids_mode)

    classified = ClassifiedInput("said_to_ash", "console", "", True, "act")
    runtime._classified_input = classified
    runtime._frame = frame.build(classified, "question", "what is on my screen", {"memory"})
    event = NS(text="what is on my screen", source="console", meta={})
    reread = Moment.capture(runtime, event, 1000.0).refresh_turn(runtime, event, 1000.0)
    check("Frame.missing is seen", reread.turn.not_available == ("screen",) and reread.turn.needs == ("screen",), f"{reread.turn.needs} / {reread.turn.not_available}")


def test_gate_decides_from_the_moment():
    print("\n=== G1. The gate, from the moment ===")
    from src.daemon.companion.attention import AttentionGate, Disposition
    from src.brain.signals import Drives
    from src.senses.base import Modality, SensorEvent

    def volunteered_offer(urgency=0.3):
        return SensorEvent(source="flow", modality=Modality.TEXT, text="x", salience=0.6, urgency=urgency, ts=1000.0, persistable=False,
                           meta={"offer": "nudger", "offer_strength": 0.95})

    def moment_with(focus_mode=False, just_started=False, not_available=()):
        return Moment(self_=SelfLayer(focus_mode=focus_mode, just_started=just_started), not_available=tuple(not_available))

    def fresh_gate():
        return AttentionGate(quiet_hours=None)

    gate = fresh_gate()
    decision = gate.decide(volunteered_offer(), Drives(), now=1000.0, moment=moment_with())
    check("no focus, not just started: said", decision.disposition == Disposition.RESPOND, str(decision.reasons))
    gate = fresh_gate()
    decision = gate.decide(volunteered_offer(), Drives(), now=1000.0, moment=moment_with(focus_mode=True))
    check("focus: held, and says who held it", decision.disposition == Disposition.OBSERVE and decision.held_by == "focus", f"{decision.disposition} {decision.held_by}")
    check("...and the held remark cost nothing: no budget spent, no politeness timer armed",
          gate._budget_spent(1000.0) == 0 and gate._last_response == 0.0 and len(gate._offers) == 0,
          f"{gate._budget_spent(1000.0)} {gate._last_response} {len(gate._offers)}")
    decision = gate.decide(volunteered_offer(), Drives(), now=1010.0, moment=moment_with())
    check("...so the same remark after the focus is still allowed", decision.disposition == Disposition.RESPOND, str(decision.reasons))

    gate = fresh_gate()
    addressed = SensorEvent(source="keyboard", modality=Modality.TEXT, text="what time is it", salience=0.6, urgency=0.0, ts=1000.0, persistable=False, addressed=True)
    check("focus never stops an answer to a question", gate.decide(addressed, Drives(), now=1000.0, moment=moment_with(focus_mode=True)).disposition == Disposition.RESPOND)
    probable = SensorEvent(source="microphone", modality=Modality.TEXT, text="what time is it", salience=0.6, urgency=0.0, ts=1000.0, persistable=False,
                           meta={"address": {"likely": True, "confidence": 0.9}})
    check("...nor to a probable one", gate.decide(probable, Drives(), now=1000.0, moment=moment_with(focus_mode=True)).disposition == Disposition.RESPOND)

    gate = fresh_gate()
    check("first minutes: an un-urgent offer is dropped", gate.decide(volunteered_offer(0.3), Drives(), now=1000.0, moment=moment_with(just_started=True)).disposition == Disposition.IGNORE)
    check("...an urgent one gets through", gate.decide(volunteered_offer(0.9), Drives(), now=1000.0, moment=moment_with(just_started=True)).disposition == Disposition.RESPOND)
    alert = SensorEvent(source="system", modality=Modality.TEXT, text="battery 4%", salience=0.9, urgency=0.95, ts=1000.0, persistable=False)
    check("...and it is only offers: a critical alert is not held", fresh_gate().decide(alert, Drives(), now=1000.0, moment=moment_with(just_started=True)).disposition == Disposition.RESPOND)

    decision = fresh_gate().decide(volunteered_offer(), Drives(), now=1000.0, moment=moment_with(not_available=[("self", "boom")]))
    check("self layer unreadable: it stays quiet rather than guess", decision.disposition == Disposition.OBSERVE and "unreadable" in " ".join(decision.reasons), str(decision.reasons))
    check("called as before, without a moment: unchanged", fresh_gate().decide(volunteered_offer(), Drives(), user_busy=0.0, now=1000.0).disposition == Disposition.RESPOND)


def test_gate_through_the_real_runtime():
    print("\n=== G2. Through the real runtime ===")
    import tempfile
    import time
    import tst_modellast as tm
    from src.daemon.agenda.focus import Focus
    from src.senses.base import Modality, SensorEvent

    runtime = tm.rig()
    lines_said = []
    original_sink = runtime.response_sink
    runtime.response_sink = lambda text, meta: (lines_said.append(text), original_sink(text, meta))
    runtime.cfg.notices_path = os.path.join(tempfile.mkdtemp(), "notices.json")
    runtime._restart_checked = True
    runtime.started_at = time.time() - 3600
    runtime.focus = Focus(clock=runtime.clock)
    runtime.focus.until = runtime.clock() + 3600

    def volunteer(line):
        said_before = len(lines_said)
        runtime.submit(SensorEvent(source="flow", modality=Modality.TEXT, text=line, salience=0.6, urgency=0.3, ts=runtime.clock(), persistable=False,
                                   meta={"offer": "situation", "offer_strength": 0.9, "say": line, "topic": "situation", "situation": "test"}))
        runtime._tick()
        return lines_said[said_before:]

    said = volunteer("Memory is 93% full, so things may slow down.")
    check("focusing: the remark is not said", said == [], str(said))
    check("...it is recorded as held, for the summary at the end", sum(runtime.focus.held.values()) == 1, str(runtime.focus.held))
    _used, answer = runtime.say("what time is it")
    check("...while a question is still answered", answer, str(answer))
    check("the moment of that line has its reading", runtime.moment is not None and runtime.moment.turn.act == "question" and runtime.moment.turn.text == "what time is it",
          str(runtime.moment and runtime.moment.turn))
    runtime.focus.until = 0.0
    said = volunteer("Memory is 94% full, so things may slow down.")
    check("after the focus: said", said == ["Memory is 94% full, so things may slow down."], str(said))


if __name__ == "__main__":
    test_capabilities_are_real()
    test_may_ash_volunteer()
    test_a_broken_layer_is_named()
    test_schema_and_consumers_agree()
    test_one_machine_read_per_tick()
    test_turn_layer_is_staged()
    test_real_objects_are_read_correctly()
    test_gate_decides_from_the_moment()
    test_gate_through_the_real_runtime()
    tw.summary() if hasattr(tw, "summary") else None
