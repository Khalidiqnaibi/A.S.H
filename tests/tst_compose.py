"""tests/tst_compose.py -- building tasks out of blocks (src/daemon/compose): the time formats, the validator over a corpus of mixed requests (the room watch is one of them), the interpreter under a fake
clock with fake sensors, the planner against a stand-in model, the plan store, and the claim gate."""
import datetime
import json
import os
import sys
import tempfile
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.daemon.compose import blocks, plan as plan_mod, planner, times
from src.daemon.compose.ledger import Ledger
from src.daemon.compose.runner import Runner
from src.daemon.compose.store import PlanStore
from src.daemon.runtime.rt_compose import ComposeMixin

failures = []
NOW = datetime.datetime(2024, 5, 1, 16, 0).timestamp()
HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = json.load(open(os.path.join(HERE, "data", "compose_corpus.json"), encoding="utf-8"))


def check(name, ok, detail=""):
    print(("  PASS  " if ok else "  FAIL  ") + name + ("" if ok else f"  {detail}"))
    if not ok:
        failures.append(name)


class FakeProbe:
    def __init__(self):
        self.battery_v = (50.0, False)
        self.files = {}
        self.procs = {"chrome.exe"}

    def battery(self):
        return self.battery_v

    def cpu(self):
        return 10.0

    def processes(self):
        return set(self.procs)

    def listdir(self, path):
        return dict(self.files)

    def mtime(self, path):
        return None


def make_rt(box):
    said, phoned, acts = [], [], []
    pipe = SimpleNamespace(route=lambda name, text: f"[{name}] {text}", act=lambda text: acts.append(text) or ("done: " + text), ask=lambda text: "an answer")
    rt = SimpleNamespace(
        privacy=SimpleNamespace(paused=False), kids=None, cfg=SimpleNamespace(guard=True, chooser_embed=None),
        periphery=SimpleNamespace(sensors={"camera": object(), "microphone": SimpleNamespace(_last_rms=0.0)}), gate=SimpleNamespace(muted=False),
        phone=SimpleNamespace(can_alert=lambda: True, notify=lambda t, alert=False: phoned.append(t) or True),
        compose_probe=FakeProbe(), _idle_seconds=lambda: 5.0, clock=lambda: box[0],
        response_sink=lambda text, meta: said.append(text), _pipeline_ctx=lambda: pipe)
    rt.obs = Ledger(None, clock=lambda: box[0])
    return rt, said, phoned, acts


def used(plan):
    reg = blocks.default()
    names = {r.source for r in plan.rules if r.source}
    for steps in [plan.now_steps, plan.finally_steps] + [r.do for r in plan.rules]:
        names.update(s.block for s in steps)
    return names


def test_times():
    print("=== times ===")
    p = times.parse_time
    check("a clock time later today", p("19:00", NOW) == datetime.datetime(2024, 5, 1, 19, 0).timestamp())
    check("a clock time already past is tomorrow's", p("07:00", NOW) == datetime.datetime(2024, 5, 2, 7, 0).timestamp())
    check("...or today's, looking back", p("07:00", NOW, past=True) == datetime.datetime(2024, 5, 1, 7, 0).timestamp())
    check("relative forward and back", p("+2h", NOW) == NOW + 7200 and p("-3h", NOW) == NOW - 10800 and p("+90s", NOW) == NOW + 90)
    check("a sentence is not a time", p("7pm", NOW) is None and p("till seven", NOW) is None and p("25:00", NOW) is None)


def test_corpus():
    print("=== the corpus: validator ===")
    box = [NOW]
    rt, *_ = make_rt(box)
    for e in CORPUS["tasks"]:
        plan, errors = plan_mod.validate(e["plan"], rt, NOW)
        check("valid: " + e["request"][:60], plan is not None, str(errors))
        if plan is not None:
            check("   uses " + ", ".join(sorted(e["blocks"])), used(plan) == set(e["blocks"]), str(used(plan)))
            check("   acts == %s" % e["acts"], plan.acts == e["acts"])
            check("   reads back", plan_mod.describe(plan, NOW).endswith("Go ahead?"))
    for e in CORPUS["invalid"]:
        plan, errors = plan_mod.validate(e["plan"], rt, NOW)
        check("rejected: " + e["why"], plan is None and any(e["error"] in x for x in errors), str(errors))
    rt.privacy.paused = True
    plan, errors = plan_mod.validate(CORPUS["tasks"][0]["plan"], rt, NOW)
    check("privacy mode makes the camera unavailable, so the plan is not valid", plan is None and any("privacy mode is on" in x for x in errors), str(errors))


def test_runner():
    print("=== the interpreter ===")
    box = [NOW]
    rt, said, phoned, acts = make_rt(box)
    raw = {"compose": True, "summary": "test", "window": {"until": "+3h"},
           "rules": [{"when": {"value": {"block": "battery_percent", "params": {}}, "op": "<", "than": 20}, "do": [{"block": "notify_phone", "params": {"text": "{what}"}}], "record": True},
                     {"when": {"every": "+1h"}, "do": [{"block": "say", "params": {"text": "stretch"}}], "record": False},
                     {"when": {"at": "16:30"}, "do": [{"block": "say", "params": {"text": "half past"}}], "record": False}],
           "finally": [{"block": "say", "params": {"text": "bye"}}]}
    plan, errors = plan_mod.validate(raw, rt, NOW)
    check("the test plan is valid", plan is not None, str(errors))
    runner = Runner(None, clock=lambda: box[0])
    t = runner.add(plan, "req", NOW)
    for dt in range(0, 3 * 3600 + 61, 60):
        box[0] = NOW + dt
        rt.compose_probe.battery_v = (15.0 if (1800 <= dt < 3600 or dt >= 6000) else 40.0, False)
        runner.tick(rt, box[0])
    check("a number rule fires when it crosses, once, and again after it has gone back", len(phoned) == 2 and phoned[0].startswith("Battery at 15%"), str(phoned))
    check("an interval rule fires on schedule", said.count("stretch") == 2, str(said))
    check("an 'at' rule fires once", said.count("half past") == 1, str(said))
    check("the finally steps run when the window ends, and the task is done", said[-1] == "bye" and t["status"] == "done", str(said[-3:]) + t["status"])
    check("what a rule recorded is in the ledger", len(rt.obs.since(NOW, "battery_percent")) == 2)

    box = [NOW]
    rt, said, phoned, acts = make_rt(box)
    raw = {"compose": True, "window": {"until": "+1h"},
           "rules": [{"when": {"event": {"block": "folder_new_files", "params": {"path": "/tmp/dl"}}}, "do": [{"block": "do_command", "params": {"text": "close the browser"}}, {"block": "say", "params": {"text": "{what}"}}]}]}
    plan, errors = plan_mod.validate(raw, rt, NOW)
    runner = Runner(None, clock=lambda: box[0])
    runner.add(plan, "req", NOW)
    rt.compose_probe.files = {"old.zip": (10, 1.0)}
    runner.tick(rt, NOW)
    rt.compose_probe.files = {"old.zip": (10, 1.0), "new.zip.crdownload": (50, 2.0), "new.zip": (100, 2.0)}
    runner.tick(rt, NOW + 60)
    check("a file still being written is not a finished download", not acts and not said)
    runner.tick(rt, NOW + 120)
    check("a finished download fires the rule: the command ran and the person was told", acts == ["close the browser"] and said == ["new.zip finished downloading"], f"{acts} {said}")

    box = [NOW]
    rt, said, phoned, acts = make_rt(box)
    rt.obs.mark_on("camera", NOW - 7200)
    rt.obs.record("camera", "stranger", "Someone I don't know is in view", t=NOW - 3600)
    rt.obs.mark_off("camera", NOW - 1800)
    plan, errors = plan_mod.validate({"compose": True, "now": [{"block": "ledger_report", "params": {"what": "camera", "from": "-3h", "to": "now"}}]}, rt, NOW)
    out = Runner(None).run_now(rt, plan, NOW)
    check("a question about the past is answered from the ledger, with coverage", "Someone I don't know is in view" in out and "camera" in out.lower(), out)
    plan, errors = plan_mod.validate({"compose": True, "now": [{"block": "ledger_report", "params": {"what": "microphone", "from": "-3h"}}]}, rt, NOW)
    out = Runner(None).run_now(rt, plan, NOW)
    check("...and says so when a sensor was never on", "wasn't on" in out, out)


def test_planner():
    print("=== the planner (a stand-in model) ===")
    box = [NOW]
    rt, *_ = make_rt(box)
    task = CORPUS["tasks"][0]
    calls = []

    def ok_llm(prompt, system):
        calls.append(prompt)
        return json.dumps(task["plan"])

    res = planner.plan_request(rt, task["request"], NOW, ok_llm)
    check("a good plan comes back as a plan", res.ok and used(res.plan) == set(task["blocks"]), str(res))
    check("the model was shown the time, the blocks and the request", "2024-05-01 16:00" in calls[0] and "camera_people" in calls[0] and task["request"] in calls[0])
    seq = iter(["this is not json", json.dumps(task["plan"])])
    n = []
    res = planner.plan_request(rt, task["request"], NOW, lambda p, s: n.append(1) or next(seq))
    check("a reply that is not JSON is asked for again, once", res.ok and len(n) == 2)
    bad = {"compose": True, "rules": [{"when": {"every": "+1h"}, "do": [{"block": "teleport", "params": {}}]}]}
    n = []
    res = planner.plan_request(rt, "x y z", NOW, lambda p, s: n.append(p) or json.dumps(bad))
    check("a plan that fails validation twice is dropped, never run", not res.ok and res.reason == "invalid" and len(n) == 2 and "rejected" in n[1], str(res))
    res = planner.plan_request(rt, task["request"], NOW, lambda p, s: "```json\n" + json.dumps(task["plan"]) + "\n```")
    check("a fenced reply is read", res.ok)
    for e in CORPUS["not_tasks"]:
        res = planner.plan_request(rt, e["request"], NOW, lambda p, s, e=e: json.dumps(e["plan"]))
        check("not a task: " + e["request"][:50], not res.ok and res.reason == e["reason"] and res.missing == e["plan"]["missing"], str(res))

    def boom(p, s):
        raise RuntimeError("no model")

    check("no model: nothing is planned", planner.plan_request(rt, "x", NOW, boom).reason == "error")

    def embed(texts):
        import numpy as np
        out = np.zeros((len(texts), 16), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                out[i, hash(w) % 16] += 1.0
        return out

    got = blocks.default().retrieve(embed, "tell me if the battery is low", k=3)
    names = {b.name for b in got}
    check("retrieval returns blocks and always the ones a plan ends with", len(got) >= 3 and {"say", "notify_phone", "ledger_report"} <= names, str(names))


def test_store():
    print("=== the plan store ===")
    d = tempfile.mkdtemp()
    st = PlanStore(os.path.join(d, "plans.jsonl"), os.path.join(d, "missing.jsonl"))
    st.record("tell me when the battery is low", {"compose": True, "summary": "x"}, "accepted")
    check("an accepted plan is offered for a similar request", len(st.similar("tell me when my battery is low please", None, 2)) == 1)
    check("...and not for an unrelated one", st.similar("what is the weather like", None, 2) == [])
    st.mark_last("stopped_early")
    check("a plan stopped early is no longer offered", st.similar("tell me when my battery is low please", None, 2) == [])
    st.note_missing("x", ["detect cats", "detect cats", "open the door"])
    check("missing capabilities are counted", st.top_missing(1) == [("detect cats", 2)], str(st.top_missing(2)))


def test_gate():
    print("=== the claim gate ===")

    class M(ComposeMixin):
        pass

    m = M()
    m.__dict__["obs"] = Ledger(None)
    check("a first-person claim about the room with nothing watching is replaced", "wasn't watching" in m._ungrounded_observation("Nobody came into the room while you were gone."))
    check("...and so is 'I didn't see anyone'", "wasn't watching" in m._ungrounded_observation("I didn't see anyone."))
    check("a story is left alone", m._ungrounded_observation("The room was quiet and nobody could have guessed what came next.") == "")
    m.__dict__["obs"].mark_on("camera", time.time() - 100)
    out = m._ungrounded_observation("No one came into the room.")
    check("when something was watching, the answer is the ledger's", out.startswith("Between"), out)


def main():
    test_times()
    test_corpus()
    test_runner()
    test_planner()
    test_store()
    test_gate()
    print("FAILED: " + ", ".join(failures) if failures else "all passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
