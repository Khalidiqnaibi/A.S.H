"""
tst_jobs.py -- work that waits on the network runs beside ASH, and is spoken when it is done.

28 Nov: 'can this PC run X' and 'learn how to ...' did their lookups on the thread that listens. Run:  PYTHONIOENCODING=utf-8 python tests/tst_jobs.py
"""

import os
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
from src.daemon.agenda import jobs  # noqa: E402

check = tw.check


def j1_jobs():
    print("\n=== J1. A job is acknowledged at once, runs beside, and is spoken when done ===")
    said = []
    j = jobs.Jobs(say=said.append)
    gate = threading.Event()

    def slow():
        gate.wait(2)
        return 42
    ack = j.start("checking Cyberpunk", slow, lambda r: f"The answer is {r}.", ack="Checking...")
    check("the caller gets the acknowledgement straight away and is not blocked", ack == "Checking..." and said == [] and len(j.active()) == 1)
    check("'what are you doing' lists it", jobs.asks_status("what are you doing?") and "checking Cyberpunk" in j.status())
    gate.set()
    for _ in range(40):
        if said:
            break
        time.sleep(0.05)
    check("the result is spoken when it ends", said == ["The answer is 42."] and not j.active(), str(said))
    check("nothing running: said so", j.status() == "Nothing running right now.")


def j2_cancel_and_fail():
    print("\n=== J2. Stopping one, and one that fails ===")
    said = []
    j = jobs.Jobs(say=said.append)
    gate = threading.Event()
    j.start("a lookup", lambda: gate.wait(2) or 1, lambda r: "done", ack="Working.")
    check("'stop that' drops it", jobs.asks_stop("stop that") and j.stop() == "Okay, dropped a lookup." and not j.active())
    gate.set()
    time.sleep(0.3)
    check("a dropped job's result is NOT said", said == [], str(said))
    s2 = []
    j2 = jobs.Jobs(say=s2.append)

    def boom():
        raise OSError("no")
    j2.start("a check", boom, lambda r: "x", ack="Working.")
    time.sleep(0.3)
    check("a job that raises ends with one honest line", s2 == ["I couldn't finish a check: OSError."], str(s2))
    check("not the other status lines", not jobs.asks_status("what time is it") and not jobs.asks_stop("stop"))


def j3_runtime():
    print("\n=== J3. On the runtime ===")
    import tst_effects as te
    from src.daemon.devices import machine
    from src.daemon.agenda import net
    from src.daemon import ambient  # noqa: F401
    h = te.rig()
    rt = getattr(h, "rt", h)
    GB = 1024 ** 3
    gate = threading.Event()
    game = {"name": "Cyberpunk 2077", "minimum": {"ram_gb": 12.0, "gpu": ["GeForce GTX 1060 6GB"], "gfx_text": "x"}, "recommended": None}

    def slow_req(name):
        gate.wait(3)
        return game
    rt._machine = machine.Machine(procs=lambda: [], mem=lambda: (50.0, GB, 16 * GB), spec=lambda: {"ram": 20 * GB, "gpus": ["NVIDIA GeForce GTX 1630"]},
                                  online=lambda: True, req=slow_req)
    t0 = time.time()
    h.say("can my pc run cyberpunk", source="console")
    took = time.time() - t0
    check("the loop is not held: an acknowledgement comes back at once, before the lookup ends", took < 1.5 and h.out[-1] == "Checking what cyberpunk needs...", f"{took:.1f}s {h.out[-1]}")
    h.say("what are you doing", source="console")
    check("while it runs, 'what are you doing' says so", "checking what cyberpunk needs" in h.out[-1], h.out[-1])
    gate.set()
    for _ in range(60):
        if any("Cyberpunk 2077" in o for o in h.out):
            break
        time.sleep(0.05)
    check("and the answer is spoken when it is ready", any(o.startswith("Probably not: Cyberpunk 2077") for o in h.out), str(h.out[-2:]))


def j4_ack_first():
    print("\n=== J4. The acknowledgement is spoken before a quick result (29 Nov: a 10 ms job said its result first) ===")
    order = []
    j = jobs.Jobs(say=lambda t: order.append(("result", t)))
    ack = j.start("reading a folder", lambda: 1, lambda r: "I read 17 files.", ack="Reading it.")
    order.append(("ack", ack))
    for _ in range(40):
        if len(order) >= 2:
            break
        time.sleep(0.05)
    check("the ack comes first, then the result", [o[0] for o in order] == ["ack", "result"], str(order))


def j5_still_working():
    print(chr(10) + "=== J5. A job past its limit says it is still working, once; a quick one does not ===")
    import time as _t
    from src.daemon.agenda.jobs import Jobs
    said = []
    js = Jobs(say=said.append, slow_s=0.2)
    js.start("the slow lookup", lambda: _t.sleep(0.6) or "x", lambda r: "Done: the slow lookup.")
    _t.sleep(1.2)
    still = [x for x in said if x.startswith("Still working on the slow lookup")]
    check("past its limit: one 'still working', then the result", len(still) == 1 and said[-1] == "Done: the slow lookup.", str(said))
    said.clear()
    js.start("the quick one", lambda: "y", lambda r: "Done: the quick one.")
    _t.sleep(0.8)
    check("quick: only the result", said == ["Done: the quick one."], str(said))


if __name__ == "__main__":
    j5_still_working()
    j1_jobs()
    j2_cancel_and_fail()
    j3_runtime()
    j4_ack_first()
    print("\n" + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
