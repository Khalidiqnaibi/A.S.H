"""tst_meaning4.py -- computer control, the page in front, installed apps, can-it-run, what left this computer, switching apps and learning from the web reached by MEANING (meaning_more.py).

Through the real runtime with the REAL sentence encoder (tst_realclassifier.rig_with_encoder) and fake executors: nothing is pressed, clicked, opened, searched or fetched. Each line was written after
the seeds and is not one of them; it must be taken by the right handler and never by the language model. Ordinary sentences with the same words must be left alone. Run:
PYTHONIOENCODING=utf-8 python tests/tst_meaning4.py     (loads the encoder: about 20 s)"""
import os
import sys
import tempfile
import time
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_realclassifier as trc  # noqa: E402
import tst_control as tc  # noqa: E402
import tst_inventory as ti  # noqa: E402
import tst_desktop as tdk  # noqa: E402
from src.daemon.devices import control, machine
from src.daemon.agenda import net
from src.daemon.nlu import meaning  # noqa: E402

check = tw.check

LINES = [
    # (said, handler that must take it)
    ("could you blow this up to fill my monitor", "_control_request"), ("make the picture go full-screen", "_control_request"), ("I'd like to see this in fullscreen please", "_control_request"),
    ("move down a little on this page", "_control_request"), ("let me see more of the page below", "_control_request"), ("go back to the top", "_control_request"),
    ("open one more tab for me", "_control_request"), ("close the tab I'm on", "_control_request"), ("what on this screen can I press", "_control_request"),
    ("start taking dictation", "_control_request"), ("I'm going to talk and I want you to type it", "_control_request"),
    ("what's this clip I've got on", "_watching_request"), ("which video am I on right now", "_watching_request"), ("who's the uploader of this", "_watching_request"),
    ("keep this video so I can find it again", "_watching_request"), ("what's the point of this lecture", "_watching_request"),
    ("which games have I got on this pc", "_inventory_request"), ("list what programs are installed here", "_inventory_request"),
    ("would starfield run okay on this laptop", "_machine_request"), ("is this computer strong enough for baldur's gate", "_machine_request"), ("could my pc cope with fortnite", "_machine_request"),
    ("have you sent anything online since this morning", "_sent_request"), ("what data have you shared over the internet today", "_sent_request"),
    ("let me see discord now", "_desktop_request"), ("bring me over to the browser", "_desktop_request"), ("hop to notepad", "_desktop_request"),
    ("what ties lieth and my sister together", "_graph_request"), ("is there any link between omar and khalid", "_graph_request"),
    ("I want you to go and study how a stack works", "_learn_request"), ("do some research on regular expressions", "_learn_request"), ("find out about turing machines on the web", "_learn_request"),
]
ORDINARY = ["I scrolled down my feed for an hour last night", "the new tab in my browser is so slow", "my friend watches that channel every day", "that video was hilarious yesterday",
            "she saves every receipt in a folder", "he downloaded too many games last year", "the page on the website looked great", "my laptop ran hot while I was gaming",
            "I sent a package to my cousin today", "we went to the market and switched cars", "I studied for my physics exam all night", "the screen in the cinema was huge"]
CTL = {"_graph_request", "_control_request", "_watching_request", "_inventory_request", "_machine_request", "_sent_request", "_desktop_request", "_learn_request"}


def build():
    rt, took = trc.rig_with_encoder()
    ex = tc.ExN()
    rt.control = control.Control(control.ControlConfig(), ex, clock=lambda: rt.clock())
    inv = ti.mk()
    inv.clock = rt.clock
    inv.items = list(ti.ITEMS)
    inv.at = rt.clock()
    rt.inventory = inv
    rt.desktop = tdk.drig()                              # fake executor: nothing is opened or switched
    rt._front_title = lambda: "Lecture 5 - YouTube - Opera"
    rt._front_url = lambda: "https://www.youtube.com/watch?v=abcdefghijk"
    GB = 1024 ** 3
    rt._machine = machine.Machine(procs=lambda: [], mem=lambda: (50.0, GB, 16 * GB), spec=lambda: {"ram": 20 * GB, "gpus": ["GTX 1630"], "cpu": "i5"}, online=lambda: False, req=lambda n: None)
    net.configure(probe=lambda: False)
    rt._learn_fetch = lambda: None                      # no network in a test
    rt.jobs.sync = True
    for name in ("_graph_request", "_control_request", "_watching_request", "_inventory_request", "_machine_request", "_sent_request", "_desktop_request", "_learn_request"):
        fn = getattr(rt, name)

        def wrap(fn=fn, name=name):
            def w(*a, **k):
                r = fn(*a, **k)
                if r:
                    took.append(name)
                return r
            return w
        setattr(rt, name, wrap())
    return rt, took


def main():
    rt, took = build()
    direct = asked = 0
    print("\n=== M1. Wordings nobody wrote a rule or an example for ===")
    for said, want in LINES:
        took.clear()
        rt._dym = None
        rt.control.dictation.on = False                 # dictation (by design) takes every line until stopped: a test must stop it
        used, out = rt.say(said)
        reply = out[-1] if out else ""
        good = not used and want in took
        near = not used and not good and "Did you mean" in reply and getattr(rt, "_dym", None) is not None
        direct += good
        asked += near
        print(f"  {'ok  ' if good else ('ASK ' if near else 'MISS')} {said!r} -> {want}   took={[t for t in took if t != '_loose_command']} model={bool(used)} {reply[:60]!r}")
    n = len(LINES)
    print(f"   {direct}/{n} taken by the right handler, {asked} more asked about, {n - direct - asked} missed")
    check("at least 70% of the unseen wordings reach the right handler directly", direct / n >= 0.70, f"{direct}/{n}")
    check("together with the 'Did you mean' asks at least 85% are not lost to the model", (direct + asked) / n >= 0.85, f"{direct}+{asked}/{n}")
    print("\n=== M2. Ordinary sentences are left alone ===")
    for said in ORDINARY:
        took.clear()
        rt._dym = None
        used, out = rt.say(said)
        stolen = [t for t in took if t in CTL]
        asked_wrong = bool(getattr(rt, "_dym", None))
        check(f"{said!r} is not taken by one of these features", not stolen and not asked_wrong, f"{took} {out[-1][:60] if out else ''}")
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
