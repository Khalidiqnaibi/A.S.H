"""
tst_smoke.py -- a one-second smoke test for the rules added in the last days: each phrase must be answered by a rule, never reach the language model.

Not a replacement for the feature tests: this is the "did I break the front door" check, run first. Phrases that need the network or the real machine are left to their own tests.

Run:  PYTHONIOENCODING=utf-8 python tests/tst_smoke.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
import tst_effects as te  # noqa: E402
from src.daemon.agenda import net
from src.daemon.devices import machine  # noqa: E402

check = tw.check

# (what is said, a part of the answer)
PHRASES = [
    ("what was the last update", ""), ("how do you use your emotions", "emotional state"), ("how does your memory work", "remembered moment"),
    ("what is repair mode", "frustrated"), ("what is a concept", "idea"), ("show me your concepts tree", "concept"),
    ("what did you send out today", ""), ("what about my emotional state", ""),
    ("tell me more about yourself", "Ash"), ("restart yourself", "Restart ASH?"), ("what rules have I taught you", "haven't taught"),
    ("what pipes have you saved", ""), ("number the screen", ""), ("press space", "Pressed space."), ("scroll down", "Scrolling down."),
    ("full screen", "Full screen."), ("copy", "Copied."), ("new tab", "New tab."), ("what went wrong today", ""),
    ("why did you say the one before it", ""), ("what did you say before that", ""), ("what was my last question", ""),
    ("can my pc run cyberpunk", "offline"),
]


def s1_front_door():
    print("\n=== S1. The newest rules are all still answered by rule ===")
    net.configure(probe=lambda: False)                     # offline: nothing here may touch the network
    h = te.rig(media=True, wonder=True)
    rt = getattr(h, "rt", h)
    ex = type("Ex", (), {"keys": lambda s, c: True, "type_text": lambda s, t: True, "click": lambda s, *a, **k: True, "move": lambda s, a: True,
                         "scroll": lambda s, n: True, "find_text": lambda s, p: None, "devices": lambda s: [], "screen_items": lambda s, limit=12: []})()
    rt.control.ex = ex
    rt._machine = machine.Machine(procs=lambda: [], mem=lambda: (50.0, 1, 2), spec=lambda: {"ram": 8 * 1024 ** 3, "gpus": ["GTX 1630"], "cpu": "i5"},
                                  online=lambda: False, req=lambda n: None)
    bad = []
    for said, part in PHRASES:
        n = len(rt.ash.calls)
        h.say(said, source="console")
        went = len(rt.ash.calls) > n
        ok = (not went) and (part.lower() in h.out[-1].lower() if part else True)
        if not ok:
            bad.append((said, h.out[-1][:70], "model" if went else ""))
    check(f"all {len(PHRASES)} phrases answered by a rule (none reached the model)", not bad, str(bad))


if __name__ == "__main__":
    s1_front_door()
    print("\n" + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
