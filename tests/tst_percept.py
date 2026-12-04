"""
tst_percept.py -- every input is typed first: said to ASH, side talk, screen, presence, threshold, quiet, other. Then in the runtime the percept of the last event is kept.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_percept.py
"""
import os
import sys
import tempfile
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
from src.daemon import percept as pc  # noqa: E402

check = tw.check


def p1_kinds():
    print(chr(10) + "=== P1. Every kind of input is typed ===")
    ev = lambda **k: NS(**{"source": "x", "text": "", "urgency": 0.0, "addressed": False, "modality": "telemetry", "meta": {}, **k})
    check("a typed line is said to ASH and expects an answer", pc.of(ev(source="console", text="hi")).kind == "said_to_ash" and pc.of(ev(source="console", text="hi")).expects == "answer")
    check("speech addressed to ASH is said to ASH", pc.of(ev(source="microphone", text="ash, what time", addressed=True)).kind == "said_to_ash")
    p = pc.of(ev(source="microphone", text="did you see the game"))
    check("speech nobody addressed to ASH is side talk, only noticed", p.kind == "side_talk" and not p.meant and p.expects == "notice")
    check("the runtime may decide it was meant (a name said)", pc.of(ev(source="microphone", text="so"), True).kind == "said_to_ash")
    check("a tab or window change is screen", pc.of(ev(source="browser_tabs", text="Docs")).kind == "screen" and pc.of(ev(source="sim:active_window")).kind == "screen")
    check("a face or motion is presence", pc.of(ev(source="camera", modality="vision")).kind == "presence")
    t = pc.of(ev(source="battery", text="3%", urgency=0.9))
    check("a battery at 3% is a threshold that expects an act", t.kind == "threshold" and t.expects == "act" and t.urgency == 0.9)
    check("idle is quiet", pc.of(ev(source="sim:idle")).kind == "quiet")
    check("an unknown source is kept as other", pc.of(ev(source="zzz")).kind == "other")


def p2_runtime():
    print(chr(10) + "=== P2. In the runtime the percept of the last event is kept ===")
    import tst_modellast as tm
    rt = tm.rig()
    rt.say("what is a pipe in linux", source="console")
    p = getattr(rt, "_percept", None)
    check("the last event was typed as said to ASH", p is not None and p.kind == "said_to_ash", str(p))


if __name__ == "__main__":
    p1_kinds()
    p2_runtime()
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
