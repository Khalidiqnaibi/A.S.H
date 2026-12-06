"""tst_convhold.py -- no unprompted moment (an offer, a tip, a question of ASH's) while a conversation is still going.
4 Dec 19:40: "You've been on the drawio 25 minutes..." came in the middle of a complaint about ASH's answers.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_convhold.py"""
import os
import sys
import tempfile
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_modellast as tm  # noqa: E402

check = tw.check


def main():
    rt = tm.rig()
    picked = []
    rt.moments = types.SimpleNamespace(pick=lambda env, now, invited=False: picked.append(now) or None)
    rt._moment_inflight = rt._wonder_inflight = None
    rt._wonder_env = lambda now, idle_s: None                       # the environment is not what is tested here
    now = rt.clock()
    rt._last_said_t = now - 20.0
    rt._moment_step(now, 30.0)
    check("20 s after the person spoke: no moment is even looked for", picked == [], str(picked))
    rt._moment_step(now, 30.0, invited=True)
    check("asked for ('ask me something'): it is", len(picked) == 1, str(picked))
    rt._last_said_t = now - 200.0
    rt._moment_step(now, 30.0)
    check("a few minutes on: a free moment again", len(picked) == 2, str(picked))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
