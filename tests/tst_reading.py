"""
tst_reading.py -- the Reading's accuracy table. Every row is a line that was really said (2 Dec 13:14-13:39, 1 Dec 14:54-15:17) with what the Reading must say about it: the act, the focus and the fix.
Nothing may rely on a Reading until the table holds; it may only grow. (30 Nov-2 Dec: the Reading was computed and then wrong on the lines that mattered.)

Run:  PYTHONIOENCODING=utf-8 python tests/tst_reading.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
from src.daemon.nlu import comprehend  # noqa: E402

check = tw.check

# (line, act, focus ("" = must be empty, None = any), fix, stack)
TABLE = [
    ("Nice, good shit.", "praise", None, "", ["fpgas"]),
    ("No, I meant you did well.", "praise", None, "", ["fpgas"]),
    ("Well done.", "praise", None, "", []),
    ("How to use them?", "question", "fpgas", "", ["fpgas"]),
    ("Okay, how to use them?", "question", "fpgas", "", ["fpgas"]),
    ("From Google, learn how to use them.", "command", None, "", ["fpgas"]),
    ("I meant CPU.", "correction", None, "CPU", ["arm chip"]),
    ("Why did you say that?", "why", "", "", ["fpgas"]),
    ("Why did you do it in the window?", "why", "", "", ["spotify"]),
    ("Keep what you learned.", "keep", None, "", []),
    ("Keep them.", "keep", None, "", []),
    ("Ash, shut down, this is awful.", "command", None, "", []),
    ("Ash, shut down.", "command", None, "", []),
    ("Bruh.", "feeling", None, "", []),
    ("Dumbass.", "feeling", None, "", []),
    ("What do you know about your code, Ash?", "question", "code", "", []),
    ("How do you use your mind?", "question", "mind", "", []),
    ("What did I tell you about my ARM chips and CPU?", "question", None, "", []),
    ("I believe that, and that's my conspiracy theory, that LMs, or really the idea of a neural network, is the most inefficient way to solve a problem ever.", "hypothesis", None, "", []),
    ("What do you think about my idea and my conspiracy theory?", "opinion", None, "", ["neural network"]),
]


def t1_table():
    print("\n=== T1. What the Reading says about the real lines ===")
    for line, act, focus, fix, stack in TABLE:
        r = comprehend.read(line, addressed=True, stack=stack)
        ok = r.act == act and (focus is None or r.focus == focus) and r.fix == fix
        check(f"{line[:58]!r} -> {act}{' / ' + focus if focus else ''}{' / fix ' + fix if fix else ''}", ok, f"{r.act} focus={r.focus!r} fix={r.fix!r}")


def t2_not_polluted():
    print("\n=== T2. Lines that are not about a subject never become the subject ===")
    from src.daemon.nlu import topicstack
    st = topicstack.Stack(clock=lambda: 0.0)
    st.push("fpgas", "question", "")
    for line in ["Nice, good shit.", "Bruh.", "Keep them.", "Why did you say that?", "I meant CPU."]:
        r = comprehend.read(line, addressed=True, stack=st.topics())
        check(f"{line!r} leaves the thread on FPGAs", r.act in ("praise", "feeling", "keep", "why", "correction"), r.act)
    check("the thread is still FPGAs", st.topics()[0] == "fpgas", str(st.topics()))


if __name__ == "__main__":
    t1_table()
    t2_not_polluted()
    print("\n" + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
