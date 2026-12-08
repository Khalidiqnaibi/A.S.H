"""tst_replaylog.py -- the replay harness (replay_log.py): heard lines are read from a log in their window, replayed through the rig, and checked against expectations.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_replaylog.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import json  # noqa: E402
import tst_wondering as tw  # noqa: E402
import replay_log as rd  # noqa: E402

check = tw.check

LOG = """2026-12-08 19:58:01,100 INFO    ash.senses.mic             Mic transcript (1.20s, address=0.80 name): 'Linda is my assistant.'
2026-12-08 19:58:09,100 INFO    ash.senses.mic             Mic transcript (0.60s, address=0.70 convo): 'Yes.'
2026-12-08 19:59:00,100 INFO    ash.senses.mic             Mic transcript (1.00s, address=0.90 name): 'Ash, talk more'
2026-12-08 22:10:00,100 INFO    ash.senses.mic             Mic transcript (1.00s, address=0.90 name): 'out of the window'
2026-12-07 19:58:01,100 INFO    ash.senses.mic             Mic transcript (1.00s, address=0.90 name): 'another day'
"""


def main():
    d = tempfile.mkdtemp()
    p = os.path.join(d, "ashd.log")
    with open(p, "w", encoding="utf-8") as f:
        f.write(LOG)
    print("\n=== R1. Reading the window ===")
    lines = rd.heard_lines(p, "2026-12-08", "19:00", "21:33")
    check("only the day and the window, in order", [t for _, t in lines] == ["Linda is my assistant.", "Yes.", "Ash, talk more"], str(lines))
    print("\n=== R2. Replayed and checked ===")
    rows = rd.replay(lines)
    check("each line has what ASH says now", len(rows) == 3 and all(r["says"] for r in rows), str(rows))
    check("the misheard sister is offered back", "Did you mean Linda is your sister?" in rows[0]["says"], rows[0]["says"])
    check("the yes keeps it", "Linda is your sister" in rows[1]["says"], rows[1]["says"])
    bad = rd.check(rows, [{"heard": "Yes.", "says": "sister"}, {"heard": "Ash, talk more", "not": "MODEL"}, {"heard": "never said", "says": "x"}])
    check("expectations: only the real misses are reported", len(bad) == 1 and "never heard" in bad[0], str(bad))
    check("the table renders", rd.table(rows).count("\n") == 4)
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
