"""tst_changedtoday.py -- "what changed in you today / since yesterday / this week?": the commits in that span, counted and named from git, and whether the running process has
them -- not the model (237 in ideas-2026-12-06-more.md). git is a stand-in here.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_changedtoday.py"""
import datetime
import os
import sys
import tempfile
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_modellast as tm  # noqa: E402
from src.daemon.selfaware import selfmodel  # noqa: E402

check = tw.check
NOW = datetime.datetime(2026, 12, 6, 20, 0).timestamp()


def fake_git(rows):
    asked = []

    def run(cmd, **kw):
        asked.append(cmd)
        return types.SimpleNamespace(returncode=0, stdout="\n".join(f"{int(t)}|{s}" for t, s in rows))
    return run, asked


def main():
    print("\n=== W1. Which lines ask it ===")
    for t in ("what changed in you today", "whats been fixed this week", "what has changed since yesterday", "Ash, what's new with you today?"):
        check(f"{t!r} -> whatsnew_today", selfmodel.parse(t) == "whatsnew_today", str(selfmodel.parse(t)))
    check("'what changed in the update' is still the recent list", selfmodel.parse("what changed in the update") == "whatsnew")

    print("\n=== W2. The answer, from git ===")
    real = selfmodel.subprocess.run
    try:
        selfmodel.subprocess.run, asked = fake_git([(NOW - 60, "Never call the person 'User': it is the placeholder"), (NOW - 3600, "Documentation: more ideas"),
                                                    (NOW - 7200, "Answer a 'no' to 'Shut ASH down completely?' instead of passing it to the model")])
        rt = types.SimpleNamespace(started_at=NOW - 1800)
        s = selfmodel.changed_since(rt, "what changed in you today", now=NOW)
        check("counted, with the code changes named and the documentation left out of the names", s.startswith("3 changes today, 2 to how I work.") and "Never call the person 'User'" in s
              and "Documentation" not in s, s)
        check("the span asked is the one looked up (today: since midnight)", "--since=2026-12-06 00:00" in asked[-1], str(asked[-1]))
        check("what came after the start needs a restart, and it says so", "1 of them came after I started" in s and "restart me to load it" in s, s)
        selfmodel.changed_since(rt, "since yesterday", now=NOW)
        check("'since yesterday' looks from yesterday's midnight", "--since=2026-12-05 00:00" in asked[-1], str(asked[-1]))
        selfmodel.subprocess.run, _ = fake_git([])
        check("nothing: said so", selfmodel.changed_since(rt, "today", now=NOW) == "Nothing has changed in my code today.")
    finally:
        selfmodel.subprocess.run = real

    print("\n=== W3. In the runtime: no model ===")
    rt = tm.rig()
    used, said = rt.say("what changed in you today")
    check("answered by rule", not used and said and ("today" in said[-1] or "history" in said[-1]), f"{used} {said}")
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
