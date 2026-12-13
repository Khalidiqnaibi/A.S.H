"""tst_selftest.py -- 'test yourself': the wording is read loosely; the checks run through a fake runner (nothing is started), with a temporary memory in the environment; the result is said honestly;
memory pressure stops it from starting. Run:  PYTHONIOENCODING=utf-8 python tests/tst_selftest.py"""
import os
import sys
import tempfile
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
from src.daemon.selfaware import selftest as st  # noqa: E402

check = tw.check


def main():
    print("\n=== S1. Asking ===")
    for t in ["run your tests", "Ash, run a self check", "run the regression tests", "run diagnostics", "can you run your own tests", "self-test"]:
        check(f"{t!r} asks", st.asks(t))
    for t in ["test the new feature", "check my memory", "test yourself", "are all your features working", "run the tests for the app"]:
        check(f"{t!r} does not", not st.asks(t))
    print("\n=== S2. Running, with a fake runner ===")
    seen = {}

    def runner(cmd, **kw):
        seen["cmd"], seen["env"] = cmd, kw.get("env", {})
        return NS(stdout="ok   tst_probe.py\nFAIL tst_pipeline.py\n\n6/8 files passed in 80s\n  failed: tst_pipeline.py (rc=1)\n  failed: tst_hygiene.py (rc=1)\n", stderr="")
    r = st.run(os.getcwd(), runner)
    check("the real checks are named, in another process, with a temporary memory", "run_all.py" in seen["cmd"][1] and "tst_probe" in seen["cmd"] and "ash-selftest-" in seen["env"].get("ASH_MEMORY_DIR", ""), str(seen))
    check("the result is read", r["ok"] == 6 and r["total"] == 8 and r["failed"] == ["tst_pipeline", "tst_hygiene"], str(r))
    check("and said", "6 of 8 checks passed" in st.say(r) and "pipeline, hygiene" in st.say(r), st.say(r))
    check("all passing is said plainly", st.say({"ok": 8, "total": 8, "failed": [], "seconds": 70, "error": ""}).startswith("All 8 checks passed"))

    def boom(*a, **k):
        raise OSError()
    check("a runner that breaks is said, not raised", "couldn't finish" in st.say(st.run(os.getcwd(), boom)))
    print("\n=== S3. In the runtime ===")
    import tst_modellast as tm
    rt = tm.rig()
    rt._selftest_runner = runner
    rt._memory_percent = lambda: 50.0
    used, said = rt.say("run your tests")
    check("it starts, saying what it will do, no model", not used and said and "nothing real is touched" in said[0], f"{used} {said}")
    rt = tm.rig()
    rt._memory_percent = lambda: 95.0
    used, said = rt.say("run your tests")
    check("with memory nearly full it does not start", not used and said and "too full" in said[-1], f"{used} {said}")
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
