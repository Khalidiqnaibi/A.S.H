"""tst_replayjournal.py -- the journal replayer: reads only the lines said to ASH, drops repeats and telemetry, and reports which would still reach the model. A synthetic journal; nothing real is read.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_replayjournal.py"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import replay_journal as rj  # noqa: E402

check = tw.check


def main():
    d = tempfile.mkdtemp()
    p = os.path.join(d, "j.jsonl")
    rows = [{"source": "system", "text": "disk 92% full", "addressed": False},
            {"source": "console", "text": "what model are you running", "addressed": True},
            {"source": "microphone", "text": "Can you hear me?", "addressed": True},
            {"source": "microphone", "text": "should be the remote", "addressed": False},
            {"source": "console", "text": "what model are you running", "addressed": True},
            {"source": "console", "text": "write me a limerick about a lighthouse keeper", "addressed": True},
            {"source": "console", "text": "hi", "addressed": True}]
    open(p, "w", encoding="utf-8").write("\n".join(json.dumps(r) for r in rows) + "\n")
    print("\n=== R1. Which lines ===")
    got = rj.lines(p)
    check("only lines said to ASH, once each, and not overheard speech or telemetry", got == ["what model are you running", "Can you hear me?", "write me a limerick about a lighthouse keeper"], str(got))
    print("\n=== R2. The replay ===")
    res = rj.replay(got)
    by = {t: used for t, used, _s in res}
    check("a question about ASH is a rule, an open request reaches the model", by["what model are you running"] is False and by["write me a limerick about a lighthouse keeper"] is True, str(by))
    out = rj.report(res)
    check("the report counts and lists the model's lines", out.startswith("3 lines said to ASH; 1 would reach") and "model <- write me a limerick" in out, out)
    check("a rate limit fails the run, a looser one does not", rj.main([p, "--max-rate", "0.1"]) == 1 and rj.main([p, "--max-rate", "0.9"]) == 0)
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
