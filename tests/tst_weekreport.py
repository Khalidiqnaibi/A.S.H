"""
tst_weekreport.py -- JARVIS 22: ASH's own report card for the week ('how good were you this week', 'what are your weak spots'): the share of real lines a rule answered, the kinds of line that still go to the model,
the lines that kept coming back, the failures, and the next thing to fix -- read off what it keeps, nothing invented. Reached by meaning (real encoder).

Run:  PYTHONIOENCODING=utf-8 python tests/tst_weekreport.py
"""

import json
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
from src.daemon.companion import digest  # noqa: E402

check = tw.check
NOW = time.time()


def w1_unit():
    print(chr(10) + "=== W1. The card ===")
    d = tempfile.mkdtemp()
    f, u, c = os.path.join(d, "failures.jsonl"), os.path.join(d, "unrouted.jsonl"), os.path.join(d, "corpus.jsonl")
    open(f, "w", encoding="utf-8").write(json.dumps({"t": NOW - 86400 * 2, "when": "x", "lines": ["Bruh."], "said": ["a"]}) + chr(10))
    with open(u, "w", encoding="utf-8") as fh:
        for i in range(3):
            fh.write(json.dumps({"t": NOW - 86400 * 3 - i, "text": "How do you use your Samsung Notes feature", "why": "no_tool_matched", "tool": False, "took_s": 20.0}) + chr(10))
        fh.write(json.dumps({"t": NOW - 86400 * 4, "text": "tell me a story", "why": "no_tool_matched", "tool": False, "took_s": 3.0}) + chr(10))
    with open(c, "w", encoding="utf-8") as fh:
        for via, act in (("rule", "command"),) * 6 + (("model", "opinion"),) * 3 + (("rule", "question"), ("model", "question")):
            fh.write(json.dumps({"text": "x", "via": via, "act": act, "n": 1}) + chr(10))
    out = digest.report_card(f, u, NOW, 168.0)
    check("it grades itself from what it keeps: the rule share, the worst kinds, the models and the failures", out.startswith("My week: 64% of the 11 real lines") and "opinion (3 of 3)" in out and "4 lines went to the language model, 3 slow" in out
          and "1 time you were frustrated" in out, out)
    check("and names the line that kept coming back as the next thing to fix", "“How do you use your Samsung Notes feature” (3 times) -- that is the next thing to fix." in out, out)
    check("nothing kept: it says so", digest.report_card(os.path.join(tempfile.mkdtemp(), "none1"), os.path.join(tempfile.mkdtemp(), "none2"), NOW).startswith("I have nothing kept from this week"))


def w2_runtime():
    print(chr(10) + "=== W2. By meaning, in the runtime ===")
    import tst_realclassifier as trc
    rt, took = trc.rig_with_encoder()
    d = tempfile.mkdtemp()
    rt.cfg.repair_path, rt.cfg.unrouted_path = os.path.join(d, "failures.jsonl"), os.path.join(d, "unrouted.jsonl")
    with open(rt.cfg.unrouted_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"t": NOW - 3600, "text": "tell me a story about space", "why": "no_tool_matched", "tool": False, "took_s": 5.0}) + chr(10))
    for said in ["how good were you this week", "give me a report card on how you did this week", "what are your weak spots"]:
        took.clear()
        used, out = rt.say(said)
        check(f"{said!r} is the report card, no model", not used and out and out[-1].startswith("My week:"), f"model={used} took={took} {out[-1:]}")
    for said in ["how was my week", "grade my essay", "how good is this laptop"]:
        used, out = rt.say(said)
        check(f"{said!r} is not the report card", not any(o.startswith("My week:") for o in out[-1:]), str(out[-1:]))


if __name__ == "__main__":
    w1_unit()
    w2_runtime()
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
