"""
tst_missdrive.py -- repeated misses drive action: a needs list, one rate-limited question per weak subject (through the wonder flow), regression cases made from kinds and topics only.

Run:  PYTHONIOENCODING=utf-8 python tests/tst_missdrive.py
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
from src.daemon.learn import misslog as ml  # noqa: E402
from src.daemon.learn import missdrive as md  # noqa: E402

check = tw.check


def weak_log(topic="kubernetes", n_bad=4, extra=None):
    t = [1000.0]
    log = ml.MissLog(clock=lambda: t[0])
    for i in range(6):
        t[0] += 30
        log.open("question", [topic], t[0])
        log.route("model", t[0] + 1)
        log.settle("no that's wrong" if i < n_bad else "ok", "correction" if i < n_bad else "chatter", t[0] + 20)
    for i in range(3):
        t[0] += 30
        log.open("command", ["volume"], t[0])
        log.route("devices", t[0] + 0.2)
        log.settle("ok", "chatter", t[0] + 20)
    return log, t


def d1_needs():
    print(chr(10) + "=== D1. The needs list ===")
    log, _ = weak_log()
    ns = md.needs(log)
    check("a subject that keeps going badly is on the list", any(n["kind"] == "topic" and n["topic"] == "kubernetes" for n in ns), str(ns))
    check("a fine subject is not", not any(n["topic"] == "volume" for n in ns))
    txt = md.describe_needs(log, known=lambda t: False)
    check("said in words, with what it will do", "kubernetes" in txt and "ask you" in txt, txt)
    check("a subject it already holds is not promised a question", "ask you" not in md.describe_needs(log, known=lambda t: True))
    check("too little data says so", "too few" in md.describe_needs(ml.MissLog()))
    private, _ = weak_log(topic="C:\\Users\\me\\secret.txt")
    check("a topic that looks private is never listed", not any("secret" in n["topic"] for n in md.needs(private)))


def d2_questions():
    print(chr(10) + "=== D2. One question, rate limited ===")
    log, t = weak_log()
    from src.daemon.memory.wondering import Wonderer, Knowledge, WonderingConfig
    kb = Knowledge()
    wd = Wonderer(WonderingConfig(), kb, clock=lambda: t[0])
    dr = md.Drive(log, wd, kb)
    got = dr.maybe_ask(t[0])
    check("a repeated weak subject becomes a question for the person", got == "kubernetes" and any(x.subject == "kubernetes" and x.kind == "term" for x in wd.wonders.values()), str(got))
    check("not a second one inside the gap", dr.maybe_ask(t[0] + 60) is None)
    log2, t2 = weak_log(topic="terraform")
    log.turns.extend(log2.turns)
    check("after the gap the next subject is asked, then the daily cap holds", dr.maybe_ask(t[0] + md.GAP_S + 1) == "terraform" and dr.maybe_ask(t[0] + 2 * md.GAP_S + 2) is None)
    kb.store_term("docker", "a container tool")
    dl, tl = weak_log(topic="docker")
    d2 = md.Drive(dl, wd, kb)
    check("a subject it already holds is not asked about", d2.maybe_ask(tl[0] + 10 ** 6) is None)
    p = os.path.join(tempfile.mkdtemp(), "drive.json")
    d3 = md.Drive(log, wd, kb, p)
    d3.asked["x"] = 5.0
    d3._save()
    check("what was asked survives a restart", md.Drive(log, wd, kb, p).asked.get("x") == 5.0)


def d3_cases():
    print(chr(10) + "=== D3. Regression cases ===")
    log, _ = weak_log()
    cs = md.cases(log)
    check("a case per repeated miss, from the kind and topic", cs and cs[0]["topic"] == "kubernetes" and "kubernetes" in cs[0]["line"], str(cs))
    p = os.path.join(tempfile.mkdtemp(), "cases.json")
    check("written and merged", md.write_cases(log, p) == len(cs) and md.write_cases(log, p) == len(cs))
    raw = open(p, encoding="utf-8").read()
    check("no words the person said are on file", "wrong" not in raw and json.loads(raw)["cases"][0]["act"] == "question", raw[:200])


def d4_runtime():
    print(chr(10) + "=== D4. In the runtime (real encoder) ===")
    import tst_realclassifier as trc
    rt, took = trc.rig_with_encoder()
    for said in ["what should you get better at", "what do you need to improve", "where do you need work"]:
        used, out = rt.say(said)
        r = (out[-1] if out else "")
        check(f"'{said}' answers from the score", ("scored too few" in r or "get better at" in r or "stands out" in r) and not used, r[:120])
    wlog, _ = weak_log()
    rt.misslog.turns.extend(wlog.turns)
    rt.cfg.misslog_path = os.path.join(tempfile.mkdtemp(), "ml.json")
    rt.missdrive = md.Drive(rt.misslog, rt.wonder, rt.wonder.kb)
    rt.say("hello there")
    rt.say("what is the time")
    check("a weak subject becomes a wonder in the live flow", any(w.key == "miss:kubernetes" for w in rt.wonder.wonders.values()), str([w.key for w in rt.wonder.wonders.values()]))
    used, out = rt.say("what should you get better at")
    check("and the needs list names it", "kubernetes" in (out[-1] if out else ""), str(out)[:200])
    for said in ["what should I get better at at chess", "how do I get better at drawing"]:
        used, out = rt.say(said)
        r = (out[-1] if out else "")
        check(f"'{said}' is not the needs report", "scored too few" not in r and "stands out" not in r, r[:120])


if __name__ == "__main__":
    for f in (d1_needs, d2_questions, d3_cases, d4_runtime):
        f()
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
