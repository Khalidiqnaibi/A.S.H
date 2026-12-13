"""
tst_misslog.py -- the forecast-and-miss ledger: guesses made before acting, the next line as the truth, misses added up by kind of line and route, a cheap forecast from the past, only kinds and names
kept, forgettable; then in the runtime (real encoder): lines are scored by what the person does next, and 'where do you miss the most' is answered from the score.

Run:  PYTHONIOENCODING=utf-8 python tests/tst_misslog.py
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

check = tw.check


def m1_reaction():
    print(chr(10) + "=== M1. How the next line says the last answer landed ===")
    r = ml.reaction_of
    check("a correction", r("no that's not what I asked", "correction") == "corrected" and r("why did you do that", "question", kind="why") == "corrected")
    check("the same line again soon is a repeat; much later it is not", r("open spotify please", "command", "open spotify please", 20) == "repeated" and r("open spotify please", "command", "open spotify please", 900) == "continued")
    check("anger, undo, thanks, carrying on", r("you are so useless", "feeling") == "angry" and r("undo that", "command") == "undone" and r("thanks", "chatter") == "thanked" and r("what time is it", "question") == "continued")
    check("an ordinary feeling is not anger", r("I'm tired today", "feeling") == "continued")


def m2_ledger():
    print(chr(10) + "=== M2. Guess, settle, add up ===")
    t = [1000.0]
    log = ml.MissLog(clock=lambda: t[0])
    check("with no history there is no forecast", log.open("question", ["linux"])["forecast"] == {})
    log.route("learned", 1001.0)
    first = log.settle("thanks", "chatter", 1010.0)
    check("a turn is scored once an answer took it", first and first["reaction"] == "thanked" and not first["bad"] and log.turns[-1]["route"] == "learned")
    check("a turn nothing answered is not scored", log.open("chatter", []) and log.settle("hello", "chatter", 1020.0) is None and len(log.turns) == 1)
    for i in range(6):                                          # questions about files: always the model, always corrected
        t[0] += 30
        log.open("question", ["files"], t[0])
        log.route("model", t[0] + 12)
        log.settle("no that's wrong" if i % 3 else "what", "correction" if i % 3 else "question", t[0] + 40)
    for i in range(5):                                          # commands about volume: a rule, fine
        t[0] += 30
        log.open("command", ["volume"], t[0])
        log.route("devices", t[0] + 0.2)
        log.settle("ok", "chatter", t[0] + 20)
    f = log.forecast_for("question", ["files"])
    check("the forecast comes from the past: model, likely bad, slow", f["route"] == "model" and f["reaction"] == "bad" and f["slow"] and f["n"] >= 6, str(f))
    check("a different kind of line forecasts differently", log.forecast_for("command", ["volume"])["route"] == "devices" and log.forecast_for("command", ["volume"])["reaction"] == "ok")
    turn = log.open("command", ["volume"], t[0] + 100)
    log.route("model", t[0] + 101)
    done = log.settle("that's not what I meant", "correction", t[0] + 110)
    check("a wrong forecast is counted as a miss on the route and on the reaction", done["miss"]["route"] and done["miss"]["reaction"] and done["bad"], str(done["miss"]))
    spots = log.weak_spots()
    check("the weakest spot is the one that went badly most, with its numbers", spots[0]["name"] in ("question|files", "model") and spots[0]["bad"] >= 3, str(spots[:2]))
    rep = log.report()
    check("the report says it in words", "went badly" in rep and "Weakest:" in rep and ("questions about files" in rep or "language model" in rep), rep)
    check("too little to say says so", "too few" in ml.MissLog().report())


def m3_keep():
    print(chr(10) + "=== M3. What is kept ===")
    d = tempfile.mkdtemp()
    p = os.path.join(d, "misslog", "misslog.json")
    log = ml.MissLog(p)
    log.open("question", ["my secret password manager"], 1.0)
    log.route("model", 2.0)
    log.settle("hunter2 is my password", "statement", 3.0)
    txt = open(p, encoding="utf-8").read()
    check("only kinds, topics, routes and outcomes are on disk, never the words said", "hunter2" not in txt and "password" not in txt.replace("password manager", "") and json.loads(txt)["turns"][0]["route"] == "model", txt[:200])
    again = ml.MissLog(p)
    check("what was saved is loaded", len(again.turns) == 1)
    again.forget()
    check("forgetting empties it, on disk too", ml.MissLog(p).turns == [])
    for i in range(1700):
        log.turns.append({"act": "q", "topics": [], "key": "q|", "route": "x", "took_s": 0, "reaction": "continued", "slow": False, "miss": {}, "bad": False, "at": i, "forecast": {}})
    log.open("q", [], 5.0)
    log.route("x", 5.0)
    log.settle("ok", "chatter", 6.0)
    check("the file is capped", len(log.turns) <= 1500)


def m4_runtime():
    print(chr(10) + "=== M4. In the runtime (real encoder) ===")
    import tst_realclassifier as trc
    rt, took = trc.rig_with_encoder()
    log = rt.misslog
    check("the runtime has the ledger", log is not None)
    rt.say("what time is it")
    rt.say("what time is it now")
    rt.say("no that's wrong")
    rt.say("thanks")
    routes = [(t["route"], t["reaction"]) for t in log.turns]
    check("lines were scored by what the person did next, with the route that took them", len(routes) >= 2 and routes[0][1] == "continued" and any(r == "corrected" for _, r in routes), str(routes))
    for i in range(6):
        t0 = rt.clock()
        log.open("question", ["files"], t0)
        log.route("model", t0 + 1)
        log.settle("no that's wrong", "correction", t0 + 2)
    for said in ["where do you miss the most", "what do you get wrong most often", "how often do I have to correct you"]:
        took.clear()
        used, out = rt.say(said)
        r = out[-1] if out else ""
        check(f"{said!r} -> the score in words, no model", not used and "went badly" in r, f"model={used} took={took} {r[:140]!r}")
    for said in ["where do you live", "where did I put my keys", "I always get this wrong"]:
        used, out = rt.say(said)
        check(f"{said!r} is not a question about my misses", "went badly" not in (out[-1] if out else ""), str(out[-1:]))


if __name__ == "__main__":
    m1_reaction()
    m2_ledger()
    m3_keep()
    m4_runtime()
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
