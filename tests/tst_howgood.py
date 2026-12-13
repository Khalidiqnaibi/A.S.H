"""tst_howgood.py -- "how good are you at reminders?" is answered from the forecast-and-miss ledger (misslog.py): how many were scored and how many went badly; under
five is said to be unproven. ASH's measured record, never the model's opinion of itself (ideas-2026-12-06-more.md P8, P9).
Run:  PYTHONIOENCODING=utf-8 python tests/tst_howgood.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_modellast as tm  # noqa: E402
from src.daemon.learn.misslog import MissLog  # noqa: E402

check = tw.check


def turn(route, bad, topic=""):
    return {"act": "command", "topics": [topic] if topic else [], "key": "command|", "route": route, "took_s": 0.1, "reaction": "corrected" if bad else "continued",
            "slow": False, "miss": {}, "bad": bad, "at": 0.0, "forecast": {}}


def main():
    print("\n=== H1. The ledger ===")
    ml = MissLog(None)
    check("nothing scored: said so", "haven't scored any reminders" in ml.how_good("reminders", ["remind"]), ml.how_good("reminders", ["remind"]))
    ml.turns = [turn("reminder", False), turn("reminder", True)]
    s = ml.how_good("reminders", ["remind"])
    check("two scored: unproven, with the counts", s.startswith("Unproven") and "2 reminders" in s and "1 went badly" in s, s)
    ml.turns = [turn("reminder", False)] * 19 + [turn("reminder", True), turn("media", True)]
    s = ml.how_good("reminders", ["remind"])
    check("twenty scored: a verdict from the counts, other routes left out", s.startswith("Good") and "of the last 20" in s and "19 went right" in s, s)

    print("\n=== H2. In the runtime: by rule, never the model ===")
    rt = tm.rig()
    rt.misslog = MissLog(None)
    rt.misslog.turns = [turn("media", False)] * 6 + [turn("media", True)] * 4
    for line, want in (("how good are you at music", "Shaky"), ("Ash, are you any good with reminders?", "haven't scored"), ("how well do you handle timers", "haven't scored")):
        used, said = rt.say(line)
        check(f"{line!r}", not used and said and said[-1].startswith(want) if want[0].isupper() else (not used and said and want in said[-1]), f"{used} {said}")
    used, said = rt.say("how good is this pizza")
    check("not about ASH: left alone", not (said and "scored" in said[-1]), str(said))

    print("\n=== H3. 'Show your last 5 decisions' (232) ===")
    ml = MissLog(None)
    check("nothing scored: said so", "haven't scored any decisions" in ml.last_decisions(5))
    ml.turns = [turn("clock", False), {**turn("model", True), "act": "question", "took_s": 31.0}, turn("reminder", False)]
    s = ml.last_decisions(2)
    check("newest first, the route in words, the time when slow, the reaction",
          s.startswith("My last 2, newest first: 1) a command -> my reminder rule; you carried on; 2) a question -> the language model, 31 s; you corrected me"), s)
    rt = tm.rig()
    rt.misslog = ml
    used, said = rt.say("Ash, show me your last three decisions")
    check("in the runtime: by rule, with the count asked for", not used and said and said[-1].startswith("My last 3, newest first"), f"{used} {said}")

    print("\n=== H4. 'How often are you right when you're sure?' (P35, P36) ===")
    ml = MissLog(None)
    check("too few: said so, and how it is measured", ml.calibration_say().startswith("Too few to say: I've made 0 forecasts"))
    ok_f, bad_f = {"route": "reminder", "reaction": "ok"}, {"route": "model", "reaction": "bad"}
    ml.turns = ([{**turn("reminder", False), "forecast": ok_f}] * 6 + [{**turn("reminder", True), "forecast": ok_f}] * 3
                + [{**turn("model", False), "forecast": bad_f}] * 3 + [{**turn("model", True), "forecast": bad_f}])
    c = ml.calibration()
    check("counted from the forecasts", c == {"n": 13, "route_right": 13, "ok_expected": 9, "ok_but_bad": 3, "bad_expected": 4, "bad_but_fine": 3}, str(c))
    s = ml.calibration_say()
    check("overconfident where expected-fine went badly a third of the time; worried too much where expected trouble was fine",
          "went badly 3 times -- I'm overconfident there." in s and "it was fine 3 times -- I worry too much there." in s, s)
    rt = tm.rig()
    rt.misslog = ml
    used, said = rt.say("how often are you right when you're sure")
    check("in the runtime: by rule", not used and said and said[-1].startswith("Of 13 guesses I could check"), f"{used} {said}")
    print("\n=== H5. 'What are you unsure about?' (P9) ===")
    ml2 = MissLog(None)
    check("nothing scored: said so", ml2.unsure().startswith("I haven't scored any of my answers yet"))
    ml2.turns = [turn("reminder", False)] * 8 + [turn("model", True)] * 3 + [turn("model", False)] * 3 + [turn("weather", False)] * 2
    s = ml2.unsure()
    check("the shakiest by measured rate, and the unproven by count", s.startswith("Shakiest: the language model (50% of 6 went badly)") and "Unproven, too few to tell: weather (2)" in s
          and "reminder" not in s, s)
    rt.misslog = ml2
    used, said = rt.say("what are you unsure about")
    check("in the runtime: by rule", not used and said and said[-1].startswith("Shakiest"), f"{used} {said}")
    rt.misslog = ml
    used, said = rt.say("how sure are you about that")
    check("'how sure are you about that' is about one answer: not this", not (said and "guesses I could check" in said[-1]), str(said))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
