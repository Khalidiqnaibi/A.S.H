"""tst_logic.py -- L1/L5/L3: the logic engine. (1) The pure parts: rules and negations read from plain sentences, forward chaining with proof, truth tables, validity. (2) The real runtime with the REAL
sentence encoder: rules and facts said in plain words are kept, "what follows" is reached by meaning (an unseen wording), "why does that follow" gives the proof, a contradiction is said when it can be
derived, forgetting a rule can be undone, and ordinary talk using the same words ("suppose you're right", "if it rains I stay home") is left to the other handlers. No model is used. Run:
PYTHONIOENCODING=utf-8 python tests/tst_logic.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_MEMORY_DIR", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
from src.daemon.companion import logic as L  # noqa: E402

check = tw.check


def pure():
    print("\n=== G1. The engine alone ===")
    check("'if the camera is off then I can't see you' -> premise, negated conclusion", L.parse_rule("if the camera is off then I can't see you") == (["camera is off"], "~i can see you"))
    check("'B if A' and 'A implies B' and 'when A and B, C' are read", L.parse_rule("I stay home if it rains") == (["it rains"], "i stay home") and L.parse_rule("rain implies wet")[1] == "wet" and len(L.parse_rule("when it rains and I'm outside, I get wet")[0]) == 2)
    check("a plain sentence is not a rule", L.parse_rule("the weather is nice today") is None)
    g = L.Logic()
    g.add_rule("if the camera is off then I can't see you")
    g.add_rule("if I can't see you then I can't tell you're there")
    g.add_fact("assume the camera is off")
    known, conf = g.derive()
    check("chains two rules", "~i can tell you're there" in known and not conf, str(known))
    check("the proof names every step", g.why("I can't tell you're there").count("rule") == 2, g.why("I can't tell you're there"))
    g.add_fact("assume I can see you")
    check("a contradiction is found", bool(g.derive()[1]) and "can't both hold" in g.say_follows(), g.say_follows())
    rows, kind = L.table("A and (B or not C)")
    check("truth table: 8 rows, contingent", len(rows.splitlines()) == 9 and kind == "contingent")
    check("'if A then B' is not a tautology; 'A or not A' is", L.table("if A then B")[1] == "contingent" and L.table("A or not A")[1] == "tautology")
    check("modus ponens is valid, affirming the consequent is not", L.valid(["if A then B", "A"], "B")[0] and not L.valid(["if A then B", "B"], "A")[0])
    try:
        L.table("A and and B")
        check("a malformed expression is refused", False)
    except ValueError:
        check("a malformed expression is refused", True)


def runtime():
    import featurerig
    rt, took, f = featurerig.rig()
    print("\n=== G2. In plain words, through the real runtime ===")
    used, out = rt.say("remember if the camera is off then I can't see you")
    check("a rule is kept", not used and out[-1].startswith("Rule 1:"), out[-1])
    used, out = rt.say("remember that if I can't see you then I can't tell you're there")
    check("a second rule is kept", not used and out[-1].startswith("Rule 2:"), out[-1])
    used, out = rt.say("assume the camera is off")
    check("a fact connected to a rule is kept and its consequences said", not used and "So " in out[-1] and "tell you're there" in out[-1], out[-1])
    for said in ["what must be true given what I've told you", "what do my rules add up to"]:
        took.clear()
        used, out = rt.say(said)
        check(f"{said!r} (unseen wording) -> what follows, no model", not used and "follows" in out[-1] and "_logic_request" in took, f"{took} {out[-1][:80]}")
    used, out = rt.say("why does that follow")
    check("'why does that follow' gives the proof", not used and out[-1].startswith("Because") and "rule 1" in out[-1], out[-1])
    used, out = rt.say("assume I can see you")
    check("a contradiction is said as soon as it can be derived", "can't both hold" in out[-1], out[-1])
    used, out = rt.say("truth table for A and not B")
    check("a truth table, no model", not used and "contingent" in out[-1], out[-1][:60])
    used, out = rt.say("is this valid: if A then B; A; so B")
    check("an argument checked", not used and out[-1].startswith("Valid"), out[-1])
    used, out = rt.say("is this valid: if A then B; B; so A")
    check("an invalid one refused with the counter-example", not used and out[-1].startswith("Not valid"), out[-1])
    used, out = rt.say("forget rule 2")
    check("a rule is forgotten", "Forgot rule 2" in out[-1] and len(rt.logic.rules) == 1, out[-1])
    used, out = rt.say("undo")
    check("undo brings it back", len(rt.logic.rules) == 2, out[-1] if out else "")
    print("\n=== G2b. L2: rules proposed from what was learned, kept on a yes ===")
    st = rt._learn_store()
    st.items["stack"] = {"summary": "A stack is a data structure that follows last in first out.", "source": "wikipedia", "at": rt.clock()}
    st.items["pushdown automaton"] = {"summary": "A pushdown automaton needs a stack to recognise context-free languages.", "source": "wikipedia", "at": rt.clock()}
    n0 = len(rt.logic.rules)
    for said in ["can you come up with if-then rules out of what you know"]:
        took.clear()
        used, out = rt.say(said)
        check(f"{said!r} (unseen) -> a proposal with its source, no model", not used and "From what I've learned: if it is" in out[-1] and "Say yes" in out[-1], f"{took} {out[-1][:100]}")
    used, out = rt.say("yes")
    check("a yes keeps it as a rule and offers the next", len(rt.logic.rules) == n0 + 1 and "Kept as rule" in out[-1] and "Next:" in out[-1], out[-1][:120])
    used, out = rt.say("no")
    check("a no drops it and it is not proposed again", "dropped" in out[-1].lower() and len(rt.logic.declined) == 1, out[-1])
    used, out = rt.say("suggest some rules")
    check("nothing left to propose is said", "can't read any new rule" in out[-1], out[-1][:80])
    print("\n=== G3. Ordinary talk with the same words is left alone ===")
    for said in ["suppose you're right about that", "I assume he is late again", "remember to call my sister", "if it rains I stay home", "what follows the opening credits"]:
        before = (len(rt.logic.rules), len(rt.logic.facts))
        took.clear()
        rt.say(said)
        check(f"{said!r} is not stored as logic", (len(rt.logic.rules), len(rt.logic.facts)) == before and "_logic_request" not in took, f"{took}")


def main():
    pure()
    runtime()
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
