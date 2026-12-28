"""tests/tst_suggest.py -- the recommender (src/daemon/recommender): kinds are validated, the model's candidates are checked and ranked in code, nothing that cites evidence that does not exist is
trusted, what ASH already does is not offered back, a turned-down title stays down, and with no model the answer is the recorded evidence. No network, no real model."""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.daemon.recommender import engine, kinds as K, spec
from src.daemon.recommender.store import FeedbackStore
from src.daemon.runtime.rt_suggest import SuggestMixin

failures = []


def check(name, ok, detail=""):
    print(("  PASS  " if ok else "  FAIL  ") + name + ("" if ok else f"  {detail}"))
    if not ok:
        failures.append(name)


EV = [("You asked me to be able to: read my mail aloud", 4.0), ("Tasks needed this and I could not do it: stock price", 3.0)]


def fake(items):
    return lambda prompt, system="": "Sure.\n```json\n" + json.dumps({"items": items}) + "\n```"


def test_spec():
    check("kinds valid", set(K.KINDS) == {"additions", "steps"})
    check("bad kind refused", bool(spec.validate(spec.Kind("x y", "", "", shown=9))))


def test_engine():
    add = K.KINDS["additions"]
    good = {"title": "Read mail aloud", "why": "asked for it", "evidence": ["E1"], "effort": "medium", "risk": "low"}
    r = engine.run(add, "", EV, [], [], fake([good, {"title": "Invented thing", "why": "x", "evidence": ["E9"]}, {"title": "No source", "why": "x"}]))
    check("model used, only the sourced one kept", r.used_model and [i.title for i in r.items] == ["Read mail aloud"], str(r))
    check("sourced flag", r.items[0].sourced and r.items[0].evidence == ["E1"])
    r = engine.run(add, "", EV, ["read mail aloud"], [], fake([good]))
    check("already-have is dropped, falls back to evidence", not r.used_model and all("mail" not in i.title.lower() for i in r.items), str(r.items))
    r = engine.run(add, "", EV, [], ["Read mail aloud"], fake([good]))
    check("turned-down is not offered", all(engine.similar(i.title, "Read mail aloud") < 0.6 for i in r.items), str(r.items))
    r = engine.run(add, "", EV, [], [], None)
    check("no model: evidence as recorded", not r.used_model and len(r.items) == 2 and r.items[0].sourced, str(r.items))
    check("no model: strongest first", "mail" in r.items[0].title.lower())
    r = engine.run(add, "", EV, [], [], lambda p, s="": 1 / 0)
    check("a failing model falls back", not r.used_model and bool(r.items))
    check("parse: junk gives nothing", engine.parse("no json here") == [] and engine.parse("{bad") == [])
    steps = K.KINDS["steps"]
    r = engine.run(steps, "finish the report", [("Done already: outline", 3.0)], ["outline"], [], fake([{"title": "Write the intro", "why": "next after the outline"}]))
    check("steps: a guess is allowed and marked", r.items and not r.items[0].sourced)
    dup = [{"title": "Write intro", "why": "a", "evidence": []}, {"title": "Write the intro section", "why": "b"}]
    check("duplicates dropped", len(engine.check_and_rank(steps, "", dup, [], [], [])) == 1)


def test_store():
    d = tempfile.mkdtemp()
    p = os.path.join(d, "r.jsonl")
    s = FeedbackStore(p)
    s.record("additions", "A", "turned_down")
    s.record("additions", "B", "kept")
    s2 = FeedbackStore(p)
    check("turned-down survives a restart", s2.turned_down("additions") == ["A"] and s2.kept("additions") == ["B"])
    s2.record("additions", "A", "kept")
    check("kept later wins", s2.turned_down("additions") == [])


def test_triggers():
    A, N, X, F, Kp = SuggestMixin._SUG_ADD, SuggestMixin._SUG_NEXT, SuggestMixin._SUG_STEPSTO, SuggestMixin._SUG_FIX, SuggestMixin._SUG_KEEP
    check("add phrases", all(A.match(t) for t in ("What should you add?", "Ash, what could you learn next", "suggest some features for you", "what are you missing")))
    check("add, as it was really asked", all(A.match(t) for t in (
        "What features do you recommend adding to Ash that are not there?", "What do you recommend to add to Ash?", "Recommend stuff to add to Ash.", "Recommend features to attach.",
        "Recommend me new abilities to add to Ash.", "Ash suggests 10 additions to your features.", "What can we add into your capabilities to make you better, Ash?",
        "Ash, what other stuff we can add to you to make you better.", "What should we add to you?")))
    check("add does not take wish list", not A.match("What have I asked you to add"))
    check("add does not take other recommendations", not any(A.match(t) for t in ("recommend stuff to watch", "recommend some things to add to my salad", "what can we add to the list")))
    check("next step", N.match("What's the next step for the report?").group("g") == "the report" and N.match("what should I do next"))
    check("steps to", X.match("give me the steps to set up the router").group("g") == "set up the router")
    check("fix", F.match("step two failed").group("s") == "two")
    check("keep/not", Kp.match("keep 2").group("k") == "2" and Kp.match("not three").group("d") == "three")
    check("done_in", K.done_in("what's next, I've finished the outline") == ["the outline"])


def main():
    for t in (test_spec, test_engine, test_store, test_triggers):
        t()
    print("FAILED: " + ", ".join(failures) if failures else "all passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
