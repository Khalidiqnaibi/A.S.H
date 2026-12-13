"""tst_corpus.py -- the replay corpus: real lines are kept (scrubbed, deduplicated, never a guest's, never with privacy on) with how each was answered; "that should have been X" marks what a line must reach;
the replay judges regressions, unmet expectations and improvements. Fakes for the live instance (the real one runs in tests/live_ash.py). Run:  PYTHONIOENCODING=utf-8 python tests/tst_corpus.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_modellast as tm  # noqa: E402
import replay_corpus as rc  # noqa: E402
from src.daemon.nlu.corpus import Corpus  # noqa: E402
from src.daemon.nlu import meaning  # noqa: E402

check = tw.check


def main():
    print("\n=== C1. The corpus itself ===")
    p = os.path.join(tempfile.mkdtemp(), "corpus.jsonl")
    c = Corpus(p, scrub=lambda s: s.replace("secret", "***"))
    c.add("what model are you running", "rule")
    c.add("What model are you running", "rule")
    c.add("my secret code is 12", "model")
    check("one row per distinct line, counted, and scrubbed", len(c.rows()) == 2 and [r for r in c.rows() if r["text"].lower().startswith("what model")][0]["n"] == 2 and "secret" not in str(c.rows()), str(c.rows()))
    c.add("what model are you running", "model")
    check("the latest way it was answered is kept", [r for r in c.rows() if r["text"].lower().startswith("what model")][0]["via"] == "model")
    c.expect("whats hogging the ram", "memory")
    c.flush()
    c2 = Corpus(p)
    check("it is written and read back, with the expectation", {r["text"]: r.get("expect") for r in c2.rows()}.get("whats hogging the ram") == "memory", str(c2.rows()))
    check("a line that is empty, too long, or has no way is not kept", (c2.add("", "rule"), c2.add("x" * 300, "rule"), c2.add("hello", "nope")) and len(c2.rows()) == 3)
    print("\n=== C2. The runtime keeps the real lines ===")
    rt = tm.rig()
    rt.cfg.corpus_path = None
    rt.corpus = Corpus(os.path.join(tempfile.mkdtemp(), "c.jsonl"))
    rt.say("what model are you running")
    rt.say("write me a limerick about a lighthouse keeper")
    got = {r["text"]: r["via"] for r in rt.corpus.rows()}
    check("a rule's line is kept as 'rule', the model's as 'model'", got.get("what model are you running") == "rule" and got.get("write me a limerick about a lighthouse keeper") == "model", str(got))
    rt._choosers = {"meaning": type("C", (), {"learn": lambda self, t, l: True})()}
    rt._meaning_route = lambda text: meaning.Route("memory", "what's using my memory", 0.8, 0.3, None, None, sure=True) if "memory" in text else None
    rt._last_model_prompt = ("write me a limerick about a lighthouse keeper", rt.clock())
    rt.say("that should have been what's using my memory")
    check("'that should have been X' marks what the line must reach", {r["text"]: r.get("expect") for r in rt.corpus.rows()}.get("write me a limerick about a lighthouse keeper") == "memory", str(rt.corpus.rows()))
    print("\n=== C3. The replay judges ===")
    rows = [{"text": "a", "via": "rule", "at": 3}, {"text": "b", "via": "model", "at": 2}, {"text": "c", "via": "model", "expect": "memory", "at": 1}, {"text": "d", "via": "rule", "at": 0}]
    went_to_model = {"a": True, "b": False, "c": True, "d": False}
    res = dict((r["text"], v) for r, v in rc.replay(rows, lambda t: t, lambda t: went_to_model[t]))
    check("a rule's line that now reaches the model is a regression; a must-reach that still does is unmet; a model's line a rule answers now is improved",
          res == {"a": "regression", "b": "improved", "c": "unmet", "d": "same"}, str(res))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
