"""tst_proposals.py -- N1: the coverage queue shrinks itself. Lines the model had to answer (a fake corpus holds them) are offered one at a time as "Is that <feature>?"; a yes teaches the meaning chooser
(the line is then reached by meaning), a no is kept and not offered again. Real sentence encoder, real runtime, fake executors. Asking is reached by meaning too (an unseen wording). Run:
PYTHONIOENCODING=utf-8 python tests/tst_proposals.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_MEMORY_DIR", tempfile.mkdtemp())
import featurerig  # noqa: E402
import tst_wondering as tw  # noqa: E402
from src.daemon.learn import proposals  # noqa: E402

check = tw.check


def main():
    rt, took, f = featurerig.rig()
    d = tempfile.mkdtemp()
    rt.cfg.corpus_path = os.path.join(d, "corpus.jsonl")
    rt._declined_store = None
    rt.corpus.path = rt.cfg.corpus_path
    print("\n=== P1. The wording of asking is read by meaning ===")
    check("asks() takes the canonical wording", proposals.asks("what have you not understood") and not proposals.asks("what is a pushdown automaton"))
    for said in ["list the things I said that you couldn't handle", "which wordings of mine should you have understood by now"]:
        took.clear()
        rt.say(said)
        check(f"{said!r} reaches the proposals handler", "_proposals_request" in took, str(took))
    print("\n=== P2. Nothing to offer says so ===")
    took.clear()
    used, out = rt.say("what have you not understood")
    check("an empty corpus: told so, no model", not used and "Nothing" in (out[-1] if out else ""), str(out[-1:] if out else ""))
    print("\n=== P3. A line the model answered is offered, and a yes teaches it ===")
    line = "could you lower the brightness of my screen a notch"
    near = rt._nearest_feature(line)
    print("   nearest feature:", near)
    rt.corpus.add(line, "model")
    rt.corpus.add(line, "model")
    rt.corpus.add("tell me a story about dragons", "model")
    used, out = rt.say("what have you not understood")
    q = out[-1] if out else ""
    print("   asked:", q[:160])
    check("the line is offered with how many times and the feature it is nearest", line in q and "2 times" in q and "Is that" in q, q[:120])
    used, out = rt.say("yes")
    check("a yes is learned, not run, no model", not used and "Learned" in (out[-1] if out else ""), str(out[-1:] if out else ""))
    row = [r for r in rt.corpus.rows() if r["text"] == line][0]
    check("the corpus row now says which feature it must reach", bool(row.get("expect")), str(row))
    v = rt.chooser("meaning", __import__("src.daemon.nlu.meaning", fromlist=["x"]).make_seeds(), accept=0.5, margin=0.04).classify(line)
    check("the chooser reaches that line by meaning now", v is not None and v.label == row["expect"], str(v and (v.label, v.score)))
    print("\n=== P4. A no is kept ===")
    rt.corpus.add("my screen looks way too bright right now", "model")
    out_q = rt.say("teach yourself from what you missed")[1][-1]
    used, out = rt.say("no")
    check("a no is acknowledged", "won't ask" in out[-1], out[-1])
    again = rt.say("what have you not understood")[1][-1]
    check("the same line is not offered again", "too bright" not in again, again[:100])
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
