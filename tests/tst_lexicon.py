"""tst_lexicon.py -- C1: a pronunciation dictionary. "Say Iqnaibi as ick-nay-bee" is kept; every SPOKEN line (meta["spoken"], what the voice reads) has the word swapped, the text on screen stays as written; the list
is reached by meaning (an unseen wording), "forget how to pronounce X" drops one and undo brings it back. Real sentence encoder, real runtime, no model. Run:  PYTHONIOENCODING=utf-8 python tests/tst_lexicon.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_MEMORY_DIR", tempfile.mkdtemp())
import featurerig  # noqa: E402
import tst_wondering as tw  # noqa: E402
from src.daemon.voice import lexicon  # noqa: E402

check = tw.check


def main():
    print("\n=== X1. The pieces ===")
    check("frames", lexicon.parse("say Iqnaibi as ick-nay-bee") == ("Iqnaibi", "ick-nay-bee") and lexicon.parse("Khalid is pronounced kah-leed") == ("Khalid", "kah-leed")
          and lexicon.parse("the pronunciation of Omar is oh-mar") == ("Omar", "oh-mar"))
    check("not a pronunciation", lexicon.parse("say hello to my mom") is None and lexicon.parse("I read it like a book") is None)
    lx = lexicon.Lexicon()
    lx.add("Iqnaibi", "ick-nay-bee")
    check("whole words, any case, possessive kept; 'Iqnaibis' untouched", lx.apply("IQNAIBI's note and iqnaibi") == "ick-nay-bee's note and ick-nay-bee" and lx.apply("Iqnaibis") == "Iqnaibis")
    print("\n=== X2. Through the real runtime ===")
    rt, took, f = featurerig.rig()
    d = tempfile.mkdtemp()
    rt.cfg.corpus_path = os.path.join(d, "corpus.jsonl")
    sent = []
    orig = rt._sink
    rt._sink = lambda text, meta: (sent.append((text, meta)), orig(text, meta))[1]
    used, out = rt.say("the pronunciation of Iqnaibi is ick-nay-bee")
    check("kept, no model", not used and "ick-nay-bee" in out[-1], out[-1])
    sent.clear()
    rt.response_sink("The file is ready, Iqnaibi.", {"addressed": True, "source": "test", "pathway": "wonder"})
    text, meta = sent[-1]
    check("the screen keeps the word, the voice gets the respelling", text == "The file is ready, Iqnaibi." and meta.get("spoken") == "The file is ready, ick-nay-bee.", str(meta.get("spoken")))
    for said in ["which words have you learned to say differently"]:
        took.clear()
        used, out = rt.say(said)
        check(f"{said!r} (unseen) -> the list, no model", not used and "iqnaibi" in out[-1].lower() and "_lexicon_request" in took, f"{took} {out[-1][:70]}")
    used, out = rt.say("forget how to pronounce Iqnaibi")
    check("forgotten", "plain way" in out[-1] and not rt.lexicon.words, out[-1])
    used, out = rt.say("undo")
    check("undo brings it back", "iqnaibi" in rt.lexicon.words, str(rt.lexicon.words))
    print("\n=== X3. Ordinary talk ===")
    for said in ["I always say hello to my neighbour", "he reads like a professor", "say that again"]:
        n = dict(rt.lexicon.words)
        rt.say(said)
        check(f"{said!r} learns nothing", rt.lexicon.words == n)
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
