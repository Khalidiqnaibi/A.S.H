"""tst_conceptnaming.py -- a concept is named by its topic ("linux pipes"), not by the whole sentence that made it; and the night's sleep drops the request concepts that were grown before they were kept
out. No model. Run:  PYTHONIOENCODING=utf-8 python tests/tst_conceptnaming.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import numpy as np  # noqa: E402
import tst_wondering as tw  # noqa: E402
from src.concepts.naming import noun_phrase  # noqa: E402
from src.concepts.network import ConceptNetwork  # noqa: E402
from src.concepts.model import Origin  # noqa: E402

check = tw.check


def main():
    print("\n=== K1. The topic of a sentence ===")
    for t, want in [("use linux pipes", "linux pipes"), ("switch to discord", "discord"), ("Khalid fixed the paddle ocr bug", "paddle ocr bug"), ("I can see you look tired today", "tired today"),
                    ("how to teach you a new concept", "new concept")]:
        check(f"{t!r} -> {want!r}", noun_phrase(t) == want, noun_phrase(t))
    check("nothing to keep: the sentence, clipped", noun_phrase("What do you see?") == "What do you see?")
    check("at most three words", len(noun_phrase("big red wooden garden gate post").split()) == 3)
    print("\n=== K2. In the network ===")
    net = ConceptNetwork(dim=8) if "dim" in ConceptNetwork.__init__.__code__.co_varnames else ConceptNetwork()
    a = net.add_concept(np.eye(8)[0].astype("float32"), origin=Origin.GROWN, seed_text="Khalid fixed the paddle ocr bug")
    check("a grown concept is named by its topic", net.describe(a.id) == f"c{a.id}<paddle ocr bug>", net.describe(a.id))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
