"""tst_conceptjunk.py -- a question or an order said to ASH is an interaction, never a concept ("c35<What do you see?>" was one of its top concepts); a phrase that names
something still can be. Existing junk is pruned. Offline, nothing real touched.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_conceptjunk.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
from src.concepts.candidates import is_request_like  # noqa: E402

check = tw.check


def main():
    print("\n=== J1. Request or thing ===")
    for t in ["What do you see?", "open chrome", "how to teach you a new concept", "Ash, can you hear me", "what concepts did you learn", "switch to discord", "try a mix of faces", "tell me about your memory",
              "clean up my memory", "what did you find?"]:
        check(f"{t!r} is a request", is_request_like(t))
    for t in ["Linux pipes", "the lease agreement", "Photoshop", "paddle ocr bug", "a custom chip with computer engineer friends", "NoSQL", "Immortal"]:
        check(f"{t!r} is a thing", not is_request_like(t))
    print("\n=== J2. Pruning what is already there ===")
    import numpy as np
    from src.concepts.network import ConceptNetwork
    from src.concepts.model import Origin
    net = ConceptNetwork(dim=8) if "dim" in ConceptNetwork.__init__.__code__.co_varnames else ConceptNetwork()
    v = lambda i: np.eye(8)[i].astype("float32")
    a = net.add_concept(v(0), origin=Origin.GROWN, seed_text="What do you see?")
    b = net.add_concept(v(1), origin=Origin.GROWN, seed_text="Linux pipes")
    n = net.prune_requests()
    check("the question concept is dropped, the thing stays", n == 1 and a.id not in net.concepts and b.id in net.concepts, f"{n} {list(net.concepts)}")
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
