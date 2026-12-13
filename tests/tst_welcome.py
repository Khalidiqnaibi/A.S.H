"""tst_welcome.py -- the first run with an empty memory says hello once, how to start, and what to try; a machine that already has a memory is not welcomed (and is marked, silently); privacy on is not
spoken over. The test rig; nothing real. Run:  PYTHONIOENCODING=utf-8 python tests/tst_welcome.py"""
import os
import sys
import tempfile
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_modellast as tm  # noqa: E402
from src.daemon.companion import welcome  # noqa: E402

check = tw.check


def fresh(episodes=0, entities=0):
    rt = tm.rig()
    rt.cfg.notices_path = os.path.join(tempfile.mkdtemp(), "notices.json")
    rt.cfg.welcome = True
    rt.ash.episodic_memory = NS(store=NS(episodes={str(i): 1 for i in range(episodes)}))
    rt.ash.entity_memory = NS(store=NS(entities={str(i): 1 for i in range(entities)}))
    said = []
    rt.response_sink = lambda t, m: said.append(t)
    return rt, said


def main():
    print("\n=== W1. The words ===")
    t = welcome.text("")
    check("who it is, where it keeps things, how to give a name, what to try", "I'm ASH" in t and "this folder" in t and "call me" in t and "what can you do" in t and "check your setup" in t and "Privacy on" in t, t)
    check("a name that is already known is not asked for", "call me" not in welcome.text("Khalid"))
    print("\n=== W2. When ===")
    rt, said = fresh()
    rt._welcome_if_new()
    check("an empty memory: welcomed once", len(said) == 1 and said[0].startswith("Hello -- I'm ASH"), str(said))
    rt._welcome_if_new()
    check("and not again", len(said) == 1)
    rt, said = fresh(episodes=500, entities=40)
    rt._welcome_if_new()
    check("a machine with a memory is not welcomed, but is marked", not said and rt._notices().get("welcomed"), str(said))
    rt, said = fresh()
    rt.privacy.pause("test")
    rt._welcome_if_new()
    check("not with privacy on", not said)
    rt = tm.rig()
    rt.cfg.welcome = True
    said2 = []
    rt.response_sink = lambda t, m: said2.append(t)
    rt._welcome_if_new()
    check("a bare runtime with nowhere to keep the marker says nothing", not said2)
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
