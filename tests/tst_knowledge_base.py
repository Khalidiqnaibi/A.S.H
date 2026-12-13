"""
tst_KnowledgeBase.py -- one reading of everything ASH holds: topic parts with sources, confidence by number of different sources, the evidence for a reply, where an answer comes from. Then in the runtime.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_KnowledgeBase.py
"""
import os
import sys
import tempfile
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
from src.daemon.memory.knowledge_base import KnowledgeBase  # noqa: E402

check = tw.check


class _Claims:
    items = {"1": {"text": "I keep my pet snakes in a heated tank", "status": "open"}, "2": {"text": "dropped idea", "status": "dropped"}}

    def for_topic(self, t):
        return []


def rig(notes=("buy snake food friday",), said=("my snake is called Rex",)):
    return NS(_claims=lambda: _Claims(), notes=NS(items=[NS(said=n) for n in notes]), _recent_user=list(said), _user_sentences=lambda: list(said), _learn_store=lambda: NS(items={}))


def w1_confidence():
    print(chr(10) + "=== W1. What is held, from where, and how surely ===")
    w = KnowledgeBase(rig())
    parts = w.about("snake")
    check("parts carry their source", {s for s, _t in parts} >= {"your notes", "what you said"}, str(parts))
    check("two different sources make it held", w.confidence("snake") == "held")
    check("a topic nothing mentions is none", w.confidence("quantum tunnelling") == "none")
    check("one source is thin", KnowledgeBase(rig(notes=(), said=("my snake is called Rex",))).confidence("snake") == "thin")
    check("where an answer comes from", "from your notes" in w.sources_line("snake") or "from what you said" in w.sources_line("snake"), w.sources_line("snake"))
    check("nothing held says it is general", "general knowledge" in w.sources_line("quantum tunnelling"))


def w2_evidence():
    print(chr(10) + "=== W2. The evidence for one reply ===")
    ev = KnowledgeBase(rig()).evidence("Memory is at 62%")
    check("said holds the line, the note and the claim", any("Rex" in x for x in ev.said) and any("snake food" in x for x in ev.said) and any("heated tank" in x for x in ev.said))
    check("holds keeps open claims, not dropped ones", any("heated tank" in x for x in ev.holds) and not any("dropped idea" in x for x in ev.holds))
    check("a broken store is left out, never an error", KnowledgeBase(NS()).evidence().said == [])


def w3_runtime():
    print(chr(10) + "=== W3. In the runtime the grounding still cleans a reply ===")
    import tst_groundcheck as tg
    tg.g4_runtime()


if __name__ == "__main__":
    w1_confidence()
    w2_evidence()
    w3_runtime()
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
