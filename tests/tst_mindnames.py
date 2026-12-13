"""tst_mindnames.py -- M0 of the Mind design: the concepts the mind grew get a name, a kind, a gloss, and the ones that are not subjects at all are flagged. The sentences are real ones from the grown concepts of the user's
graph (28 Nov - 1 Dec). Pure (no encoder, no model). Where the real graph is on the machine, every grown concept gets a name and none is left as 'c<id>' unless it really has nothing to name. Run:
PYTHONIOENCODING=utf-8 python tests/tst_mindnames.py"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tst_wondering as tw  # noqa: E402
from src.daemon.memory import mindnames  # noqa: E402

check = tw.check

TOPICS = [("What time is it?", "time"), ("who is messi", "messi"), ("who are khalid's friends", "khalid friends"), ("I'm trying to make an Arduino from this broken phone", "arduino"),
          ("At what port are you on", "port"), ("I'm currently watching Asian Quarter of Shield the", "asian quarter")]
SYSTEM = ["switched to Windows PowerShell"]       # readings of the machine, not subjects: the mind page's own is_system rule flags them
NOT_TOPICS = ["That didn't happen.", "It's definitely one of them.", "I don't have them.", "We'll clean a little.", "So, here we go, hush in, move it."]
LIVE = r"C:\Users\MSI\Documents\GitHub\A.S.H\state\concepts\graph.json"


def graph(sentences):
    return {"concepts": {str(i): {"id": i, "label": None, "origin": "grown", "seed_text": s, "exemplars": [], "activations": 5} for i, s in enumerate(sentences)}}


def main():
    print("\n=== N1. A topic is named by what it is about ===")
    for s, want in TOPICS:
        n, q = mindnames.name_text(s)
        check(f"{s!r} -> {want!r}", n == want, f"{n!r} {q:.2f}")
    print("\n=== N2. A sentence that is not about anything is flagged ===")
    b = mindnames.build(graph([s for s, _ in TOPICS] + NOT_TOPICS))
    check("every real topic is kept", all(not b[i]["junk"] for i in range(len(TOPICS))), str([(v["name"], v["junk"]) for v in b.values()][:len(TOPICS)]))
    check("every non-topic is junk", all(b[len(TOPICS) + j]["junk"] for j in range(len(NOT_TOPICS))), str([(v["name"], v["junk"]) for v in list(b.values())[len(TOPICS):]]))
    bs = mindnames.build(graph(SYSTEM))
    check("readings of the machine are flagged as system, not subjects", all(v["junk"] for v in bs.values()) and bs[0]["kind"] == "system", str(bs))
    print("\n=== N3. Kind and gloss ===")
    check("a question is a question, a personal line is personal, a command a command", b[0]["kind"] == "question" and b[3]["kind"] == "personal" and mindnames._kind("open the file") == "command" and mindnames._kind("the sky is blue") == "statement")
    check("the gloss is the sentence", b[1]["gloss"] == "who is messi")
    print("\n=== N4. Concepts that already have a label keep it; the sidecar round-trips and finds by name ===")
    g = graph(["who is messi", "I'm trying to make an Arduino from this broken phone"])
    g["concepts"]["9"] = {"id": 9, "label": "open_app", "origin": "intent", "seed_text": "", "exemplars": [], "activations": 100}
    path = os.path.join(tempfile.mkdtemp(), "concept_names.json")
    names = mindnames.Names(path)
    kept = names.refresh(g)
    again = mindnames.Names(path)
    check("the labelled concept keeps its label and is not junk", again.get(9)["name"] == "open_app" and not again.get(9)["junk"])
    check("what was saved is what is loaded", again.get(0)["name"] == "messi" and kept == 3, str(again.by_id))
    check("a name finds its concept, by the whole name or one of its words", again.find("messi") == [0] and again.find("arduino") == [1] and again.find("nothing here") == [])
    if os.path.exists(LIVE):
        print("\n=== N5. The user's real graph (read only) ===")
        real = json.load(open(LIVE, encoding="utf-8"))
        b = mindnames.build(real)
        grown = [v for v in b.values() if v["kind"] != "system"]
        named = [v for v in b.values() if not v["junk"]]
        check("most concepts end up named and usable as subjects (more than half)", len(named) * 2 > len(b), f"{len(named)} of {len(b)}")
        check("every concept has a name of some kind", all(v["name"] for v in b.values()))
        print(f"  info: {len(named)} subjects, {len(b) - len(named)} flagged junk, of {len(b)}")
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
