"""tst_videonotes.py -- S7: notes from the video in front. The video's words are faked (nothing is fetched); "take notes from this video" / "save what he said about stacks as a note" (unseen wordings, by
meaning, real encoder, real runtime) keep a note under the video's title -- the key sentences, or the sentences about the topic -- that the ordinary note lookup finds; no video page in front says so; ordinary
talk about notes is left alone. Run:  PYTHONIOENCODING=utf-8 python tests/tst_videonotes.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_MEMORY_DIR", tempfile.mkdtemp())
import featurerig  # noqa: E402
import tst_wondering as tw  # noqa: E402
from src.daemon.learn import videonotes  # noqa: E402
from src.daemon.memory.notes import Notes  # noqa: E402

check = tw.check
WORDS = ("A stack is a last in first out structure. You push an item on top and pop the top item off. The stack is what lets a pushdown automaton remember opening brackets. "
         "Queues work the other way round and serve the oldest item first. Today's sponsor makes socks.")


def main():
    print("\n=== N1. The pieces ===")
    check("topic: 'what he said about stacks as a note' -> stacks", videonotes.topic_of("save what he said about stacks as a note") == "stacks" and videonotes.topic_of("take notes from this video") == "")
    b = videonotes.body("Stacks 101", WORDS, "stacks")
    check("the topic's sentences are kept, not the sponsor", "last in first out" in b and "remember opening brackets" in b and "socks" not in b and b.startswith("From “Stacks 101” about stacks"), b)
    check("no topic: the sentences that carry the most", "stack" in videonotes.body("Stacks 101", WORDS).lower())
    rt, took, f = featurerig.rig()
    rt.notes = Notes(os.path.join(tempfile.mkdtemp(), "n.json"))
    rt._read_video_words = lambda: ("Stacks 101", WORDS, "captions")
    print("\n=== N2. Through the real runtime ===")
    for said in ["get down on paper what the presenter explains about queues", "make me some notes while this talk is on"]:
        took.clear()
        used, out = rt.say(said)
        check(f"{said!r} (unseen) -> a note, no model", not used and out[-1].startswith("Noted from the captions") and "_videonotes_request" in took, f"{took} {out[-1][:100]}")
    check("two notes are kept, the first about queues", len(rt.notes.items) == 2 and "queues" in rt.notes.items[0].said.lower(), str([n.said[:60] for n in rt.notes.items]))
    rt._read_video_words = lambda: ("", "", "")
    used, out = rt.say("take notes from this video")
    check("no video page / offline says so", not used and "can't read the video" in out[-1], out[-1])
    print("\n=== N3. Ordinary talk ===")
    for said in ["I took notes in class all morning", "my notes from the lecture are a mess", "write a note for the landlord"]:
        took.clear()
        rt.say(said)
        check(f"{said!r} is not a video note", "_videonotes_request" not in took, str(took))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
