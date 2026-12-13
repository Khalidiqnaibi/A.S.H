"""tst_recommend.py -- S8: "recommend me a video". From what is being studied (the lesson missed in the quiz, else the last one learned) a YouTube search for "<topic> explained" is OFFERED with the reason; a yes
opens the search through the search handler (a fake executor records the URL: nothing is opened); a no does nothing; no lessons says so. Reached by meaning (unseen wordings), real encoder, real runtime, no
model. Run:  PYTHONIOENCODING=utf-8 python tests/tst_recommend.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_MEMORY_DIR", tempfile.mkdtemp())
import featurerig  # noqa: E402
import tst_wondering as tw  # noqa: E402
from src.daemon.agenda import recommend  # noqa: E402

check = tw.check


def main():
    print("\n=== R1. The pieces ===")

    class S:
        items = {"stack": {"summary": "x", "at": 5.0}, "turing machine": {"summary": "y", "at": 9.0, "quiz": {"right": 0, "wrong": 2}}, "queue": {"summary": "z", "at": 1.0}}
    check("the missed lesson wins over the newest", recommend.topic(S, 10.0) == ("turing machine", "you've missed it in the quiz 2 times"), str(recommend.topic(S, 10.0)))
    S.items["turing machine"].pop("quiz")
    check("else the last one learned", recommend.topic(S, 10.0)[0] == "turing machine" and "last thing" in recommend.topic(S, 10.0)[1])
    rt, took, f = featurerig.rig()
    opened = []
    rt.desktop.ex.open = lambda u: (opened.append(u), True)[1]
    st = rt._learn_store()
    st.items.clear()
    print("\n=== R2. Through the real runtime ===")
    used, out = rt.say("can you suggest a video that would help me with my studies")
    check("nothing learned: says so", not used and "don't know what you're studying" in out[-1], out[-1])
    st.items["binary search"] = {"summary": "Binary search halves a sorted range at each step.", "source": "wikipedia", "at": 5.0}
    st.items["tcp handshake"] = {"summary": "Three messages open a TCP connection.", "source": "wikipedia", "at": 9.0, "quiz": {"right": 0, "wrong": 3}}
    for said in ["what should I watch to get better at this subject"]:
        took.clear()
        used, out = rt.say(said)
        check(f"{said!r} (unseen) -> a search is offered with the reason, no model, nothing opened", not used and "tcp handshake explained" in out[-1] and "missed it in the quiz 3 times" in out[-1] and not opened, f"{took} {out[-1][:120]}")
    used, out = rt.say("yes")
    check("a yes opens the YouTube search", not used and opened and "youtube.com" in opened[-1] and "tcp" in opened[-1].lower(), f"{opened} {out[-1][:80] if out else ''}")
    opened.clear()
    rt.say("suggest a video to help me understand this topic")
    used, out = rt.say("no")
    check("a no opens nothing", not opened and "won't search" in out[-1], out[-1])
    print("\n=== R3. Ordinary talk ===")
    for said in ["I watched a great video yesterday", "my brother recommended a restaurant", "that video you showed me was funny"]:
        took.clear()
        rt.say(said)
        check(f"{said!r} is not a request for a recommendation", "_recommend_request" not in took and not opened, str(took))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
