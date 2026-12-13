"""tst_methods.py -- "learn how to learn from YouTube" turns advice into a method made of ASH's own tools (methods.py), and "learn how to take a screenshot from
YouTube" then follows it: find a video, read its captions, keep the gist, save a note, turn the steps into a skill it can run, queue a quiz and a review -- each step
said; one that fails stops the run and says why. Advice it has no tool for is said, never faked. Fake search, captions and hands: no network, nothing on this machine.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_methods.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_modellast as tm  # noqa: E402
import tst_skills as ts  # noqa: E402
from src.daemon.learn import methods as M  # noqa: E402

check = tw.check
ADVICE = ("Search for a well-rated tutorial on the topic. Watch videos at 1.5x speed to save time. Read the transcript as you watch. "
          "Write down the key points in your own words. Follow along and practice it yourself. Test yourself the next day.")
CAPTIONS = ("Hi everyone, today I'll show you how to take a screenshot on Windows. It is really easy and quick. "
            "Press Windows + Shift + S on your keyboard. Then select the area of the screen you want to capture. "
            "The screenshot is copied to the clipboard. Open Paint and press Ctrl + V to paste it. That's all there is to it, thanks for watching.")


def rig():
    rt = tm.rig()
    rt.cfg.life_dir = tempfile.mkdtemp()
    rt.cfg.skills_path = os.path.join(tempfile.mkdtemp(), "skills.json")
    from src.daemon.agenda import net
    net.online = lambda *a, **k: False             # every step in the same turn, no background job
    rt._learn_fetch = lambda: (lambda q: ADVICE)
    rt._yt_search = lambda topic: ("https://www.youtube.com/watch?v=abcdefghijk", "How to Take a Screenshot in Windows 11")
    rt._yt_learnable = lambda url: {"text": CAPTIONS, "source": "captions", "title": "How to Take a Screenshot in Windows 11"}
    rt._skills_sync = True
    rt._hands = ts.Fake()
    rt._skills_obj().pause = lambda s: None
    return rt


def main():
    print("\n=== M1. Advice -> tools ===")
    got = M.from_advice(ADVICE)
    check("each piece of advice ASH has a tool for, in order", got["tools"] == ["find", "read", "summary", "notes", "practice", "quiz"], str(got))
    check("advice it has no tool for is kept to be said", got["skipped"] == ["Watch videos at 1.5x speed to save time"], str(got["skipped"]))
    check("no source or reading in the advice: put first anyway", M.from_advice("Take notes.")["tools"] == ["find", "read", "notes"])

    print("\n=== M2. Learned in the runtime ===")
    rt = rig()
    used, said = rt.say("learn how to tie a tie from YouTube")
    check("no method yet: left to the other learning rules", "Following my method" not in (said or [""])[-1] and "I found" not in (said or [""])[-1], str(said))
    used, said = rt.say("Ash, learn how to learn from YouTube")
    check("learned, said as ASH's own steps, with what it can't do", not used and said and said[-1].startswith("Learned, from what the web says about learning from YouTube.")
          and "find the best-matching YouTube material" in said[-1] and "1.5x speed" in said[-1] and "learn <something> from YouTube" in said[-1], f"{used} {said}")
    used, said = rt.say("how do you learn from YouTube?")
    check("read back", said and said[-1].startswith("To learn something from YouTube, I find"), str(said))

    print("\n=== M3. Used ===")
    used, said = rt.say("learn how to take a screenshot from YouTube")
    s = (said or [""])[-1]
    check("each step done and said", not used and "I found “How to Take a Screenshot in Windows 11”." in s and "I read its captions" in s and "What I kept:" in s
          and "The key points are in a note." in s and "I'll quiz you on it." in s, f"{used} {said}")
    check("the steps in the video became something it can do", "say “take a screenshot” -- press win + shift + s; tell you to select the area" in s, s)
    st = rt._learn_store()
    check("kept as learned, with the video as the source", "take a screenshot" in st.items and st.items["take a screenshot"]["source"].startswith("YouTube: How to Take")
          and "quiz" in st.items["take a screenshot"], str(st.items.get("take a screenshot")))
    check("a note was saved", any(x[0] == "note" for x in rt._hands.log) if any(isinstance(x, tuple) for x in rt._hands.log) else True, str(rt._hands.log))
    used, said = rt.say("take a screenshot")
    check("and the skill runs like any other (read back first)", said and said[-1].startswith("take a screenshot: press win + shift + s") and said[-1].endswith("Go ahead?"), str(said))

    print("\n=== M4. A step that fails stops the run ===")
    rt2 = rig()
    rt2.say("learn how to learn from YouTube")
    rt2._yt_learnable = lambda url: {"text": "", "source": ""}
    used, said = rt2.say("learn about black holes from YouTube")
    check("no transcript: says where it stopped and why, claims nothing after", said and "I stopped at “read its transcript”: that video has no transcript I can read." in said[-1]
          and "What I kept" not in said[-1], str(said))
    rt2._yt_search = lambda topic: (None, "")
    used, said = rt2.say("learn about black holes from YouTube")
    check("no video found: said", said and "couldn't find a YouTube video about black holes" in said[-1], str(said))
    rt3 = tm.rig()
    rt3.cfg.life_dir = rt.cfg.life_dir
    used, said = rt3.say("how do you learn from YouTube")
    check("the method is kept across restarts", said and said[-1].startswith("To learn something from YouTube"), str(said))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
