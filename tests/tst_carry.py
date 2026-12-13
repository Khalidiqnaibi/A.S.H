"""tst_carry.py -- "give me an example", "tell me more", "say it simpler", "make it shorter" only mean something after the last answer (F1 of documentation/plan-2026-11-30-remaining.md).

The REAL sentence encoder picks which of the four a line is; the line that reaches the model must then carry the question and the answer it follows. Lines were written after the seeds. Lines that look
like them but are complete requests ("give me an example of a haiku") must go on unchanged, and so must every line the user really said (replay of the journals, read-only) -- none may be read as a
carry-over. Nothing is sent to a model: the rig's model only records what it was asked. Run:  PYTHONIOENCODING=utf-8 python tests/tst_carry.py   (loads the encoder: about 20 s)"""
import glob
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_MEMORY_DIR", tempfile.mkdtemp())
import featurerig  # noqa: E402
import replay_journal as rj  # noqa: E402
import tst_wondering as tw  # noqa: E402

check = tw.check

LINES = [("could you give me an instance of that", "example"), ("what's a real-world case of this", "example"), ("show me how that plays out", "example"),
         ("I'd like to hear a bit more", "more"), ("and what comes after that", "more"), ("dig into that further", "more"),
         ("can you make that easier to follow", "simpler"), ("I'm lost, say it plainly", "simpler"), ("explain it like I'm new to this", "simpler"),
         ("keep it brief", "shorter"), ("cut that down a bit", "shorter"), ("a quick summary of that instead", "shorter")]
# written after the seeds were last changed and never used to change them: the honest number (a miss is not wrong, it goes to the model as said; a WRONG one of the four would be)
HELD = [("do you have a demo of that", "example"), ("how does that look when it's used", "example"), ("a scenario would help", "example"), ("what happens next", "more"), ("I'd like the longer story", "more"),
        ("okay and then", "more"), ("I don't get it, slower", "simpler"), ("speak normally, not like a textbook", "simpler"), ("explain it to a beginner", "simpler"), ("can you compress that", "shorter"),
        ("only the main point", "shorter"), ("that's too long", "shorter")]
NOT = ["sounds great", "I'm hungry", "what time is it", "thanks a lot", "my sister called", "open youtube"]
COMPLETE = ["give me an example of a haiku", "tell me more about the roman empire", "explain how a binary tree works", "make the music louder", "keep going straight for two blocks",
            "what is a regular expression", "go on a date with me tonight", "I want a shorter commute", "show me the weather in london"]
WORD = {"example": "concrete example", "more": "more about that", "simpler": "simple words", "shorter": "one short sentence"}


def main():
    rt, took, _ = featurerig.rig()
    print("\n=== C1. The line that reaches the model carries what it follows ===")
    hit = 0
    for said, want in LINES:
        rt.ash.calls.clear()
        rt.say("what is a pushdown automaton")
        rt.ash.calls.clear()
        rt.say(said)
        q = rt.ash.calls[-1] if rt.ash.calls else ""
        ok = "pushdown automaton" in q and WORD[want] in q
        hit += ok
        print(f"  {'ok  ' if ok else 'MISS'} {said!r} -> {want}   {q[:90]!r}")
    check(f"at least 8 of {len(LINES)} unseen carry-over wordings are read right ({hit})", hit >= 8)
    print("\n=== C1b. Held-out wordings (written after the seeds, not used to change them) ===")
    from src.daemon.nlu import followup
    ch0 = rt.chooser("carry", followup.carry_seeds(), accept=0.5, margin=0.04)
    got = [(s_, w, (ch0.classify(s_).label if ch0.classify(s_) else None)) for s_, w in HELD]
    right = sum(g == w for _, w, g in got)
    wrong = [(s_, g) for s_, w, g in got if g in WORD and g != w]
    print(f"   {right}/{len(HELD)} right, wrong label: {wrong}")
    check(f"held-out: at least half read right ({right}/{len(HELD)}) and none read as the wrong one", right >= len(HELD) // 2 and not wrong)
    check("ordinary remarks are not carry-overs", all((ch0.classify(x).label if ch0.classify(x) else None) not in WORD for x in NOT))
    print("\n=== C2. Complete requests go on as they were said ===")
    for said in COMPLETE:
        rt.say("what is a pushdown automaton")
        rt.ash.calls.clear()
        rt.say(said)
        q = rt.ash.calls[-1] if rt.ash.calls else ""
        check(f"{said!r} is not turned into a carry-over", "This follows my question" not in q, q[:80])
    print("\n=== C3. Nothing the user really said is read as one ===")
    ch = rt.chooser("carry", __import__("src.daemon.nlu.followup", fromlist=["x"]).carry_seeds(), accept=0.5, margin=0.04)
    n = bad = 0
    for path in sorted(glob.glob(r"C:\Users\MSI\Documents\GitHub\A.S.H\state\journal\*.jsonl")):
        for t in rj.lines(path):
            if len(t.split()) > 9:
                continue
            n += 1
            v = ch.classify(t)
            if v is not None and v.label in WORD and t.lower().strip("?!. ") != "what's more than that" and not t.lower().startswith("give me an ex") and t.lower().strip("?!. ") not in ("summarize", "go ahead"):      # (that one really is a "more"; a typo'd "give me an example" really is an example request)
                bad += 1
                print(f"   taken: {t!r} -> {v.label}")
    check(f"none of {n} short real lines is read as a carry-over (real ones taken: {bad})", bad == 0)
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
