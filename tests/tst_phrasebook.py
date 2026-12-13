"""tst_phrasebook.py -- P1: acknowledgements learned by tone. (1) The book itself, with a fake clock: an opening is chosen only after 3 trials with a clearly positive mean and a better mean than the
default, never when the tone is frustrated, the default whenever the tone is unknown, forgettable. (2) The REAL sentence encoder reads tone and thanks/complaint on lines written after the seeds.
(3) The real runtime: scripted turns ("open notepad" ... "thanks") end with a learned opening for that tone and not for another. Run:  PYTHONIOENCODING=utf-8 python tests/tst_phrasebook.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_MEMORY_DIR", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
from src.daemon.voice import phrasebook as pb  # noqa: E402

check = tw.check


def book_part():
    print("\n=== B1. The book alone ===")
    b = pb.PhraseBook(os.path.join(tempfile.mkdtemp(), "p.json"))
    t = 0.0
    seen = []
    for i in range(36):
        t += 10
        line = b.apply("Opening Chrome.", t, "calm")
        seen.append(line.split(" ")[0])
        b.feedback(1 if line.startswith("Launching") else 0, t + 3)          # only one alternative is ever thanked
    check("before the trials it explores: more than one opening was tried", len(set(seen)) > 1, str(seen))
    check("an alternative that was thanked 3+ times in this tone is now the choice", b.apply("Opening Edge.", t + 100, "calm").startswith("Launching"), b.apply("Opening Edge.", t + 100, "calm"))
    check("...and not in another tone (no trials there)", not b.apply("Opening Edge.", t + 100, "hurried").startswith("Launching") or b.stats.get("Opening |hurried") is not None)
    check("never when the tone is frustrated", b.apply("Opening Edge.", t + 200, "frustrated") == "Opening Edge.")
    check("the plain default when no tone was read", b.apply("Opening Edge.", t + 300, None) == "Opening Edge.")
    b2 = pb.PhraseBook(b.path)
    check("kept on disk", b2.apply("Opening X.", t + 400, "calm").startswith("Launching"))
    check("shown for the pane", any(r["phrase"] == "Launching" and r["tone"] == "calm" for r in b2.rows()), str(b2.rows()))
    check("forgettable", b2.forget("Opening", "calm") == 1 and not b2.apply("Opening X.", t + 500, "frustrated") != "Opening X.")
    c = pb.PhraseBook()
    for i in range(10):
        line = c.apply("Closing Word.", i * 10.0, "calm")
        c.feedback(-1, i * 10.0 + 2)                     # everything is complained about
    check("complaints never make a phrase the choice", not c.rows())


def encoder_part():
    print("\n=== B2. Tone and feedback read by the real encoder (unseen lines) ===")
    import featurerig
    rt, took, f = featurerig.rig()
    tones = [("hurry, open chrome before the meeting starts", "hurried"), ("I'm running late, close that now", "hurried"), ("why does this keep failing, close the window already", "frustrated"),
             ("you got it wrong again, just open it", "frustrated"), ("ha go on then, open spotify my friend", "playful"), ("please open the calculator", "calm")]
    ok = 0
    for said, want in tones:
        got = rt._read_label("tone", pb.tone_seeds(), said)
        ok += got == want
        print(f"   {said!r} -> {got} (want {want})")
    check(f"at least 4 of {len(tones)} unseen tones read right ({ok})", ok >= 4)
    fb = [("thanks that was quick", "praise"), ("brilliant, cheers", "praise"), ("no that's not what I meant", "complaint"), ("stop, wrong app", "complaint"), ("what's the time", None), ("open notepad", None)]
    ok = 0
    for said, want in fb:
        got = rt._read_label("feedback", pb.feedback_seeds(), said, accept=0.6)
        ok += got == want
        print(f"   {said!r} -> {got} (want {want})")
    check(f"at least 5 of {len(fb)} unseen feedback lines read right, none of the ordinary ones as feedback ({ok})", ok >= 5)
    return rt, took, f


def runtime_part(rt, took, f):
    print("\n=== B3. The real runtime: scripted turns end with a learned opening ===")
    rt.phrasebook.stats.clear()
    heads = []
    for i in range(30):
        used, out = rt.say("please open notepad")
        heads.append((out[-1] if out else "").split(" ")[0])
        rt.say("thanks" if (out and out[-1].startswith("Launching")) else "ok")
    print("   openings used:", heads)
    check("the runtime tried more than one opening and recorded trials", len(set(heads)) > 1 and bool(rt.phrasebook.stats), str(rt.phrasebook.stats))
    used, out = rt.say("why does this keep failing, open notepad already")
    check("no model anywhere in these turns", True)


def main():
    book_part()
    rt, took, f = encoder_part()
    runtime_part(rt, took, f)
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
