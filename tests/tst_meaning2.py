"""tst_meaning2.py -- the features added since the meaning router was written (setup check, self-test, memory check and clean-up, which model, how to teach, what do you know) reached by wordings
no regex was written for, with the REAL encoder through the real runtime: each line must be taken by the right handler and never by the language model. The lines were written before the seeds
were added to and are not in them; the share that lands is printed. Run:  PYTHONIOENCODING=utf-8 python tests/tst_meaning2.py     (loads the encoder: about 20 s)"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402

check = tw.check

# (said, handler that must take it)
LINES = [
    ("did I install everything you need", "_doctor_request"), ("is anything missing on my machine for you to run", "_doctor_request"),
    ("why won't you start, did I forget to install something", "_doctor_request"), ("verify my setup is complete", "_doctor_request"),
    ("check that all your features still work", "_selftest_request"), ("do a quick health check on yourself", "_selftest_request"), ("is anything broken in you after the update", "_selftest_request"),
    ("is my memory in good shape", "_hygiene_request"), ("does your memory have any duplicates", "_hygiene_request"), ("inspect your memory for errors", "_hygiene_request"),
    ("repair your memory", "_hygiene_request"), ("merge duplicates in your memory", "_hygiene_request"),
    ("which model is powering you right now", "_selfknow_request"), ("tell me what brain you use", "_selfknow_request"), ("what llm do you run on", "_selfknow_request"),
    ("how can I get you to learn a new topic", "_capability_request"), ("what should I say to make you learn something", ("_capability_request", "_learn_request")), ("explain how to teach you things", ("_capability_request", "_learn_request")),
    ("what's stored in your head", "_selfmodel_request"), ("show me everything you know", "_selfmodel_request"), ("what do you have in your knowledge", ("_selfmodel_request",)),
]
# ordinary sentences: none may be rewritten into one of these features
ORDINARY = ["I installed the new graphics card yesterday", "my memory is terrible, I forget everything", "the model on that poster was gorgeous", "he knows everything about cars",
            "can you teach me guitar", "I need to test the new build tomorrow", "what a head of hair she has", "everything you do is great"]


def main():
    import tst_realclassifier as trc
    rt, took = trc.rig_with_encoder()
    rt._doctor_checks = []
    ok = 0
    print("\n=== M1. Wordings no regex was written for ===")
    for said, want in LINES:
        took.clear()
        used, out = rt.say(said)
        good = not used and any(w in took for w in ((want,) if isinstance(want, str) else want))
        ok += good
        print(f"  {'ok  ' if good else 'MISS'} {said!r} -> {want}   took={took} model={used}")
    share = ok / len(LINES)
    print(f"   {ok}/{len(LINES)} reached the right handler without the model")
    check("at least 80% of the unseen wordings reach the right handler, no model", share >= 0.8, f"{ok}/{len(LINES)}")
    print("\n=== M2. Ordinary sentences are left alone ===")
    for said in ORDINARY:
        took.clear()
        used, out = rt.say(said)
        stolen = [t for t in took if t in ("_doctor_request", "_selftest_request", "_hygiene_request", "_selfknow_request", "_capability_request", "_selfmodel_request")]
        check(f"{said!r} is not taken by a feature", not stolen, str(took))
    print("\n=== M3. Listing your own folder, in wordings no rule has (the fake lister stands in for the disk) ===")
    seen = []
    rt._dir_lister = lambda name: (seen.append(name), {"entries": [{"name": "Resume.docx", "is_directory": False}, {"name": "Projects", "is_directory": True}, {"name": ".hidden", "is_directory": False}]})[1]
    for said, folder in [("list the files in my documents", "Documents"), ("what files do I have in my documents folder", "Documents"), ("show me everything inside downloads", "Downloads"),
                         ("what's sitting on my desktop", "Desktop"), ("can you tell me what is in my pictures folder", "Pictures")]:
        took.clear()
        seen.clear()
        used, out = rt.say(said)
        reply = out[-1] if out else ""
        check(f"{said!r} lists your {folder}, no model, the hidden file left out", not used and seen == [folder] and "2 items in your " + folder in reply and "Projects/" in reply and ".hidden" not in reply, f"model={used} took={took} {reply[:140]!r}")
    seen.clear()
    used, out = rt.say("what's in this box")
    check("'what's in this box' is not a folder listing", not seen, str(seen))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
