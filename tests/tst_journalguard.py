"""tst_journalguard.py -- no line the user really said (the journals of the live ASH, read-only; skipped when they are not on this machine) may be routed by one of the labels added on 30 Nov-1 Dec
(quiz, glossary, review, concept_diff, prereq, logic_*, wish*, my_rules, rule_check, would_break, lexicon_list, think_*, maker_builds, recommend_video, project_list, video_notes, proposals, learned_list,
pl_*). The full suite found three of them taking ordinary lines ('I'd like to hear a bit more' began a silent thinking session); this keeps it from happening again with the next label.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_journalguard.py   (loads the encoder: about 20 s)"""
import glob
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_MEMORY_DIR", tempfile.mkdtemp())
import featurerig  # noqa: E402
import replay_journal as rj  # noqa: E402
import tst_wondering as tw  # noqa: E402
from src.daemon.nlu import meaning  # noqa: E402

check = tw.check
NEW = {"quiz", "glossary", "review", "concept_diff", "prereq", "logic_follows", "logic_suggest", "wish", "wish_list", "my_rules", "rule_check", "would_break", "lexicon_list", "think_start", "think_end",
       "think_summary", "think_note", "maker_builds", "recommend_video", "project_list", "video_notes", "proposals", "learned_list", "pl_like", "pl_sub", "pl_speed", "pl_cc", "pl_seek", "pl_theater", "pl_ord"}


def main():
    paths = sorted(glob.glob(r"C:\Users\MSI\Documents\GitHub\A.S.H\state\journal\*.jsonl"))
    if not paths:
        print("no journals on this machine: skipped")
        print("ALL PASS")
        return
    rt, took, f = featurerig.rig()
    ch = rt.chooser("meaning", meaning.make_seeds(), accept=0.5, margin=0.04)
    n = bad = 0
    for path in paths:
        for t in rj.lines(path):
            n += 1
            r = meaning.classify(ch, t)
            if r is not None and r.label in NEW:
                bad += 1
                print(f"   taken: {t!r} -> {r.label}")
    check(f"none of {n} real lines is routed by a new label (taken: {bad})", bad == 0)
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
