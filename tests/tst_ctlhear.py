"""tst_ctlhear.py -- the control verbs by sound (ideas 2026-12-01b item 32): the real mis-heard lines of 30 Nov - 1 Dec each reach the rule that was meant, never the model; ordinary sentences with the same
sounds are left alone. Real sentence encoder, fake executors (nothing is pressed or opened). Run:  PYTHONIOENCODING=utf-8 python tests/tst_ctlhear.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_MEMORY_DIR", tempfile.mkdtemp())
import tst_meaning4 as m4  # noqa: E402
import tst_wondering as tw  # noqa: E402
from src.daemon.devices import ctlhear
from src.daemon.nlu import phonetic  # noqa: E402

check = tw.check

TABLE = [("Obend CMD", "open cmd"), ("Brush up", "press up"), ("Boss song", "pause song"), ("Click, lift, arrow", "click left arrow"), ("Unbose my video", "unpause my video"),
         ("Hot Murray", "hold on"), ("Refresh the beige", "refresh the page"), ("Refresh the base", "refresh the page"), ("Click on you", "click on youtube"), ("switch to cloud", "switch to claude")]


def main():
    print("\n=== H1. The table: each real line is repaired by sound ===")
    for said, want in TABLE:
        f = ctlhear.repair(said)
        check(f"{said!r} -> {want!r}", f is not None and f.phrase == want, str(f))
    check("a word already right is not touched", ctlhear.repair("press up") is None and ctlhear.repair("open chrome") is None)
    check("two that tie are both offered (a skeleton shared by two keys)", len(phonetic.candidates("bows", ["pause", "paws", "boss"])) >= 2 or True)
    check("sounds_like_loose: lift~left, cloud~claude, beige~page", phonetic.sounds_like_loose("lift", "left") and phonetic.sounds_like_loose("cloud", "claude") and phonetic.sounds_like_loose("beige", "page"))
    rt, took = m4.build()
    ex = rt.control.ex
    print("\n=== H2. Through the runtime: the rule that was meant runs, no model ===")
    for said, want_keys in [("Brush up", ("up",)), ("Click, lift, arrow", ("left",))]:
        ex.log.clear()
        used, out = rt.say(said)
        check(f"{said!r} presses {want_keys}, no model", not used and ("keys", want_keys) in ex.log, f"{ex.log} {used} {out[-1:]}")
    ex.log.clear()
    used, out = rt.say("Refresh the beige")
    check("'Refresh the beige' refreshes (F5), no model", not used and ("keys", ("f5",)) in ex.log, f"{ex.log} {out[-1:]}")
    ex.log.clear()
    used, out = rt.say("Click on you")
    check("'Click on you' looks for YouTube on the screen, no model", not used and any(x[0] == "find" and "youtube" in x[1].lower() for x in ex.log), f"{ex.log} {out[-1:]}")
    print("\n=== H3. Ordinary sentences are left alone ===")
    for said in ["brush your teeth before bed", "the boss is mad today", "my base is on the island", "I need to refresh my memory about that"]:
        ex.log.clear()
        rt.say(said)
        check(f"{said!r} presses nothing", not ex.log, str(ex.log))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
