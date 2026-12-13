"""tst_ctlmore.py -- the control layer after it acts (ideas 2026-12-01b items 26, 27, 29, 30, 31, 35; ideas 2026-12-01 items 14, 15), each with the real line of 30 Nov - 1 Dec. Real sentence encoder, fake
executors and a fake volume (nothing is pressed, clicked or set). Run:  PYTHONIOENCODING=utf-8 python tests/tst_ctlmore.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_MEMORY_DIR", tempfile.mkdtemp())
import tst_control as tc  # noqa: E402
import tst_meaning4 as m4  # noqa: E402
import tst_wondering as tw  # noqa: E402
from src.daemon.devices import control, ctlmore, devicehelp  # noqa: E402

check = tw.check


class ExScreen(tc.ExN):
    """A fake screen reader: the word is 'on the screen' once `appears_after` presses have been made."""
    appears_after = 3

    def find_text(self, phrase):
        self.log.append(("find", phrase))
        presses = len([x for x in self.log if x[0] == "keys"])
        return (10, 10) if presses >= self.appears_after else None


def main():
    print("\n=== M0. The pure parts ===")
    check("repeat_parse: the real line", ctlmore.repeat_parse("Keep pressing up until you see IWR in the first of the command") == ("up", "IWR"))
    check("mood by sound: hubby is happy", ctlmore.mood_face("Make a hubby face") == ["happy"] and ctlmore.mood_face("make a sad face") == ["sad"] and ctlmore.mood_face("make a sandwich") is None)
    check("bare number", ctlmore.bare_number("25.") == 25 and ctlmore.bare_number("I have 25 apples") is None)
    check("kinds", ctlmore.kind("Why do you do it in the window?") == "why" and ctlmore.kind("you just didn't go back") == "correction" and ctlmore.kind("bruh") == "wrong" and ctlmore.kind("I didn't go to the gym") is None)
    check("frustration", ctlmore.frustration("You're so smart yet so fucking dumb") and ctlmore.frustration("shut the fuck up") and not ctlmore.frustration("that movie was great"))
    rt, took = m4.build()
    ex = ExScreen()
    rt.control = control.Control(control.ControlConfig(), ex, clock=lambda: rt.clock())
    vols = []
    rt._bt, rt._net, rt._awake = devicehelp.Bluetooth(clock=lambda: rt.clock()), devicehelp.Network(), devicehelp.Awake(clock=lambda: 0.0)
    rt._volume = devicehelp.Volume(get=lambda: 30, set_=lambda n: vols.append(n) or True)
    print("\n=== M1. Why / a correction about the last control action (item 30), 'that was wrong' (14) ===")
    rt.say("go back")
    check("the back was pressed", ("keys", ("alt", "left")) in ex.log, str(ex.log))
    used, out = rt.say("You didn't type it, you just typed it without clicking the search bar")
    check("the correction is answered with what ASH did, by rule, not the model", not used and "I pressed Back" in out[-1] and "try again" in out[-1], f"{used} {out[-1:]}")
    ex.log.clear()
    used, out = rt.say("yes")
    check("a yes tries it again", ("keys", ("alt", "left")) in ex.log, f"{ex.log} {out[-1:]}")
    used, out = rt.say("Why do you do it in the window?")
    check("'Why do you do it in the window?' says what it did, no model", not used and "I pressed Back" in out[-1], f"{used} {out[-1:]}")
    rt.say("no")
    ex.log.clear()
    rt.say("new tab")
    used, out = rt.say("bruh")
    check("'bruh' right after a control action offers the undo", "New tab" in out[-1] and "undo" in out[-1], f"{used} {out[-1:]}")
    ex.log.clear()
    rt.say("yes")
    check("and the undo closes the tab", ("keys", ("ctrl", "w")) in ex.log, str(ex.log))
    print("\n=== M2. A frustration remark: repair mode, no model, quiet two minutes (31) ===")
    used, out = rt.say("You're so smart yet so fucking dumb")
    check("'You're so smart yet so fucking dumb' gets a short sorry, not the model", not used and out and out[-1].startswith("Sorry") and len(out[-1]) < 160, f"{used} {out[-1:]}")
    n_out = len(out)
    used, out = rt.say("That's no time for jokes, shut the fuck up")
    check("'shut the fuck up' never reaches the model", not used, f"{used} {out[-1:]}")
    check("repair mode is on and ASH is quiet for two minutes", rt.repair.active(rt.clock()) and rt._quiet_until is not None, str(rt.repair.until))
    print("\n=== M3. Three 'never mind's become one question (15) ===")
    rt2, _ = m4.build()
    rt2.control = control.Control(control.ControlConfig(), ExScreen(), clock=lambda: rt2.clock())
    outs = []
    for _ in range(3):
        used, out = rt2.say("Never mind.")
        outs.append(out[-1] if out else "")
    check("the third asks what the person is trying to do", "what are you trying to do" in outs[-1], str(outs))
    print("\n=== M4. A bare number after a volume command is the volume (35) ===")
    rt.say("set the volume to 40")
    vols.clear()
    used, out = rt.say("25.")
    check("'25.' sets the volume to 25, no model", not used and vols == [25], f"{used} {vols} {out[-1:]}")
    vols.clear()
    rt.clock_advance = None
    print("\n=== M5. 'Keep pressing up until you see X' (26) ===")
    ex.log.clear()
    used, out = rt.say("Keep pressing up until you see IWR in the first of the command")
    ups = [x for x in ex.log if x[0] == "keys"]
    check("presses up until the (fake) screen shows IWR, then stops, no model", not used and len(ups) == 3 and "stopped after 3 presses" in out[-1], f"{used} {len(ups)} {out[-1:]}")
    ex.appears_after = 99
    ex.log.clear()
    used, out = rt.say("keep pressing down until you see settings")
    check("never forever: stops after 15 and says so", len([x for x in ex.log if x[0] == "keys"]) == 15 and "can't see" in out[-1], f"{len(ex.log)} {out[-1:]}")
    print(chr(10) + "=== M5b. A request with a condition, as a sequence (3 Dec: switch to terminal, click up arrow untill the start of the command is iwr, click enter) ===")
    from src.daemon.devices import ctlbridge
    rt._ctl_sleep = lambda s: None
    switched = []
    _orig_act = ctlbridge._act
    ctlbridge._act = lambda r, t: (switched.append(t) or "Switched to terminal.")
    for said in ["switch to terminal , click up arrow untill the start of the command is iwr , click enter", "switch to terminal then click up arrow untill you see iwr then click enter"]:
        ex.appears_after = 4
        ex.log.clear()
        switched.clear()
        used, out = rt.say(said)
        keys = [x[1] for x in ex.log if x[0] == "keys"]
        check(f"{said[:50]!r}: switches, presses up until iwr is there, THEN enter, no model", not used and switched == ["switch to terminal"] and keys == [("up",)] * 4 + [("enter",)] and out[-1].startswith("Done:"), f"{used} {switched} {keys} {out[-1:]}")
    ex.appears_after = 99
    ex.log.clear()
    used, out = rt.say("switch to terminal , click up arrow untill the start of the command is iwr , click enter")
    keys = [x[1] for x in ex.log if x[0] == "keys"]
    check("when it never appears: 15 presses, enter is NOT pressed, and it says where it stopped", keys == [("up",)] * 15 and ("enter",) not in keys and "did not go on" in out[-1], f"{keys[-2:]} {out[-1:]}")
    ctlbridge._act = lambda r, t: ""
    ex.appears_after = 1
    ex.log.clear()
    used, out = rt.say("switch to terminal , click up arrow untill the start of the command is iwr , click enter")
    check("when the switch fails nothing is pressed", not [x for x in ex.log if x[0] == "keys"] and "couldn't switch" in out[-1], str(out[-1:]))
    ctlbridge._act = _orig_act
    check("a plain press enter and ordinary sentences are not sequences", ctlmore.sequence_parse("press enter") is None and ctlmore.sequence_parse("open spotify and play a song") is None and ctlmore.sequence_parse("I clicked up until it hurt, then I stopped") is None)
    print("\n=== M6. Read me that list / what's on the screen (27) ===")
    used, out = rt.say("read me what's on the screen")
    check("reads the screen's lines numbered", not used and "1, Subscribe" in out[-1], f"{used} {out[-1:]}")
    print("\n=== M7. 'Make a hubby face' (29) ===")
    used, out = rt.say("Make a hubby face")
    check("a happy face, not the model", not used, f"{used} {out[-1:]}")
    print("\n=== M8. Ordinary sentences are left alone ===")
    for said in ["I didn't go to the gym today", "why did you leave so early yesterday", "the list on the fridge is long"]:
        ex.log.clear()
        n_before = len(vols)
        rt.say(said)
        check(f"{said!r} did nothing to the machine", not ex.log and len(vols) == n_before, str(ex.log))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
