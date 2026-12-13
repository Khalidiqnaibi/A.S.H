"""tst_learnapply.py -- what ASH learns how to do, it can then DO: "learn how to take a screenshot" turns the instructions it found into steps (skills.py) -- the keys it
can press, the apps it can open -- and what only the person can do ("select the area") becomes a step it says at that point. Then "take a screenshot" runs them, read back
and confirmed the first time. A definition is knowledge, not a skill. Fake hands and a fake search: nothing on this machine is touched.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_learnapply.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_modellast as tm  # noqa: E402
import tst_skills as ts  # noqa: E402
from src.daemon.learn import learnweb, skills  # noqa: E402

check = tw.check
FOLDER = "Open Notepad. Type the note you want to keep, then press Ctrl + S to save the note."
HOWTO = ("To take a screenshot on Windows 11, press Windows + Shift + S on your keyboard. Then select the area of the screen you want to capture. "
         "The screenshot is copied to the clipboard. Open Paint and press Ctrl + V to paste it.")


def main():
    print("\n=== A1. Instructions -> steps ===")
    st = learnweb.howto_steps(HOWTO)
    check("keys pressed, the person's part said, an app opened", st == [{"do": "press", "keys": ["win", "shift", "s"]}, {"do": "tell", "text": "Select the area of the screen you want to capture."},
                                                                      {"do": "open_app", "app": "paint"}, {"do": "press", "keys": ["ctrl", "v"]}], str(st))
    check("a definition is not a skill", learnweb.howto_steps("A screenshot is a digital image of what is shown on a screen.") == [])
    check("a step that deletes or installs refuses the whole thing", learnweb.howto_steps("Open the store. Click Install now.") == [])
    check("key combos", skills.combo_keys("Ctrl + Shift + Esc") == ["ctrl", "shift", "esc"] and skills.combo_keys("Ctrl+Alt+Delete") is None and skills.combo_keys("the moon") is None)

    print("\n=== A2. Learned, then used ===")
    rt = tm.rig()
    rt.cfg.life_dir = tempfile.mkdtemp()
    rt.cfg.skills_path = os.path.join(tempfile.mkdtemp(), "skills.json")
    rt._learn_fetch = lambda: (lambda q: FOLDER)
    from src.daemon.agenda import net
    net.online = lambda *a, **k: False             # learned in the same turn (no background job), from the fake search
    rt._skills_sync = True
    h = ts.Fake()
    rt._hands = h
    rt._skills_obj().pause = lambda s: None
    out = []
    sink = rt.response_sink
    rt.response_sink = lambda t, m: (out.append(t), sink(t, m))
    used, said = rt.say("Ash, learn how to keep a notepad note")
    check("said it can do it now, with the steps", not used and said and "I can do it now -- say “keep a notepad note”" in said[-1] and "press ctrl + s" in said[-1]
          and "tell you to type the note" in said[-1], f"{used} {said}")
    used, said = rt.say("keep a notepad note")
    check("first time: read back, a yes asked for, nothing done yet", not used and said and said[-1].endswith("Go ahead?") and h.log == [], f"{said} {h.log}")
    rt.say("yes")
    check("a yes runs it: the app, the keys, the person told their part, enter", ("app", "notepad") in h.log and ("keys", ("ctrl", "s")) in h.log
          and any("Type the note" in o for o in out), f"{h.log} {out[-5:]}")
    print("\n=== A2b. 8 Dec: how-tos from wikiHow, not definitions ===")
    WT = ("Intro text.\n== Steps ==\n===On the Stove===\n#Soak and [[Rinse Rice|rinse the rice]] before cooking. Add the rice to a bowl.[[Image:x.jpg|center]]\n#* a tip\n"
          "#Boil the water.<ref>http://x</ref> Pour 2 cups.\n===In a Cooker===\n#Use the cooker.\n")
    check("the first method's numbered steps, each its first sentence, markup gone", learnweb.steps_from_wikitext(WT) == ["Soak and rinse the rice before cooking.", "Boil the water."],
          str(learnweb.steps_from_wikitext(WT)))
    check("page names in wikiHow's style, 'make' also tried as 'create', computer things also 'on Windows'",
          learnweb.wikihow_titles("make a new folder") == ["Make a New Folder", "Create a New Folder", "Make a New Folder on Windows", "Create a New Folder on Windows"]
          and learnweb.wikihow_titles("cook rice") == ["Cook Rice"], str(learnweb.wikihow_titles("make a new folder")))
    WT2 = ("==Steps==\n===Object===\n#The goal is to checkmate the king.\n===The Pieces===\n#Rooks (the towers){endbold} They move in lines.\n"
           "===Settings===\n#Click {{MacButton|Personalize}}. It opens settings.\n")
    check("'==Steps==' without spaces, one step per section, button templates kept, the bold marker ends the headline",
          learnweb.steps_from_wikitext(WT2) == ["The goal is to checkmate the king.", "Rooks (the towers).", "Click Personalize."], str(learnweb.steps_from_wikitext(WT2)))
    asked = []

    def fetch_whole(q):
        asked.append(q)
        return "How to change your desktop background in windows (wikiHow): 1. Right-click the desktop. 2. Click Personalize." if q == "change my desktop background in windows" else "Windows is an operating system."

    class St:
        items, queue, last_saved = {}, [], {}

        def save(self):
            pass

        def clock(self):
            return 0.0
    out = learnweb.learn("change my desktop background in windows", St(), fetch_whole, lambda c: [], None)
    check("a how-to found for the whole sentence is not split at 'in' (no lesson on 'windows')", out["concepts"] == ["change my desktop background in windows"] and "windows" not in St.items,
          f"{out['concepts']} {list(St.items)}")
    check("a how-to verb is a how-to ('keep', 'play')", learnweb.procedural("keep a notepad note") and learnweb.procedural("play chess") and not learnweb.procedural("black holes"))
    rt3 = tm.rig()
    rt3.cfg.life_dir = tempfile.mkdtemp()
    rt3.cfg.skills_path = os.path.join(tempfile.mkdtemp(), "skills.json")
    rt3._learn_fetch = lambda: (lambda q: "")
    used, said = rt3.say("learn how to make a new folder")
    check("'make a new folder' is the shortcut, runnable by the words asked", not used and "make a new folder" in rt3._skills_obj().skills and "ctrl + shift + n" in said[-1], str(said))
    st3 = rt3._learn_store()
    st3.items["entropy"] = {"summary": "Entropy is a thermodynamic state variable that measures disorder in a system.", "source": "google", "at": rt3.clock()}
    used, said = rt3.say("quiz me on entropy")
    check("'quiz me on <something learned>' asks from that lesson, not the notes", not used and said and said[-1].startswith("About “entropy”"), str(said))
    print("\n=== A3. 7 Dec 21:53-21:54: shortcuts learned as definitions ===")
    from src.daemon.learn import shortcuts
    check("'the keyboard shortcut for copying' is the shortcut for copy", shortcuts.asked_for("the keyboard shortcut for copying") == "copy" and shortcuts._name("pasting") == "paste")
    check("'keyboard shortcuts' / 'a list of keyboard shortcuts' is all of them", shortcuts.wants_all("keyboard shortcuts") and shortcuts.wants_all("a list of keyboard shortcuts")
          and not shortcuts.wants_all("fix laptops"))
    rt2 = tm.rig()
    rt2.cfg.life_dir = tempfile.mkdtemp()
    rt2.cfg.skills_path = os.path.join(tempfile.mkdtemp(), "skills.json")
    rt2._learn_fetch = lambda: (lambda q: "In computing, a keyboard shortcut is a sequence or combination of keystrokes on a computer keyboard.")
    used, said = rt2.say("learn keyboard shortcuts")
    sk = rt2._skills_obj().skills
    check("every shortcut is a skill it can run, not a definition", not used and said and "28 shortcuts" in said[-1] and "say “copy”" in said[-1]
          and "copy" in sk and sk["copy"]["steps"] == [{"do": "press", "keys": ["ctrl", "c"]}] and "sequence or combination" not in said[-1], f"{used} {said}")
    rt3 = tm.rig()
    rt3.cfg.life_dir = tempfile.mkdtemp()
    rt3.cfg.skills_path = os.path.join(tempfile.mkdtemp(), "skills.json")
    rt3._learn_fetch = rt2._learn_fetch
    used, said = rt3.say("learn the keyboard shortcut for copying")
    check("'the shortcut for copying': Ctrl+C, as a skill named copy", said and "press Control plus C" in said[-1] and "copy" in rt3._skills_obj().skills
          and "copying" not in rt3._learn_store().items, f"{said} {list(rt3._learn_store().items)}")
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
