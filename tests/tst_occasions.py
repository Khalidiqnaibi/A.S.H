"""
tst_occasions.py -- JARVIS 19: people and occasions. "Omar's birthday is March 3" is kept; "whose birthday is coming up" lists the next ones; "what should I get Omar for his birthday" says what Omar is known to like and how many days
are left -- and does not invent a product. Reached by meaning (real encoder).

Run:  PYTHONIOENCODING=utf-8 python tests/tst_occasions.py
"""

import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
from src.daemon.agenda import occasions as oc  # noqa: E402

check = tw.check


def o1_unit():
    print(chr(10) + "=== O1. The pieces ===")
    check("a birthday is read from what was said", oc.parse_birthday("Omar's birthday is March 3") == ("Omar", (3, 3)) and oc.parse_birthday("my sister's birthday is on 12 December") == ("sister", (12, 12))
          and oc.parse_birthday("Remember Sara's birthday is 5th of May") == ("Sara", (5, 5)))
    check("the user's own birthday is the older rule's, not this one", oc.parse_birthday("my birthday is March 3") is None)
    check("the person a gift question is about", oc.person_in("what should I get Omar for his birthday") == "Omar" and oc.person_in("gift idea for my sister") == "sister" and oc.person_in("what would Omar like as a present") == "Omar")
    now = time.mktime((2026, 12, 2, 12, 0, 0, 0, 0, -1))
    o = oc.Occasions(os.path.join(tempfile.mkdtemp(), "o.json"), clock=lambda: now)
    o.add("Omar", 12, 5)
    o.add("Sara", 3, 3)
    o.add("Lina", 12, 1)
    up = o.upcoming(now, 30)
    check("the next ones, soonest first; a birthday that just passed is next year, not soon", [(n, d) for n, d, _ in up] == [("Omar", 3)], str(up))
    check("it survives a restart, found by first name too", oc.Occasions(o.path).for_person("omar")["day"] == 5 and oc.Occasions(o.path).for_person("Omar Khalil")["name"] == "Omar")
    check("said plainly", oc.say_upcoming(up) == "Coming up: Omar's birthday in 3 days." and oc.say_upcoming([]).startswith("No birthdays in the next month"))
    check("a gift line names what is known and no product", "known to like jazz, chess" in oc.gift_line("Omar", ["jazz", "chess"], 3) and "won't name a product" in oc.gift_line("Omar", ["jazz"], None) and "I don't know what Sara likes yet" in oc.gift_line("Sara", [], None))


def o2_runtime():
    print(chr(10) + "=== O2. In the runtime, by meaning ===")
    import tst_realclassifier as trc
    rt, took = trc.rig_with_encoder()
    rt.cfg.life_dir = tempfile.mkdtemp()
    rt._occasions_obj = None
    rt.clock = lambda: time.mktime((2026, 12, 2, 12, 0, 0, 0, 0, -1))
    used, out = rt.say("Omar's birthday is December 5")
    check("said to ASH, a birthday is kept and read back", out and out[-1] == "Got it -- Omar's birthday is December 5.", str(out[-1:]))
    for said in ["whose birthday is coming up", "any birthdays soon", "who has a birthday this week"]:
        took.clear()
        used, out = rt.say(said)
        check(f"{said!r} lists it, no model", not used and out and "Omar's birthday in 3 days" in out[-1], f"model={used} took={took} {out[-1:]}")
    if getattr(rt, "taste", None) is not None:
        rt.taste.observe("Omar likes jazz and chess")
    for said in ["what should I get Omar for his birthday", "what would Omar like as a present"]:
        took.clear()
        used, out = rt.say(said)
        check(f"{said!r} says what Omar is known to like and the days left, no model", not used and out and "Omar" in out[-1] and ("jazz" in out[-1].lower() or "don't know what Omar likes" in out[-1]) and "in 3 days" in out[-1], f"model={used} took={took} {out[-1:]}")
    for said in ["happy birthday to you", "what should I buy my mother"]:
        used, out = rt.say(said)
        check(f"{said!r} is not a gift answer", not any("known to like" in o or "don't know what" in o for o in out[-1:]), str(out[-1:]))


if __name__ == "__main__":
    o1_unit()
    o2_runtime()
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
