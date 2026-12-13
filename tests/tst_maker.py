"""tst_maker.py -- C3/C4: building where some parts do not arrive. A profile (what can't be had, a budget) is kept from plain sentences and checked against what the person says they want to buy; the parts on hand
are kept and "what can I build with what I have" (an unseen wording, by meaning) matches builds to them, naming what is one part short. Real sentence encoder, real runtime, no model. Ordinary talk with the
same words ("I have a headache", "what can I cook with these vegetables") is left alone. Run:  PYTHONIOENCODING=utf-8 python tests/tst_maker.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_MEMORY_DIR", tempfile.mkdtemp())
import featurerig  # noqa: E402
import tst_wondering as tw  # noqa: E402
from src.daemon.learn import maker  # noqa: E402

check = tw.check


def main():
    print("\n=== M1. The parsing ===")
    check("can't-get", maker.parse_cant_get("I can't get imported electronics here") == "imported electronics" and maker.parse_cant_get("Arduino boards don't arrive here") == "Arduino boards")
    check("parts", maker.parse_have("I have a servo, a battery and an old phone lying around") == ["servo", "battery", "old phone"])
    check("budget and buy", maker.parse_budget("my budget is 50 dollars") == 50 and maker.parse_buy("should I buy an ESP32 from Amazon for 30")["where"] == "Amazon")
    check("ordinary sentences are not any of them", maker.parse_have("I have a headache") is None and maker.parse_cant_get("I can't get over how good that was") is None)
    rt, took, f = featurerig.rig()
    rt.cfg.corpus_path = os.path.join(tempfile.mkdtemp(), "corpus.jsonl")
    print("\n=== M2. Through the real runtime ===")
    used, out = rt.say("what can I build with the parts I have")
    check("no parts yet: asks for them", not used and "don't know what parts" in out[-1], out[-1])
    used, out = rt.say("I can't get imported electronics here")
    check("the profile is kept", not used and out[-1].startswith("Noted") and rt.maker.d["cant"] == ["imported electronics"], out[-1])
    used, out = rt.say("my budget is 20")
    check("a budget is kept", rt.maker.d["budget"] == 20, out[-1])
    used, out = rt.say("I have a servo, an Arduino nano and a 18650 battery lying around")
    check("parts are kept", not used and "3 in all" in out[-1], out[-1])
    used, out = rt.say("should I buy an ESP32 from Amazon")
    check("a purchase against the profile is warned about, no model", not used and "ships from abroad" in out[-1], out[-1])
    used, out = rt.say("should I buy a resistor pack for 50")
    check("over the budget is said", not used and "over the 20" in out[-1], out[-1])
    for said in ["given my parts, what should I make", "is there a project I could do with these components"]:
        took.clear()
        used, out = rt.say(said)
        check(f"{said!r} (unseen) -> builds from the parts, no model", not used and "desk pointer" in out[-1] and "_maker_request" in took, f"{took} {out[-1][:110]}")
    print("\n=== M3. Ordinary talk ===")
    for said in ["I have a headache today", "what can I cook with these vegetables", "I can't get over how funny that was"]:
        n = (len(rt.maker.d["have"]), len(rt.maker.d["cant"]))
        took.clear()
        rt.say(said)
        check(f"{said!r} is not kept or answered by the maker handler", (len(rt.maker.d["have"]), len(rt.maker.d["cant"])) == n and "_maker_request" not in took, str(took))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
