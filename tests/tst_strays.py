"""tst_strays.py -- answers nobody asked for, each with the real line of 1 Dec that showed it. (1) a how-question about ASH is not answered "Yes."; a can-you question still is. (2) "Why?" after a
"yes" never says the user asked for "Yes.". (3) a command ("Okay, privacy mode for 10 minutes") is not a question about ASH's rules, while "would that break one of your rules" still is. (4) a bare
statement ("Good luck.") never reaches the knowing gate. Real sentence encoder, real runtime. Run:  PYTHONIOENCODING=utf-8 python tests/tst_strays.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_MEMORY_DIR", tempfile.mkdtemp())
import featurerig  # noqa: E402
import tst_wondering as tw  # noqa: E402
from src.daemon.selfaware import capabilities, explain  # noqa: E402

check = tw.check


def main():
    print("\n=== Y1. The leading Yes. follows the form of the question ===")
    says = "Yes. Say “from Google, learn how to ...”"
    check("a how-question gets the content", capabilities.opening("how to teach you a new concept", says) == "Say “from Google, learn how to ...”")
    check("a can-you question keeps its yes", capabilities.opening("can you learn new things", says) == says)
    rt, took, f = featurerig.rig()
    rt.cfg.corpus_path = os.path.join(tempfile.mkdtemp(), "corpus.jsonl")
    used, out = rt.say("how can I teach you a new concept")
    check("through the runtime: no leading Yes. for a how-question", not out or not out[-1].startswith("Yes"), str(out[-1:]))
    used, out = rt.say("can you chain commands together")
    check("through the runtime: a can-you question still says Yes", out and out[-1].startswith("Yes"), str(out[-1:]))
    print("\n=== Y2. 'Why?' never explains the user's own answer ===")
    for q in ["Yes.", "yeah", "OK", "No."]:
        r = explain.explain({"kind": "asked", "query": q}) if hasattr(explain, "explain") else ""
        check(f"after {q!r} the why is about my act, not 'You asked me to: {q}'", f"You asked me to: \"{q}\"" not in str(r) and "went by it" in str(r), str(r))
    r = explain.explain({"kind": "asked", "query": "what time is it"})
    check("an ordinary asked-why is unchanged", "what time is it" in str(r), str(r))
    print("\n=== Y3. A command is not a rules question ===")
    for said in ["Okay, privacy mode for 10 minutes.", "turn on privacy mode for ten minutes", "send my reply to Omar", "open the file I touched yesterday"]:
        took.clear()
        rt.say(said)
        check(f"{said!r} is not taken by the rules handler", "_constraints_request" not in took, str(took))
    for said in ["would that break any of your rules", "what are your rules"]:
        took.clear()
        used, out = rt.say(said)
        check(f"{said!r} still reaches the rules", "_constraints_request" in took, f"{took} {out[-1:]}")
    print("\n=== Y4. A bare statement never reaches the knowing gate ===")
    for said in ["Good luck.", "Not in class, so."]:
        rt.ash.calls.clear() if hasattr(rt.ash, "calls") else None
        calls = []
        gate = getattr(rt, "_knowing_gate", None)
        used, out = rt.say(said)
        check(f"{said!r} looks nothing up", not any("Looking that up" in o or "learn" in o.lower() for o in out), str(out[-2:]))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
