"""tst_learned.py -- L0: the Learned pane. "Show me everything you've learned" gives a numbered list (lesson, source, age); while it is on screen "forget number 2", "drop the third one" and
"change number 1 to ..." act on it, "undo" brings a forgotten one back. The list is reached by MEANING (an unseen wording), through the real runtime with the real sentence encoder. A number that is
not on the list is said so; nothing is forgotten without a list on screen. Run:  PYTHONIOENCODING=utf-8 python tests/tst_learned.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_MEMORY_DIR", tempfile.mkdtemp())
import featurerig  # noqa: E402
import tst_wondering as tw  # noqa: E402
from src.daemon.learn import learned  # noqa: E402

check = tw.check


def main():
    rt, took, f = featurerig.rig()
    st = rt._learn_store()
    now = rt.clock()
    st.items["tcp handshake"] = {"summary": "Three messages open a TCP connection.", "source": "wikipedia", "at": now - 3 * 86400}
    st.items["binary search"] = {"summary": "Halve the sorted range each step.", "source": "your folder kb", "at": now - 3600}
    print("\n=== L1. Nothing on screen: a bare 'forget number 2' is not acted on ===")
    before = dict(st.items)
    rt.say("forget number 2")
    check("no list shown: nothing is forgotten", st.items == before, str(list(st.items)))
    print("\n=== L2. The list is reached by meaning ===")
    for said in ["could you print out every lesson you hold, numbered", "read out the lessons you are holding, one by one"]:
        took.clear()
        used, out = rt.say(said)
        r = out[-1] if out else ""
        check(f"{said!r} -> the numbered list, no model", not used and "1." in r and "wikipedia" in r, f"{took} {r[:80]!r}")
    print("\n=== L3. Forget and change by number ===")
    used, out = rt.say("show me everything you've learned")
    rs = learned.rows(st, rt._skills_obj(), rt.clock())
    first = rs[0]["name"]
    check("newest first", first == "binary search", str([r["name"] for r in rs[:3]]))
    used, out = rt.say("forget number 1")
    check(f"'forget number 1' forgets {first!r}, no model", not used and first not in st.items and "Forgot" in out[-1], out[-1][:90])
    used, out = rt.say("undo")
    check("undo brings it back", first in st.items, out[-1][:80] if out else "")
    rt.say("show me everything you've learned")
    used, out = rt.say("change the second one to Two hosts agree on sequence numbers first")
    names = [r["name"] for r in learned.rows(st, rt._skills_obj(), rt.clock())]
    check("an edit changes the summary and marks you as the source", any(v.get("source") == "you" and v["summary"].startswith("Two hosts") for v in st.items.values()), out[-1][:90])
    used, out = rt.say("forget number 99")
    check("a number that is not on the list is said so", "no such number" in out[-1], out[-1][:90])
    print("\n=== L4. The pure parts ===")
    rs = [{"n": 1, "kind": "lesson", "name": "a", "source": "", "age": ""}, {"n": 2, "kind": "lesson", "name": "b", "source": "", "age": ""}]
    check("'drop the last one' picks the last", learned.pick("drop the last one", rs)[1][0]["name"] == "b")
    check("an ordinary sentence is not a pick", learned.pick("I forgot the second one at home", rs)[0] is None)
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
