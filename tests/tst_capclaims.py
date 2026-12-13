"""tst_capclaims.py -- every command ASH tells the person to say (the quoted examples in capabilities.py, "Yes -- say “close that” ...") is taken by a rule, never handed
to the language model -- whether the feature is on or not (then the rule says it isn't set up). A claim in ASH's self-description that no rule backs is a lie about itself
(226 in ideas-2026-12-06-more.md). Uses the real sentence encoder, since some commands are found by meaning.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_capclaims.py"""
import os
import re
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
from src.daemon.selfaware.capabilities import CAPS  # noqa: E402

check = tw.check
# Quoted bits that are syntax, not a command on their own ("A, then B"; "only if it mentions X").
NOT_COMMANDS = {"then", "only if it mentions X", "remember"}


def examples():
    out = []
    for c in CAPS:
        for q in re.findall(r"“([^”]{3,80})”", c.says):
            q = q.strip(" ?.!")
            if "<" in q or "..." in q or "…" in q or q in NOT_COMMANDS:
                continue
            out.append((c.name, q))
    return out


def main():
    import tst_realclassifier as trc
    ex = examples()
    check("there are examples to check", len(ex) >= 20, str(len(ex)))
    for name, q in ex:
        rt, took = trc.rig_with_encoder()
        used, said = rt.say(q, source="console")
        check(f"[{name}] {q!r} is taken by a rule", not used, f"{list(took)[:2]} {(said or [''])[-1][:80]}")
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
