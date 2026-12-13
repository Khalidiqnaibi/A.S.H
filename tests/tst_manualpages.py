"""tst_manualpages.py -- the manual cannot fall behind the code (ideas-2026-12-01 items 5-8, 20). (1) every handler of ambient._rules has a generated page with the fixed sections; (2) the first example of
every page that is reached by meaning goes through the REAL router (the sentence encoder) to the label its page names; (3) 'which command is for X', 'how do I set a reminder' (the one example), 'list your
features', 'show section learning', 'export what you know' (a Markdown file), 'no tips' and the once-a-day tip from a feature never used. Real sentence encoder, no model. Run:
PYTHONIOENCODING=utf-8 python tests/tst_manualpages.py"""
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_MEMORY_DIR", tempfile.mkdtemp())
import featurerig  # noqa: E402
import tst_wondering as tw  # noqa: E402
from src.daemon.selfaware import manualpages as mp  # noqa: E402

check = tw.check


def main():
    print("\n=== G1. Every handler has a page ===")
    ps = mp.pages()
    hs = mp._handlers()
    check("a page for every handler in _rules", all(h in ps for h in hs), ", ".join(h for h in hs if h not in ps))
    check("every page has a name, a section and limits", all(p.name and p.section and p.limits for p in ps.values()))
    check("a page for each meaning-reached handler has examples", all(p.examples for p in ps.values() if p.label), ", ".join(p.handler for p in ps.values() if p.label and not p.examples))
    page = ps["_reminder_request"]
    txt = mp.render(page)
    check("the page has the man sections", all(k in txt for k in ("NAME", "SYNOPSIS", "EXAMPLES", "LIMITS", "SEE ALSO", "STATE")), txt)
    rt, took, f = featurerig.rig()
    rt.cfg.corpus_path = os.path.join(tempfile.mkdtemp(), "corpus.jsonl")
    print("\n=== G2. Each page's first example reaches its handler through the real router ===")
    bad = []
    for h, p in ps.items():
        if not p.label or not p.synopsis:
            continue
        r = rt._meaning_route(p.synopsis)
        if r is None or r.label != p.label:
            bad.append(f"{h}: {p.synopsis!r} -> {getattr(r, 'label', None)}")
    check("examples reach their label", not bad, "; ".join(bad[:6]))
    print("\n=== G3. apropos, how-do-I, the index, a section ===")
    for said, want in [("which command is for setting an alarm", "reminder"), ("how do I set a reminder", "Say:"), ("is there a command to find my files", "file")]:
        took.clear()
        used, out = rt.say(said)
        check(f"{said!r} -> {want!r} from the manual, no model", not used and want in out[-1] and "_manualdesk_request" in took, f"{took} {out[-1][:160]}")
    used, out = rt.say("how do I set a reminder")
    check("how-do-I gives the one example, limits and see-also, not a paragraph", "remind me" in out[-1].lower() and "Limits:" in out[-1] and "See also:" in out[-1] and len(out[-1]) < 400, out[-1])
    for said, want in [("list your features", "learning ("), ("show section learning", "Section learning")]:
        used, out = rt.say(said)
        check(f"{said!r} -> {want!r}", not used and want in out[-1], out[-1][:160])
    for said in ["how do I teach my dog to sit", "how do I get to the airport from here", "what can you do"]:
        took.clear()
        rt.say(said)
        check(f"{said!r} is not the manual desk's", "_manualdesk_request" not in took, str(took))
    print("\n=== G4. Export ===")
    rt.cfg.life_dir = tempfile.mkdtemp()
    used, out = rt.say("export what you know")
    path = os.path.join(rt.cfg.life_dir, "ash-knowledge.md")
    body = open(path, encoding="utf8").read() if os.path.exists(path) else ""
    check("one Markdown file with the pages and what was taught", "## learning" in body and "### reminder" in body and "What you taught me" in body and "ash-knowledge.md" in out[-1], out[-1])
    print("\n=== G5. The daily tip ===")
    sent = []
    orig_sink = rt.response_sink
    rt.response_sink = lambda text, meta=None: sent.append(text)
    rt._is_free_moment = lambda now: True
    rt._tip_context_words = lambda: ["notes", "remind", "music", "browser", "screen", "files", "video", "learn"]      # a tip has to fit what is in front of them now
    rt._tip_at = 0.0
    rt.started_at = time.time() - 3600.0      # a settled session: up an hour, a few exchanges (a tip never takes the first free moment)
    rt.stats["responded"] = max(rt.stats.get("responded", 0), 10)
    rt._tip_step(time.time())
    check("a tip about a feature never used, with the way to stop it", sent and sent[0].startswith("Did you know?") and "no tips" in sent[0], str(sent))
    saved_at, n_sent = rt._tip_at, len(sent)
    rt._tip_at = 0.0
    rt._learn_pending = (["an ARM chip"], time.time())
    rt._tip_step(time.time() + 5)
    check("no tip while ASH's own question ('is that right? keep them?') is waiting (2 Dec 13:33)", len(sent) == n_sent, str(sent))
    rt._learn_pending = None
    rt._last_user_at = time.time() + 5
    rt._tip_step(time.time() + 10)
    check("no tip while the person is mid-conversation", len(sent) == n_sent, str(sent))
    rt._last_user_at = 0.0
    rt._tip_at = saved_at
    rt._tip_step(time.time() + 60)
    check("only one a day", len(sent) == 1, str(sent))
    rt.response_sink = orig_sink
    used, out = rt.say("no tips")
    rt._tip_at = 0.0
    rt._tip_step(time.time() + 90000)
    check("'no tips' turns them off", "no more tips" in out[-1] and len(sent) == 1, f"{out[-1]} {sent}")
    # 4 Dec 19:16: "control: click, scroll..." while drawing a database diagram. A tip has to fit what is in front of them; nothing fits, no tip.
    import time as _t
    rt2 = __import__("tst_modellast").rig()
    got = []
    rt2.response_sink = lambda text, meta=None: got.append(text)
    rt2._is_free_moment = lambda now: True
    rt2.started_at = _t.time() - 3600.0
    rt2.stats["responded"] = 10
    rt2._tip_at = 0.0
    rt2._tip_context_words = lambda: ["zzqx", "wvvk"]
    rt2._tip_step(_t.time())
    check("nothing fits what they are doing: no tip", got == [], str(got))
    rt2._tip_at = 0.0
    rt2._tip_context_words = lambda: ["diagram", "screen", "read", "look"]
    rt2._tip_step(_t.time())
    check("drawing a diagram: the tip is one that fits it", got and any(w in got[0].lower() for w in ("screen", "read", "look")), str(got))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
