"""tst_recsys.py -- JARVIS 1-5: one recommender. Candidates from taste, lessons, the quiz, the break budget and the maker profile each carry a reason; the score is taste fit + context + novelty - recently offered;
two are offered, never ten; "why" is answered honestly; "less like this" lowers the kind and writes the dislike into taste. A yes opens through the (fake) desktop executor. Reached by meaning with the real
encoder; ordinary sentences are not taken. Run:  PYTHONIOENCODING=utf-8 python tests/tst_recsys.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_MEMORY_DIR", tempfile.mkdtemp())
import featurerig  # noqa: E402
import tst_wondering as tw  # noqa: E402
from src.daemon.agenda import recsys  # noqa: E402
from src.daemon.learn.maker import Maker  # noqa: E402

check = tw.check


class FakeTaste:
    user_key = "me"

    def __init__(self, rows):
        self.rows = rows
        self.observed = []

    def items(self, key, polarity=0, kind="", limit=8, min_abs=None):
        return [r for r in self.rows if (not kind or r["kind"] == kind) and (not polarity or (r["score"] > 0) == (polarity > 0))][:limit]

    def observe(self, text, *a, **kw):
        self.observed.append(text)
        return []

    def __getattr__(self, name):               # everything else the runtime asks of a taste: nothing known
        return lambda *a, **k: None if name in ("answer", "wants", "find") else ""


def main():
    print("\n=== C1. The scorer ===")
    t = [1000.0]
    taste = FakeTaste([{"item": "Daft Punk", "kind": "music", "score": 0.9}, {"item": "lofi beats", "kind": "music", "score": 0.6}, {"item": "metal", "kind": "music", "score": -0.8}])
    r = recsys.Recommender(clock=lambda: t[0])
    ctx = recsys.Ctx(hour=23, activity="coding", sitting_min=20)
    got = r.pick(recsys.music_source(taste, ctx), ctx)
    check("coding at night: the calm one outranks the stronger like, each with a reason", got[0].title == "lofi beats" and "you liked lofi beats" in got[0].reason, str([(c.title, c.score, c.reason) for c in got]))
    check("two are offered, never ten", len(r.pick([recsys.Candidate("music", f"s{i}", "x", fit=0.5) for i in range(10)], ctx, n=10)) == 2)
    got = r.pick(recsys.music_source(taste, ctx), ctx)
    check("recently offered is not offered again at once", all(c.title != "lofi beats" for c in got), str([c.title for c in got]))
    t[0] += 7 * 3600
    got = r.pick(recsys.music_source(taste, ctx), ctx)
    check("...but is after a while", any(c.title == "lofi beats" for c in got))
    check("why is honest about how little it has seen", "I have only seen 2 things" in r.why(), r.why())
    c = r.less()
    check("'less like this' turns that one down and lowers its kind", c is not None and r.less_kind["music"] > 0 and r.score(c, ctx) < 0, str(r.score(c, ctx)))
    mk = Maker()
    mk.have(["servo", "arduino", "battery"])
    mk.cant_get("imported electronics")
    b = recsys.builds_source(mk)
    check("builds: only ones whose parts are on hand, with the constraint in the reason", b and all("every part" in x.reason for x in b), str([(x.title, x.reason) for x in b]))
    check("a break only after a long sit", not recsys.break_source(recsys.Ctx(sitting_min=30)) and "75 minutes" in recsys.break_source(recsys.Ctx(sitting_min=75))[0].reason)

    print("\n=== C2. Through the real runtime ===")
    rt, took, f = featurerig.rig()
    opened = []
    rt.desktop.ex.open = lambda u: (opened.append(u), True)[1]
    from src.daemon import jarvis
    ft = FakeTaste([{"item": "lofi beats", "kind": "music", "score": 0.7}, {"item": "Daft Punk", "kind": "music", "score": 0.9}])
    rt.taste = ft
    used, out = rt.say("suggest some music for me")
    check("a music suggestion by meaning, no model, with the reason and an offer to play", not used and "because you liked" in out[-1] and "Say yes" in out[-1], f"{took} {out[-1]}")
    used, out = rt.say("yes")
    check("a yes plays through the executor (spotify search), nothing real", opened and opened[-1].startswith("spotify:search:"), f"{opened} {out[-1]}")
    used, out = rt.say("why did you suggest that")
    check("'why' explains", not used and "because" in out[-1] and "only seen 2" in out[-1], out[-1])
    used, out = rt.say("less like this")
    check("'less like this' is taken, and the dislike goes into taste", not used and "less music" in out[-1] and any("don't like" in o for o in ft.observed), f"{out[-1]} {ft.observed}")
    st = rt._learn_store()
    st.items.clear()
    st.items["tcp handshake"] = {"summary": "Three messages open a TCP connection.", "source": "x", "at": 9.0, "quiz": {"right": 0, "wrong": 3}}
    used, out = rt.say("what should I study next")
    check("what to learn next: the lesson missed in the quiz, with why", not used and "tcp handshake" in out[-1] and "missed it in the quiz 3" in out[-1], out[-1])
    for said in ["the music at the party was too loud", "she suggested we go to the beach", "I will study tomorrow", "why did the bus come late"]:
        took.clear()
        used, out = rt.say(said)
        check(f"{said!r} is not a recommendation request", not any(w in " ".join(out) for w in ("Two ideas", "I'd suggest", "because you")), " ".join(out)[-100:])
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
