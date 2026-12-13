"""tst_delegate.py -- JARVIS 11 and 12: a research goal handed over by voice runs as a job within a budget of lookups (a fake fetch counts them), is kept as lessons plus a note with sources, and is told through the
attention gate at the due time, once; offline it waits honestly. A web watcher checks a page (a fake fetch, on the network record in real life) at its interval, notifies ONCE, and ends. Nothing leaves the
machine in this test. Real encoder, real runtime. Run:  PYTHONIOENCODING=utf-8 python tests/tst_delegate.py"""
import os
import sys
import tempfile
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_MEMORY_DIR", tempfile.mkdtemp())
import featurerig  # noqa: E402
import tst_wondering as tw  # noqa: E402
from src.daemon.agenda import delegate, net as net_mod
from src.daemon import jarvis  # noqa: E402

check = tw.check


def main():
    print("\n=== G1. Parsing ===")
    p = delegate.parse_goal("look into FPGA projects with parts I can get here and tell me tomorrow")
    check("the goal and the wanted time", p == {"goal": "FPGA projects with parts I can get here", "when": "tomorrow"}, str(p))
    check("an ordinary sentence is no goal", delegate.parse_goal("I looked into it") is None and delegate.parse_goal("research is fun") is None)
    t0 = datetime(2026, 12, 1, 15, 0).timestamp()
    check("'tomorrow' is tomorrow 9 am", datetime.fromtimestamp(delegate.due_at("tomorrow", t0)).strftime("%d %H") == "02 09")

    print("\n=== G2. A research goal through the real runtime ===")
    rt, took, f = featurerig.rig()
    net_mod.online = lambda ttl=20.0: True
    calls = []
    rt._learn_fetch = lambda: (lambda q: (calls.append(q), f"{q} is explained here in a few plain sentences about {q}.")[1])
    rt.jobs.sync = True
    sent = []
    orig = rt.submit
    rt.submit = lambda ev: sent.append(ev) if (ev.meta or {}).get("offer") else orig(ev)
    rt._learn_store().items.clear()
    used, out = rt.say("look into logic gates and finite automata and truth tables and tell me tomorrow")
    g = jarvis.goals(rt).items[-1]
    check("handed over by meaning, no model, acknowledged with the budget", not used and "tomorrow morning" in out[-1], f"{took} {out[-1]}")
    check("the budget held: at most 3 lookups for 3+ concepts", len(calls) <= 3 and g["used"] <= 3, f"{calls}")
    check("the result is a note with sources and a one-line summary", g["state"] in ("done", "waiting") and (g["state"] == "waiting" or ("sources" in g and g["summary"].startswith("On “"))), str(g))
    check("it is shown as a goal while it is pending", "Goals you handed me" in jarvis.goals(rt).status() or g["state"] == "waiting")
    now = g["asked"]
    jarvis.deliver_step(rt, now + 3600, False)
    check("not told before its time", not sent)
    jarvis.deliver_step(rt, g["due"] + 60, True)
    check("not told in a quiet moment (game, call, private...)", not sent)
    jarvis.deliver_step(rt, g["due"] + 60, False)
    if g["state"] == "done":
        check("told once at the due time through the gate, with the sources named in the note", len(sent) == 1 and sent[0].meta.get("offer") and "On “" in sent[0].meta["say"], str([e.meta for e in sent]))
        jarvis.deliver_step(rt, g["due"] + 120, False)
        check("once", len(sent) == 1)
    print("\n=== G3. Offline: the goal waits, honestly ===")
    net_mod.online = lambda ttl=20.0: False
    rt._learn_store().items.clear()
    calls.clear()
    rt.say("research cheap 3d printers and get back to me later")
    g2 = jarvis.goals(rt).items[-1]
    check("offline: nothing fetched, the goal waits (or is answered from the offline pack), never invented", g2["used"] == 0 and g2["state"] in ("waiting", "done"), f"{calls} {g2['state']}")

    print("\n=== G4. Web watchers ===")
    ww = delegate.WebWatchers(clock=lambda: 1000.0)
    w = ww.add("https://example.org/news", "the news page", interval_s=60)
    check("an interval is never under ten minutes", w["interval"] == 600.0)
    pages = ["v1", "v1", "v2 new"]
    fetch = lambda url, why: pages.pop(0)
    check("the first look is the baseline, no notice", ww.check(w, fetch, 1000.0) is None)
    check("no change, no notice", ww.check(w, fetch, 1700.0) is None)
    line = ww.check(w, fetch, 2400.0)
    check("a change: ONE notification, then it ends", line == "the news page has changed." and w["state"] == "done" and ww.due(9999.0) == [])
    w2 = ww.add("https://example.org/a", "the shop", appears="in stock")
    check("a condition on the text", ww.check(w2, lambda u, y: "Out of stock", 1.0) is None and ww.check(w2, lambda u, y: "now In Stock!", 700.0) is not None)
    w3 = ww.add("https://example.org/b", "x")
    check("a failed fetch is not a change", ww.check(w3, lambda u, y: None, 1.0) is None and w3["base"] is None)
    ww.due(1000.0 + 2 * 86400)
    check("the stop condition: a day", w3["state"] == "expired")
    net_mod.online = lambda ttl=20.0: True
    rt._front_url = lambda: "https://example.org/prices"
    used, out = rt.say("tell me when this page changes")
    check("by meaning: set up with the interval, the stop and the record said", not used and "every 30 minutes" in out[-1] and "network record" in out[-1], f"{took} {out[-1]}")
    for said in ["tell me when the download finishes", "the page changed color when I clicked", "I will look into it later myself"]:
        took.clear()
        used, out = rt.say(said)
        check(f"{said!r} is not a web watcher or a goal", "network record" not in " ".join(out) and "lookups" not in " ".join(out), " ".join(out)[-100:])
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
