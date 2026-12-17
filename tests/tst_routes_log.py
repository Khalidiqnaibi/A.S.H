"""
tests/tst_routes_log.py -- the decision log, the teach loop and the six routes that used to hide in _resolve_step (src/daemon/runtime/routes.py, routes_report.py).

  L1  the six handlers are routes, in their old order, with their old guards, and _resolve_step no longer calls them
  L2  the order handlers are offered a line is unchanged; guests, loose lines and non-user sources skip them as before
  L3  handler_names() lists features (the six, _wonder_hear, _guest_action, _control_request), not wrappers
  L4  every seeded route is a route, every route is a method of the runtime
  L5  the log: what was scored, picked, declined and taken, for every classified line and only those
  L6  the teach loop (a real Chooser): a rule's catch is kept; a wrong pick is kept as an ordinary line; guests and loose lines teach nothing
  L7  the report: precision and recall at each threshold, from a log made by hand

The encoder is a bag of words, so this checks the mechanics, not how good the real encoder's scores are: that is what routes.jsonl and routes_report.py are for.

Run:  PYTHONIOENCODING=utf-8 python tests/tst_routes_log.py
"""
import hashlib
import inspect
import json
import os
import re
import sys
import tempfile
import types

import numpy as np

os.environ.setdefault("ASH_NO_VEC_CACHE", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.daemon.ambient import AmbientRuntime  # noqa: E402
from src.daemon.nlu.chooser import Chooser, NONE  # noqa: E402
from src.daemon.runtime import routes, routes_report  # noqa: E402

failures = []


def check(name, ok, detail=""):
    print(("  PASS  " if ok else "  FAIL  ") + name + ("" if ok else f"  {detail}"))
    if not ok:
        failures.append(name)


def bag_of_words(texts):
    vectors = np.zeros((len(texts), 512), dtype=np.float32)
    for row, text in enumerate(texts):
        for word in re.findall(r"[a-z']+", str(text).lower()):
            vectors[row, int(hashlib.md5(word.encode()).hexdigest(), 16) % 512] += 1.0
    return vectors


def line(text, source="console", **meta):
    return types.SimpleNamespace(text=text, source=source, meta=dict(meta))


def runtime(takes=(), scores_for=None, real_chooser=False, log_path=None):
    """A runtime with every handler faked: `takes` accept the line, and the order they were offered it is kept."""
    rt = AmbientRuntime.__new__(AmbientRuntime)
    offered = []
    for name in {r.name for r in routes.ROUTES}:
        setattr(rt, name, lambda ev, now, _n=name: offered.append(_n) or _n in takes)
    rt.context = rt.play = None
    rt.cfg = types.SimpleNamespace(corrections=False, route_classify=True, route_accept=0.6, route_band=0.05, chooser_embed=object(), route_log_path=log_path)
    taught = []
    if real_chooser:
        made = {}

        def factory(name, seeds, accept=0.6, margin=0.05):
            if name not in made:
                made[name] = Chooser(name, bag_of_words, seeds, path=None, accept=accept, margin=margin)
            return made[name]
        rt.chooser = factory
    else:
        def fake(name, seeds, accept=0.6, margin=0.05):
            return types.SimpleNamespace(classify=lambda t: types.SimpleNamespace(scores=scores_for(t) if scores_for else {}), learn=lambda t, label: taught.append((t, label)) or True)
        rt.chooser = fake
    rt._user_source = lambda ev: str(ev.source).lower() in ("console", "microphone", "mic")
    rt._meant_for_ash = lambda ev: True
    rt._run_route_pipe = lambda ev, now, parts: True
    return rt, offered, taught


def test_the_six_are_routes():
    print("\n=== L1. The six handlers are routes ===")
    names = [r.name for r in routes.ROUTES]
    six = ["_ustate_heard", "_which_part_request", "_remember_about_request", "_how_sure_request", "_where_was_i_request", "_brain_scan_request"]
    i = names.index("_ustate_heard")
    check("they are routes, in their old order, right after kids mode and before the line is rewritten", names[i - 1] == "_kids_request" and names[i:i + 6] == six and names[i + 6] == "_resolve_step",
          str(names[:12]))
    guards = {r.name: r.guards for r in routes.ROUTES}
    check("with the guards the inline block had: not a guest, not read loosely, from a person",
          all(guards[n] == (routes.NOT_GUEST, routes.NOT_LOOSE, routes.USER_SOURCE) for n in six), str({n: [g.__name__ for g in guards[n]] for n in six}))
    check("they sit inside the pinned head: classification can never reorder them", all(names.index(n) < routes._HEAD for n in six))
    source = inspect.getsource(AmbientRuntime._resolve_step)
    check("_resolve_step no longer calls them", not any(n in source for n in six), source[:200])
    check("...and still rewrites the line against working memory", "resolve(" in source and "newest_only" in source)


def test_order_is_unchanged():
    print("\n=== L2. The order of offers ===")
    rt, offered, _ = runtime()
    rt.cfg.route_classify = False
    routes.dispatch(rt, line("something nobody takes"), 1.0)
    expected = [r.name for r in routes.ROUTES if all(g(rt, line("x"), False, False) for g in r.guards)]
    check("a person's line is offered to every route whose guards hold, in registry order", offered == expected, f"{len(offered)} vs {len(expected)}")
    check("...the six first (after kids mode)", offered[1:7] == ["_ustate_heard", "_which_part_request", "_remember_about_request", "_how_sure_request", "_where_was_i_request", "_brain_scan_request"])
    for label, ev in (("a guest", line("x", guest=True)), ("a line read loosely", line("x", read_as="meaning")), ("a sensor", line("x", source="screen"))):
        rt, offered, _ = runtime()
        rt.cfg.route_classify = False
        routes.dispatch(rt, ev, 1.0)
        check(f"{label}: the six are skipped", "_ustate_heard" not in offered and "_brain_scan_request" not in offered, str(offered[:5]))
    rt, offered, _ = runtime(takes={"_how_sure_request"})
    rt.cfg.route_classify = False
    took = routes.dispatch(rt, line("how sure are you"), 1.0)
    check("the first to take it ends the offers, as the chain did", took is True and offered[-1] == "_how_sure_request" and "_where_was_i_request" not in offered, str(offered))


def test_handler_names():
    print("\n=== L3. handler_names ===")
    names = routes.handler_names()
    check("the six are features now", all(n in names for n in ("_ustate_heard", "_which_part_request", "_remember_about_request", "_how_sure_request", "_where_was_i_request", "_brain_scan_request")))
    check("a wrapper that hides a feature stands for it", all(n in names for n in ("_control_request", "_wonder_hear", "_guest_action")))
    check("a wrapper that is not a feature is left out", not any(n in names for n in ("_resolve_step", "_care_step", "_moment_reply_step", "_wonder_reply_step", "_guest_action_step", "_dictation_step")))
    check("no name twice", len(names) == len(set(names)))
    check("each is a method of the runtime", all(hasattr(AmbientRuntime, n) for n in names), str([n for n in names if not hasattr(AmbientRuntime, n)]))


def test_registry_is_consistent():
    print("\n=== L4. Registry ===")
    check("every seeded route is a route (else dispatch would raise)", all(k in routes._BY_NAME for k in routes.SEEDS), str([k for k in routes.SEEDS if k not in routes._BY_NAME]))
    check("every route is a method of the runtime", all(hasattr(AmbientRuntime, r.name) for r in routes.ROUTES), str([r.name for r in routes.ROUTES if not hasattr(AmbientRuntime, r.name)]))
    names = [r.name for r in routes.ROUTES]
    twice = sorted({n for n in names if names.count(n) > 1})
    check("only _dangling_request is listed twice (the old chain called it twice, with different guards)", twice == ["_dangling_request"], str(twice))
    check("...and no seeded route is, because dispatch finds a picked route by name", not [n for n in twice if n in routes.SEEDS])
    check("the pinned head ends at a route that exists", routes.PINNED_UNTIL in routes._BY_NAME)


# an ordinary rule that is NOT pinned, has no guards and no seeds: what takes a line when the classifier was wrong about it
LATE = next(r.name for r in routes.ROUTES[routes._HEAD:] if r.name not in routes.SEEDS and not r.guards)


def weather_scores(text):
    return {"_weather_request": 0.9, "_email_request": 0.3, NONE: 0.2}


def test_the_log():
    print("\n=== L5. The log ===")
    path = os.path.join(tempfile.mkdtemp(), "state", "routes.jsonl")
    rt, offered, _ = runtime(takes={"_weather_request"}, scores_for=weather_scores, log_path=path)
    routes.dispatch(rt, line("what's the weather"), 1.0)
    entry = rt.__dict__["_route_log"].recent[-1]
    check("a picked route that takes the line: via picked, with its score and the floor", entry["via"] == "picked" and entry["taker"] == "_weather_request" and entry["picked"] == ["_weather_request"]
          and entry["scores"]["_weather_request"] == 0.9 and entry["scores"]["none"] == 0.2, str(entry))
    check("...and it is on disk, one json line, in a folder made on the way", json.loads(open(path, encoding="utf-8").read().splitlines()[0])["taker"] == "_weather_request")

    rt, offered, _ = runtime(takes={LATE}, scores_for=weather_scores)
    routes.dispatch(rt, line("what's the weather"), 1.0)
    entry = rt.__dict__["_route_log"].recent[-1]
    check("a picked route that declines: it is named, and the rule that did take the line", entry["declined"] == ["_weather_request"] and entry["taker"] == LATE and entry["via"] == "priority", str(entry))
    check("...the declined route was not asked twice", offered.count("_weather_request") == 1)

    rt, offered, _ = runtime(takes=(), scores_for=lambda t: {NONE: 0.5})
    routes.dispatch(rt, line("blah blah"), 1.0)
    entry = rt.__dict__["_route_log"].recent[-1]
    check("a line nobody takes is logged with no taker (it goes to the model)", entry["taker"] == "" and entry["picked"] == [], str(entry))

    rt, offered, _ = runtime(takes={"_kids_request"}, scores_for=weather_scores)
    routes.dispatch(rt, line("anything"), 1.0)
    check("a line the pinned head took is not classified, so not logged", "_route_log" not in rt.__dict__)
    rt, offered, _ = runtime(scores_for=weather_scores)
    rt.cfg.route_classify = False
    routes.dispatch(rt, line("what's the weather"), 1.0)
    check("classification off: nothing logged", "_route_log" not in rt.__dict__)
    rt, offered, _ = runtime(scores_for=weather_scores)
    routes.dispatch(rt, line("what's the weather", source="screen"), 1.0)
    check("not from a person: nothing logged", "_route_log" not in rt.__dict__)
    real_split = routes.split
    routes.split = lambda rt, text: ["what's the weather", "do i have email"]               # how a line is cut is tst_routes.py's business; here, that a cut is written down
    try:
        rt, offered, _ = runtime(scores_for=weather_scores)
        routes.dispatch(rt, line("what's the weather and do i have email"), 1.0)
    finally:
        routes.split = real_split
    check("a line split into parts is logged as split", rt.__dict__["_route_log"].recent[-1]["via"] == "split" and rt.__dict__["_route_log"].recent[-1]["taker"] == "(parts)")
    rt, offered, _ = runtime(takes={"_weather_request"}, scores_for=weather_scores)
    rt._run_route_pipe = lambda ev, now, parts: (_ for _ in ()).throw(RuntimeError("boom"))
    check("a failure while classifying leaves the priority order standing", routes.dispatch(rt, line("what's the weather and what's the news"), 1.0) is True)


def test_the_teach_loop():
    print("\n=== L6. The teach loop ===")
    odd_weather = "will the sky open up on saturday afternoon"
    rt, offered, _ = runtime(takes={"_weather_request"}, real_chooser=True)
    check("a line worded unlike any seed is not picked", routes.classify(rt, odd_weather) == [], str(routes.classify(rt, odd_weather)))
    routes.dispatch(rt, line(odd_weather), 1.0)
    check("the weather rule took it anyway: it is kept as a weather line", odd_weather in rt.chooser("routes", {}).learned.get("_weather_request", []), str(rt.chooser("routes", {}).learned))
    check("...so the classifier now picks it", routes.classify(rt, odd_weather) == ["_weather_request"], str(routes.classify(rt, odd_weather)))

    wrong = "what's the weather in the sandbox folder"
    rt, offered, _ = runtime(takes={LATE}, real_chooser=True)
    before = routes.classify(rt, wrong)
    routes.dispatch(rt, line(wrong), 1.0)
    check("a line the classifier sent to weather, which declined and another rule took, is kept as ordinary",
          before == ["_weather_request"] and wrong in rt.chooser("routes", {}).learned.get(NONE, []), f"{before} {rt.chooser('routes', {}).learned}")
    check("...and is not sent there again", routes.classify(rt, wrong) == [], str(routes.classify(rt, wrong)))

    rt, offered, _ = runtime(takes={LATE}, real_chooser=True)
    routes.dispatch(rt, line("tell me a silly joke about pigeons"), 1.0)
    check("an ordinary line an unseeded rule took, with nothing picked and declined, teaches nothing", not rt.chooser("routes", {}).learned.get(NONE) and not rt.chooser("routes", {}).learned.get(LATE),
          str(rt.chooser("routes", {}).learned))

    for label, ev in (("a guest", line(odd_weather, guest=True)), ("a line read loosely", line(odd_weather, read_as="meaning"))):
        rt, offered, _ = runtime(takes={"_weather_request"}, real_chooser=True)
        routes.dispatch(rt, ev, 1.0)
        check(f"{label} teaches nothing", not rt.chooser("routes", {}).learned.get("_weather_request"), str(rt.chooser("routes", {}).learned))

    rt, offered, taught = runtime(takes={"_weather_request"}, scores_for=weather_scores)
    del rt.chooser
    rt.chooser = lambda *a, **k: types.SimpleNamespace(classify=lambda t: types.SimpleNamespace(scores=weather_scores(t)))        # a chooser that cannot learn
    check("a chooser that cannot learn does not break the line", routes.dispatch(rt, line("what's the weather"), 1.0) is True)


def test_the_report():
    print("\n=== L7. The report ===")
    seeded = ["w"]
    log = [
        {"text": "a", "via": "picked", "picked": ["w"], "declined": [], "taker": "w", "scores": {"w": 0.9, "none": 0.1}},
        {"text": "b", "via": "priority", "picked": ["w"], "declined": ["w"], "taker": "", "scores": {"w": 0.7, "none": 0.2}},
        {"text": "c", "via": "priority", "picked": [], "declined": [], "taker": "w", "scores": {"w": 0.4, "none": 0.3}},
        {"text": "d", "via": "split", "taker": "(parts)"},
    ]
    summary = routes_report.summarize(log, seeded)
    rows = {row["accept"]: row for row in summary["by_threshold"]}
    check("at 0.60: one right pick, one wrong, one missed -> precision 0.5, recall 0.5", rows[0.6]["precision"] == 0.5 and rows[0.6]["recall"] == 0.5, str(rows[0.6]))
    check("at 0.80: only the sure one is picked -> precision 1.0, recall 0.5", rows[0.8]["precision"] == 1.0 and rows[0.8]["recall"] == 0.5, str(rows[0.8]))
    check("at 0.50: the miss is still a miss (0.4 < 0.5)", rows[0.5]["recall"] == 0.5, str(rows[0.5]))
    check("per route: picked, took, declined, missed", summary["by_route"]["w"] == {"picked": 2, "declined": 1, "took": 2, "missed": 1}, str(summary["by_route"]))
    check("the wrong pick and the miss are listed to be read", summary["wrong"][0]["text"] == "b" and summary["missed"][0]["text"] == "c")
    check("a split line is counted, not scored", summary["split"] == 1 and summary["classified"] == 3)
    text = routes_report.render(summary)
    check("it renders", "by threshold" in text and "latest misses" in text and "precision" in text)
    check("an empty log renders", "nothing yet" in routes_report.render(routes_report.summarize([], seeded)))
    path = os.path.join(tempfile.mkdtemp(), "r.jsonl")
    open(path, "w", encoding="utf-8").write("\n".join(json.dumps(e) for e in log) + "\nnot json\n")
    check("the loader skips what is not json", len(routes_report.load(open(path, encoding="utf-8"))) == 4)


def main():
    test_the_six_are_routes()
    test_order_is_unchanged()
    test_handler_names()
    test_registry_is_consistent()
    test_the_log()
    test_the_teach_loop()
    test_the_report()
    print("\nFAILED: " + ", ".join(failures) if failures else "\nall passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
