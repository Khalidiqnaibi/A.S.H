"""tests/tst_routes.py -- the route registry and the choice by confidence (src/daemon/runtime/routes.py)."""
import os, sys, types
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.daemon.runtime import routes
from src.daemon.ambient import AmbientRuntime

failures = []


def check(name, ok, detail=""):
    print(("  PASS  " if ok else "  FAIL  ") + name + ("" if ok else f"  {detail}"))
    if not ok:
        failures.append(name)


def runtime(scores_for, takes=()):
    """A runtime with every handler faked: `takes` accept the line; scores_for(text) stands in for the encoder."""
    rt = AmbientRuntime.__new__(AmbientRuntime)
    log, parts = [], []
    for name in {r.name for r in routes.ROUTES}:
        setattr(rt, name, lambda ev, now, _n=name: log.append(_n) or _n in takes)
    rt.context = rt.play = None
    rt.cfg = types.SimpleNamespace(corrections=False, route_classify=True, route_accept=0.6, route_band=0.05, chooser_embed=object())
    rt.chooser = lambda *a, **k: types.SimpleNamespace(classify=lambda t: types.SimpleNamespace(scores=scores_for(t)))
    rt._user_source = rt._meant_for_ash = lambda ev: True
    rt._run_route_pipe = lambda ev, now, p: parts.append(p) or True
    return rt, log, parts


def ev(text):
    return types.SimpleNamespace(text=text, source="console", meta={}, addressed=True)


def main():
    print("=== decide ===")
    d = lambda s: routes.decide(s, 0.6, 0.05)
    check("nothing over the threshold: none", d({"a": 0.5, "none": 0.1}) == [])
    check("one clear route: single", d({"a": 0.8, "b": 0.62, "none": 0.2}) == ["a"])
    check("two close routes: multiple, best first", d({"a": 0.78, "b": 0.81, "none": 0.2}) == ["b", "a"])
    check("ordinary talk scoring higher wins", d({"a": 0.7, "none": 0.9}) == [])

    print("=== dispatch ===")
    head = [r.name for r in routes.ROUTES[:routes._HEAD]]
    rt, log, _ = runtime(lambda t: {"_weather_request": 0.9}, takes={"_weather_request"})
    check("the picked route takes the line", routes.dispatch(rt, ev("rain?"), 1.0))
    check("pinned routes go first, then the picked one", log[-1] == "_weather_request" and set(log[:-1]) <= set(head), str(log[-3:]))

    rt, log, _ = runtime(lambda t: {"_weather_request": 0.9})
    check("a declined line is not taken", not routes.dispatch(rt, ev("rain?"), 1.0))
    check("...and no route is asked twice", len(log) == len(set(log)), str(len(log)))

    rt, log, _ = runtime(lambda t: {"_weather_request": 0.9}, takes={"_voice_command", "_weather_request"})
    routes.dispatch(rt, ev("privacy mode"), 1.0)
    check("a pinned route beats the classifier", "_weather_request" not in log)

    scores = lambda t: {"_weather_request": 0.9 if "weather" in t else 0.1, "_email_request": 0.9 if "email" in t else 0.1}
    rt, log, parts = runtime(scores)
    routes.dispatch(rt, ev("what's the weather and do I have new email"), 1.0)
    check("two read-only requests are both run", parts == [["what's the weather", "do I have new email"]], str(parts))
    rt, log, parts = runtime(scores)
    routes.dispatch(rt, ev("remember bread and butter"), 1.0)
    check("clauses are only candidates: _run_route_pipe decides whether each is a request of its own", parts == [["remember bread", "butter"]], str(parts))
    check("a line with one clause, or more than four, is never offered", routes.split(rt, "what's the weather") == [] and routes.split(rt, "a and b and c and d and e") == [])

    check("every seeded route exists", set(routes.SEEDS) <= {r.name for r in routes.ROUTES})
    missing = [r.name for r in routes.ROUTES if not hasattr(AmbientRuntime, r.name)]
    check("every route is a method", not missing, str(missing))

    print("FAILED: " + ", ".join(failures) if failures else "all passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
