"""
tst_reasoner.py -- predicates, expiry, unknown and missing conditions (src/daemon/companion/reasoner.py).

Run:  PYTHONIOENCODING=utf-8 python tests/tst_reasoner.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.daemon.companion import reasoner as r  # noqa: E402

now = [100.0]
e = r.Reasoner(r.BASE_RULES, clock=lambda: now[0])
assert e.ask("can", "see_screen")[0] is None
e.tell("reader", "screen")
for p, a in (("paused", "privacy"), ("blocked", "window"), ("private", "window")):
    e.tell(p, a, value=False)
assert e.ask("can", "see_screen")[0] is True
e.tell("paused", "privacy")
assert e.ask("can", "see_screen")[0] is False
now[0] = 200.0
assert e.ask("can", "see_screen")[0] is None                                  # facts expire
assert r.atom("reader", "screen") in e.missing("can", "see_screen")
e.tell("disabled", "send")
assert e.ask("may_click", "send")[0] is False
assert r.parse_clause("front_app(X) & is_private(X) -> may_not_read(X)")
assert r.parse_clause("a(X) -> b(Y)") is None
print("all passed")
