"""
tst_compose_chain.py -- one step's named result feeding the next (compose/plan.py, runner.py, builtin.py).

Run:  PYTHONIOENCODING=utf-8 python tests/tst_compose_chain.py
"""

import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.daemon.compose import plan, runner  # noqa: E402

copied = []
pipe = types.SimpleNamespace(find_files=lambda q: ["lease.txt"], read_file=lambda p: "Rent\n100\nUtilities\nwater\nPets\nNo dogs.", copy=lambda t: copied.append(t) or True)
rt = types.SimpleNamespace(privacy=types.SimpleNamespace(paused=False), kids=None, _pipeline_ctx=lambda: pipe, clock=lambda: 1000.0, compose_probe=object(),
                           obs=types.SimpleNamespace(record=lambda *a, **k: None), response_sink=lambda *a: None)
raw = {"compose": True, "now": [{"block": "find_file", "params": {"query": "lease"}, "as": "file"},
                                {"block": "read_file", "params": {"path": "{file}"}, "as": "body"},
                                {"block": "pick_lines", "params": {"text": "{body}", "about": "pets"}, "as": "rules"},
                                {"block": "copy_text", "params": {"text": "{rules}"}}]}
p, errors = plan.validate(raw, rt, 1000.0)
assert p is not None, errors
out = runner.Runner().run_now(rt, p, 1000.0)
assert copied == ["Pets\nNo dogs."] and "Rent" not in out, (copied, out)

pipe.find_files = lambda q: []
copied.clear()
runner.Runner().run_now(rt, p, 1000.0)
assert copied == []                                        # nothing found: nothing copied
bad = {"compose": True, "now": [raw["now"][0], {"block": "do_command", "params": {"text": "{file}"}}]}
assert plan.validate(bad, rt, 1000.0)[0] is None
print("all passed")
