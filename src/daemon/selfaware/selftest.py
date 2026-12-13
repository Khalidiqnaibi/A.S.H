"""
src/daemon/selfaware/selftest.py

"Run your tests": ASH runs its own fast checks -- the same tests the repository ships, in a separate process, with every actuator a fake and its memory pointed at a temporary folder --
and says which passed and which did not. It never touches the real apps, the real memory or the network, and it only starts when there is memory to spare.

    asks(text)                     "run your tests", "run a self test", "run your regression tests" ("test yourself" is the live check of what works on this machine)
    SET                            the quick tests it runs
    run(root, runner)              -> {"ok": n, "total": m, "failed": [names], "seconds": s}   (runner is subprocess.run; tests pass a fake)
    say(result)                    one honest sentence
"""

from __future__ import annotations

import os
import re
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List

SET = ["tst_probe", "tst_modellast", "tst_capabilities", "tst_commands", "tst_pipeline", "tst_selfknow", "tst_learnweb", "tst_hygiene"]

_ASK = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:can|could)\s+you\s+)?(?:please\s+)?(?:run\s+(?:all\s+)?(?:your|the)\s+(?:own\s+)?(?:code\s+|unit\s+|regression\s+|self[\s-]?)?(?:tests?|checks|diagnostics?)|run\s+(?:a\s+)?(?:self[\s-]?(?:test|check)|diagnostics?|regression\s+tests?)|self[\s-]?test)\W*$", re.I)
# "test yourself" / "are your features working" are the live check of what works HERE (devicehelp / selfcare); this is the code's own test run.


def asks(text: str) -> bool:
    return bool(_ASK.match((text or "").strip()))


def run(root: str, runner: Callable[..., Any], names: List[str] = None, timeout: float = 600.0) -> Dict[str, Any]:
    names = names or SET
    t0 = time.time()
    mem = tempfile.mkdtemp(prefix="ash-selftest-")
    env = dict(os.environ, ASH_MEMORY_DIR=mem, ASH_BRAIN_STATE=os.path.join(mem, "brain"), PYTHONIOENCODING="utf-8")
    try:
        p = runner([sys.executable, os.path.join(root, "tests", "run_all.py"), *names], cwd=root, env=env, capture_output=True, text=True, timeout=timeout)
        out = (getattr(p, "stdout", "") or "") + (getattr(p, "stderr", "") or "")
    except Exception as e:
        return {"ok": 0, "total": len(names), "failed": [], "seconds": time.time() - t0, "error": type(e).__name__}
    m = re.search(r"(\d+)/(\d+) files passed", out)
    failed = re.findall(r"failed:\s+(tst_\w+)\.py", out) or re.findall(r"^FAIL\s+(tst_\w+)\.py", out, re.M)
    ok, total = (int(m.group(1)), int(m.group(2))) if m else (0, len(names))
    return {"ok": ok, "total": total, "failed": failed, "seconds": time.time() - t0, "error": "" if m else "no result"}


def say(r: Dict[str, Any]) -> str:
    if r.get("error"):
        return f"I couldn't finish checking myself ({r['error']})."
    if r["failed"]:
        return f"{r['ok']} of {r['total']} checks passed in {int(r['seconds'])} s. Not working: " + ", ".join(n.replace("tst_", "") for n in r["failed"]) + "."
    return f"All {r['total']} checks passed in {int(r['seconds'])} s -- the rules, the self-knowledge, the pipes, the learning and the memory cleaner all behave."
