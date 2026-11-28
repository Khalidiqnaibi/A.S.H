"""tst_pressure.py -- memory at 90% or more with the language model idle for two minutes: it is let go and ASH says so once (28 Nov: memory sat at 93-94% and 15 model calls were
cancelled). Not while a question is fresh, not when memory is fine, not twice in ten minutes. Fakes only.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_pressure.py"""
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_modellast as tm  # noqa: E402

check = tw.check


def main():
    print("\n=== M1. Memory pressure lets the idle model go ===")
    rt = tm.rig()
    rt.cfg.unload_mem_pct = 90.0
    unloaded, said = [], []
    rt._unload_model = lambda: unloaded.append(1)
    rt.response_sink = lambda text, meta: said.append(text)
    mem = [93.0]
    rt._memory_percent = lambda: mem[0]
    now = 10000.0
    rt._last_model_at = now - 30
    rt._unload_when_idle(now)
    check("a fresh question: nothing is unloaded", not unloaded and not getattr(rt, "_model_unloaded", False))
    rt._last_model_at = now - 300
    mem[0] = 60.0
    rt._unload_when_idle(now)
    check("memory fine: nothing is unloaded", not unloaded)
    mem[0] = 93.0
    rt._unload_when_idle(now)
    time.sleep(0.3)
    check("idle and at 93%: unloaded, and said", len(unloaded) == 1 and said and "93%" in said[-1] and "language model" in said[-1], f"{unloaded} {said}")
    rt._model_unloaded = False
    rt._unload_when_idle(now + 60)
    time.sleep(0.2)
    check("not again within ten minutes", len(unloaded) == 1 and len(said) == 1, f"{unloaded} {said}")
    rt2 = tm.rig()
    rt2._memory_percent = lambda: 99.0
    rt2._unload_model = lambda: unloaded.append(2)
    rt2._last_model_at = 1.0
    rt2._unload_when_idle(10000.0)
    check("off by default (a bare runtime)", len(unloaded) == 1)
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
