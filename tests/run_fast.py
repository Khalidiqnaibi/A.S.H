"""run_fast.py -- run test files in parallel and print only what failed, and the slowest files.

    python tests/run_fast.py                       every tests/tst_*.py
    python tests/run_fast.py tst_moments tst_dwell  just these
    python tests/run_fast.py --uses _moment_step    the test files that mention a name (what a change touches)
    options: -j N (workers, default: CPU count minus one, at most 8), -t SECONDS (per file, default 240)

One file run at a time took about 40 minutes for the whole suite; in parallel it is a few. Each file is its own process, so tests cannot see each other.
"""
import glob
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FAIL = re.compile(r"^\s*FAIL\b", re.M)


def pick(args):
    names = [a for a in args if not a.startswith("-")]
    if "--uses" in args:
        word = args[args.index("--uses") + 1]
        names = [n for n in names if n != word]
        files = [f for f in sorted(glob.glob(os.path.join(HERE, "tst_*.py"))) if word in open(f, encoding="utf-8", errors="ignore").read()]
        return files + [os.path.join(HERE, n if n.endswith(".py") else n + ".py") for n in names]
    if names:
        return [os.path.join(HERE, n if n.endswith(".py") else n + ".py") for n in names]
    return sorted(glob.glob(os.path.join(HERE, "tst_*.py")))


def run(path, timeout):
    t0 = time.time()
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    try:
        p = subprocess.run([sys.executable, path], cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
        out = (p.stdout or "") + (p.stderr or "")
        fails = [ln.strip() for ln in out.splitlines() if FAIL.match(ln)]
        bad = bool(fails) or (p.returncode != 0 and not fails)
        if p.returncode != 0 and not fails:
            fails = ["exit " + str(p.returncode) + ": " + (out.strip().splitlines() or [""])[-1][:200]]
    except subprocess.TimeoutExpired:
        bad, fails = True, [f"timed out after {timeout} s"]
    return os.path.basename(path)[:-3], bad, fails, time.time() - t0


def main(args):
    j = int(args[args.index("-j") + 1]) if "-j" in args else max(1, min(8, (os.cpu_count() or 2) - 1))
    t = float(args[args.index("-t") + 1]) if "-t" in args else 240.0
    skip = {args[args.index(f) + 1] for f in ("-j", "-t") if f in args}
    files = list(dict.fromkeys(os.path.normcase(os.path.abspath(f)) for f in pick([a for a in args if a not in skip]) if os.path.exists(f)))   # each file once
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=j) as ex:
        results = list(ex.map(lambda f: run(f, t), files))
    bad = [r for r in results if r[1]]
    for name, _b, fails, secs in sorted(bad):
        print(f"{name} ({secs:.0f} s):")
        for f in fails[:5]:
            print("   " + f[:240])
    slow = sorted(results, key=lambda r: -r[3])[:5]
    print(f"\n{len(results) - len(bad)}/{len(results)} files passed in {time.time() - t0:.0f} s with {j} workers. Slowest: "
          + ", ".join(f"{n} {s:.0f} s" for n, _b, _f, s in slow))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
