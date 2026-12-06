"""tst_onename.py -- no class defines two methods with the same name. The later one silently replaces the earlier: on 6 Dec a new _run_steps was
replaced by an old one of the same name and every 'X, then Y' line went quiet; _old_name_request was defined twice (and called twice). Property
getter/setter pairs are allowed. Static: the source is read, nothing is imported.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_onename.py"""
import ast
import collections
import glob
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    bad = []
    for f in glob.glob(os.path.join(ROOT, "src", "**", "*.py"), recursive=True):
        try:
            tree = ast.parse(open(f, encoding="utf-8").read())
        except SyntaxError as e:
            bad.append(f"{f}: does not parse ({e})")
            continue
        for c in ast.walk(tree):
            if not isinstance(c, ast.ClassDef):
                continue
            names = [n.name for n in c.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and not n.decorator_list]
            for name, k in collections.Counter(names).items():
                if k > 1:
                    bad.append(f"{os.path.relpath(f, ROOT)}: {c.name}.{name} is defined {k} times (the last one wins)")
    for b in bad:
        print("  FAIL  " + b)
    print("\n" + ("ALL PASS" if not bad else "FAILED"))
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    main()
