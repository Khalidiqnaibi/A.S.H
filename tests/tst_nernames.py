"""tst_nernames.py -- the person's names reach the entity ruler from settings, never built in. Run: PYTHONIOENCODING=utf-8 python tests/tst_nernames.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.memory.ner import NERExtractor
ok = True
def check(n, c):
    global ok; ok = ok and bool(c); print(("PASS " if c else "FAIL ") + n)
n = NERExtractor()
check("no name is built in", n.user_names == [])
n.set_user_names(["Zaphod", "two words"])
check("a name is kept, a two-word one is skipped", n.user_names == ["zaphod"])
n.set_user_names(["zaphod"])
check("no duplicates", n.user_names == ["zaphod"])
if n.nlp is not None:
    e = n.extract("Zaphod is on the phone")
    check("the ruler knows the name as a person", any(x["text"].lower() == "zaphod" and x["label"] == "PERSON" for x in e))
print("ALL PASS" if ok else "FAILED"); sys.exit(0 if ok else 1)
