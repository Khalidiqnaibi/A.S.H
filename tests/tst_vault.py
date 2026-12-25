"""
tst_vault.py -- the markdown copy of the lessons (src/daemon/learn/vault.py).

  V1  A lesson gets a note with where it came from; links name other lessons
  V2  An edited note changes the lesson; a renamed one is still it; a deleted one drops it
  V3  Nothing is lost when the folder is gone, a note is broken, or the lesson was learned again

Run:  PYTHONIOENCODING=utf-8 python tests/tst_vault.py
"""

import glob
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.daemon.learn import learnweb  # noqa: E402

failed = []


def check(name, ok):
    print(("  ok   " if ok else "  FAIL ") + name)
    if not ok:
        failed.append(name)


def make():
    d = tempfile.mkdtemp()
    st = learnweb.Store(os.path.join(d, "learned.json"), clock=lambda: 1000.0, vault_dir=os.path.join(d, "vault"))
    st.items["linux pipes"] = {"summary": "Pipes join one program's output to another.", "source": "google", "at": 1.0}
    st.items["shell scripts"] = {"summary": "Scripts often use linux pipes.", "source": "google", "at": 2.0}
    st.save()
    return d, st


def note(d, lesson):
    for p in glob.glob(os.path.join(d, "vault", "*.md")):
        if f'lesson: "{lesson}"' in open(p, encoding="utf-8").read():
            return p
    return None


def edit(path, old, new):
    text = open(path, encoding="utf-8").read().replace(old, new)
    open(path, "w", encoding="utf-8").write(text)


d, st = make()
check("V1 provenance", 'source: "google"' in open(note(d, "linux pipes"), encoding="utf-8").read())
check("V1 link", "|linux pipes]]" in open(note(d, "shell scripts"), encoding="utf-8").read())
st.used("linux pipes")
check("V1 use counted", "uses: 1" in open(note(d, "linux pipes"), encoding="utf-8").read())

edit(note(d, "linux pipes"), "Pipes join", "A pipe joins")
st.sync()
check("V2 edit taken", st.items["linux pipes"]["summary"].startswith("A pipe joins") and st.items["linux pipes"]["edited"])
os.rename(note(d, "linux pipes"), os.path.join(d, "vault", "mine.md"))
check("V2 rename keeps it", st.sync() == [] and "linux pipes" in st.items)
os.remove(note(d, "linux pipes"))
again = learnweb.Store(st.path, vault_dir=os.path.join(d, "vault"))
check("V2 delete drops it, across a restart", again.sync() == ["linux pipes"] and "linux pipes" not in again.items)
learnweb.forget(again, ["shell scripts"])
check("V2 forgetting removes the note", note(d, "shell scripts") is None)

d, st = make()
shutil.rmtree(os.path.join(d, "vault"))
check("V3 folder gone", st.sync() == [] and len(st.items) == 2 and note(d, "linux pipes"))
p = note(d, "linux pipes")
open(p, "w", encoding="utf-8").write("half typed")
check("V3 broken note", st.sync() == [] and "linux pipes" in st.items and open(p, encoding="utf-8").read() == "half typed")
d, st = make()
os.remove(note(d, "linux pipes"))
st.items["linux pipes"] = {"summary": "Learned again.", "source": "google", "at": 5.0}
st.save()
check("V3 relearned wins", "linux pipes" in st.items and note(d, "linux pipes"))

print("\nFAILED: " + ", ".join(failed) if failed else "\nall passed")
sys.exit(1 if failed else 0)
