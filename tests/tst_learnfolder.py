"""tst_learnfolder.py -- "learn from my documents folder": each readable file becomes a concept with its gist, kept beside what was learned from the web; only reads, offline, no model.
A temporary folder of files; nothing real is read. Run:  PYTHONIOENCODING=utf-8 python tests/tst_learnfolder.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
from src.daemon.learn import learnfolder as lf  # noqa: E402
from src.daemon.learn import learnweb as lw  # noqa: E402
from src.daemon.nlu import pipeline as pl  # noqa: E402

check = tw.check


def main():
    print("\n=== F1. Asking ===")
    for t, want in [("learn from my documents folder", "documents"), ("Ash, learn from the folder C:\\work\\notes", "C:\\work\\notes"), ("study this file C:\\a\\lease.pdf", "C:\\a\\lease.pdf"),
                    ("learn from my projects folder", "projects"), ("learn from this : C:\\Users\\MSI\\Desktop\\KB\\ASH\\kb", "C:\\Users\\MSI\\Desktop\\KB\\ASH\\kb"), ("learn from this: C:\\work\\notes", "C:\\work\\notes"), ("learn this folder : C:\\work", "C:\\work"), ("learn from google", None), ("learn how to make a thumbnail", None), ("learn from the web", None)]:
        got = lf.parse(t)
        check(f"{t!r} -> {want!r}", got == want, str(got))
    print("\n=== F2. Learning a folder ===")
    d = tempfile.mkdtemp()
    os.makedirs(os.path.join(d, "sub"))
    open(os.path.join(d, "lease_agreement.txt"), "w", encoding="utf-8").write("The tenant may keep one cat. Pets are allowed with a deposit of two hundred dollars. The lease runs twelve months from the first of March.")
    open(os.path.join(d, "sub", "pipes.md"), "w", encoding="utf-8").write("A pipe sends the output of one command to the next command so small tools can be combined into one job without temporary files.")
    open(os.path.join(d, "tiny.txt"), "w", encoding="utf-8").write("hi")
    open(os.path.join(d, "photo.png"), "wb").write(b"\x89PNG....")
    store = lw.Store(None)
    out = lf.learn(d, store, lambda p, n: open(p, encoding="utf-8").read(n), pl.summarize)
    check("each readable file is one concept, named by the file", sorted(out["learned"]) == ["lease agreement", "pipes"], str(out))
    check("a tiny file is skipped, a picture is not even looked at", out["skipped"] == 1, str(out))
    check("the gist and the source are kept", "cat" in store.items["lease agreement"]["summary"] and "your folder" in store.items["lease agreement"]["source"], str(store.items))
    check("and said, asking if it is right", lf.say(out).startswith("I read 2 files in") and lf.say(out).endswith("Is that right?"), lf.say(out))
    check("one file works too", lf.learn(os.path.join(d, "lease_agreement.txt"), lw.Store(None), lambda p, n: open(p, encoding="utf-8").read(n), pl.summarize)["learned"] == ["lease agreement"])
    check("an empty folder is said plainly", "couldn't read anything" in lf.say({"learned": [], "skipped": 0, "folder": "x"}))
    print("\n=== F2b. Skill-style markdown files (29 Nov: learned as '--- name: connector-discovery-selection description: ...') ===")
    d2 = tempfile.mkdtemp()
    open(os.path.join(d2, "14_connector_discovery_selection.md"), "w", encoding="utf-8").write("---\nname: connector-discovery-selection\ndescription: Find and use the user's connected apps before answering.\n---\n# Connector discovery\n\nWhen a task needs an app, **search** the connector list first, then pick the best match. See [docs](http://x).\n")
    st2 = lw.Store(None)
    out2 = lf.learn(d2, st2, lambda p, n: open(p, encoding="utf-8").read(n), pl.summarize)
    k = out2["learned"][0] if out2["learned"] else ""
    check("the file number is not part of the concept's name", k == "connector discovery selection", str(out2["learned"]))
    check("the front matter is not part of what is kept: the description and the text are", "---" not in st2.items[k]["summary"] and "name:" not in st2.items[k]["summary"] and "Find and use the user" in st2.items[k]["summary"], st2.items[k]["summary"])
    check("and markdown marks are gone", "**" not in st2.items[k]["summary"] and "](" not in st2.items[k]["summary"], st2.items[k]["summary"])
    print("\n=== F3. Finding the folder ===")
    check("a plain name is looked up under the home folder", lf.resolve("documents", os.path.dirname(d), lambda p: p.endswith("Documents")) .endswith("Documents"))
    check("a full path is used as it is, when it exists", lf.resolve(d, "~") == d and lf.resolve("C:\\nowhere\\x", "~", lambda p: False) == "")
    print("\n=== F4. In the runtime ===")
    import tst_modellast as tm
    rt = tm.rig()
    rt.cfg.life_dir = tempfile.mkdtemp()
    used, said = rt.say("learn from the folder " + d)
    check("it reads the folder, by rule, no model", not used and said and "tell you what I kept" in said[0], f"{used} {said}")
    check("and what it kept is in the learned list", set(rt._learn_store().items) >= {"lease agreement", "pipes"}, str(list(rt._learn_store().items)))
    used, said = rt.say("what did you learn")
    check("'what did you learn' says it, with where it came from", not used and said and "lease agreement" in said[-1] and "your folder" in said[-1], f"{used} {said}")
    used, said = rt.say("learn from the folder C:\\definitely\\not\\here")
    check("a folder that is not there is said", not used and said and "couldn't find" in said[-1], f"{used} {said}")
    from src.daemon.learn import learnfolder as _lf
    for said, want in [(r"learn all of the documents in this path : C:\Users\x\KB", r"C:\Users\x\KB"), (r"study the files at D:\notes\week 1.", r"D:\notes\week 1"), ("learn from google", None), ("learn how to cook pasta", None)]:
        check(f"3 Dec wording: {said!r} -> {want!r}", _lf.parse(said) == want, str(_lf.parse(said)))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
