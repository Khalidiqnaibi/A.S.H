# -*- coding: utf-8 -*-
"""
tst_passages.py -- "learn from this folder" kept 300 characters of a book's title page; asked about anything in it ASH did not know what was meant (5 Dec). A document is now read page by page into passages you can ask
(passages.py, bookreader.py, learnfolder.py, docask.py), the answer is the passage with the document and the page, the model is handed the same passage, the subject is not looked up on the web, and the document's terms
become concepts in the graph.

Run:  PYTHONIOENCODING=utf-8 python tests/tst_passages.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
from src.daemon.learn import bookreader, docask, learnfolder, passages as P
from src.daemon.memory import mindbrief  # noqa: E402

check = tw.check

BOOK = [
    "Soap. Cleanliness is the keystone of health. To make soap, mix sodium hydroxide with water and fat, then stir until it thickens. Pour the mixture into a mould and let it cure for four weeks. The soap is ready when it is hard.",
    "Water wheels. A water wheel turns when running water pushes its paddles. The mechanical energy of the water wheel can grind grain. Build the water wheel beside a stream with a steady flow of cold water.",
    "Paper. To make paper, soak rags in water until they break into fibres, spread the pulp on a screen, press it and let it dry in the sun. Recycled paper is made in the same way from waste paper.",
    "Glass. Glass is made by heating sand with soda ash until it melts. Sulfuric acid is not needed. Let the glass cool slowly or it will crack. Sulfuric acid, sodium hydroxide and cold water appear often in chemistry.",
] * 3


def p1_store():
    print(chr(10) + "=== P1. The passage store ===")
    ch = P.chunk("One sentence here. " * 80)
    check("a long text is cut into passages of about 700 characters, none tiny", 2 <= len(ch) and all(30 <= len(c) <= 900 for c in ch), str([len(c) for c in ch]))
    st = P.PassageStore(None)
    r = st.add_document("The Rebuilding Guide", "guide.pdf", [(i + 1, t) for i, t in enumerate(BOOK)])
    check("a document becomes passages with their pages", r["passages"] >= 12 and r["pages"] == 12 and st.count() == r["passages"], str(r))
    h = st.search("how do I make soap", 3)
    check("a question finds the passage that answers it, with the page (plurals and tenses matched)", h and "sodium hydroxide" in h[0]["text"] and h[0]["page"] in (1, 5, 9) and st.search("making soaps")[0]["page"] in (1, 5, 9), str(h[:1]))
    check("most of the question's words must be in the passage: a near miss is not an answer", st.confident("how do I make soap") and not st.confident("how do I make a quantum computer") and not st.confident("zeppelin"), "")
    check("a question with only stop words matches nothing", st.search("what is the") == [] and not st.confident("tell me about it"))
    check("terms that mark the document: pairs first", "sulfuric acid" in st.terms("The Rebuilding Guide", 8) or "cold water" in st.terms("The Rebuilding Guide", 8), str(st.terms("The Rebuilding Guide", 8)))
    st.add_document("The Rebuilding Guide", "guide.pdf", [(1, "Only one page now about ropes. Twist the fibres into strands and twist the strands into rope.")])
    check("learning the same source again replaces it, never doubles it", len(st.docs()) == 1 and not st.confident("how do I make soap"), str(st.docs()))
    check("forgetting a document takes its passages", st.forget("the rebuilding guide") == 1 and st.count() == 0)


def p2_reader(tmp):
    print(chr(10) + "=== P2. Reading whole documents ===")
    import fitz
    pdf = os.path.join(tmp, "x-y_compress.pdf")
    d = fitz.open()
    d.set_metadata({"title": "The Rebuilding Guide"})
    for t in BOOK[:4]:
        pg = d.new_page()
        pg.insert_textbox(fitz.Rect(40, 40, 550, 800), t, fontsize=11)
    d.save(pdf)
    r = bookreader.read_pages(pdf)
    check("a PDF is read page by page with its own title", r["title"] == "The Rebuilding Guide" and r["pages_read"] == 4 and len(r["pieces"]) == 4 and not r["partial"], str({k: v for k, v in r.items() if k != "pieces"}))
    r2 = bookreader.read_pages(pdf, max_pages=2)
    check("a page cap says so", r2["partial"] and r2["pages_read"] == 2 and "stopped after 2 pages" in r2["reason"], str(r2["reason"]))
    txt = os.path.join(tmp, "notes.txt")
    open(txt, "w", encoding="utf-8").write("My Field Notes On Soap\n\n" + " ".join(BOOK) * 2)
    r3 = bookreader.read_pages(txt)
    check("a text file is read in blocks, titled from its first line", r3["title"] == "My Field Notes On Soap" and len(r3["pieces"]) >= 2, r3["title"])
    check("a file name is humanised only as a last resort", bookreader.humanize("how-to-invent-everything-ryan-north_compress") == "how to invent everything ryan north")


def p3_learnfolder(tmp):
    print(chr(10) + "=== P3. Learn from a folder keeps what it says ===")
    from src.daemon.learn import learnweb
    st = learnweb.Store(None)
    ps = P.PassageStore(None)
    reader = lambda f, n: open(f, encoding="utf-8", errors="ignore").read(n) if f.endswith(".txt") else ""
    out = learnfolder.learn(tmp, st, reader, lambda t: t[:200], passages=ps, pager=bookreader.read_pages)
    names = [d["title"] for d in out["docs"]]
    check("both files became documents with passages", len(out["docs"]) == 2 and ps.count() >= 8 and "The Rebuilding Guide" in names and "My Field Notes On Soap" in names, str(names))
    check("the lesson is named for the document, not its file name", "The Rebuilding Guide" in st.items and st.items["The Rebuilding Guide"].get("doc") == "The Rebuilding Guide", str(list(st.items)))
    said = learnfolder.say(out)
    check("what it says is checkable: pages, passages and a question to ask", "I read “The Rebuilding Guide” (4 pages" in said and "ask me about it, for example" in said, said[:300])
    big = os.path.join(tmp, "big.pdf")
    open(big, "wb").write(b"%PDF-1.4 " + b"x" * 10)
    out2 = learnfolder.learn(big, learnweb.Store(None), lambda f, n: "", lambda t: t, getsize=lambda f: 400_000_000, passages=P.PassageStore(None), pager=bookreader.read_pages)
    check("a file too big even for this is NAMED with why, not 'skipped: 1'", out2["skipped_files"] == [("big.pdf", "too big")] and "Not read: big.pdf (too big)" in learnfolder.say_docs(out2), str(out2["skipped_files"]))
    old = learnfolder.learn(tmp, learnweb.Store(None), reader, lambda t: t[:200])
    check("without a passage store it behaves as before (one gist per file)", old["docs"] == [] and len(old["learned"]) >= 1, str(old["learned"]))


def p4_ask():
    print(chr(10) + "=== P4. Asking a document ===")
    st = P.PassageStore(None)
    st.add_document("The Rebuilding Guide", "g.pdf", [(i + 1, t) for i, t in enumerate(BOOK)])
    for t, want in [("what does the book say about making soap", "soap"), ("according to my documents how do I make paper", "paper"), ("look in the book for water wheels", "water wheels"),
                    ("in the pdf, how do they make glass", "glass"), ("search my documents for soap", "soap")]:
        check(f"{t!r} -> topic {want!r}", want in docask.topic_of(t).lower(), docask.topic_of(t))
    say, more = docask.answer(st, "what does the book say about making soap")
    check("the answer is the passage, with the title and the page, and there is more", say.startswith("From “The Rebuilding Guide”, page") and "sodium hydroxide" in say and more.startswith("Also in “The Rebuilding Guide”"), say[:160])
    say, _m = docask.answer(st, "what does the book say about quantum chess")
    check("nothing about it: it says it looked, and where", say.startswith("I looked in “The Rebuilding Guide”") and "found nothing about quantum chess" in say, say)
    say, _m = docask.answer(st, "how do I make a quantum computer")
    check("no document cue and no match: not taken (None)", say is None)
    hits = st.search("how do I make paper", 2)
    for h in hits:
        h["query"] = "how do I make paper"
    note = mindbrief.documents_note(hits)
    check("the model is handed the passage with its title and page, and told not to go beyond it", note.startswith("[From the documents you read: “The Rebuilding Guide”, page") and "do not add facts that are not in it" in note, note[:160])


def p5_runtime(tmp):
    print(chr(10) + "=== P5. In the runtime, by meaning ===")
    import tst_realclassifier as trc
    rt, took = trc.rig_with_encoder()
    rt.cfg.life_dir = tempfile.mkdtemp()
    rt._passages_obj = None
    rt.jobs.sync = True
    used, out = rt.say("learn from this " + tmp)
    check("learning the folder reads the documents into passages and says what it read", rt._passages().count() >= 8 and any("I read “The Rebuilding Guide”" in o for o in out), str(out[-1:]))
    for said in ["what does the book say about making soap", "look in the book for how to make paper"]:
        took.clear()
        used, out = rt.say(said)
        check(f"{said!r} is answered from the passage, with the page, no model", not used and out and out[-1].startswith("From “The Rebuilding Guide”, page") and "_jarvis_request" in took, f"model={used} took={took} {out[-1:]}")
    used, out = rt.say("more")
    check("'more' says the next passage", out and out[-1].startswith("Also in “") and ", page " in out[-1], str(out[-1:]))
    used, out = rt.say("what does the book say about quantum chess")
    check("what the book does not say: it says it looked", out and "found nothing about quantum chess" in out[-1], str(out[-1:]))
    for said in ["what does the news say about the election", "the book is on the table"]:
        used, out = rt.say(said)
        check(f"{said!r} is not a question to the documents", not any(o.startswith("From “") or "found nothing" in o for o in out[-1:]), str(out[-1:]))
    from src.daemon.memory import knowabout
    check("'what do you know about sodium hydroxide' now includes the document, with the page", any("the document “" in src and "page" in src for src, _t in knowabout.gather(rt, "sodium hydroxide")), str(knowabout.gather(rt, "sodium hydroxide")))
    check("a subject the documents cover is not looked up on the web", rt._knows_concept("sodium hydroxide") and not rt._knows_concept("zeppelin navigation"))
    check("the document's terms are concepts in the graph", rt.graph.find("sulfuric acid") is not None or rt.graph.find("cold water") is not None, str(rt.graph.counts()))


if __name__ == "__main__":
    tmp = tempfile.mkdtemp()
    p1_store()
    p2_reader(tmp)
    p3_learnfolder(tmp)
    p4_ask()
    p5_runtime(tmp)
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
