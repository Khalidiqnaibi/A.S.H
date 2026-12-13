# -*- coding: utf-8 -*-
"""
tst_toldterms.py -- 5 Dec 10:44: ASH had just been told "ARM is a type of architecture for CPUs" (the question queue kept it), and the model answered "ARM stands for Advanced Micro Devices". What the person defined reaches
the model for the line that uses the word, as theirs, and "what do you know about ARM" says it.

Run:  PYTHONIOENCODING=utf-8 python tests/tst_toldterms.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
import tst_effects as te  # noqa: E402
from src.daemon.memory import knowabout, mindbrief  # noqa: E402

check = tw.check


def t1_note():
    print(chr(10) + "=== T1. The note ===")
    n = mindbrief.terms_note([("ARM", "a type of architecture for CPUs"), ("CBU", "CPU, I was wrong in saying CPU")])
    check("the definitions, as the person's, to be used exactly", n.startswith("[Words the person defined for you: ARM = a type of architecture for CPUs; CBU = CPU.") and "do not replace them with your own guess" in n, n)
    check("nothing defined: no note", mindbrief.terms_note([]) == "")


def t2_runtime():
    print(chr(10) + "=== T2. In the runtime ===")
    rt = te.rig(wonder=True, knowledge_path=os.path.join(tempfile.mkdtemp(), "k.json"), wonder_path=os.path.join(tempfile.mkdtemp(), "w.json"))
    kb = rt.wonder.kb
    with kb._lock:
        kb.terms["arm"] = {"term": "ARM", "definition": "a type of architecture for CPUs"}
        kb.terms["samsung flow"] = {"term": "Samsung Flow", "definition": "an app i use to display my phone on my pc"}
    check("a line that uses the word finds its definition; a line that does not finds nothing", rt._told_terms("what does ARM stand for") == [("ARM", "a type of architecture for CPUs")] and rt._told_terms("what is the weather") == []
          and rt._told_terms("is samsung flow running")[0][0] == "Samsung Flow" and rt._told_terms("the arm of the chair") == [("ARM", "a type of architecture for CPUs")], str(rt._told_terms("the arm of the chair")))
    parts = knowabout.gather(rt, "arm")
    check("'what do you know about ARM' includes what you told me, as a term", any(src == "what you told me, as a term" and "a type of architecture for CPUs" in t for src, t in parts), str(parts))
    rt._user_sentences = lambda: ["from google learn how to make sourdough bread", "from google learn how to make sourdough bread", "explain sourdough to me",
                                  "I baked sourdough yesterday", "I baked sourdough yesterday"]
    said = [t for src, t in knowabout.gather(rt, "sourdough") if src == "what you said"]
    check("what you said on a subject: only things said about it, once each -- never the requests (6 Dec live run quoted 'from google learn how to ...' twice)",
          said == ["“I baked sourdough yesterday”"], str(said))
    rt.brain.briefing_note = ""
    rt.say("that ignores my VC and what does ARM stand for")
    check("the model's briefing for that line carries the definition", "ARM = a type of architecture for CPUs" in str(getattr(rt.brain, "briefing_note", "")), str(getattr(rt.brain, "briefing_note", ""))[:200])


if __name__ == "__main__":
    t1_note()
    t2_runtime()
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
