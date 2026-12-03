"""tst_realclassifier.py -- the lines that were really said to ASH (27-29 Nov), through the real runtime with the REAL sentence encoder and classifier attached (the ordinary test rig has none, which
is how "check my memory" passed every test and then answered with the CPU and battery numbers on the real thing). Each line says which handler must take it; the language model must not.
Only what acts on the machine is faked. Run:  PYTHONIOENCODING=utf-8 python tests/tst_realclassifier.py     (loads the encoder: about 20 s)"""
import os
import re
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_modellast as tm  # noqa: E402

check = tw.check

# (the line as it was said, the handler that must take it)
REAL = [
    ("check my memory", "_hygiene_request"),
    ("clean up my memory", "_hygiene_request"),
    ("how to teach you a new concept", "_capability_request"),
    ("what can you do with concepts", "_capability_request"),
    ("what model are you running", "_selfknow_request"),
    ("what concepts do you know", "_selfmodel_request"),
    ("what do you know", "_memdesk_request"),   # the memory front desk owns the topic-less question now (it asks which store)
    ("show me the concept tree for you", "_selfmodel_request"),
    ("how do you make a coverage check", "_kept_request"),
    ("learn from this : C:\\no-such-folder\\kb", "_learn_request"),
    ("what did your learn about linux pipes", "_learn_request"),
    ("how to use linux pipes", "_kept_request"),
    ("what is linux pipes", "_kept_request"),
    ("what did you learn", "_learn_request"),
    ("test them", "_learn_request"),
    ("try a mix of faces", "_voice_command"),
    ("angry face", "_voice_command"),
    ("how does that map to what you have", "_learn_request"),
    ("how is it similar to your pipes", "_learn_request"),
    ("from google learn about Linux", "_learn_request"),
    ("which questions went to the model today", "_digest_request"),
    ("what went wrong today", "_digest_request"),
    ("run your tests", "_selftest_request"),
]


def rig_with_encoder():
    rt = tm.rig()
    from tools.shared_model import load
    from tools.classification import EMBEDDING_MODEL_NAME
    m = load(EMBEDDING_MODEL_NAME)
    rt.cfg.chooser_embed = lambda texts: m.encode(list(texts), normalize_embeddings=True)
    rt.cfg.chooser_dir = tempfile.mkdtemp()
    rt.cfg.life_dir = tempfile.mkdtemp()
    rt._memory_percent = lambda: 40.0
    rt._selftest_runner = lambda *a, **k: type("P", (), {"stdout": "1/1 files passed in 1s", "stderr": ""})()
    st = rt._learn_store()
    st.items["coverage check"] = {"summary": "Before saying a task is done, list what was asked and check each item against the result.", "source": "your folder kb", "at": 2}
    st.items["use linux pipes"] = {"summary": "A pipeline chains processes so the output of each feeds the next.", "source": "wikipedia", "at": 1}
    took = []
    for name in [n for n in dir(rt) if n.endswith("_request") or n in ("_voice_command", "_loose_command")]:
        fn = getattr(rt, name)

        def wrap(fn=fn, name=name):
            def w(*a, **k):
                r = fn(*a, **k)
                if r:
                    took.append(name)
                return r
            return w
        setattr(rt, name, wrap())
    return rt, took


def relations_part():
    print("\n=== R2. People and relationships, real encoder (29 Nov: 'show me the relationship tree for khalid' -> \"I don't know the relationship tree for Khalid\") ===")
    import tst_effects as te
    from tools.shared_model import load
    from tools.classification import EMBEDDING_MODEL_NAME
    m = load(EMBEDDING_MODEL_NAME)
    d = tempfile.mkdtemp()
    rt = te.rig(wonder=True, knowledge_path=os.path.join(d, "k.json"), wonder_path=os.path.join(d, "w.json"))
    rt.cfg.chooser_embed = lambda texts: m.encode(list(texts), normalize_embeddings=True)
    rt.cfg.chooser_dir = tempfile.mkdtemp()
    rt.brain.user = "Khalid"
    rt.ash.user = "Khalid"; rt.ash.user_aliases = {"Immortal"}          # the name they used before: still them
    rt.say("remember linda is my sister", source="console")
    for said in ["show me the relationship tree for khalid", "show me the 2nd degree relatives for immortal", "show me the relationship tree", "show me the family tree of linda"]:
        n, before = len(rt.ash.calls), len(rt.out)
        rt.say(said, source="console")
        reply = rt.out[-1] if len(rt.out) > before else ""
        check(f"{said!r} is answered from the people ASH was told about, no model", len(rt.ash.calls) == n and ("Two steps" in reply or "Nobody beyond" in reply or "only know" in reply or "Khalid" in reply or "Linda" in reply), f"{reply[:140]!r}")


def knowabout_part():
    print("\n=== R4. 'What do you know about X' across everything kept, real encoder ===")
    import tst_effects as te
    from tools.shared_model import load
    from tools.classification import EMBEDDING_MODEL_NAME
    m = load(EMBEDDING_MODEL_NAME)
    d = tempfile.mkdtemp()
    rt = te.rig(wonder=True, notes=True, notes_path=os.path.join(d, "n.json"), knowledge_path=os.path.join(d, "k.json"), wonder_path=os.path.join(d, "w.json"))
    rt.cfg.chooser_embed = lambda texts: m.encode(list(texts), normalize_embeddings=True)
    rt.cfg.chooser_dir = tempfile.mkdtemp()
    rt.cfg.life_dir = tempfile.mkdtemp()
    rt.brain.user = "Khalid"
    rt.say("remember linda is my sister", source="console")
    rt.say("remember that Linda likes green tea", source="console")
    rt._learn_store().items["linda's tea shop"] = {"summary": "A small shop Linda wants to open selling green tea.", "source": "your notes", "at": 1}
    n, before = len(rt.ash.calls), len(rt.out)
    rt.say("what do you know about linda", source="console")
    reply = rt.out[-1] if len(rt.out) > before else ""
    check("'what do you know about linda' merges the people, the notes and what was learned, no model", len(rt.ash.calls) == n and reply.startswith("About linda:") and "sister" in reply and "green tea" in reply and "learned" in reply, f"{reply[:300]!r}")
    n, before = len(rt.ash.calls), len(rt.out)
    rt.say("tell me everything about omar", source="console")
    check("nothing known about omar: it does not make something up (the line goes on to the other rules)", not (rt.out[-1] if len(rt.out) > before else "").startswith("About omar:"))


def main():
    print("\n=== R1. Real lines, real encoder ===")
    rt, took = rig_with_encoder()
    check("the real encoder is attached (a rig without one would prove nothing here)", rt.cfg.chooser_embed is not None)
    for said, want in REAL:
        took.clear()
        used, out = rt.say(said)
        check(f"{said[:55]!r} -> {want}, no model", not used and want in took, f"model={used} took={took} said={(out[-1] if out else '')[:100]!r}")
    print("\n=== R3. A learned concept beside ASH's own feature (29 Nov: asked three times) ===")
    for said in ["what are the similarity between them and your pipe tool", "how are linux pipes similar to your pipe tool", "compare linux pipes with your pipes"]:
        took.clear()
        used, out = rt.say(said)
        reply = out[-1] if out else ""
        check(f"{said[:60]!r} -> a comparison with what they share, no model", not used and "_learn_request" in took and "my pipes" in reply and "What they share:" in reply and "output" in reply, f"model={used} {reply[:260]!r}")
    print("\n=== R5. Follow-ups that need the last answer (27-29 Nov: 'what about now', 'what does that mean/eman') ===")
    took.clear()
    rt.say("what did you learn")
    used, out = rt.say("what does that mean")
    reply = out[-1] if out else ""
    check("'what does that mean' looks up a term of the last answer in what was learned, no model", not used and "_followup_request" in took and re.match(r"^[\w -]+: ", reply) is not None and ("pipeline" in reply.lower() or "pipe" in reply.lower()), f"model={used} took={took} {reply[:200]!r}")
    used, out = rt.say("what does that eman")
    check("a mis-typed 'eman' is the same question", not used and out and (re.match(r"^[\w -]+: ", out[-1]) is not None or "Which part" in out[-1]) and ("pipeline" in out[-1].lower() or "pipe" in out[-1].lower() or "Which part" in out[-1]), f"model={used} {(out[-1] if out else '')[:160]!r}")
    rt.say("what is 6 times 7 then double that")
    took.clear()
    used, out = rt.say("what about now")
    check("'what about now' asks the last question again, no model", not used and out and "84" in out[-1], f"model={used} took={took} {(out[-1] if out else '')[:120]!r}")
    print("\n=== R6. 'How would you ...' said without doing it (28 Nov: the model described a browser's address bar) ===")
    for said, want in [("how would you search a youtube video", "search for"), ("what would you do if I said open chrome", "directly"), ("what happens if I say shutdown", "directly"),
                       ("how would you find my lease, summarize it and save it as a note", "wait for your yes"), ("how would you teleport to mars", "language model")]:
        took.clear()
        used, out = rt.say(said)
        reply = out[-1] if out else ""
        check(f"{said[:62]!r} -> {want!r}, nothing run, no model", not used and "_dryrun_request" in took and want in reply, f"model={used} took={took} {reply[:200]!r}")
    print("\n=== R7. Typos and mishearings, real encoder (they reached the model or the wrong rule) ===")
    for said, want in [("chek my memory", "_hygiene_request"), ("claen up my memory", "_hygiene_request"), ("how to tecah you a new conecpt", "_capability_request"),
                       ("what did you lern about linux pipes", "_learn_request"), ("wat model are you runing", "_selfknow_request")]:
        took.clear()
        used, out = rt.say(said)
        check(f"{said!r} -> {want}, no model", not used and want in took, f"model={used} took={took} {(out[-1] if out else '')[:100]!r}")
    relations_part()
    knowabout_part()
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
