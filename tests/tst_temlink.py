"""tst_temlink.py -- the where-engine connected to what ASH does (src/daemon/learn/temlink.py, phase C of
documentation/design-2026-12-08-hippocampus-tem.md): relations never said worked out from the ones that were and offered as a
guess; "where were we"; what usually comes after an app; what came after a part of something read; a skill that went differently;
what it has mapped; forgetting one map; and ASH_TEM=0 leaving everything as it was. Fake hands only.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_temlink.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["ASH_BRAIN_STATE"] = tempfile.mkdtemp()
os.environ.setdefault("ASH_NO_VIDEO_TOOLS", "1")
import tst_wondering as tw  # noqa: E402
import tst_modellast as tm  # noqa: E402
from src.daemon.learn import temlink  # noqa: E402

check = tw.check


def main():
    print("\n=== C1. People: a relation never said, worked out and offered as a guess ===")
    rt = tm.rig()
    rt.cfg.life_dir = tempfile.mkdtemp()
    kb = rt.wonder.kb
    kb.store_relation("Sara", role="sister")
    kb.store_between("Lina", "Sara", "Lina is Sara's daughter")
    kb.store_relation("Omar", role="brother")
    kb.store_between("Omar", "Ali", "cousins")
    used, said = rt.say("who is Lina to me?")
    check("'who is Lina to me': I think she is your niece, with the path", not used and said and said[-1].startswith("I think Lina is your niece")
          and "Sara" in said[-1] and said[-1].endswith("Is that right?"), str(said))
    used, said = rt.say("why did you say that?")
    check("'why?' says it was worked out by rule", said and "worked it out" in said[-1] and "not by the language model" in said[-1], str(said))
    rt.say("who is Lina to me?")
    used, said = rt.say("yes")
    check("a yes keeps it as told", said and "Lina is your niece" in said[-1] and kb.people["lina"]["relation"] == "niece", f"{said} {kb.people.get('lina')}")
    used, said = rt.say("how is Ali related to me?")
    check("Ali, my brother's cousin, is my cousin", said and said[-1].startswith("I think Ali is your cousin"), str(said))
    used, said = rt.say("no, he's my friend")
    check("'no, he's my friend' corrects it, and keeps the right one", said and "not your cousin" in said[-1] and kb.people["ali"]["relation"] == "friend", f"{said} {kb.people.get('ali')}")
    kb.store_between("Omar", "Zaid", "cousins")
    used, said = rt.say("who is Zaid to me?")
    used, said2 = rt.say("no")
    used, said3 = rt.say("who is Zaid to me?")
    check("a plain no: that guess is not offered again for that person", said and "your cousin" in said[-1] and said2 and said2[-1].startswith("Okay, not your cousin")
          and not any("I think Zaid" in s for s in said3), f"{said} {said2} {said3}")
    used, said = rt.say("who is Sara to me?")
    check("someone said outright is left to the people memory", not any("I think" in s for s in said), str(said))
    lk = rt._tem_link()
    kb.store_relation("Maya", role="sister")
    kb.store_between("Noor", "Maya", "Noor is Maya's son")
    lk.sync_people(kb)
    q = lk.question()
    check("a free moment's question from a gap", q and "Noor your nephew" in q and "you never said" in q, str(q))

    print("\n=== C1b. Who is X's relation ===")
    kb.store_relation("Afif", role="father")
    kb.store_relation("Linda", role="sister")
    used, said = rt.say("who is Afif's daughter?")
    check("Afif's daughter is Linda, your sister -- from the people map, not Wikipedia", said and "Linda, your sister" in said[-1] and "Wikipedia" not in said[-1], str(said))
    used, said = rt.say("Afif's son is Hadi")
    check("a stated relative is kept as a link and not answered as a question", said and said[-1].startswith("Got it -- Afif's son is Hadi"), str(said))
    used, said = rt.say("who is Afif's son?")
    check("and asked back", said and "Hadi" in said[-1], str(said))

    print("\n=== C2. The conversation: where were we ===")
    lk.trail.clear()
    lk.topic("click youtube", [])
    lk.topic("press escape", [])
    lk.topic("a b", [])
    for noise in ("huh yo", "breath f11", "uh um okay"):
        lk.topic(noise, [])
    from src.daemon.learn.temlink import misheard_topic
    check("mishearings are not subjects", all(misheard_topic(n) for n in ("huh yo", "breath f11", "uh um okay")) and not misheard_topic("black holes") and not misheard_topic("raspberry pi"))
    check("a command or a mishearing is not a conversation subject", not lk.trail)
    lk.topic("black holes", [])
    lk.topic("dinner plans", ["black holes"])
    used, said = rt.say("what were we talking about before this?")
    check("'what were we talking about before this' goes back to the subject before this one", said and said[-1] == "We were on black holes.", str(said))

    print("\n=== C3. The computer: what usually comes after an app ===")
    for _ in range(5):
        for app in ("code.exe", "chrome.exe", "slack.exe"):
            lk.window(app)
    used, said = rt.say("what do I usually open after code?")
    check("after VS Code: Chrome, then Slack, counted", said and said[-1].startswith("After code you usually open chrome") and "then slack" in said[-1], str(said))
    p = lk.next_app()
    check("and what comes next now is predicted", p is not None and p.obs == "code", str(p))
    check("a private window is not mapped", lk.window("bank.exe", private=True) is None and "bank" not in lk.engine.envs["pc:general"].nodes)

    print("\n=== C4. Something read or watched, in order ===")
    lk.sequence("video", "Can we build an artificial hippocampus", ["The position module tracks where you are.", "The memory module binds what and where.",
                                                                      "Grid cells emerge from prediction."])
    used, said = rt.say("what did he say right after the memory module?")
    check("what came right after a part", said and "Grid cells emerge" in said[-1], str(said))
    used, said = rt.say("what came before the part about grid cells?")
    check("and right before", said and "binds what and where" in said[-1], str(said))

    print("\n=== C5. Skills, status, forgetting, the switch ===")
    steps = [{"do": "open_app", "app": "notepad"}, {"do": "press", "keys": ["ctrl", "s"]}]
    lk.skill_ran("save note", steps, {"ok": True})
    check("a skill that fails where it worked before is said", lk.skill_ran("save note", steps, {"ok": False, "step": 1}) == "That went differently from before: step 2 worked the other times.")
    used, said = rt.say("what have you mapped?")
    check("what it has mapped, per kind", said and said[-1].startswith("What I've mapped") and "people:" in said[-1] and "pc:" in said[-1], str(said))
    lk.window("code.exe", "thesis")
    check("a project with a few switches has no map of its own yet", "pc:thesis" not in lk.engine.envs)
    for i in range(24):
        lk.window(("notepad.exe", "calc.exe")[i % 2], "thesis")
    lk.window("code.exe", "thesis")
    used, said = rt.say("forget what happened in thesis")
    check("forgetting one map", said and said[-1].startswith("Forgotten") and "pc:thesis" not in lk.engine.envs, str(said))
    check("nothing speaks before it has been right often enough", not lk.may_speak("pc") or lk.engine.accuracy("pc")[1] >= temlink.MIN_PREDICTIONS)
    lk.save()
    back = temlink.Link(os.environ["ASH_BRAIN_STATE"], prior=False)
    bk = temlink.Link(os.environ["ASH_BRAIN_STATE"])
    bk._prior()
    check("the made-up families are not saved (the file is small), and the rules still stand after a restart",
          os.path.getsize(lk.engine.path) < 400_000 and len(bk.engine.families["people"].trusted_rules("cousin")) >= 100, str(os.path.getsize(lk.engine.path)))
    check("it all survives a restart, what was refused included", back.engine.envs.get("pc:general") is not None and ("zaid", "cousin") in back.rejected)
    sleep = lk.sleep()
    check("sleep scores every map again", sleep["checked"] > 0, str(sleep))
    check("the shadow log has what it expected and what happened", os.path.exists(lk.shadow_path))
    print("\n=== C6. Routes, running ahead, anticipation, the day, analogy, a free moment's question ===")
    used, said = rt.say("how are Noor and Lina connected?")
    check("how two people are connected, by the shortest chain", said and "Noor is Maya's son" in said[-1] and "Lina" in said[-1], str(said))
    check("running ahead: from code (the thesis switch is on the computer's one map too), chrome, then slack", lk.next_apps(n=2) == ["chrome", "slack"], str(lk.next_apps(n=2)))
    from src.daemon.agenda import anticipate
    a = anticipate.Anticipator(clock=lambda: 1e9)
    n = a.step(anticipate.AnticipationContext(now=1e9, next_app=("chrome", "after code, 5 times")))
    check("anticipation offers what usually comes next, with why", n is not None and n.say == "You usually open chrome next (after code, 5 times). Open it?", str(n and n.say))
    import datetime as _dt
    mon = _dt.datetime(2026, 12, 7, 9, 30).timestamp()
    for wk in range(4):
        lk.day(mon + wk * 7 * 86400, "email")
        lk.day(mon + wk * 7 * 86400 + 3600, "coding")
    lk.engine.score["day"] = __import__("collections").deque([1] * 30, maxlen=100)
    check("the day: at 9 on a Monday you're usually on email", lk.day_expect(mon + 28 * 86400, "gaming") == "email" and lk.day_expect(mon + 28 * 86400, "email") is None)
    sk = rt._skills_obj()
    sk.teach({"phrase": "search youtube for topic", "slots": ["topic"], "steps": [{"do": "open_url", "url": "https://youtube.com"}, {"do": "type", "text": "$topic"}]})
    an = lk.analogy("search spotify for jazz", sk.skills)
    check("a skill by analogy: the site swapped, the rest the same", an and an["phrase"] == "search spotify for topic" and an["steps"][0]["url"] == "https://spotify.com", str(an))
    check("not by analogy when the word is not in the steps, or is a little word", lk.analogy("search my for jazz", sk.skills) is None and lk.analogy("find youtube for jazz", sk.skills) is None)
    kb.store_relation("Hind", role="sister")
    kb.store_between("Rami", "Hind", "Rami is Hind's son")
    q = rt._tem_gap(None, rt.clock())
    check("a free moment asks about a gap", q and "Rami your nephew" in q[0], str(q))
    check("and the answer keeps it", rt._tem_gap_answer("yes", rt.clock()) == "Got it -- Rami is your nephew." and kb.people["rami"]["relation"] == "nephew")
    ps = rt._passages()
    ps.add_document("Notes on memory", "notes.txt", [(1, "Sleep moves memories to cortex. Replay is interleaved. Old and new are mixed.")])
    used, said = rt.say("what comes after the part about replay is interleaved?")
    check("a document read is in order too", said and "Old and new are mixed" in said[-1], str(said))

    ps.add_document("Pipes talk", "https://example.test/v", [(1, "Welcome to this talk about pipes."), (3, "The important thing is that grep filters lines by a pattern. Remember that.")], note="video")
    ans = rt._lesson_say(("pipes talk", {"summary": "A talk about pipes in the shell and what they do for you.", "source": "the video's captions"}), "what did he say about grep filtering lines")
    check("a lesson is answered from the relevant part of what was kept, with where", ans.startswith("The important thing is that grep filters lines by a pattern.") and "minute 3" in ans, ans)
    plain = rt._lesson_say(("pipes talk", {"summary": "A talk about pipes.", "source": "the video's captions"}), "what did he say about kayaks")
    check("with nothing relevant kept, the lesson's own text is given", plain.startswith("pipes talk:"), plain)

    print("\n=== C7. One door: recall, the world model, places ===")
    used, said = rt.say("pull up everything on chrome")
    check("'everything on chrome' says where it was seen", said and "used on your computer" in said[-1], str(said))
    from daemon.memory.knowledge_base import KnowledgeBase
    w = KnowledgeBase(rt)
    check("the world model asks the same engine", "pc:general" in w.where("slack") and w.next("pc:general", "switch_app") is not None)
    lk.place("arrive", "home")
    lk.place("arrive", "office-wifi")
    check("places moved between are a map too", lk.engine.envs["place:home"].has_edge("home", "arrive", "office-wifi"))

    print("\n=== C8. When did we talk about something like this (by meaning) ===")
    import numpy as np

    def emb(texts):                               # a stand-in encoder: a bag of word vectors, so shared words mean shared meaning
        out = []
        for t in texts:
            v = np.zeros(384, dtype=np.float32)
            for w in str(t).lower().split():
                v += np.random.default_rng(abs(hash(w.rstrip("s"))) % (2 ** 32)).standard_normal(384).astype(np.float32)
            out.append(v)
        return out
    rt.cfg.chooser_embed = emb
    lk.topic("the physics of black holes", ["dinner plans"], vec=emb(["the physics of black holes"])[0])
    used, said = rt.say("when did we last talk about black holes?")
    check("found by meaning, with the day", said and said[-1].startswith("We talked about the physics of black holes on "), str(said))

    os.environ["ASH_TEM"] = "0"
    rt2 = tm.rig()
    used, said = rt2.say("where were we?")
    check("ASH_TEM=0: the engine is off and nothing of it answers", rt2._tem_link() is None and not any("We were on" in s for s in said), str(said))
    os.environ.pop("ASH_TEM")
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
