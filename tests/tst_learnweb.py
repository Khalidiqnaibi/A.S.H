"""tst_learnweb.py -- learning something ASH has never seen: the problem is broken into concepts; each is checked against the user's own history first, else googled (or queued with no
connection and done when the network is back); each is saved with a skill that goes to the same search; then 'is that right?' -- a no forgets what was just saved. Fakes only: nothing is
searched, saved to the user's skills or written outside a temp folder. Also: the life-presence step really runs on the tick (a same-named method had shadowed it). Offline.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_learnweb.py"""
import inspect
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
from src.daemon.learn import learnweb as lw  # noqa: E402

check = tw.check


def main():
    print("\n=== L1. Reading the ask, breaking the problem ===")
    check("'learn how to ...' is read", lw.parse("Learn how to make a thumbnail in photoshop from google") == "make a thumbnail in photoshop", str(lw.parse("Learn how to make a thumbnail in photoshop from google")))
    check("other ways of asking", lw.parse("go and learn about rigging in blender") == "rigging in blender" and lw.parse("teach yourself how to solder") == "solder")
    check("'From Google, learn how to ...' (28 Nov, said three times, went to the model)", lw.parse("From Google, learn how to open Discord and type in it.") == "open Discord and type in it"
          and lw.parse("From Google, learn how to open a YouTube video.") == "open a YouTube video", str(lw.parse("From Google, learn how to open a YouTube video.")))
    check("'learn from Google how to ...'", lw.parse("Ash, Learn from Google how to chunk tasks to smaller tasks.") == "chunk tasks to smaller tasks")
    check("a plain sentence is not an ask", lw.parse("I learned something today") is None and lw.parse("what time is it") is None)
    check("concepts: the task and the tool", lw.concepts("make a thumbnail in photoshop") == ["make a thumbnail", "photoshop"], str(lw.concepts("make a thumbnail in photoshop")))
    check("a list is split, capped at five", lw.concepts("python, flask, docker, redis, celery and nginx and git") == ["python", "flask", "docker", "redis", "celery"])

    print("\n=== L2. The method ===")
    d = tempfile.mkdtemp()
    st = lw.Store(os.path.join(d, "learned.json"), clock=lambda: 1000.0)
    taught = []
    hist = lambda c: ["you wrote: photoshop layers, then export as png"] if c == "photoshop" else []
    web = lambda c: "A thumbnail is made by opening the canvas, adding text, and exporting it." if "thumbnail" in c else ""
    out = lw.learn("make a thumbnail in photoshop", st, web, hist, teach=taught.append)
    check("your own history comes first, the web fills the rest", out["from_history"] == ["photoshop"] and out["from_web"] == ["make a thumbnail"] and not out["queued"], str(out))
    check("each concept is saved with where it came from", st.items["photoshop"]["source"] == "your own history" and st.items["make a thumbnail"]["source"] == "google")
    check("and a skill that goes to the same search", sorted(t["phrase"] for t in taught) == ["make a thumbnail", "photoshop"] and taught[0]["steps"][0]["do"] == "search")
    check("what it says ends by asking", lw.say(out).endswith("to drop it.") and "make a thumbnail -- A thumbnail is made by opening the canvas" in lw.say(out) and "(the web)" in lw.say(out) and "(what you did yourself)" in lw.say(out), lw.say(out))
    check("it survives a restart", lw.Store(os.path.join(d, "learned.json")).items.keys() == st.items.keys())
    print("\n=== L3. Offline: queued, done later ===")
    def down(c):
        raise OSError("no network")
    st2 = lw.Store(os.path.join(d, "l2.json"), clock=lambda: 1.0)
    out = lw.learn("rigging in blender", st2, down, lambda c: [], teach=taught.append)
    check("no connection: queued and said so", out["queued"] == ["rigging", "blender"] and "queued" in lw.say(out) and st2.queue == ["rigging", "blender"], lw.say(out))
    check("no fetch at all (privacy on) queues too", lw.learn("solder", lw.Store(None), None, lambda c: [])["queued"] == ["solder"])
    done = lw.drain(st2, lambda c: "A short explanation of " + c, teach=taught.append)
    check("when the network is back the queue is done", done == ["rigging", "blender"] and not st2.queue and "rigging" in st2.items, str(done))
    check("the status lists what it learned", "rigging" in st2.status() and lw.Store(None).status().startswith("Nothing learned"))
    check("forget removes it", lw.forget(st2, ["rigging"]) == 1 and "rigging" not in st2.items)
    check("snippets are read from a results page", lw.snippet_from_html('<a class="result__snippet" href="x">Use <b>layers</b> &amp; text</a>') == "Use layers & text")
    check("the method is in steps", len(lw.METHOD) == 5 and lw.asks_method("how do you learn from google") and lw.asks_status("what are you learning"))

    print("\n=== L3b. Online but the search came back empty is not 'offline' (28 Nov) ===")
    calls = []

    def fake_get(url, timeout):
        calls.append(url)
        if "duckduckgo" in url:
            return 202, "<html>anomaly</html>"
        if "bing.com" in url:
            return 200, '<li class="b_algo"><h2>t</h2><p class="b_lineclamp2">May 13, 2015 &#0183; Break a big task into steps you can finish in one sitting.</p></li>'
        return 200, "{}"
    from src.daemon.agenda import net as _net
    real_get, real_online = lw._get, lw.is_online
    _clear = lambda: _net._state.__setitem__("mem", {})
    lw._get = fake_get
    try:
        _clear()
        got = lw.web_fetch("chunk tasks")
        check("DuckDuckGo's bot check falls through to Bing, and the date is dropped", got == "Break a big task into steps you can finish in one sitting." and any("duckduckgo" in c for c in calls) and any("bing.com" in c for c in calls), f"{got!r} {calls}")

        def only_wiki(url, timeout):
            if "wikipedia" in url:
                return 200, '{"query":{"search":[{"title":"Chunking","snippet":"a <span class=\\"searchmatch\\">task</span> method"}]}}'
            return 200, ""
        lw._get = only_wiki
        _clear()
        check("and then to Wikipedia", lw.web_fetch("chunking") == "Chunking: a task method", lw.web_fetch("chunking"))
        lw._get = lambda url, timeout: (200, "")
        _clear()
        out = lw.learn("chunk tasks", lw.Store(None), lw.web_fetch, lambda c: [])
        check("the web answered and had nothing: said so, NOT queued as offline", out["empty"] == ["chunk tasks"] and not out["queued"] and "reached the web" in lw.say(out), str(out))

        def dead(url, timeout):
            raise lw.NoConnection("no route")
        lw._get = dead
        _clear()
        out = lw.learn("chunk tasks", lw.Store(None), lw.web_fetch, lambda c: [])
        check("no network at all: queued, and said so", out["queued"] == ["chunk tasks"] and not out["empty"] and "no connection" in lw.say(out).lower(), str(out))
    finally:
        lw._get, lw.is_online = real_get, real_online
    check("Bing snippets are read", lw.snippet_from_bing('<li class="b_algo"><p class="b_lineclamp3">Plain words about a thing that is long enough to count.</p></li>').startswith("Plain words"))

    print("\n=== L3c. What was learned is SHOWN, and 'tell me what you learned' is said in the same breath (30 Nov) ===")
    gs = {"logic gates": ("A logic gate is a device that performs a Boolean function. It takes one or more binary inputs and produces one output. Gates are built from transistors.", "google")}
    one = {"concepts": ["logic gates"], "saved": ["logic gates"], "from_web": ["logic gates"], "from_history": [], "queued": [], "empty": [], "rejected": [], "gists": gs}
    check("the confirmation shows the first sentence and where it came from, and asks", lw.say(one) == "Kept: logic gates -- A logic gate is a device that performs a Boolean function. (the web). Say “no” to drop it.", lw.say(one))
    loose = dict(one, gists={"logic gates": ("a thing", "google")})
    check("a short or loose match is FLAGGED (not sure) and asked about, while a good one is kept and said once", lw.say(loose).startswith("I learned: logic gates -- a thing (the web).") and "I'm not sure about logic gates" in lw.say(loose) and "Is that right?" in lw.say(loose)
          and lw.confident("logic gates", gs["logic gates"][0], "google") and lw.confident("x", "y", "my offline knowledge pack") and not lw.confident("logic gates", "Search the world's information, including webpages, images, videos and more. Google has many special features.", "google"), lw.say(loose))
    told = lw.say(one, tell=True)
    check("told: all of it, no question", told.startswith("Here's what I learned: logic gates -- A logic gate is a device") and "built from transistors" in told and "Is that right" not in told, told)
    for said, want in (("logic gates and tell me what you learned", ("logic gates", True)), ("logic gates, then tell me about it", ("logic gates", True)), ("push down automata and explain it to me", ("push down automata", True)),
                       ("use linux pipes", ("use linux pipes", False)), ("how to tell time and set a clock", ("how to tell time and set a clock", False))):
        check(f"split: {said!r}", lw.split_tell(said) == want, str(lw.split_tell(said)))

    print("\n=== L4. In the runtime ===")
    import tst_modellast as tm

    def rig(fetch):
        rt = tm.rig()
        rt.cfg.life_dir = tempfile.mkdtemp()
        rt._learn_fetch = lambda: fetch
        rt._learn_history = lambda c: []
        rt.cfg.skills_path = os.path.join(tempfile.mkdtemp(), "skills.json")
        return rt
    rt = rig(lambda c: "Something about " + c)
    used, said = rt.say("learn how to make a thumbnail in photoshop")
    import time as _t1
    for _ in range(60):                                   # the lookup runs beside the loop and its result follows the acknowledgement
        if getattr(rt, "_learn_pending", None):
            break
        _t1.sleep(0.1)
    check("learned by rule, no model, and asked if right", not used and getattr(rt, "_learn_last", None) and lw.say(rt._learn_last[0]).endswith("to drop it.") and sorted(rt._skills_obj().skills) == ["make a thumbnail", "photoshop"], f"{used} {said} {sorted(rt._skills_obj().skills)}")
    used, said = rt.say("no")
    check("a no forgets them", said and said[-1].startswith("Okay -- forgot 2"), f"{said}")
    rt = rig(down)
    used, said = rt.say("go and learn about rigging in blender")
    import time as _t0
    for _ in range(50):                                     # the lookup runs beside the loop when the network is up: wait for it, as a person would
        if "rigging" in rt._learn_store().queue and not rt.jobs.active():
            break
        _t0.sleep(0.1)
    check("offline it queues and says so", not used and "rigging" in rt._learn_store().queue and (said and ("queued" in said[-1] or "Looking that up" in said[-1])), f"{used} {said}")
    used, said = rt.say("what are you learning")
    check("the queue is listed", said and "rigging" in said[-1], f"{said}")
    used, said = rt.say("what are you doing")
    check("'what are you doing' says what is waiting to be learned", not used and said and "Waiting for a connection to learn" in said[-1] and "rigging" in said[-1], f"{used} {said}")
    print("\n=== L5. What it found, said with substance; a link and a comparison are not concepts (28 Nov) ===")
    check("a link is read, not googled as a phrase", lw.concepts("from this video: https://youtu.be/7PjAXqTPYPg?si=abc") == [], str(lw.concepts("from this video: https://youtu.be/7PjAXqTPYPg?si=abc")))
    check("'how they are similar to your pipe feature' is about ASH, not something to look up", lw.concepts("use linux pipes, how they are similar to your pipe feature") == ["use linux pipes"], str(lw.concepts("use linux pipes, how they are similar to your pipe feature")))
    st = lw.Store(None)
    st.items["linux pipes"] = {"summary": "A pipe sends the output of one command to the next.", "source": "the web", "at": 1}
    check("the status says what each concept is and where it came from", "linux pipes (the web): A pipe sends" in st.status(), st.status())
    for t in ["what did you find", "what concepts did you learn", "what did you learn", "anything new you picked up"]:
        check(f"{t!r} asks for what was learned (once something was)", lw.asks_status(t, active=True))
    check("but not before anything was, and not a file search or a how", not lw.asks_status("what did you find", active=False) and not lw.asks_status("what files did you find", active=True) and not lw.asks_status("how did you learn that", active=True))
    rt = rig(lambda c: "A pipe sends one command's output to the next, as in " + c + ".")
    used, said = rt.say("learn how to use linux pipes")
    used, said = rt.say("what did you find")
    check("in the runtime 'what did you find' is answered from what it learned, no model", not used and said and "linux pipes" in said[-1] and "A pipe sends" in said[-1], f"{used} {said}")
    rt = rig(lambda c: "")
    rt._learn_history = type(rt)._learn_history.__get__(rt)
    rt.notes = None
    check("the request that started it is not 'your own history'", rt._learn_history("linux") == [], str(rt._learn_history("linux")))
    print("\n=== L6. No connection, and it still knows something: the offline knowledge pack ===")
    check("the pack holds a concept by its title or an alias, whole words", "output of one command" in lw.pack_lookup("use linux pipes") and lw.pack_lookup("pipes") and not lw.pack_lookup("photoshop") and not lw.pack_lookup("gitar lessons"))
    st3 = lw.Store(None)
    out = lw.learn("how to use linux pipes", st3, None, lambda c: [], None)
    check("offline, a concept in the pack is learned from it and also queued for the web", out["from_pack"] == ["use linux pipes"] and "use linux pipes" in st3.queue and st3.items["use linux pipes"]["source"] == "my offline knowledge pack", str(out))
    check("and said so", "use linux pipes -- " in lw.say(out) and "(my offline pack)" in lw.say(out), lw.say(out))
    out = lw.learn("rigging in blender", lw.Store(None), None, lambda c: [], None)
    check("a concept it knows nothing of is still only queued", out["queued"] and not out["from_pack"], str(out))
    rt = rig(down)
    used, said = rt.say("learn how to use linux pipes")
    import time as _t
    for _ in range(40):
        if "use linux pipes" in rt._learn_store().items:
            break
        _t.sleep(0.1)
    check("in the runtime, offline: learned from the pack, by rule, no model", not used and rt._learn_store().items.get("use linux pipes", {}).get("source") == "my offline knowledge pack", f"{used} {said} {rt._learn_store().items}")
    from src.daemon import ambient
    src = inspect.getsource(ambient.AmbientRuntime._social_step)
    check("the life-presence step is on the tick (it was shadowed by the camera step of the same name)", "_life_presence_step" in src and "_study().tick" in src)
    check("the two steps are different methods", ambient.AmbientRuntime._life_presence_step is not ambient.AmbientRuntime._presence_step)

    print("\n=== L9. Something to do is learned as steps, not a definition (5 Dec 23:13) ===")
    d = tempfile.mkdtemp()
    st = lw.Store(os.path.join(d, "learned.json"), clock=lambda: 1000.0)
    defn = lambda c: "Inspiron laptops: Dell Inspiron laptops are a discontinued consumer-oriented line of laptop computers."
    out = lw.learn("fix laptops", st, defn, lambda c: [])
    check("a product line is not kept as how to fix laptops", "fix laptops" not in st.items and "fix laptops" in out["rejected"], str(out))
    steps = lambda c: "To fix a laptop that won't start, unplug it, remove the battery, then hold the power button for 30 seconds."
    out = lw.learn("fix laptops", st, steps, lambda c: [])
    check("instructions are kept", "fix laptops" in st.items, str(out))
    out = lw.learn("linux pipes", st, lambda c: "A pipeline in Unix connects the output of one command to the input of the next.", lambda c: [])
    check("something to know is still learned from a definition", "linux pipes" in st.items, str(out))

    print("\n=== The list: no junk, no number or file names, no cut sentences ===")
    ls = lw.Store(os.path.join(tempfile.mkdtemp(), "l.json"))
    ls.items["youtube.py"] = {"summary": "a YouTube video is a type of video on YouTube", "source": "your own history", "at": 3}
    ls.items["3.6K"] = {"summary": "Some transcript piece", "source": "video", "at": 2}
    ls.items["sourdough"] = {"summary": "Bread made with a starter. It is left to rise for hours before baking in a hot oven until golden.", "source": "wikipedia", "at": 1}
    st_line = ls.status()
    check("a file name, a number and a chat-made lesson are not listed", "youtube.py" not in st_line and "3.6K" not in st_line and "sourdough" in st_line, st_line)
    check("the gist ends at a sentence, not mid-word", "Bread made with a starter." in st_line and "hot oven" not in st_line, st_line)
    check("names: numbers and files are bad, subjects are not", lw.bad_name("3.6K") and lw.bad_name("(2) 12:30") and lw.bad_name("youtube.py") and not lw.bad_name("sourdough") and not lw.bad_name("Python 3"))

    check("a tab title becomes a lesson name: no '(2)', no '- YouTube', never a number",
          lw.clean_title("(2) The Modular Architecture of Intelligence - YouTube") == "The Modular Architecture of Intelligence" and lw.clean_title("3.6K", "youtube.com") == "youtube.com"
          and lw.clean_title("", "host") == "host")
    from src.daemon.nlu import front
    check("what you told me: a statement is a telling; a request, or ASH's own words quoted back, is not",
          front.is_telling("My brother likes chess.") and not front.is_telling("Recommend me videos about my conspiracy theory")
          and not front.is_telling("About my conspiracy theory I told you about") and not front.is_telling("I said: hello"))

    print("\n=== Today, and forgetting one lesson (189 in ideas-2026-12-06-more.md) ===")
    import tst_modellast as tm
    rt = tm.rig()
    st = rt._learn_store()
    st.items["sourdough"] = {"summary": "Bread made with a starter.", "source": "wikipedia", "at": rt.clock()}
    st.items["linux pipes"] = {"summary": "Chains processes.", "source": "wikipedia", "at": rt.clock() - 3 * 86400}
    used, said = rt.say("what did you learn today")
    check("'what did you learn today' is today's lessons only", not used and said and said[-1].startswith("Today I learned sourdough") and "linux" not in said[-1], f"{used} {said}")
    used, said = rt.say("forget what you learned about sourdough")
    check("'forget what you learned about X' drops that lesson", not used and said and said[-1] == "Forgot what I learned about sourdough." and "sourdough" not in st.items, f"{used} {said}")
    used, said = rt.say("forget what you learned about cheese")
    check("a lesson it does not hold: said, with what it does hold", said and "haven't learned anything about cheese" in said[-1] and "linux pipes" in said[-1], str(said))
    used, said = rt.say("what did you learn today")
    check("nothing today: said, pointing at the older ones", said and said[-1] == "Nothing new today. I hold 1 lesson from before -- say “what did you learn” for it.", str(said))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
