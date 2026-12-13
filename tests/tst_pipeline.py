"""tst_pipeline.py -- things ASH can already do, chained like a Unix pipe: each stage's output feeds the next. Typed stages, joined by commas / 'then' / '|';
read-only pipes just run, the first stage that changes something is read back and asked about once; 'in the background', 'what are you doing?', 'stop that'.
Everything is a fake context: nothing is searched, opened, copied or written. Offline.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_pipeline.py"""
import os
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
from src.daemon.nlu import pipeline as pl  # noqa: E402

check = tw.check

LEASE = ("The lease runs for twelve months from the first of March. Rent is due on the first of each month by bank transfer. "
         "Pets are allowed only with the written consent of the landlord, and a deposit of 200 pounds applies. "
         "The tenant must give two months notice before leaving. Repairs under fifty pounds are the tenant's cost. "
         "The landlord may inspect the flat with 24 hours notice.")


class Fake(pl.Ctx):
    def __init__(self, files=("C:/docs/lease.pdf",), page=LEASE, gate=None):
        self.files, self.page, self.notes, self.copied, self.opened, self.gate = list(files), page, [], [], [], gate

    def find_files(self, q):
        return list(self.files)

    def read_file(self, path):
        return LEASE

    def search_open(self, q):
        self.opened.append(q)
        return True

    def read_page(self):
        return self.page

    def memory(self, q):
        return "kept: " + q

    def lesson(self, q):
        return "From the talk: grep filters lines by a pattern." if "pipes" in q else ""

    def note(self, text):
        self.notes.append(text)
        return True

    def remember(self, name, text):
        self.notes.append(f"{name}={text}")
        return True

    def copy(self, text):
        self.copied.append(text)
        return True


def run(text, ctx):
    p = pl.parse(text)
    stages = p["parallel"][0]
    r = pl.Run(1, text, stages)
    return pl.run_stages(ctx, r, pause=lambda s: None), r


def main():
    print("\n=== P1. Reading a pipe: stages found by what they do ===")
    p = pl.parse("Find the lease, summarize it, and tell me what it says about pets.")
    names = [s.name for s in p["parallel"][0]] if p else None
    check("find -> summarize -> about", names == ["find_files", "summarize", "about"], str(names))
    p = pl.parse("find the lease | read it | summarize it")
    check("the | syntax is the same pipe", p and [s.name for s in p["parallel"][0]] == ["find_files", "read_file", "summarize"], str(p))
    p = pl.parse("Search Google for pygame sprites, read the first result and save it as a note")
    check("search -> read the page -> note", p and [s.name for s in p["parallel"][0]] == ["search_web", "read_page", "note"] and p["parallel"][0][0].arg == "pygame sprites", str(p))
    check("a single request is not a pipe", pl.parse("find the lease") is None and pl.parse("what time is it") is None and pl.parse("I like jazz and blues") is None)
    p = pl.parse("search for pygame sprites and then summarize it in the background")
    check("'in the background' is read", p and p["background"], str(p))
    p = pl.parse("find the lease and summarize it meanwhile search for cats and read the page")
    check("'meanwhile' splits two pipes that run together", p and len(p["parallel"]) == 2, str(p))

    print("\n=== P2. Types: what one gives, the next takes ===")
    st = pl.parse("summarize it, copy it")["parallel"][0]
    check("a pipe that starts with nothing to work on is said so before it runs", pl.check_types(st) is not None)
    st = pl.parse("find the lease, summarize it")["parallel"][0]
    check("files feed a text stage (the first file is read: an adapter)", pl.check_types(st) is None)
    st = pl.parse("search for cats, summarize it")["parallel"][0]
    check("a page feeds a text stage (the page is read)", pl.check_types(st) is None)
    st = pl.parse("find the lease, copy it, summarize it")["parallel"][0]
    check("a stage that gives nothing cannot feed the next", pl.check_types(st) is not None and "stage 3" in pl.check_types(st), str(pl.check_types(st)))

    print("\n=== P3. Running ===")
    out, r = run("find the lease, summarize it, tell me what it says about pets", Fake())
    check("the answer is the lease's own sentence on pets", "Pets are allowed" in out and r.state == "done", out)
    f = Fake()
    out, r = run("find the lease, read it, summarize it, save it as a note", f)
    check("the summary is what was kept", f.notes and "lease" in f.notes[0].lower() and out == "Kept as a note.", f"{f.notes} {out}")
    f = Fake()
    out, r = run("search for pygame sprites, read the first result, copy it", f)
    check("search -> page -> copied", f.opened == ["pygame sprites"] and len(f.copied) == 1 and out == "Copied.", f"{f.opened} {f.copied} {out}")
    out, r = run("find the lease, summarize it", Fake(files=()))
    check("a stage that finds nothing ends the pipe, named", out.startswith("Stopped at stage 1") and r.state == "failed", out)
    out, r = run("find the lease, tell me what it says about parrots", Fake())
    check("nothing on the topic is said, not made up", "nothing in it about parrots" in out, out)
    check("the summary keeps sentences in their order and is shorter", pl.summarize(LEASE, 2) in LEASE.replace("  ", " ") or len(pl.summarize(LEASE, 2)) < len(LEASE))

    print("\n=== P4. Cancel and status ===")
    runs = pl.Runs()
    stages = pl.parse("find the lease, summarize it")["parallel"][0]
    r = runs.new("x", stages)
    check("status lists it", "find lease" in runs.status() and "stage 1 of 2" in runs.status(), runs.status())
    check("stop that stops it", runs.stop().startswith("Stopping") and r.cancel.is_set())
    out = pl.run_stages(Fake(), r)
    check("a cancelled pipe says so", out == "Stopped." and r.state == "cancelled", out)
    check("nothing running says so", runs.status() == "Nothing running right now.")
    check("the phrases", pl.asks_status("what are you doing right now") and pl.asks_stop("stop that") and not pl.asks_stop("stop"))

    print("\n=== P5. In the runtime ===")
    import tst_modellast as tm

    def rig(ctx):
        rt = tm.rig()
        rt.rt = rt
        rt._pipeline_ctx = lambda: ctx
        return rt
    f = Fake()
    rt = rig(f)
    used, said = rt.say("find the lease, summarize it, and tell me what it says about pets")
    check("a read-only pipe just runs, no model", not used and said and "Pets are allowed" in said[-1], f"{used} {said}")
    f = Fake()
    rt = rig(f)
    used, said = rt.say("find the lease, summarize it and save it as a note")
    check("a pipe that changes something is read back first", not used and said and said[-1].startswith("So:") and said[-1].endswith("Go ahead?") and not f.notes, f"{used} {said}")
    used, said = rt.say("yes")
    check("on a yes it runs, as one", f.notes and said and "note" in said[-1].lower(), f"{f.notes} {said}")
    f = Fake()
    rt = rig(f)
    rt.say("find the lease, summarize it and save it as a note")
    used, said = rt.say("no")
    check("on a no nothing is kept", not f.notes and said and "not doing" in said[-1], f"{f.notes} {said}")
    rt = rig(Fake())
    used, said = rt.say("summarize it, copy it")
    check("a pipe that cannot join is said so", not used and said and said[-1].startswith("That doesn't join up"), f"{used} {said}")
    rt = rig(Fake())
    used, said = rt.say("what's the capital of Peru")
    check("an ordinary question still goes to the model", used, f"{used} {said}")

    print("\n=== P6. The page in front, read for real (a fake tab and a fake fetch) ===")
    html = "<html><head><title>T</title><style>p{}</style></head><body><h1>Pygame sprites</h1><p>A sprite is a 2D image. Use pygame.sprite.Sprite.</p><script>x()</script></body></html>"
    check("a page becomes its text", pl.html_to_text(html) == "Pygame sprites\nA sprite is a 2D image. Use pygame.sprite.Sprite.", repr(pl.html_to_text(html)))
    check("the tab in front is fetched", "sprite" in pl.front_page_text({"url": "https://x.test/a"}, lambda u: pl.html_to_text(html)))
    check("no tab, or no connection, gives nothing (the stage says so)", pl.front_page_text(None) == "" and pl.front_page_text({"url": "https://x.test"}, lambda u: 1 / 0) == "")
    rt = tm.rig()
    rt.periphery.sensors["browser_tabs"] = type("BT", (), {"front_url": "https://x.test/a"})()
    rt._page_fetch = lambda u: pl.html_to_text(html)
    got = rt._pipeline_ctx().read_page()
    check("the runtime's reader gives the front tab's text", "A sprite is a 2D image" in got, got)
    rt._page_fetch = lambda u: 1 / 0
    check("and nothing when it can't reach it", rt._pipeline_ctx().read_page() == "")

    print("\n=== P7. A pipe given a name ===")
    import tempfile as _tf
    nm = pl.Named()
    check("the saving and the asking", pl.parse_save("call that my lease check") == "my lease check" and pl.parse_save("save that as morning routine") == "morning routine"
          and pl.parse_save("remember that I like tea") is None and pl.asks_list("what pipes have you saved"))
    nm.add("My lease check", "find the lease, summarize it")
    check("a name is found without 'my' or 'the'", nm.find("the lease check") == "lease check" and pl.parse_run("run my lease check", nm) == "lease check" and pl.parse_run("run chrome", nm) is None)
    check("and forgotten", pl.parse_forget("forget the lease check pipe", nm) == "lease check" and nm.drop("lease check") and not nm.items)
    d = _tf.mkdtemp()
    a = pl.Named(d + "/p.json")
    a.add("x y", "find the lease")
    check("kept across runs", pl.Named(d + "/p.json").items == {"x y": "find the lease"})
    rt = rig(Fake())
    used, said = rt.say("call that my lease check")
    check("with nothing run yet, it is not claimed", used, f"{used} {said}")
    rt = rig(Fake())
    rt.say("find the lease, summarize it, and tell me what it says about pets")
    used, said = rt.say("call that pet check")
    check("the last pipe is saved under the name", not used and said and "run pet check" in said[-1] and rt._named_pipes().items.get("pet check", "").startswith("find the lease"), f"{used} {said}")
    used, said = rt.say("run pet check")
    check("and run again by name, no model", not used and said and "Pets are allowed" in said[-1], f"{used} {said}")
    used, said = rt.say("what pipes have you saved")
    check("listed", not used and said and "pet check" in said[-1], f"{used} {said}")
    used, said = rt.say("forget the pet check pipe")
    check("forgotten", not used and said and said[-1] == "Forgot pet check." and not rt._named_pipes().items, f"{used} {said}")
    print("\n=== P10. Commands for the computer are action stages ===")
    done = []

    class Acts(Fake):
        def act(self, text):
            done.append(text)
            if "delete" in text:
                raise pl.Pause("Press delete? Say yes.")
            return "Did " + text + "."
    out, r = run("Switch to Opera and make it full screen", Acts())
    check("each command runs, in order, and what each said comes back in one line", done == ["Switch to Opera", "make it full screen"] and out == "Did Switch to Opera. Did make it full screen.", f"{done} {out}")
    done.clear()
    out, r = run("press space then press delete then scroll down", Acts())
    check("a command that asks first stops the pipe there with its question", done == ["press space", "press delete"] and out.endswith("Press delete? Say yes.") and r.state == "failed", f"{done} {out}")
    check("a reminder takes the rest of the sentence, so it can only end a pipe", pl.parse("remind me to open chrome and close word") is None
          and [st.name for st in pl.parse("open chrome and remind me in ten minutes to call mom")["parallel"][0]] == ["act", "act"])
    check("timers, the weather and a photo are action stages too", [st.name for st in pl.parse("set a timer for 5 minutes and open spotify")["parallel"][0]] == ["act", "act"]
          and pl.parse("what's the weather and open chrome") is not None and pl.parse("take a photo and open photos") is not None)
    print("\n=== P11. ASH's own tools as stages: the calculator and its read-only answers ===")
    names = lambda t: [st.name for g in pl.parse(t)["parallel"] for st in g]
    check("a sum is a stage, and 'that' is what the stage before gave", names("what is 12 times 7 then double that") == ["calc", "calc"], str(names("what is 12 times 7 then double that")))
    out, r = run("what is 12 times 7 then double that", Fake())
    check("12 x 7 doubled is 168", out == "168" and r.state == "done", out)
    out, r = run("what is 15 percent of 240, then multiply that by 3", Fake())
    check("a sum on a sum, with the calculator ASH already has", out == "108", out)
    out, r = run("what is 5 plus 5 and then save that as a note", Fake())
    check("and a sum can feed a note", out == "Kept as a note.", out)

    class Asks(Fake):
        def ask(self, text):
            return {"what model are you running": "I'm thinking with mistral.", "what's my specs": "16 GB of memory."}.get(text, "")
    pl.ASK_HOOK = lambda c: c if c in ("what model are you running", "what's my specs") else None
    out, r = run("what model are you running and what's my specs", Asks())
    check("two of its own answers, one after the other, both said", names("what model are you running and what's my specs") == ["ask", "ask"] and r.state == "done" and "16 GB" in out and "mistral" in out, out)
    out, r = run("what model are you running, then save that as a note", Asks())
    check("an answer of its own can be kept as a note", out == "Kept as a note." and r.state == "done", out)
    pl.ASK_HOOK = None
    check("without a reader nothing is guessed", pl.parse("what model are you running and what's my specs") is None)
    print("\n=== P13. Sources and a condition: the clipboard, the screen, 'only if it mentions' ===")

    class Srcs(Fake):
        def clipboard(self):
            return "Invoice 1042 from Acme: total due 310 dollars by Friday."

        def read_screen(self):
            return "Welcome back. Nothing new today."
    check("the clipboard and the screen are stages that start a pipe", names("read the clipboard, summarize it") == ["read_clipboard", "summarize"] and names("read the screen then tell me") == ["read_screen", "say"])
    out, r = run("read the clipboard, only if it mentions invoice, then save it as a note", Srcs())
    check("a condition that holds lets it go on", out == "Kept as a note." and r.state == "done", out)
    out, r = run("read the screen, only if it mentions invoice, then save it as a note", Srcs())
    check("one that does not stops it there, saying so", out == "It doesn't mention invoice, so I stopped there." and r.state == "done", out)

    class Empty(Fake):
        def clipboard(self):
            return ""
    out, r = run("read the clipboard then summarize it", Empty())
    check("an empty clipboard stops it, naming the stage", out.startswith("Stopped at stage 1 (read the clipboard)") and r.state == "failed", out)
    print("\n=== P13b. What was learned is a source ===")
    check("'take what you learned about X' starts a pipe", names("take what you learned about pipes, then tell me") == ["learned", "say"], str(names("take what you learned about pipes, then tell me")))
    out, r = run("take what you learned about pipes, pick out what it says about grep, then tell me", Fake())
    check("and the lesson goes on through the other stages", "grep filters lines" in out and r.state == "done", out)
    out, r = run("read the lessons on kayaks, then tell me", Fake())
    check("nothing learned about it stops it, naming the subject", out.startswith("Stopped at stage 1") and "kayaks" in out and r.state == "failed", out)
    print("\n=== P14. A saved pipe on a schedule ===")
    nm = pl.Named(None)
    nm.add("pet check", "find the lease, summarize it, tell me what it says about pets")
    check("'run X every morning at 9' and 'every evening at 6 run X' and weekdays", pl.parse_schedule("run pet check every morning at 9", nm) == ("pet check", 9, 0, "daily")
          and pl.parse_schedule("every evening at 6 run pet check", nm) == ("pet check", 18, 0, "daily") and pl.parse_schedule("run pet check every weekday at 7:30 am", nm) == ("pet check", 7, 30, "weekdays"))
    check("only a saved pipe: 'run chrome every day' is not one", pl.parse_schedule("run chrome every day", nm) is None)
    sc = pl.Schedule(None)
    sc.add("pet check", 9, 0)
    check("not before its time, then once a day, up to three hours late", sc.due(8, 59, 1, "2026-11-29") == [] and sc.due(9, 0, 1, "2026-11-29") == ["pet check"] and sc.due(11, 59, 1, "2026-11-29") == ["pet check"] and sc.due(12, 30, 1, "2026-11-29") == [])
    sc.mark("pet check", "2026-11-29")
    check("and not twice in a day", sc.due(9, 5, 1, "2026-11-29") == [] and sc.due(9, 5, 1, "2026-11-30") == ["pet check"])
    sc.add("weekday pipe", 9, 0, "weekdays")
    check("weekdays skip the weekend", "weekday pipe" not in sc.due(9, 0, 5, "2026-12-05") and "weekday pipe" in sc.due(9, 0, 0, "2026-12-07"))
    check("unscheduling by name", pl.parse_unschedule("stop running pet check every day", sc) == "pet check" and sc.drop("pet check") and not sc.drop("pet check"))
    print("\n=== P12. In the runtime: the real rules answer, and the model is not asked ===")
    import tst_modellast as tm
    rt = tm.rig()
    used, said = rt.say("what is 6 times 7 then double that")
    check("a sum chain is answered", not used and said and "84" in said[-1], f"{used} {said}")
    rt = tm.rig()
    used, said = rt.say("what model are you running and what are my specs")
    check("its model, then the machine, no language model", not used and said and ("GB" in said[-1] or "memory" in said[-1].lower() or "processor" in said[-1].lower()), f"{used} {said}")
    rt = tm.rig()
    rt.cfg.life_dir = tempfile.mkdtemp()
    rt.say("what is 6 times 7 then double that")
    used, said = rt.say("call that math check")
    used, said = rt.say("run math check every morning at 9")
    check("a saved read-only pipe is scheduled, by rule", not used and said and "every day at 09:00" in said[-1], f"{used} {said}")
    used, said = rt.say("what is scheduled")
    check("and listed", not used and said and "math check every day at 09:00" in said[-1], f"{used} {said}")
    import time as _time
    spoken = []
    orig_sink = rt.response_sink
    rt.response_sink = lambda text, meta: (spoken.append(text), orig_sink(text, meta))
    nine_oh_one = _time.mktime((2026, 12, 7, 9, 1, 0, 0, 0, -1))
    rt._pipe_schedule_step(nine_oh_one)
    for _ in range(50):
        if spoken:
            break
        _time.sleep(0.1)
    check("at nine it runs by itself and says what it found", spoken and spoken[0] == "math check: 84", str(spoken))
    rt._pipe_schedule_step(nine_oh_one + 60)
    _time.sleep(0.3)
    check("and only once that day", len(spoken) == 1, str(spoken))
    rt.say("what is 5 plus 5 and then save that as a note")
    rt.say("yes")
    used, said = rt.say("call that notes pipe")
    used, said = rt.say("run notes pipe every evening at 6")
    check("a pipe that changes something is not scheduled", not used and said and "I only schedule pipes that just read" in said[-1], f"{used} {said}")
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
