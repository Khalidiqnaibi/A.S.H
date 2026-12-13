"""tst_cutoff.py -- 26 Nov lines that went to the model: "what is gta 6" (33 s; it said the game was not out -- facts refused any topic with a
digit), "What are the biomarkers that tend to..." and "can I be here on..." (Whisper's "..." -- cut off), and "Luxibrize." (one word, nothing).
Fakes only; no network.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_cutoff.py"""
import os
import sys
import tempfile
import urllib.error
import urllib.parse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_modellast as tm  # noqa: E402
from src.daemon.agenda.facts import Facts, FactsConfig, topic_of  # noqa: E402

check = tw.check
GTA = {"type": "standard", "extract": "Grand Theft Auto VI is an upcoming action-adventure game developed by Rockstar Games. It is due to be released "
       "in 2026."}


class Fetch:
    """Pages by title; Wikipedia's search by query. Anything else is a 404."""
    def __init__(self, pages, search=None):
        self.pages, self.search, self.calls = pages, search or {}, []

    def __call__(self, url, timeout):
        self.calls.append(url)
        if "action=opensearch" in url:
            q = urllib.parse.unquote(url.split("search=", 1)[1])
            hit = self.search.get(q.lower())
            return [q, [hit] if hit else [], [], []]
        title = urllib.parse.unquote(url.rsplit("/", 1)[1]).replace("_", " ")
        if title in self.pages:
            return self.pages[title]
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)


def main():
    print("\n=== C1. A name with a number in it is a topic ===")
    for q, want in (("what is gta 6", "gta 6"), ("what is Windows 11", "Windows 11"), ("what's a PS5", "PS5"), ("what is COVID-19", "COVID-19"),
                    ("tell me about python 3.12", "python 3.12")):
        check(f"{q!r} -> {want!r}", topic_of(q) == want, str(topic_of(q)))
    for q in ("what is 15 times 23", "what is 5 km in miles", "what is 1984", "what is 7 + 8", "what is 3 hours", "what is my score 10"):
        check(f"still not a topic: {q!r}", topic_of(q) is None, str(topic_of(q)))

    print("\n=== C2. Found under its acronym, or by Wikipedia's own search ===")
    f = Fetch({"GTA 6": GTA})
    say = Facts(FactsConfig(enabled=True), fetch=f).hear("what is gta 6")
    check("'gta 6' is tried as 'GTA 6'", say and say.startswith("Grand Theft Auto VI is") and say.endswith("(Wikipedia)"), str(say))
    f = Fetch({"Grand Theft Auto VI": GTA}, search={"gta 6": "Grand Theft Auto VI"})
    say = Facts(FactsConfig(enabled=True), fetch=f).hear("what is gta 6")
    check("no page under the words said: Wikipedia's search finds it", say and say.startswith("Grand Theft Auto VI is"), str(say))
    check("...sending only the topic", all(("gta" in u.lower()) or ("Grand" in u) for u in f.calls), str(f.calls))
    f = Fetch({})
    say = Facts(FactsConfig(enabled=True), fetch=f).hear("what is zxqvb")
    check("nothing anywhere: said so", say == "I couldn't find a Wikipedia page for “zxqvb”.", str(say))

    print("\n=== C3. Cut off ===")
    for line, want in (("What are the biomarkers that tend to...", "To what? I lost the end of that."),
                       ("Ash, can I be here on...", "On what? I lost the end of that."),
                       ("Ash, learn from Google how to...", "How to do what? I lost the end of that."),         # 5 Dec 23:12: the kept-lessons rule answered it
                       ("Ash, what do you remember about...", "About what? I lost the end of that."),
                       ("Switch to Gemini's…", "I only caught part of that -- say the rest?")):
        rt = tm.rig()
        used, said = rt.say(line, source="microphone")
        check(f"heard {line!r} -> {want!r}", not used and said and said[-1] == want, f"{used} {said}")
    for line in ("how to", "Ash, how to.", "how do i"):
        rt = tm.rig()
        used, said = rt.say(line)
        check(f"a bare {line!r} asks for the rest, no model (6 Dec live run)", not used and said and said[-1] == "How to do what? I lost the end of that.", f"{used} {said}")
    rt = tm.rig()
    used, said = rt.say("how do i get to the station")
    check("a whole 'how do I' question is not cut", not (said and "lost the end" in said[-1]), f"{used} {said}")
    rt = tm.rig()
    used, said = rt.say("What are the biomarkers that tend to...", source="console")
    check("typed with '...': not taken as cut (people type that)", not (said and said[-1] == "To what? I lost the end of that."), f"{used} {said}")
    rt = tm.rig()
    rt.say("What are the biomarkers that tend to...", source="microphone")
    used, said = rt.say("What are the biomarkers that tend to...", source="microphone")
    check("said the same way again: it goes on", used, f"{used} {said}")

    print("\n=== C3b. The rest, said after 'say the rest?', is joined to the cut line ===")
    from src.senses.base import Modality, SensorEvent
    rt = tm.rig()
    rt.say("Ash, learn from Google how to...", source="microphone")
    ev = SensorEvent(source="microphone", modality=Modality.TEXT, text="fix laptops", addressed=True)
    rt._join_cut_line(ev)
    check("'fix laptops' becomes the whole request", ev.text == "Ash, learn from Google how to fix laptops", ev.text)
    ev = SensorEvent(source="microphone", modality=Modality.TEXT, text="what time is it", addressed=True)
    rt._join_cut_line(ev)
    check("the cut line is used up: a later line is left as it was", ev.text == "what time is it", ev.text)
    rt = tm.rig()
    rt.say("Ash, learn from Google how to...", source="microphone")
    ev = SensorEvent(source="microphone", modality=Modality.TEXT, text="Ash, learn from Google how to fix laptops", addressed=True)
    rt._join_cut_line(ev)
    check("the whole request said again stands alone", ev.text == "Ash, learn from Google how to fix laptops", ev.text)
    rt = tm.rig()
    rt.say("Ash, learn from Google how to...", source="microphone")
    rt._dangling_at -= 60.0
    ev = SensorEvent(source="microphone", modality=Modality.TEXT, text="fix laptops", addressed=True)
    rt._join_cut_line(ev)
    check("a minute later it is not joined", ev.text == "fix laptops", ev.text)
    for new in ("Ash, switch to Claude, then shut down.", "open Claude", "shut down", "turn off the mic"):
        rt = tm.rig()
        rt.say("Ash, learn from Google how to...", source="microphone")
        ev = SensorEvent(source="microphone", modality=Modality.TEXT, text=new, addressed=True)
        rt._join_cut_line(ev)
        check(f"a new command {new!r} stands alone, not the end of the cut line", ev.text == new, ev.text)
    print("\n=== C4. One word, the recogniser unsure of it, taken by nothing ===")
    from src.senses.base import Modality, SensorEvent

    def heard(rt, text, conf):
        n, before = len(rt.calls), len(rt._outs)
        rt.submit(SensorEvent(source="microphone", modality=Modality.TEXT, text=text, addressed=True, salience=0.9, urgency=0.6, meta={"asr_conf": conf}))
        rt._tick()
        return len(rt.calls) > n, rt._outs[before:]

    def mrig():
        rt = tm.rig()
        rt._outs = []
        sink = rt.response_sink
        rt.response_sink = lambda t, m: (rt._outs.append(t), sink(t, m))
        return rt
    rt = mrig()
    used, said = heard(rt, "Luxibrize.", -0.8)
    check("'Luxibrize.' heard unsure -> 'Sorry?', no model", not used and said == ["Sorry?"], f"{used} {said}")
    used, said = heard(rt, "Luxibrize.", -0.8)
    check("...said again, it goes on", used, f"{used} {said}")
    rt = mrig()
    used, said = heard(rt, "Later.", -0.1)
    check("a real word heard surely goes on as before", "Sorry?" not in said, f"{used} {said}")
    rt = tm.rig()
    used, said = rt.say("Wink.", source="microphone")
    check("a one-word command still works", said and said[-1] != "Sorry?", f"{used} {said}")
    rt = tm.rig()
    used, said = rt.say("Thanks.", source="microphone")
    check("...and a thanks", said and said[-1] != "Sorry?", f"{used} {said}")
    print("\n=== C5. A short line heard unsure, taken by nothing (5 Dec 22:51 'Ash, he careful.' went to the model) ===")
    rt = mrig()
    used, said = heard(rt, "Ash, he careful.", -0.8)
    check("said back and asked again, no model", not used and said and "he careful" in said[-1] and "say it again" in said[-1], f"{used} {said}")
    used, said = heard(rt, "Ash, he careful.", -0.8)
    check("...said again, it goes on", used, f"{used} {said}")
    rt = mrig()
    used, said = heard(rt, "Ash, he careful.", -0.2)
    check("heard surely: goes on as before", "say it again" not in " ".join(said), f"{used} {said}")
    rt = mrig()
    used, said = heard(rt, "Ash, shut down now.", -0.8)
    check("a command a rule takes is still taken, unsure or not", said and "say it again" not in said[-1], f"{used} {said}")
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
