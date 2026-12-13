"""
tst_watching_page.py -- the pronouns for the page in front: what am I watching, who made this, save this video, summarize this video.

Run:  PYTHONIOENCODING=utf-8 python tests/tst_watching_page.py
"""

import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
from src.daemon.vision import watching as w  # noqa: E402

check = tw.check


def p1_unit():
    print("\n=== P1. What is asked, and what the title is ===")
    for t, k in (("what am I watching", "what"), ("what's playing", "what"), ("what is this video", "what"), ("who made this", "who"), ("who is this channel", "who"), ("what channel is this", "who"),
                 ("save this video", "save"), ("bookmark this", "save"), ("summarize this video", "gist"), ("what's this video about", "gist")):
        check(f"{t!r} -> {k}", w.parse(t) == k, str(w.parse(t)))
    for t in ("remember that", "remember this", "note that", "keep that"):
        check(f"a bare pronoun is NOT 'save this video' (30 Nov: 'Remember that.' saved the video title instead of what was just said): {t!r}", w.parse(t) is None, str(w.parse(t)))
    for t in ("what time is it", "who is Linda", "save the file", "what is this", "who made you"):
        check(f"not: {t!r}", w.parse(t) is None, str(w.parse(t)))
    check("the title is cleaned of the site and the browser", w.clean_title("(2) Lecture 5 - NoSQL - YouTube - Opera") == "Lecture 5 - NoSQL")
    check("what: a video page, and honestly when there is none", w.what_say("Lecture 5 - YouTube - Opera") == "You're watching \u201cLecture 5\u201d." and w.what_say("Report - Word").startswith("I can't tell"))
    check("who: the channel, or why not", w.who_say({"author_name": "CS Dept", "title": "Lecture 5"}, "") == "\u201cLecture 5\u201d is by CS Dept." and "online" in w.who_say(None, "x"))


def p2_runtime():
    print("\n=== P2. On the runtime ===")
    import tst_effects as te
    h = te.rig(notes=True)
    rt = getattr(h, "rt", h)
    rt._front_title = lambda: "(2) Lecture 5 - YouTube - Opera"
    rt._front_url = lambda: "https://www.youtube.com/watch?v=abcdefghijk"
    n = len(rt.ash.calls)
    h.say("what am I watching", source="console")
    check("answered from the window in front, no model", h.out[-1] == "You're watching \u201cLecture 5\u201d." and len(rt.ash.calls) == n, h.out[-1])
    from src.daemon.agenda import net
    net.configure(probe=lambda: True)
    rt.jobs.sync = True
    real = net.get_json
    net.get_json = lambda url, why, timeout=6.0, headers=None, limit=0: {"author_name": "CS Dept", "title": "Lecture 5"}
    try:
        h.say("who made this", source="console")
        check("the channel comes back from the lookup and is said", any(o == "\u201cLecture 5\u201d is by CS Dept." for o in h.out[-3:]), str(h.out[-3:]))
    finally:
        net.get_json = real
    if rt.notes is not None:
        h.say("save this video", source="console")
        check("saved as a note with the address", h.out[-1] == "Saved \u201cLecture 5\u201d to your notes." and any("abcdefghijk" in x.said for x in rt.notes.items), h.out[-1])
    rt._front_title = lambda: "Report - Word"
    rt._front_url = lambda: ""
    from src.senses.base import Modality, SensorEvent
    ev = SensorEvent(source="console", modality=Modality.TEXT, text="what am I watching", addressed=True, salience=0.9, urgency=0.6)
    check("with no video in front it is left to the rules that own it (the music, the notes)", rt._watching_request(ev, rt.clock()) is False)


if __name__ == "__main__":
    p1_unit()
    p2_runtime()
    print("\n" + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
