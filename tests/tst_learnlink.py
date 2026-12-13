"""tst_learnlink.py -- "learn from this <link>": the page is READ (its title and description), the lesson names where it came from, and a no or an undo takes it back. The page fetch is injected
(nothing here touches the network); the page text is built like a real video page and a real article. Run:  PYTHONIOENCODING=utf-8 python tests/tst_learnlink.py"""
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_modellast as tm  # noqa: E402
from src.daemon.learn import learnlink, learnweb  # noqa: E402

check = tw.check

VIDEO = ('<html><head><title>Linux Pipes Explained - YouTube</title><meta property="og:title" content="Linux Pipes Explained">'
         '<meta property="og:description" content="Short version of the description."></head><body><script>var ytInitialPlayerResponse = {"videoDetails":{"shortDescription":'
         '"How the pipe operator connects the output of one command to the input of the next.\\nChapters: 0:00 intro, 1:10 grep, 3:40 sort and uniq."}};</script></body></html>')
ARTICLE = '<html><head><title>Pipeline (Unix) - Wikipedia</title><meta name="description" content="In Unix-like computer operating systems, a pipeline is a mechanism for inter-process communication."></head></html>'


def main():
    print("\n=== K1. Reading a page ===")
    check("a link is found in a line", learnlink.url_in("learn from this : https://youtu.be/7PjAXqTPYPg?si=2yGEPmh82ULwKp9w") == "https://youtu.be/7PjAXqTPYPg?si=2yGEPmh82ULwKp9w")
    t, d = learnlink.read(VIDEO)
    check("a video page: its title, and its WHOLE description, not the short one", t == "Linux Pipes Explained" and d.startswith("How the pipe operator connects"), f"{t!r} {d!r}")
    t, d = learnlink.read(ARTICLE)
    check("an article: the title without the site name, and the description tag", t == "Pipeline (Unix)" and "inter-process communication" in d, f"{t!r} {d!r}")
    check("a page with neither says so", learnlink.read("<html><body>hi</body></html>") == ("", ""))
    WIKI = ("<html><head><title>Entropy - Wikipedia</title></head><body><nav><p>Main menu and a great many navigation links that are not the article at all, really none of them.</p></nav>"
            "<p class='mw-empty-elt'></p><p><b>Entropy</b> is a thermodynamic state variable that quantifies the distribution of accessible microstates in a system.<sup>[1]</sup></p></body></html>")
    check("8 Dec: no description tag (Wikipedia): the opening paragraph, not the menu, citation marks gone",
          learnlink.body_text(WIKI) == "Entropy is a thermodynamic state variable that quantifies the distribution of accessible microstates in a system.", learnlink.body_text(WIKI))
    print("\n=== K2. In the runtime ===")

    def rig(get):
        rt = tm.rig()
        rt.cfg.life_dir = tempfile.mkdtemp()
        rt._learn_fetch = lambda: learnweb.web_fetch
        rt._link_get = get
        rt._learn_history = lambda c: []
        rt.cfg.skills_path = os.path.join(tempfile.mkdtemp(), "skills.json")
        return rt

    def wait(rt):
        for _ in range(80):
            if getattr(rt, "_learn_pending", None) and not rt.jobs.active():
                return
            time.sleep(0.1)
    rt = rig(lambda url, timeout: (200, VIDEO))
    used, said = rt.say("learn from this : https://youtu.be/7PjAXqTPYPg?si=2yGEPmh82ULwKp9w")
    wait(rt)
    st = rt._learn_store()
    check("a video link is read and kept, no model, said with what it holds", not used and "Linux Pipes Explained" in st.items and "pipe operator" in st.items["Linux Pipes Explained"]["summary"]
          and st.items["Linux Pipes Explained"]["source"] == "the video's description", f"{used} {said} {st.items}")
    used, said = rt.say("no")
    check("a no forgets it", "Linux Pipes Explained" not in st.items, f"{said}")
    used, said = rt.say("learn this page https://en.wikipedia.org/wiki/Pipeline_(Unix)")
    rt2 = rig(lambda url, timeout: (200, ARTICLE))
    used, said = rt2.say("learn from https://en.wikipedia.org/wiki/Pipeline_(Unix)")
    wait(rt2)
    check("an article link too", "Pipeline (Unix)" in rt2._learn_store().items, str(rt2._learn_store().items))
    used, said = rt2.say("undo")
    check("and 'undo' takes it back", "Pipeline (Unix)" not in rt2._learn_store().items, f"{said}")
    rt3 = rig(lambda url, timeout: (403, ""))
    heard = []
    _orig = rt3.response_sink
    rt3.response_sink = lambda t, m=None: (heard.append(t), _orig(t, m))[1]
    used, said = rt3.say("learn from this https://example.com/private")
    for _ in range(80):
        if not rt3.jobs.active() and any("couldn't read" in x for x in heard):
            break
        time.sleep(0.1)
    time.sleep(0.3)
    check("a page that will not load is said plainly (not 'nothing to learn')", not used and any("couldn't read anything" in x for x in heard), f"{said} {heard}")
    from src.daemon.learn import learnlink as _ll
    class _St:
        items = {}
        def save(self): pass
    page = '<html><head><title>There are levels to pointers in C - YouTube</title><meta property="og:description" content="Enjoy the videos and music you love, upload original content, and share it all with friends, family, and the world on YouTube."></head></html>'
    out = _ll.learn("https://www.youtube.com/shorts/HXmoSwrSmXY", _St(), lambda u, t: (200, page))
    check("3 Dec: a video page that only carries the site's standard text keeps nothing and says so", out.get("error") == "boilerplate" and "standard text" in _ll.say(out), str(out))
    check("the standard text is never a description", _ll._boilerplate("Enjoy the videos and music you love") and not _ll._boilerplate("How pipes connect commands"))
    track = "https://www.youtube.com/api/timedtext?v=x&lang=en"
    pg = '<html><title>Pipes - YouTube</title><script>{"captionTracks":[{"baseUrl":"' + track + '","languageCode":"en"}],"audioTracks":[]}</script></html>'
    xml = "<transcript>" + "".join('<text start="%d" dur="5">%s</text>' % (t, w) for t, w in [(1, "Welcome to this talk about pipes in the shell."), (60, "The important thing is that pipes pass text between two programs."), (140, "Step 2 is to redirect the output to a file called out.txt."), (200, "Remember that grep filters lines by a pattern."), (260, "Thanks for watching everyone and see you soon.")]) + "</transcript>"
    saved = {}

    class _St2:
        items = saved
        last_saved = {}
        queue = []
        clock = staticmethod(time.time)

        def save(self):
            pass
    out = _ll.learn("https://www.youtube.com/watch?v=abcdefghijk", _St2(), lambda u, t: (200, pg if "watch" in u else xml))
    sy = _ll.say(out)
    check("V0: a video with timed captions is kept section by section, and says what it read and did not look at", len(saved) >= 2 and any("@2:00" in k for k in saved) and "did not look at the screen" in sy and "Is that right?" in sy, f"{list(saved)} {sy[:200]}")
    docs = []
    saved_d = {}
    _St2.items = saved_d
    _ll.learn("https://www.youtube.com/watch?v=abcdefghijk", _St2(), lambda u, t: (200, pg if "watch" in u else xml), document=lambda t, u, p: docs.append((t, u, p)))
    _St2.items = saved
    check("V0b: the whole transcript goes to the document store, minute by minute, named without the site", docs and docs[0][0] == "Pipes" and [m for m, _t in docs[0][2]] == [1, 2, 3, 4, 5]
          and "grep filters lines" in docs[0][2][3][1], str(docs and docs[0]))
    from src.daemon.learn import videofetch as _vf, videojob as _vj
    _saved = (_vf.available, _vf.read_video)
    _vf.available = lambda: {"download": True, "transcribe": True, "frames": True}
    _seen = {}

    def _fake_read(u, cues, ocr, ok, title="", have=None, say=None):
        _seen["ocr"] = ocr
        return _vj.run([(1.0, "Welcome to this talk about pipes in the shell."), (50.0, "As you can see the command is cat file."), (130.0, "The important thing is pipes pass text.")], 200, grab=lambda t: t, ocr=ocr, title=title)
    _vf.read_video = _fake_read
    saved2 = {}

    class _St3(_St2):
        items = saved2
    out = _ll.learn("https://www.youtube.com/watch?v=abcdefghijk", _St3(), lambda u, t: (200, pg if "watch" in u else xml), ocr=lambda f: "slide text number %d on the screen" % int(f))
    _vf.available, _vf.read_video = _saved
    check("V1: with the tools and a screen reader the whole video job runs (frames read), not only the captions", _seen.get("ocr") is not None and "looked at" in out.get("video", "") and any("slide text" in v["summary"] for v in saved2.values()), str(out.get("video")))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
