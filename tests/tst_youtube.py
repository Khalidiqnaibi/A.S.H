"""
tst_youtube.py -- "learn from this video": the video's captions (or, when YouTube withholds them, its title and description) read, summarised and kept as something learned.

Run:  PYTHONIOENCODING=utf-8 python tests/tst_youtube.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
from src.daemon.learn import youtube as y  # noqa: E402
from src.daemon.nlu import pipeline as pl  # noqa: E402

check = tw.check

PAGE = ('<title>Lecture 5 - NoSQL document stores - YouTube</title><script>var x={"videoDetails":{"title":"Lecture 5 - NoSQL document stores","author":"CS Dept",'
        '"shortDescription":"Why document stores exist.\\nCovers JSON documents, indexes and sharding.","keywords":["nosql","mongodb"]},'
        '"captionTracks":[{"baseUrl":"https://www.youtube.com/api/timedtext?v=abcdefghijk\\u0026lang=de","languageCode":"de","kind":"asr"},'
        '{"baseUrl":"https://www.youtube.com/api/timedtext?v=abcdefghijk\\u0026lang=en","languageCode":"en"}],"audioTracks":[]};</script>')
XML = '<transcript><text start="0">A document store keeps JSON documents.</text><text start="3">Indexes make queries fast &amp;amp; cheap.</text></transcript>'
URL = "https://www.youtube.com/watch?v=abcdefghijk&t=30"


def y1_unit():
    print("\n=== Y1. The page and its captions ===")
    check("the id, from the usual shapes", y.video_id(URL) == "abcdefghijk" and y.video_id("https://youtu.be/abcdefghijk") == "abcdefghijk" and y.video_id("https://example.com/watch?v=abc") is None)
    check("the English, human track is chosen over an automatic one in another language", y._track_url(PAGE) == "https://www.youtube.com/api/timedtext?v=abcdefghijk&lang=en", str(y._track_url(PAGE)))
    check("timed text becomes plain text", y.parse_captions(XML) == "A document store keeps JSON documents. Indexes make queries fast & cheap.")
    d = y.details(PAGE)
    check("title, author, description and tags come from the page's own data", d["title"] == "Lecture 5 - NoSQL document stores" and d["author"] == "CS Dept" and "JSON documents" in d["description"] and d["keywords"] == ["nosql", "mongodb"], str(d))
    seen = []

    def fetch(u, why):
        seen.append(why)
        return XML if "timedtext" in u else PAGE
    got = y.learnable(URL, fetch)
    check("with captions: they are the text, said to be captions", got["source"] == "captions" and got["text"].startswith("A document store") and got["title"].startswith("Lecture 5"), str(got))
    check("each request has a plain reason (it goes on the record)", seen == ["the video's page", "the video's caption file"], str(seen))

    def withheld(u, why):
        if "timedtext" in u:
            raise OSError("empty")
        return PAGE
    got = y.learnable(URL, withheld)
    check("captions withheld: the title, description and tags, said to be that", got["source"] == "description" and "JSON documents" in got["text"] and "Tags: nosql, mongodb" in got["text"], str(got))
    check("not a video: nothing", y.learnable("https://example.com", fetch) == {"title": "", "text": "", "source": ""})


def y2_pipe():
    print("\n=== Y2. As a pipe ===")
    check("'learn from this video' stands for a pipe", pl.learn_this("learn from this video") == "read the video, summarize it, learn from it" and pl.learn_this("Ash, learn from this page.") == "read the page, summarize it, learn from it"
          and pl.learn_this("learn how to open discord") is None)
    from src.daemon.learn import learnweb as lw
    for said in ("Learn from this video everything it has to offer.", "Learn from this video what you can.", "learn from this page everything", "Learn from this video."):
        check(f"{said!r} is the video in front (a pipe), NOT a topic to google (30 Nov: 'I couldn't find a thing to learn in that')", pl.learn_this(said) is not None and lw.parse(said) is None, f"{pl.learn_this(said)} {lw.parse(said)}")
    check("a topic is still a topic", lw.parse("learn about logic gates") == "logic gates" and pl.learn_this("learn about logic gates") is None)
    for said in ("Learn from this lecture.", "learn from what's on my screen", "learn from what I'm watching", "Learn from this presentation everything it teaches.", "study from this window"):
        check(f"{said!r} is whatever is in front (the ladder: captions, else the screen's text), NOT a topic to google", pl.learn_this(said) == "read the video, summarize it, learn from it" and lw.parse(said) is None, f"{pl.learn_this(said)} {lw.parse(said)}")
    check("a page or an article keeps the page pipe", pl.learn_this("learn from this article") == "read the page, summarize it, learn from it")
    p = pl.parse("read the video, summarize it, learn from it")
    check("three stages: read the video | summarize | learn", p and [s.name for s in p["parallel"][0]] == ["read_video", "summarize", "learn"] and pl.check_types(p["parallel"][0]) is None and not pl.needs_yes(p["parallel"]), str(p))

    class Fake(pl.Ctx):
        def __init__(self, text="A document store keeps JSON documents. Indexes make queries fast. Sharding splits data across machines. Many more words follow to be long enough to summarise properly here."):
            self.text, self.kept = text, []

        def read_video(self):
            return self.text

        def learn(self, text):
            self.kept.append(text)
            return "I learned it. Is that right?"
    ctx = Fake()
    r = pl.Run(1, "x", p["parallel"][0])
    out = pl.run_stages(ctx, r, pause=lambda s: None)
    check("the pipe reads, summarises, keeps -- and says what it kept", out == "I learned it. Is that right?" and len(ctx.kept) == 1 and "document store" in ctx.kept[0] and r.state == "done", f"{out} {ctx.kept}")
    out = pl.run_stages(Fake(""), pl.Run(2, "x", pl.parse("read the video, summarize it, learn from it")["parallel"][0]), pause=lambda s: None)
    check("no video / offline: stopped at the stage, named", out.startswith("Stopped at stage 1 (read the video)") and "online" in out, out)


def y3_runtime():
    print("\n=== Y3. On the runtime ===")
    import tst_effects as te
    h = te.rig()
    rt = getattr(h, "rt", h)

    class Fake(pl.Ctx):
        def read_video(self):
            return "Document stores keep JSON documents. Indexes make queries fast. Sharding splits data across machines and many more words follow here."

        def learn(self, text):
            return "I learned “Lecture 5” from the video's captions: " + text[:40] + "... Is that right?"
    rt._pipeline_ctx = lambda: Fake()
    n = len(rt.ash.calls)
    h.say("learn from this video", source="console")
    check("said to ASH: read, summarised, kept, no model", h.out[-1].startswith("I learned “Lecture 5” from the video's captions") and len(rt.ash.calls) == n, h.out[-1])


def y4_screen_ladder():
    print(chr(10) + "=== Y4. Not a YouTube page: the screen is the next rung ===")
    import tst_effects as te
    rt = te.rig()
    rt.cfg.life_dir = tempfile.mkdtemp()
    rt._front_url = lambda: "https://example.com/verilog-intro"
    rt._front_title = lambda: "Intro to Verilog - Opera"
    ctx = rt._pipeline_ctx()
    page = "Verilog is a hardware description language. A module has inputs and outputs. Assign statements describe combinational logic. Always blocks describe registers and clocked logic. " * 2
    ctx.read_screen = lambda: page
    got = ctx.read_video()
    check("a page that is not a video is read from the screen", got.startswith("Verilog is a hardware description language"), got[:60])
    out = ctx.learn(got)
    check("kept as a lesson that says it came from the screen (not the sound), and asks if it is right", "what was on the screen" in out and "Intro to Verilog" in out and out.endswith("Is that right?"), out[:200])
    check("the lesson is in the store with that source", "what was on the screen" in str(rt._learn_store().items.get("Intro to Verilog", {}).get("source", "")), str(rt._learn_store().items))
    ctx.read_screen = lambda: "Play"
    check("a screen with almost no text teaches nothing (the title alone is not a lesson)", ctx.read_video() == "")
    ctx.read_screen = lambda: ""
    check("private or blocked window: the reader gives nothing, so nothing is learned", ctx.read_video() == "")


def y5_link_and_transcript():
    print(chr(10) + "=== Y5. 7 Dec 21:49-21:52: the link in the line, ASH's console in front, captions withheld ===")
    import tst_effects as te
    from src.daemon.agenda import net
    rt = te.rig()
    rt.cfg.life_dir = tempfile.mkdtemp()
    LINK = "https://www.youtube.com/watch?v=ceFFEmkxTLg"
    check("'learn from this video : <link>' is the video pipe", pl.learn_this("learn from this video : " + LINK) == "read the video, summarize it, learn from it" and pl.link_in("learn from this video : " + LINK) == LINK)
    check("'learn from <link>' alone is left to the link reader", pl.learn_this("learn from " + LINK) is None)
    rt._front_url = lambda: "http://127.0.0.1:8765/"            # ASH's own console in front, as on 7 Dec
    rt._front_title = lambda: "A.S.H"
    seen = []
    import src.daemon.learn.youtube as yt
    real = yt.learnable
    yt.learnable = lambda url, fetch: (seen.append(url), {"title": "How Your Brain Chooses What to Remember", "text": "How Your Brain Chooses What to Remember. Visit brilliant.org.", "source": "description"})[1]
    online = net.online
    net.online = lambda *a, **k: True
    try:
        rt._video_transcriber = lambda url: "Memories are tagged for keeping while you learn. Sleep replays the tagged ones. " * 5
        rt._video_link = (LINK, rt.clock())
        ctx = rt._pipeline_ctx()
        got = ctx.read_video()
        check("the link given is read, not the window in front", seen == [LINK], str(seen))
        check("captions withheld: the sound, transcribed, is what is learned", got.startswith("Memories are tagged") and rt._last_video["source"] == "transcript", got[:60])
        out = ctx.learn(got)
        check("said to come from the transcribed sound", "the video's sound, transcribed here" in out, out[:200])
        rt._video_transcriber = lambda url: ""
        got = ctx.read_video()
        out = ctx.learn(got)
        check("no transcript either: it says only the description was read, and why", "only the video's title and description" in out and "didn't give me its captions" in out, out[:250])
    finally:
        yt.learnable = real
        net.online = online


if __name__ == "__main__":
    y5_link_and_transcript()
    y4_screen_ladder()
    y1_unit()
    y2_pipe()
    y3_runtime()
    print("\n" + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
