"""
tst_videofetch.py -- V1: the heavy half of learning a video, with no video: the tools are looked for and named when missing, nothing is fetched without them, the audio is transcribed when there are no
captions, frames are read and their text kept, the machine struggling stops it, and the temporary files are gone afterwards. Fake downloader, transcriber, capture and OCR.

Run:  PYTHONIOENCODING=utf-8 python tests/tst_videofetch.py
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
from src.daemon.learn import videofetch as vf  # noqa: E402

check = tw.check
ALL = {"download": True, "transcribe": True, "frames": True}
made = []


class FakeYDL:
    def __init__(self, opts):
        self.opts = opts

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def download(self, urls):
        kind = os.path.basename(self.opts["outtmpl"]).split(".")[0]
        p = os.path.join(os.path.dirname(self.opts["outtmpl"]), kind + ".mp4")
        open(p, "wb").write(b"x")
        made.append(p)


class Seg:
    def __init__(self, s, t):
        self.start, self.text = s, t


class FakeWhisper:
    def transcribe(self, path, **kw):
        return [Seg(2, " Welcome to the talk about pipes. "), Seg(50, "As you can see on the screen, the command is cat file."), Seg(130, "The important thing is pipes pass text."),
                Seg(200, "Step 2 is to redirect to out.txt."), Seg(300, "Thanks everyone for watching today.")], None


class FakeCap:
    def __init__(self, path):
        self.t = 0.0

    def set(self, prop, ms):
        self.t = ms / 1000.0

    def get(self, prop):
        return 0

    def read(self):
        return (self.t < 330, "frame@%d" % self.t)

    def release(self):
        pass


def main():
    print(chr(10) + "=== V1. Tools, transcript, frames, clean-up ===")
    check("what is missing is named, and nothing when all are there", "yt-dlp" in vf.missing_line({"download": False, "transcribe": True, "frames": True}) and vf.missing_line(ALL) == "")
    check("available() reports the three tools as booleans", set(vf.available()) == {"download", "transcribe", "frames"} and all(isinstance(v, bool) for v in vf.available().values()))
    d = tempfile.mkdtemp()
    p = vf.download("https://youtu.be/x", d, "audio", FakeYDL)
    check("the file is fetched into the folder", p.endswith("audio.mp4") and os.path.exists(p), p)
    check("a failing downloader gives '' and not an exception", vf.download("u", tempfile.mkdtemp(), "video", lambda o: (_ for _ in ()).throw(OSError("x"))) == "")
    cues = vf.transcribe(p, FakeWhisper)
    check("the audio is transcribed with times", len(cues) == 5 and cues[0] == (2.0, "Welcome to the talk about pipes."), str(cues[:1]))
    job = vf.read_video("https://youtu.be/x", [], lambda img: "cat file | grep error then wc -l counts matches" if ("@50" in img or "@51" in img) else "slide: " + img, title="Pipes", have=ALL,
                        ydl_factory=FakeYDL, model_factory=FakeWhisper, capture_factory=FakeCap)
    check("no captions: the transcript was made here, and said so", job["transcribed"] and job["source"].startswith("transcript") and job["speech_s"] == 5, str(job["source"]))
    check("frames were read too, and their text kept beside the speech", job["frames_read"] >= 6 and any("counts matches" in x for s in job["sections"] for x in s["screen"]), str(job["frames_read"]))
    check("the temporary files are gone", any("ash_video_" in f for f in made) and not any(os.path.exists(f) for f in made if "ash_video_" in f), str(made))
    seen = []
    job2 = vf.read_video("u", [(float(i), "Hello everyone and welcome to the talk about pipes in the shell.") for i in range(0, 300, 50)], lambda i: "text on the screen here", resource_ok=lambda: (seen.append(1) or len(seen) < 5),
                         have=ALL, ydl_factory=FakeYDL, model_factory=FakeWhisper, capture_factory=FakeCap)
    check("with captions it does not transcribe, and a struggling machine stops the frames", not job2["transcribed"] and job2["stopped_at"] is not None, str(job2["stopped_at"]))
    job3 = vf.read_video("u", [(1.0, "Hello everyone and welcome to the talk about pipes in the shell."), (30.0, "More words so there is something to read here.")], lambda i: "x",
                         have={"download": False, "transcribe": False, "frames": False})
    check("with no tools it reads what it has and says what would let it do more", job3["frames_possible"] is False and "yt-dlp" in job3["missing"], job3["missing"])
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
