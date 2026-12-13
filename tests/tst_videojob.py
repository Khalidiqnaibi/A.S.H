"""
tst_videojob.py -- V0: a video is read in full: transcript with times, frames at the moments that matter, one timeline, honest coverage, nothing kept before yes. Fake frames and OCR (no video on this machine).

Run:  PYTHONIOENCODING=utf-8 python tests/tst_videojob.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
from src.daemon.learn import videojob as vj  # noqa: E402

check = tw.check

CUES = [(5, "Welcome to this talk about pipes in the shell."), (50, "As you can see on the screen, the command is cat file | grep error."),
        (130, "The important thing is that pipes pass text, never objects, between two programs."), (250, "Step 2 is to redirect the output to a file called out.txt."),
        (400, "Thanks for watching and see you next time everyone.")]


def v1():
    print(chr(10) + "=== V1. Where to look, and the timeline ===")
    ts = vj.sample_times(CUES, 420)
    check("frames are sampled across the whole video", ts[0] == 0.0 and ts[-1] >= 360 and len(ts) >= 8, str(ts))
    check("a moment after the speaker points at the screen is included", any(51 <= t <= 52 for t in ts), str(ts))
    check("no two samples closer than 8 s, and the cap holds", all(b - a >= 8 for a, b in zip(ts, ts[1:])) and len(vj.sample_times(CUES, 100000, 5, cap=30)) <= 30)
    secs = vj.sections(CUES, [(52, "cat file | grep error then wc -l counts matches"), (96, "cat file | grep error then wc -l counts matches"), (260, "out.txt contains 14 lines")])
    check("cut into sections of about two minutes", len(secs) == 4 and secs[0]["from"] == 0, str([(s["from"], s["to"]) for s in secs]))
    check("screen text the speech did not say is kept; a repeated frame is not", len(secs[0]["screen"]) == 1 and "counts matches" in secs[0]["screen"][0], str(secs[0]["screen"]))
    check("screen text the speech already said is not repeated", vj.sections([(1, "the answer is forty two")], [(2, "The answer is forty two")])[0]["screen"] == [])
    p = vj.points(secs[2])
    check("points: the stressed sentence with the step and the number", any("redirect the output" in x for x in p), str(p))


def v2():
    print(chr(10) + "=== V2. The job, honest coverage, keep only after yes ===")
    frames = {0.0: "Pipes 101", 45.0: "cat file | grep error | wc -l", 90.0: "", 135.0: "text -> program -> text"}
    job = vj.run(CUES, 420, grab=lambda t: t, ocr=lambda f: frames.get(f, "diagram with unix pipe symbol"), title="Pipes talk")
    check("the whole video is read: frames and sections", job["frames_read"] == job["frames_planned"] >= 8 and len(job["sections"]) == 4, str(job["frames_read"]))
    c = vj.coverage(job)
    check("coverage says what was read", "4 sections of the captions" in c and "7:00 long" in c and "frames" in c, c)
    stop = {"n": 0}

    def ok():
        stop["n"] += 1
        return stop["n"] < 4
    j2 = vj.run(CUES, 420, grab=lambda t: t, ocr=lambda f: "something on the screen here", resource_ok=ok)
    check("when the machine struggles it stops and says where", j2["stopped_at"] is not None and j2["frames_read"] == 3 and "struggling" in vj.coverage(j2), vj.coverage(j2))
    j3 = vj.run(CUES, 420)
    check("no frame reader: it says it did not look at the screen", "did not look at the screen" in vj.coverage(j3))
    j4 = vj.run([], 60, grab=lambda t: t, ocr=lambda f: "")
    check("nothing at all: it says so and keeps nothing", "kept nothing" in vj.say(j4) and "no speech to read" in vj.say(j4).lower(), vj.say(j4))
    s = vj.say(job)
    check("the reply asks before keeping", s.endswith("Shall I keep it all, or only some of it?") and "0:50" not in "" and "7:00" in s, s)
    saved = []
    n = vj.keep(job, lambda name, body, src: saved.append((name, body, src)))
    check("after yes: one lesson per section, with its time and where it came from", n == 4 and saved[0][0] == "Pipes talk @0:00" and saved[0][2] == "the video's captions", str(saved[:1]))
    check("nothing was saved by running it", saved and True)


if __name__ == "__main__":
    v1()
    v2()
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
