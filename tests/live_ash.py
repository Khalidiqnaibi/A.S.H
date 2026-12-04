"""live_ash.py -- a REAL ASH, started for the test: the real daemon, the real sentence encoder and classifier, the real rules, the real concept network and memory code, the real Ollama model and the real web
for learning -- in a fresh copy of the repository, with its own empty memory, its own ports, and everything that would act on the machine switched off (apps, media keys, mail, smart home, speech, the
face, the console window, the microphone, the camera, the screen). It never touches your ASH, your memory, your Ollama or any process but its own.

    PYTHONIOENCODING=utf-8 python tests/live_ash.py                       the built-in cases (the lines that failed on real use)
    PYTHONIOENCODING=utf-8 python tests/live_ash.py --journal state/journal/2026-11-29.jsonl   also replay the lines said to ASH in a journal, and report which reached the model
    PYTHONIOENCODING=utf-8 python tests/live_ash.py --keep                keep the temporary copy (and its logs) afterwards

Cases are (what is said, a check on what comes back). A case fails when the reply is wrong OR when the language model answered it ("pathway" slow) and it should not have.
"""
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

PORT, UIPORT, TABPORT = 18787, 18788, 18831
SWITCHED_OFF = ["ui", "face", "speech", "desktop", "media", "email", "smarthome", "samsung_notes", "phone", "photobooth", "vision", "filesearch", "calendar", "weather", "free_moments", "remarks",
                "play", "kids", "voice", "watch", "briefings", "routines", "research"]


TRAP = r"""
# live-test trap: nothing the instance does may touch this machine. Every attempt is recorded in live_trap.log and refused.
import os, subprocess, sys, time
_LOG = os.path.join(os.environ.get("ASH_MEMORY_DIR", "."), "live_trap.log")
def _rec(kind, what):
    try:
        open(_LOG, "a", encoding="utf-8").write(f"{time.time():.0f} {kind} {str(what)[:200]}\n")
    except Exception:
        pass
_orig_popen = subprocess.Popen
_APPS = ("notepad", "calc", "calculator", "chrome", "msedge", "opera", "firefox", "excel", "outlook", "winword", "powerpnt", "explorer", "spotify", "discord", "code", "wt", "mspaint", "vlc", "slack", "teams", "terminal", "taskkill", "ms-settings", "xdg-open", "open")
def _is_launch(args):
    parts = [str(x) for x in args] if isinstance(args, (list, tuple)) else str(args).split()
    low = " ".join(parts).lower()
    first = os.path.basename(parts[0]).lower().replace(".exe", "") if parts else ""
    if first in _APPS:
        return True
    return (" start " in " " + low + " " and first in ("cmd", "powershell", "pwsh")) or "start-process" in low or "taskkill" in low or "stop-process" in low
class _P(_orig_popen):
    def __init__(self, args, *a, **k):
        if _is_launch(args):
            _rec("popen", args)
            args, k, a = [sys.executable, "-c", "pass"], {}, ()
        super().__init__(args, *a, **k)
subprocess.Popen = _P
if hasattr(os, "startfile"):
    os.startfile = lambda target, *a, **k: _rec("startfile", target)
os.system = lambda cmd: (_rec("system", cmd), 0)[1]
try:
    import webbrowser
    webbrowser.open = lambda url, *a, **k: (_rec("webbrowser", url), True)[1]
except Exception:
    pass
try:
    import ctypes
    u = ctypes.windll.user32
    for name in ("keybd_event", "SendInput", "mouse_event", "SetCursorPos", "SetForegroundWindow", "ShowWindow", "PostMessageW", "SendMessageW"):
        setattr(u, name, (lambda n: (lambda *a, **k: (_rec("user32." + n, a[:2]), 0)[1]))(name))
except Exception:
    pass
"""


def stage(dest: str) -> None:
    """A copy of the repository as it is on disk now (committed and not), without any memory or state: a fresh install."""
    files = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True).stdout.splitlines()     # new files not yet committed too
    skip = ("entities.json", "episodic_memory.json", "episodic_memory.jsonl", "state/", "logs/", "documentation/")
    for f in files:
        if f.startswith(skip) or not os.path.exists(os.path.join(ROOT, f)):
            continue
        d = os.path.join(dest, f)
        os.makedirs(os.path.dirname(d), exist_ok=True)
        shutil.copy2(os.path.join(ROOT, f), d)
    for extra in ("knowledge",):
        if os.path.isdir(os.path.join(ROOT, extra)) and not os.path.isdir(os.path.join(dest, extra)):
            shutil.copytree(os.path.join(ROOT, extra), os.path.join(dest, extra))
    cfg = {k: {"enabled": False} for k in SWITCHED_OFF}
    cfg["control"] = {"enabled": True, "host": "127.0.0.1", "port": PORT, "require_token": True}
    cfg["ui"] = {"enabled": False, "port": UIPORT, "open_on_start": False, "open_on_message": False}
    cfg["sensors"] = {"browser_tabs": {"enabled": False, "port": TABPORT}}
    for f in [x for x in os.environ.get("ASH_LIVE_FEATURES", "").split(",") if x]:          # features to switch ON for a wide run (the trap in sitecustomize refuses every launch, key press and click)
        cfg[f] = {"enabled": True}
    if os.environ.get("ASH_LIVE_NO_DEFER"):                  # a busy machine (memory over 92%) would defer every model question and shift the replies; to test the answers, not the governor
        cfg["llm"] = {"defer_at_memory_pct": 101}
    os.makedirs(os.path.join(dest, "_trap"), exist_ok=True)
    open(os.path.join(dest, "_trap", "sitecustomize.py"), "w", encoding="utf-8").write(TRAP)
    json.dump(cfg, open(os.path.join(dest, "daemon.json"), "w"), indent=1)


def _port_free(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


class Live:
    def __init__(self, keep: bool = False):
        self.keep, self.dir, self.proc, self.token = keep, tempfile.mkdtemp(prefix="ash-live-"), None, None

    def start(self, timeout: float = 420.0) -> None:
        for p in (PORT, UIPORT, TABPORT):
            if not _port_free(p):
                raise RuntimeError(f"port {p} is in use -- something else is running there; not starting")
        stage(self.dir)
        if getattr(self, "seed_lessons", None):
            os.makedirs(os.path.join(self.dir, "state", "life"), exist_ok=True)
            json.dump({"items": self.seed_lessons, "queue": []}, open(os.path.join(self.dir, "state", "life", "learned.json"), "w", encoding="utf-8"))
        env = dict(os.environ, PYTHONPATH=os.path.join(self.dir, "_trap"), PYTHONIOENCODING="utf-8", ASH_MEMORY_DIR=self.dir, ASH_BRAIN_STATE=os.path.join(self.dir, "state", "brain"), ASH_CONCEPT_STATE=os.path.join(self.dir, "state", "concepts"))
        out = open(os.path.join(self.dir, "live.out"), "w", encoding="utf-8")
        self.proc = subprocess.Popen([sys.executable, "ashd.py", "--dry", "--config", "daemon.json"], cwd=self.dir, env=env, stdout=out, stderr=subprocess.STDOUT)
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError("ASH exited while starting -- see " + os.path.join(self.dir, "live.out"))
            try:
                tp = os.path.join(self.dir, "state", "control.token")
                if os.path.exists(tp):
                    self.token = open(tp, encoding="utf-8").read().strip()
                    if self._ctl("status", 5.0).get("ok"):
                        return
            except Exception:
                pass
            time.sleep(3)
        raise RuntimeError("ASH did not come up in time")

    def _ctl(self, cmd: str, timeout: float):
        from src.daemon.service import control_client
        return control_client(cmd, port=PORT, timeout=timeout, token=self.token)

    def answers(self):
        """Everything ASH has said so far, from its own log (a lookup that runs beside the loop answers later than the reply to the line)."""
        try:
            rows = open(os.path.join(self.dir, "logs", "ashd.log"), encoding="utf-8", errors="replace").read().splitlines()
        except OSError:
            return []
        return [l.split("[ANSWER via speak] ", 1)[1] for l in rows if "[ANSWER via speak] " in l]

    def say(self, text: str, timeout: float = 240.0, settle: float = 90.0, first_wait: float = 10.0):
        """What a person typing `text` to ASH gets: {"text", "pathway", ...}. The words are read from ASH's own log (the control reply can arrive one answer late after a lookup that
        ran beside the loop); a first reply that is only "looking that up" is waited past, to the answer that follows."""
        n0 = len(self.answers())
        try:
            r = self._ctl("say " + text, timeout)
        except Exception as e:
            return {"ok": False, "error": type(e).__name__, "text": ""}
        ack = re.compile(r"^(?:I don't know .{2,60} yet -- looking it up|Looking that up|Reading it|Checking myself|One sec|Give me a second|On it|Working on it|Let me see|Hmm, let me chew|Beep boop)")
        t0, got = time.time(), []
        while time.time() - t0 < settle:
            got = self.answers()[n0:]
            if got and not ack.match(got[-1]):
                break
            if not got and time.time() - t0 > first_wait:
                break
            time.sleep(1.0)
        real = [g for g in got if not ack.match(g)]
        return dict(r, text=(real[-1] if real else got[-1]) if got else str(r.get("text") or ""))

    def stop(self) -> None:
        try:
            if self.proc is not None and self.proc.poll() is None:
                try:
                    self._ctl("shutdown", 10.0)
                except Exception:
                    pass
                try:
                    self.proc.wait(timeout=30)
                except Exception:
                    self.proc.terminate()                  # our own process, and only that one
        finally:
            if not self.keep:
                shutil.rmtree(self.dir, ignore_errors=True)


    def lessons(self):
        """What ASH has kept as lessons, read from its own file."""
        try:
            return json.load(open(os.path.join(self.dir, "state", "life", "learned.json"), encoding="utf-8")).get("items", {})
        except Exception:
            return {}


def used_model(r) -> bool:
    return str(r.get("pathway") or "").lower() in ("slow", "escalated")


# (said, check on the reply text, may the model answer it?)
CASES = [
    ("how to teach you a new concept", lambda t: "from Google" in t, False),
    ("what can you do with concepts", lambda t: "from Google" in t, False),
    ("what model are you running", lambda t: "thinking with" in t, False),
    ("what is 12 times 7", lambda t: "84" in t, False),
    ("what do you know", lambda t: t.startswith("I know "), False),
    ("what concepts do you know", lambda t: "concept" in t and "Say “from Google" not in t, False),
    ("show me the concept tree for you", lambda t: "concept" in t, False),
    ("learn from this : {kb}", lambda t: "I read 3 files" in t, False),
    ("ye thats right", lambda t: "keep" in t.lower(), False),
    ("what did you learn", lambda t: "coverage check" in t and "---" not in t and "name:" not in t, False),
    ("how do you make a coverage check", lambda t: "coverage check" in t and "checklist" in t.lower() or "list what was asked" in t.lower(), False),
    ("show me the relationship tree for khalid", lambda t: len(t) > 10 and "don't know the relationship tree" not in t, False),
    ("show me the 2nd degree relatives for immortal", lambda t: len(t) > 10 and "don't know the 2nd degree" not in t, False),
    ("learn how to use linux pipes", lambda t: len(t) > 20, False),
    ("what did your learn about linux pipes", lambda t: ("process" in t.lower() or "pipeline" in t.lower()) and "Say “from Google" not in t, False),
    ("how to use linux pipes", lambda t: ("process" in t.lower() or "pipeline" in t.lower()) and len(t) > 60, False),
    ("test them", lambda t: len(t) > 20, False),
    ("why", lambda t: len(t) > 20, False),
    ("try a mix of faces", lambda t: True, False),
    ("check my memory", lambda t: "looks clean" in t or "episodes" in t, False),
    ("clean up my memory", lambda t: "clean" in t.lower() or "Go ahead" in t, False),
    ("which questions went to the model today", lambda t: len(t) > 10, False),
    ("what do you know about linux pipes", lambda t: t.startswith("About linux pipes"), False),
    ("what are the similarity between them and your pipe tool", lambda t: "What they share:" in t and "my pipes" in t, False),
    ("what did you learn", lambda t: len(t) > 20, False),
    ("what does that mean", lambda t: len(t) > 15, False),
    ("how would you search a youtube video", lambda t: "Google search" in t, False),
    ("what model are you running", lambda t: "thinking with" in t, False),
    ("what about now", lambda t: "thinking with" in t, False),
    ("check your setup", lambda t: "setup" in t.lower() or "issing" in t or "complete" in t, False),
    ("chek my memory", lambda t: "looks clean" in t or "episodes" in t or "memory" in t.lower(), False),
    ("claen up my memory", lambda t: "clean" in t.lower() or "Go ahead" in t, False),
    ("how to tecah you a new conecpt", lambda t: "from Google" in t, False),
    # 30 Nov: the session that went wrong, as lines -- by meaning, never the model
    ("Stop, stop, stop, stop.", lambda t: "plan" not in t.lower() and "Go ahead" not in t, True),
    ("how is Omar connected to me", lambda t: "don't have" in t or "Omar" in t, False),
    ("have you sent anything online since this morning", lambda t: "sent" in t.lower() or "Nothing" in t or "request" in t.lower(), False),
    ("what apps do I have installed", lambda t: True, True),
    # the knowing gate: an unknown concept is learned (online) before the answer -- the model may answer after, with the lesson in hand
    ("what is a stellarator", lambda t: len(t) > 25 and "I don't know" not in t[:30], True),
    # 30 Nov, the features of this session on a real instance (no model for any of them)
    ("remember if the camera is off then I can't see you", lambda t: t.startswith("Rule 1:"), False),
    ("assume the camera is off", lambda t: "Assuming" in t and "see you" in t, False),
    ("what must be true given what I've told you", lambda t: "follows" in t, False),
    ("why does that follow", lambda t: t.startswith("Because"), False),
    ("truth table for A and not B", lambda t: "contingent" in t or t.startswith("a |"), False),
    ("is this valid: if A then B; A; so B", lambda t: t.startswith("Valid"), False),
    ("show me everything you've learned", lambda t: t.startswith("What I've learned") or "haven't learned" in t, False),
    ("show my glossary", lambda t: "glossary" in t.lower(), False),
    ("I want you to be able to keep track of my gym days", lambda t: "Noted as request" in t, False),
    ("what have I asked you to add", lambda t: "asked me to add" in t or "gym days" in t, False),
    ("what have you not understood", lambda t: "model" in t or "Nothing" in t, False),
    ("quiz me", lambda t: "_____" in t or "haven't learned enough" in t, False),
    ("stop the quiz", lambda t: "quiz" in t.lower(), False),
]


# 29 Nov, as it really happened: the junk the old learner kept (taken from the real learned.json), your own skill file, then the questions and the forgetting that failed.
JUNK = {"use linux pipes ad an ai agent": {"summary": "Watch Netflix movies & TV shows online or stream right to your smart TV, game console, PC, Mac, mobile, tablet and more.", "source": "google", "at": 5.0},
        "how pipes work": {"summary": "Pipes of Peace is the fifth solo album by the English singer-songwriter Paul McCartney, released on 31 October 1983 through Parlophone and Columbia Records.", "source": "google", "at": 4.0},
        "Linux": {"summary": "Immortal: and this is me : KHALID IQNAIBI AI Software Engineer Backend & GenAI Developer khalidqnabi@gmail.com", "source": "your own history", "at": 3.0}}


def run_scenario(live: Live, kbfile: str):
    """Multi-turn, with the state read back from the file after each step. Returns the number of failures."""
    bad = 0

    def step(said, ok, what, wait=90.0, model_ok=False):
        nonlocal bad
        r = live.say(said, settle=wait)
        t = str(r.get("text") or "")
        L = live.lessons()
        good = bool(ok(t, L)) and (model_ok or not used_model(r))
        bad += 0 if good else 1
        print(f"{'PASS' if good else 'FAIL'}  {said[:50]!r}  [{r.get('pathway') or '?'}]  {what}  ->  {t[:130]!r}  lessons={sorted(L)}")
    step("learn from this : " + kbfile, lambda t, L: "linux pipes" in t.lower() and "Algorithmic guide" in t, "reads the file and says what it kept")
    step("yes", lambda t, L: "linux pipes" in L, "keeps it")
    step("what are pipes", lambda t, L: "Netflix" not in t and "McCartney" not in t and ("pipeline" in t.lower() or "Algorithmic" in t), "answers from YOUR file, not the advertisement or the album")
    step("nope forget that", lambda t, L: "Forgot" in t and "linux pipes" not in L, "forgets the lesson just answered (no regex had 'nope')")
    step("undo", lambda t, L: "linux pipes" in L, "brings it back")
    step("forget linux pipes", lambda t, L: "I have" in t and "Linux" in L, "names the two lessons that hold those words, and does not touch the lesson 'Linux'")
    step("yes", lambda t, L: "linux pipes" not in L and "use linux pipes ad an ai agent" not in L and "how pipes work" in L, "forgets exactly those")
    junk = ("Netflix", "McCartney", "Pipes of Peace", "KHALID", "Parlophone")
    step("what are pipes", lambda t, L: not any(j in t for j in junk), "no junk lesson is given as an answer (the album still sits in the store, and is never said)")
    step("how do I use a pipe", lambda t, L: not any(j in t for j in junk), "nor to a question in other words (nothing is known now, so the model may answer it, but never with the junk)", model_ok=True)
    step("clean up what you learned", lambda t, L: "how pipes work" in t and "Forget them?" in t, "names what does not look like what it says, and asks")
    step("yes", lambda t, L: "how pipes work" not in L and "Linux" not in L, "and forgets exactly that")
    return bad


def run_cases(live: Live, kb: str):
    bad = 0
    for said, ok, model_ok in CASES:
        said = said.replace("{kb}", kb)
        r = live.say(said)
        t = str(r.get("text") or "")
        good = bool(r.get("ok", True)) and ok(t) and (model_ok or not used_model(r))
        bad += 0 if good else 1
        print(f"{'PASS' if good else 'FAIL'}  {said[:60]!r}  [{r.get('pathway') or r.get('error') or '?'}]  {t[:150]!r}")
    return bad


def replay_journal(live: Live, path: str, limit: int = 60):
    sys.path.insert(0, os.path.join(ROOT, "tests"))
    import replay_journal as rj
    texts = rj.lines(path)[:limit]
    went = []
    for t in texts:
        r = live.say(t)
        if used_model(r):
            went.append((t, str(r.get("text") or "")[:100]))
    print(f"\n{len(texts)} lines replayed on the live instance; {len(went)} reached the language model")
    for t, a in went:
        print(f"  model <- {t}   -> {a!r}")
    return len(went)


def main(argv):
    keep = "--keep" in argv
    live = Live(keep=keep)
    live.seed_lessons = JUNK
    kb = tempfile.mkdtemp(prefix="ash-kb-")
    open(os.path.join(kb, "linux-pipes.md"), "w", encoding="utf-8").write("---|name: linux-pipes|description: Algorithmic guide to building, checking, and debugging Linux pipelines, followed by a reference description of pipes and common pipe-stage tools.|---|# Linux Pipes: Algorithm|Build a pipeline one stage at a time. Add a stage, run it with head, check the output, then add the next.|".replace("|", chr(10)))
    md1 = "---|name: coverage-check|description: Before saying a task is done, list what was asked and check each item against the result.|---|# Coverage check||Write the checklist of what was asked, then tick each item with evidence. Anything unticked is said plainly.|"
    md2 = "---|name: connector-discovery|description: Find and use the user's connected apps before answering.|---|When a task needs an app, search the connector list first, then pick the best match.|"
    open(os.path.join(kb, "01_coverage_check.md"), "w", encoding="utf-8").write(md1.replace("|", chr(10)))
    open(os.path.join(kb, "02_connector_discovery.md"), "w", encoding="utf-8").write(md2.replace("|", chr(10)))
    try:
        print("starting a real ASH (fresh copy, empty memory, nothing acting on this machine) ...", flush=True)
        live.start()
        print("up. running the cases ...\n", flush=True)
        bad = 0 if "--scenario" in argv else run_cases(live, kb)          # --scenario: only the turn-by-turn part
        print("\n--- 29 Nov, turn by turn ---")
        bad += run_scenario(live, os.path.join(kb, "linux-pipes.md"))
        for i, a in enumerate(argv):
            if a == "--journal" and i + 1 < len(argv):
                replay_journal(live, argv[i + 1])
        print(f"\n{len(CASES) - bad}/{len(CASES)} cases passed.  (copy kept at {live.dir})" if keep else f"\n{len(CASES) - bad}/{len(CASES)} cases passed.")
        return 1 if bad else 0
    finally:
        live.stop()
        shutil.rmtree(kb, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
