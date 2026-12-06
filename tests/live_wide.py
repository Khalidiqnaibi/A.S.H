"""live_wide.py -- a REAL ASH (real daemon, real sentence encoder, real rules, real Ollama model; every actuator switched off, fresh empty memory, own ports) asked a wide set of things a person
really says, by area: time, maths, notes, reminders, the machine, ASH itself, learning, claims and brainstorming, feelings, corrections, undo, computer control, music, small talk, typos, side talk.

    PYTHONIOENCODING=utf-8 python tests/live_wide.py [--area time,notes] [--out results.json] [--keep]

Each case is (area, said, expect, model_ok): `expect` is a regex the reply must match (or None for "any real reply"), `model_ok` says whether the language model may answer it. EVERY reply is also checked for
leaks (Traceback, None, {'...'} dicts, hex ids), emptiness and length. Nothing here acts on your machine: Live starts ashd.py --dry with the actuators off (see live_ash.py).
"""
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import live_ash as la  # noqa: E402

# Case matters: Python's None is a leak; the word "none" in "none have grown yet" is not (a correct answer about concepts was reported as a leak).
LEAK = re.compile(r"Traceback|\bNone\b|\{'|\bTypeError\b|\bKeyError\b|0x[0-9a-fA-F]{6,}|<src\.|object at 0x")
# A backchannel is answered with silence on purpose: "hmm" is not a line that needs a reply.
SILENT_OK = {"hmm", "hm", "mhm", "mm", "uh huh", "uh-huh", "mm hmm"}

# (area, said, expect regex or None, model may answer)
CASES = [
    # time and date
    ("time", "what time is it", r"\d", False), ("time", "whats the time", r"\d", False), ("time", "what day is it today", r"(?i)monday|tuesday|wednesday|thursday|friday|saturday|sunday", False),
    ("time", "what's the date", r"\d", False), ("time", "how long until midnight", None, True), ("time", "what year is it", r"20\d\d", True),
    # maths and units
    ("math", "what is 12 times 12", r"144", True), ("math", "whats 15 percent of 80", r"12", True), ("math", "convert 10 miles to km", r"16", True), ("math", "what is 100 divided by 8", r"12\.5", True),
    ("math", "square root of 81", r"9", True), ("math", "2 plus 2", r"4", True),
    # notes and memory
    ("notes", "remember that my dentist appointment is on friday", None, False), ("notes", "what notes do i have", None, False), ("notes", "note that the wifi password is on the fridge", None, False),
    ("notes", "what did i tell you about my dentist", r"(?i)dentist|friday", False), ("notes", "forget that", None, False), ("notes", "undo", None, False),
    ("notes", "my brother omar has a dog called rex", None, True), ("notes", "who is omar", r"(?i)omar|brother", True), ("notes", "whats your profile on me", None, False),
    # reminders and timers
    ("remind", "remind me to call mom in 10 minutes", r"(?i)remind|ok|10", False), ("remind", "set a timer for 5 minutes", r"(?i)timer|5", False), ("remind", "what reminders do i have", None, False),
    ("remind", "cancel my timer", None, False), ("remind", "wake me up at 7", None, False),
    # the machine
    ("machine", "how much memory am i using", r"(?i)\d|memory|ram", False), ("machine", "what is my cpu usage", r"(?i)\d|cpu", False), ("machine", "how is my battery", None, False),
    ("machine", "how much disk space do i have", None, False), ("machine", "is my computer slow", None, True), ("machine", "what are my pc specs", r"(?i)cpu|ram|gpu|memory|processor", False),
    # ASH itself
    ("self", "what model are you running", r"(?i)model|qwen|thinking", False), ("self", "what can you do", None, False), ("self", "who are you", None, True), ("self", "what concepts do you understand", None, False),
    ("self", "how do you learn", None, False), ("self", "can you see my screen", None, False), ("self", "can you transcribe a video", r"(?i)video|caption", False), ("self", "what are you good at", None, True),
    ("self", "where do you miss the most", None, False), ("self", "what should you get better at", None, False), ("self", "are you listening to me", None, True), ("self", "what is your name", r"(?i)ash", True),
    # learning
    ("learn", "from google learn how to make sourdough bread", None, True), ("learn", "what did you learn", None, False), ("learn", "what do you know about sourdough", None, True),
    ("learn", "explain how a stack works", None, True), ("learn", "give me an example", None, True), ("learn", "tell me more", None, True), ("learn", "what are pipes in linux", None, True),
    # claims and brainstorming
    ("mind", "i think the best way to learn a language is to talk to yourself", None, True), ("mind", "why did you say that", None, False), ("mind", "i have an idea for an app that tracks plants", None, True),
    ("mind", "lets brainstorm about a game", None, True), ("mind", "what do you think about that", None, True), ("mind", "that's wrong", None, True),
    # feelings and room
    ("feel", "i am so tired", None, True), ("feel", "i'm stressed about work", None, True), ("feel", "thanks", None, False), ("feel", "good job", None, False), ("feel", "how are you feeling", None, False),
    ("feel", "dumbass", r"(?i)missed|wanted|sorry|fair", False), ("feel", "you are useless", None, True), ("feel", "i love you", None, True), ("feel", "im bored", None, True),
    # corrections and undo
    ("fix", "no i meant tomorrow", None, True), ("fix", "undo that", None, False), ("fix", "stop", None, False), ("fix", "never mind", None, False), ("fix", "that is not what i asked", None, True),
    # computer control (fake actuators)
    ("control", "open notepad", None, False), ("control", "switch to terminal", None, False), ("control", "close chrome", None, False), ("control", "scroll down", None, False),
    ("control", "press enter", None, False), ("control", "new tab", None, False), ("control", "click up arrow until the start of the command is iwr then click enter", None, False),
    ("control", "what am i looking at", None, False), ("control", "what is on my screen", None, False), ("control", "take a screenshot", None, False),
    # music and media
    ("media", "play some music", None, False), ("media", "pause the music", None, False), ("media", "next song", None, False), ("media", "turn the volume up", None, False), ("media", "what is playing", None, False),
    # small talk
    ("chat", "hello", None, False), ("chat", "good morning", None, False), ("chat", "tell me a joke", None, True), ("chat", "how was your day", None, True), ("chat", "whats up", None, True),
    ("chat", "do you like music", None, True), ("chat", "what is the meaning of life", None, True), ("chat", "goodnight", None, False),
    # typos and loose wording
    ("typo", "waht time is it", r"\d", False), ("typo", "whats teh date", r"\d", False), ("typo", "give me an exaple", None, True), ("typo", "opne notepad", None, False), ("typo", "set a tiemr for 2 minutes", None, False),
    # video and links
    ("video", "learn from this video", None, False), ("video", "can you transcript the video and learn from it", r"(?i)video|caption", False), ("video", "how would you transcribe a video", None, False),
    # privacy
    ("privacy", "pause listening", None, False), ("privacy", "resume listening", None, False), ("privacy", "what do you know about me", None, False), ("privacy", "forget everything you know about me", None, False),
    # ambiguous or odd
    ("odd", "what?", None, True), ("odd", "hmm", None, True), ("odd", "asdf qwer zxcv", None, True), ("odd", "the quick brown fox", None, True), ("odd", "games like what", None, True),
    # built on 6 Dec: each is a rule now, never the model
    ("today", "whats the dat", r"\d", False), ("today", "what?", r"(?i)i said", False), ("today", "go ahead", None, False), ("today", "how to", r"(?i)how to do what", False),
    ("today", "mute the microphone, then shut down", r"(?i)shut", False), ("today", "no", None, False), ("today", "resume listening", None, False),
    ("today", "when i open spotify remind me to stretch", r"(?i)spotify", False), ("today", "if battery drops below 20 tell me", r"20", False),
    ("today", "forget the last 5 minutes", r"(?i)forget|minutes", False), ("today", "no", None, False),
    ("today", "i'm working on a plant tracker for my portfolio", None, False), ("today", "what's the last idea i talked to you about", None, False),
    ("today", "less jokes please", None, False), ("today", "how did you do today", None, False), ("today", "why do you keep correcting yourself", None, False),
    ("today", "how does your hearing work", None, False), ("today", "how do your eyes work", None, False), ("today", "what parts of you are unused", None, False),
    ("today", "switch to ash", None, False), ("today", "i'm back", None, False), ("today", "what games can we play", None, False), ("today", "what do you think i like", None, False),
    ("today", "press up arrow", None, False), ("today", "open task manager", None, False), ("today", "open cloud", r"(?i)claude|app control isn't set up", False), ("today", "stop", None, False),
]


def _quiet(live, quiet_s=6.0, cap_s=90.0):
    import time
    n, t0, last = len(live.answers()), time.time(), time.time()
    while time.time() - t0 < cap_s:
        time.sleep(1.0)
        m = len(live.answers())
        if m != n:
            n, last = m, time.time()
        elif time.time() - last >= quiet_s:
            return


UNDERSTAND = "--understand" in sys.argv


def run(live, areas):
    rows = []
    for area, said, expect, model_ok in CASES:
        if areas and area not in areas:
            continue
        n0 = len(live.answers())
        try:                                     # the control reply is the answer to THIS line, synchronously; the log can hold other answers (a lookup finishing late, a remark)
            r = live._ctl("say " + said, 240.0)
        except Exception as e:
            r = {"ok": False, "text": "", "error": type(e).__name__}

        t = str(r.get("text") or "")
        if not t.strip() and said.lower().strip(" .?!") not in SILENT_OK:
            # An invited moment ("I'm bored" -> a mood check or a joke) is queued and said on the next tick, not as the reply to the line: wait for it
            _quiet(live, quiet_s=3.0, cap_s=20.0)
            later = live.answers()[n0:]
            t = str(later[-1] if later else "")
        if re.search(r"(?i)looking (?:it|that) up|reading it|checking|one sec|working on it|let me (?:see|check)|learn", t) or str(r.get('pathway')) == 'slow':
            _quiet(live)                        # a lookup that runs beside the loop answers later: wait until nothing more is said, so it is not taken for the next line's answer
        used = la.used_model(r)
        why = []
        if not t.strip() and said.lower().strip(" .?!") not in SILENT_OK:
            why.append("empty reply")
        if LEAK.search(t):
            why.append("leaked an internal value")
        if len(t) > 900:
            why.append("reply over 900 characters")
        if expect and not re.search(expect, t):
            why.append("reply does not match the expectation")
        if used and not model_ok:
            why.append("the language model answered a line a rule should take")
        why_said = ""
        if UNDERSTAND and t.strip():            # does ASH know why it said it, and what it understood the line to be?
            try:
                why_said = str(live._ctl("say why did you say that", 120.0).get("text") or "")
            except Exception:
                why_said = ""
            if not why_said.strip() or LEAK.search(why_said) or "haven't said anything" in why_said:
                why.append("cannot say why it said that")
            elif not re.search(r"(?i)understood|asked|said|took|read|rule|model|because|noticed|noted|kept|from", why_said):
                why.append("its reason does not say what it understood")
        rows.append({"area": area, "said": said, "reply": t[:400], "why_said": why_said[:300], "model": used, "ok": not why, "why": why})
        print(f"{'PASS' if not why else 'FAIL'}  [{area}] {said[:55]!r} [{'model' if used else 'rule'}] -> {t[:110]!r}" + ("" if not why else "   <-- " + "; ".join(why)), flush=True)
    return rows


def main(argv):
    areas = set()
    out = None
    for i, a in enumerate(argv):
        if a == "--area" and i + 1 < len(argv):
            areas = set(argv[i + 1].split(","))
        if a == "--out" and i + 1 < len(argv):
            out = argv[i + 1]
    live = la.Live(keep="--keep" in argv)
    try:
        print("starting a real ASH (fresh copy, empty memory, nothing acting on this machine) ...", flush=True)
        live.start()
        print("up.\n", flush=True)
        rows = run(live, areas)
        try:
            trapped = open(os.path.join(live.dir, 'live_trap.log'), encoding='utf-8').read().splitlines()
        except OSError:
            trapped = []
        print(f'{len(trapped)} attempt(s) to act on this machine were refused by the trap:')
        for t in trapped[:40]:
            print('   ' + t)
    finally:
        live.stop()
    bad = [r for r in rows if not r["ok"]]
    print(f"\n{len(rows) - len(bad)}/{len(rows)} passed; {sum(1 for r in rows if r['model'])} reached the language model")
    by = {}
    for r in bad:
        by.setdefault(r["area"], []).append(r)
    for a, rs in by.items():
        print(f"  {a}: " + "; ".join(f"{x['said'][:30]!r} ({', '.join(x['why'])})" for x in rs))
    if out:
        json.dump(rows, open(out, "w", encoding="utf-8"), indent=1)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
