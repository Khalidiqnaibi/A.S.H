"""live_mind.py -- the Mind work on a REAL ASH (same isolation as live_ash.py: fresh copy, empty memory, own ports, nothing acting on the machine, the real Ollama model): the 1 Dec 14:54 conversation about neural
networks and the 2 Dec lines, said in order. It prints every reply with the pathway that gave it and flags the known bad answers; reading the replies is the check (the model's words are not asserted).

    PYTHONIOENCODING=utf-8 python tests/live_mind.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import live_ash as la  # noqa: E402

LINES = [
    "I believe, and this is my conspiracy theory, that LMs, or really the idea of a neural network, is the most inefficient way to solve a problem ever.",
    "My idea is that we need a better neural network that is a simulation of the human neurons",
    "What do you think?",
    "What do you think about my idea and my conspiracy theory?",
    "What do you remember about my conspiracy theory about the neural network?",
    "Why?",
    "What can you tell me about your memory structure?",
    "Nice, good shit",
    "I meant CPU",
    "How do you use your mind",
    "what are the weak spots in your code",
    "what patterns have you noticed in what I do",
]
BAD = ["Let's focus on refining your ideas", "I don't know if I can provide a meaningful response", "Video: The 7 Levels", "CPU at", "looking it up first", "How to change your conspiracy theory"]


def main():
    live = la.Live(keep="--keep" in sys.argv)
    try:
        print("starting a real ASH ...", flush=True)
        live.start()
        print("up.\n", flush=True)
        bad = 0
        for s in LINES:
            r = live.say(s, settle=120.0)
            t = str(r.get("text") or "")
            flag = [b for b in BAD if b.lower() in t.lower()]
            bad += bool(flag)
            print(f"> {s}\n  [{r.get('pathway') or '?'}] {t[:420]}" + (f"\n  !! known bad answer: {flag}" if flag else "") + "\n", flush=True)
        print(f"{len(LINES) - bad}/{len(LINES)} without a known bad answer")
        return 1 if bad else 0
    finally:
        live.stop()


if __name__ == "__main__":
    sys.exit(main())
