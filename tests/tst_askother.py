"""
tst_askother.py -- 'Ask that to Gemini' (1 Dec 15:16, went to the model): the last question handed to another assistant. Nothing is sent by ASH: the assistant's page is opened in the person's browser, the question is
on the clipboard too, and nothing happens until a yes that has been told exactly what will be passed on.

Run:  PYTHONIOENCODING=utf-8 python tests/tst_askother.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
from src.daemon.agenda import askother  # noqa: E402

check = tw.check


def a1_unit():
    print(chr(10) + "=== A1. The pieces ===")
    check("the assistant is named in the line", askother.assistant("Ask that to Gemini.") == "gemini" and askother.assistant("put that question to Chat GPT") == "chatgpt"
          and askother.assistant("see what Copilot says about that") == "copilot" and askother.assistant("ask that to the machine") is None)
    check("a request to ask is an ask; a command that names an app is not (5 Dec 15:29, 15:30)", all(askother.is_ask(x) for x in ("ask that to Gemini", "put that question to ChatGPT", "see what Copilot says about that", "send my last question to Claude"))
          and not any(askother.is_ask(x) for x in ("tell me the time then switch to Claude then shut down", "make a plan: tell me the time then switch to Claude then shut down", "Switch to Cloud, then shut down.", "switch to Claude", "open Claude", "close Claude and shut down")))
    check("'cloud' is Claude only after 'ask / to / with', not the weather", askother.assistant("ask that to cloud") == "claude" and askother.assistant("the cloud was full of storms") is None)
    lines = ["What do you think about my conspiracy theory about neural networks?", "How much faster is an FPGA than a GPU for matrix multiplication?", "Ask that to Gemini."]
    check("the last real question, not the request to ask", askother.last_question(lines) == "How much faster is an FPGA than a GPU for matrix multiplication?", askother.last_question(lines))
    check("questions about ASH itself are not passed on", askother.last_question(["What do you know about your memory?"]) == "")
    check("the page: ChatGPT and Claude take the question in the address; Gemini does not", askother.url_for("chatgpt", "a b?") == "https://chatgpt.com/?q=a%20b%3F" and askother.url_for("gemini", "x") == "https://gemini.google.com/app")


def a2_runtime():
    print(chr(10) + "=== A2. By meaning, with a yes ===")
    import tst_realclassifier as trc
    rt, took = trc.rig_with_encoder()
    opened, clip = [], []

    class Ex:
        def open(self, target):
            opened.append(target)
            return True
    rt.desktop = type("D", (), {"ex": Ex(), "_pending": None, "hear": lambda self, *a, **k: None})()
    rt.clipboard = type("C", (), {"write": lambda self, t: clip.append(t) or True})()
    rt._said_log.append("How much faster is an FPGA than a GPU for matrix multiplication?")
    took.clear()
    used, out = rt.say("ask that to Gemini")
    check("'ask that to Gemini' says exactly what it will open and pass on, and asks", not used and "Gemini" in out[-1] and "How much faster is an FPGA" in out[-1] and out[-1].endswith("Go ahead?") and opened == [], f"model={used} {out[-1:]} {opened}")
    used, out = rt.say("yes")
    check("a yes opens it and puts the question on the clipboard too", opened == ["https://gemini.google.com/app"] and clip and clip[0].startswith("How much faster") and "Opened Gemini" in out[-1], f"{opened} {clip} {out[-1:]}")
    opened.clear()
    rt._said_log.append("What is a pushdown automaton?")
    used, out = rt.say("put that question to ChatGPT")
    used, out = rt.say("no")
    check("a no sends nothing", opened == [] and "won't send" in out[-1], f"{opened} {out[-1:]}")
    for said in ["tell me the time then switch to Claude then shut down", "make a plan: tell me the time then switch to Claude then shut down", "Switch to Cloud, then shut down.", "switch to Claude"]:
        used, out = rt.say(said)
        check(f"{said!r} is not offered as a question to send to Claude", not any("passes your question" in o or "Go ahead?" in o and "Claude" in o for o in out), str(out[-2:]))
    used, out = rt.say("ask Omar to call me back")
    check("'ask Omar to call me back' is not it", "Go ahead?" not in (out[-1] if out else ""), str(out[-1:]))


if __name__ == "__main__":
    a1_unit()
    a2_runtime()
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
