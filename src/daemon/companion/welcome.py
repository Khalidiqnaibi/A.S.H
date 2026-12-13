"""
src/daemon/companion/welcome.py

What ASH says the first time it runs with an empty memory -- a fresh clone ships none of the previous user's. Short: who it is, what it keeps and where, how to tell it a name, and five things to try that
all work without a language model.
"""

from __future__ import annotations


def text(user: str = "") -> str:
    who = "" if user and user.strip().lower() not in ("user", "the user", "") else " Say “call me <your name>” so I know who you are."
    return ("Hello -- I'm ASH. I run on this computer, keep what I learn about you in this folder, and nothing leaves the machine unless you turn a feature on." + who
            + " Try: “what can you do”, “remember Omar is my cousin”, “learn from my documents folder”, “learn how to make a thumbnail”, or “check your setup”. “Privacy on” stops me looking and listening.")
