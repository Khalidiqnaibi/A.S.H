"""tst_affect.py -- the mood written into an episode and a concept is not the review classifier's certainty about "up arrow" (3 Dec: 'learn from my notes' -0.999, 'diagnosis' +0.96, 'up arrow' +0.978).
Run: PYTHONIOENCODING=utf-8 python tests/tst_affect.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tst_wondering as tw  # noqa: E402
from src.daemon.companion import affect  # noqa: E402

check = tw.check
SAYS = {"sentiment": "negative", "confidence": 0.999}
for t in ["learn from my notes", "diagnosis", "up arrow", "this statement is false", "what notes do i have", "give me an example", "switch to terminal then click up arrow until you see iwr", "what is your level of knowledge of your code"]:
    g = affect.gate(t, SAYS)
    check(f"{t!r} carries no feeling: neutral", g["sentiment"] == "neutral", str(g))
for t in ["dumbass", "you can dumbass", "Nice, good shit", "so your knowme code and features are useless .. wow", "I hate this!", "thanks"]:
    g = affect.gate(t, SAYS)
    check(f"{t!r} carries feeling: the classifier's reading is kept", g["sentiment"] == "negative", str(g))
check("a long mixed line is never certain", affect.gate("so your knowme code and features are useless .. wow", SAYS)["confidence"] <= 0.7)
check("nothing in, nothing out", affect.gate("hello", {}) == {})
print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
sys.exit(0 if tw.OK else 1)
