"""tst_tts_retry.py -- when Kokoro's phonemizer raises on a span (28 Nov: "words count mismatch"), the reply is not left without a voice: the span is tried again as plain text, then in halves,
and only a part that still fails is skipped. A fake engine; no model, no audio. Run:  PYTHONIOENCODING=utf-8 python tests/tst_tts_retry.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import numpy as np  # noqa: E402
import tst_wondering as tw  # noqa: E402
from tools import tts  # noqa: E402

check = tw.check


class Fake:
    def __init__(self, bad):
        self.bad, self.calls = bad, []

    def create(self, text, voice="", speed=1.0, lang=""):
        self.calls.append(text)
        if self.bad(text):
            raise ValueError("words count mismatch")
        return np.ones(100, dtype="float32") * 0.1, 24000


def engine(bad):
    e = tts.TTSEngine.__new__(tts.TTSEngine)
    e.engine = Fake(bad)
    return e


def main():
    print("\n=== T1. A span the phonemizer chokes on ===")
    tts.np = np
    e = engine(lambda t: False)
    s, r = e._say_span("Hello there.", "af_heart", 1.0)
    check("a good span is one call", s is not None and r == 24000 and len(e.engine.calls) == 1)
    e = engine(lambda t: "#" in t or "\u2192" in t)
    s, r = e._say_span("Open it \u2192 then #close it.", "af_heart", 1.0)
    check("a symbol it chokes on: said again as plain text", s is not None and e.engine.calls[-1] == "Open it then close it." and len(e.engine.calls) == 2, str(e.engine.calls))
    e = engine(lambda t: len(t.split()) > 5)
    s, r = e._say_span("one two three four five six seven eight nine ten", "af_heart", 1.0)
    check("a long one it chokes on: said in two halves", s is not None and len(s) == 200, f"{None if s is None else len(s)} {e.engine.calls}")
    e = engine(lambda t: True)
    s, r = e._say_span("hi", "af_heart", 1.0)
    check("one that cannot be said is skipped, not raised", s is None)
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
