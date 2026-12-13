"""tst_selfknow.py -- ASH knows what it runs on and does not claim senses it hasn't: 'what model are you running', 'what can you see', 'can you hear me' are answered from the
live state; a model answer that says it sees/hears when the camera or microphone is off is replaced; a changed model is said once. Fakes only, offline.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_selfknow.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
from src.daemon.selfaware import selfknow as sk  # noqa: E402

check = tw.check
F = {"model": "mistral", "light_model": "qwen3.5:1.5b", "face": True, "camera": False, "screen": True, "muted": False, "paused": False, "episodes": 1400, "entities": 380}


def main():
    print("\n=== S1. Asking ===")
    for t, want in [("what model are you running", "model"), ("which model is answering", "model"), ("what can you see right now", "see"), ("can you see me", "see"),
                    ("can you hear me", "hear"), ("are you listening right now", "hear"), ("Ash, what are you running on", "model"), ("what is the capital of peru", None), ("can you see the problem here", None)]:
        check(f"{t!r} -> {want}", sk.asks(t) == want, str(sk.asks(t)))
    print("\n=== S2. Answers come from the state ===")
    check("the model, and that it is mostly rules", "mistral" in sk.answer("model", F) and "rules" in sk.answer("model", F))
    check("camera off is said", "camera is off" in sk.answer("see", F), sk.answer("see", F))
    check("privacy on means nothing is seen", sk.answer("see", dict(F, paused=True)).startswith("No"))
    check("8 Dec 14:40: 'how can I connect the extension' and 'what extension' are answered with the steps, no model",
          sk.asks("How can I connect the extension?") == "extension" and sk.asks("What extension?") == "extension"
          and "Load unpacked" in sk.answer("extension", dict(F, tabs=False)) and "extension/ash-tabs" in sk.answer("extension", dict(F, tabs=False))
          and "sensor is on" in sk.answer("extension", dict(F, tabs=True)))
    check("8 Dec: a model that says it will switch (nothing ran) or that it saw you clicking (nothing was watched) is replaced",
          sk.ungrounded("Understood. I'll switch to Gemini now.", F).startswith("I haven't done that") and sk.ungrounded("You're building something fun, huh? I see you've been clicking around.", F).startswith("I haven't been watching")
          and sk.ungrounded("Sure, I'll explain how Gemini differs from Claude.", F) is None)
    check("a muted microphone is said", "microphone is off" in sk.answer("hear", dict(F, muted=True)))
    print("\n=== S3. Claims that are not so ===")
    check("'I can see you look tired' with the camera off is replaced", sk.ungrounded("I can see you look tired today.", F) and "can't see you" in sk.ungrounded("I can see you look tired today.", F), str(sk.ungrounded("I can see you look tired today.", F)))
    check("with the camera on it stands", sk.ungrounded("I can see you look tired today.", dict(F, camera=True)) is None)
    for ok in ("I see you've been exploring some interesting YouTube videos.", "I see you're frustrated.", "I can see you're working hard on this.", "I see you want to learn logic.", "I see that you like logic."):
        check(f"a bare 'I see you ...' that means 'I understand' is not a claim to have looked (30 Nov: it was replaced by 'I can't see you right now'): {ok!r}", sk.ungrounded(ok, F) is None, str(sk.ungrounded(ok, F)))
    check("a real claim still is: 'I see you at your desk'", sk.ungrounded("I see you at your desk.", F) is not None)
    check("'I heard you' with the microphone muted is replaced", sk.ungrounded("I heard you say that.", dict(F, muted=True)) is not None)
    check("an ordinary sentence is left alone", sk.ungrounded("The match starts at eight and I see why you like it.", F) is None)
    check("'I've opened Chrome' with nothing run is replaced", "nothing ran" in (sk.ungrounded("Sure, I've opened Chrome for you.", F) or ""), str(sk.ungrounded("Sure, I've opened Chrome for you.", F)))
    check("'I muted the mic' is replaced, and 'I opened up about it' is not", sk.ungrounded("I muted the mic.", F) is not None and sk.ungrounded("The shop opened late and I was annoyed.", F) is None)
    heard = {"episodes": 5}
    has = lambda words: "parrot" in words
    check("'I remember you said ...' with nothing like it in memory is replaced", "don't actually have that" in (sk.ungrounded("I remember you said your parrot was called Kiwi.", dict(F, **heard), lambda w: False) or ""))
    check("and stands when memory has it", sk.ungrounded("I remember you said your parrot was called Kiwi.", dict(F, **heard), has) is None)
    check("with an empty memory it is replaced with no lookup at all", sk.ungrounded("I remember when we talked about parrots.", dict(F, episodes=0)) is not None)
    print("\n=== S4. A changed model ===")
    check("said when it changed", sk.model_change("mistral", "qwen3.5:4b") == "I'm thinking with qwen3.5:4b now; last time it was mistral.")
    check("not when it didn't, or the first time", sk.model_change("mistral", "mistral") == "" and sk.model_change("", "mistral") == "")
    print("\n=== S5. In the runtime ===")
    import tst_modellast as tm
    rt = tm.rig()
    used, said = rt.say("what can you see right now")
    check("answered by rule, no model", not used and said and "camera" in said[-1], f"{used} {said}")
    rt = tm.rig()
    used, said = rt.say("are you listening right now")
    check("hearing answered by rule", not used and said and True, f"{used} {said}")
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


def s9_bare_see():
    print(chr(10) + "=== S9. 'What do you see?' with nothing on (4 Dec 12:58, 12:59, 19:05: the model made something up) ===")
    from src.daemon.selfaware import selfknow
    check("'What do you see?' is the senses question", selfknow.asks("What do you see?") == "see", str(selfknow.asks("What do you see?")))
    f = {"paused": False, "camera": False, "screen": False}
    a = selfknow.answer("see", f)
    check("both off: said, with how to make it look", "camera is off" in a and "look around" in a, a)
    check("'what do you see in this code' is not it", selfknow.asks("what do you see in this code") is None)
    import tst_modellast as tm
    rt = tm.rig()
    rt.say("I want to build something with a Raspberry Pi")
    used, said = rt.say("Did you hear me, Ash?")
    check("4 Dec 13:12: 'Did you hear me?' says what was heard last, no model", not used and said and "Raspberry Pi" in said[-1], str(said))
    check("'did you hear about the new phone' is not it", selfknow.asks("did you hear about the new phone") is None)


if __name__ == "__main__":
    s9_bare_see()
    main()
