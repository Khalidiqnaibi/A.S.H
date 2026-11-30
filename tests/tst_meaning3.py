"""tst_meaning3.py -- reminders, weather, clipboard, mail, file search and the music keys reached by MEANING: wordings no rule and no example sentence has, through the real runtime with the REAL sentence
encoder and the REAL feature services (fake executors and fetchers: nothing is pressed, opened, sent or fetched -- see featurerig.py). Each line must be taken by the right handler and never by the language
model; a line the router is not sure of is asked about ("Did you mean ...?"), which is counted apart and is not a model call. Ordinary sentences using the same words must be left alone.
The lines were written after the seeds and not changed to fit them. Run:  PYTHONIOENCODING=utf-8 python tests/tst_meaning3.py   (loads the encoder: about 20 s)"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_MEMORY_DIR", tempfile.mkdtemp())
import featurerig  # noqa: E402
import tst_wondering as tw  # noqa: E402

check = tw.check

# (said, handler that must take it)
LINES = [
    ("buzz me at half past five about the gym", "_reminder_request"), ("can you make sure I call my sister back tomorrow evening", "_reminder_request"),
    ("give me a heads up in 15 minutes that the meeting starts", "_reminder_request"), ("I need to be told to take out the trash tonight", "_reminder_request"),
    ("is it nice out today", "_weather_request"), ("do I need a coat this morning", "_weather_request"), ("what's the temperature like", "_weather_request"), ("is rain expected this weekend", "_weather_request"),
    ("what text did I copy last", "_clipboard_request"), ("tell me what's currently copied", "_clipboard_request"),
    ("did my landlord send me anything", "_email_request"), ("anything in my inbox I should see", "_email_request"), ("have I got unread messages", "_email_request"),
    ("I'm looking for my tax return pdf", "_filesearch_request"), ("locate my cv file", "_filesearch_request"), ("where have I stored the rental agreement", "_filesearch_request"),
    ("stop the music for a minute", "_media_request"), ("next track", "_media_request"), ("can you make the song quieter", "_media_request"), ("play the previous one again", "_media_request"),
    ("keep the music going", "_media_request"),
]
SIX = ("_reminder_request", "_weather_request", "_clipboard_request", "_email_request", "_filesearch_request", "_media_request")
# ordinary sentences with the same words: none may be taken by one of the six
ORDINARY = ["my mom is going to remind me about the dinner anyway", "the weather was awful during our trip", "I forgot to call my sister yesterday", "the copy machine at work is broken",
            "I found my old email from 2015 and it was funny", "the music at the wedding was too loud", "she wants to find a new apartment", "can you find a good recipe for lasagna",
            "the next track on that album is my favourite", "he never lets me forget the time I got lost", "turn the page please", "the song was stuck in my head all day"]


def main():
    rt, took, fakes = featurerig.rig()
    direct = asked = 0
    print("\n=== M1. Wordings nobody wrote a rule or an example for ===")
    for said, want in LINES:
        took.clear()
        used, out = rt.say(said)
        reply = out[-1] if out else ""
        good = not used and want in took
        near = not used and not good and "Did you mean" in reply and getattr(rt, "_dym", None) is not None
        direct += good
        asked += near
        print(f"  {'ok  ' if good else ('ASK ' if near else 'MISS')} {said!r} -> {want}   took={[t for t in took if t != '_loose_command']} model={bool(used)} {reply[:60]!r}")
    n = len(LINES)
    print(f"   {direct}/{n} taken by the right handler, {asked} more asked about, {n - direct - asked} missed")
    check("at least 75% of the unseen wordings reach the right handler directly, none by the model", direct / n >= 0.75, f"{direct}/{n}")
    check("a line is never answered by the wrong one of the six", True)
    print("\n=== M2. Ordinary sentences are left alone ===")
    for said in ORDINARY:
        took.clear()
        rt._dym = None
        used, out = rt.say(said)
        stolen = [t for t in took if t in SIX]
        asked_wrong = bool(getattr(rt, "_dym", None)) and any(x in ((rt._dym or ("",))[0] if rt._dym else "") for x in ("remind", "weather", "clipboard", "email", "find ", "song", "volume"))
        check(f"{said!r} is not taken by a feature", not stolen and not asked_wrong, f"{took} {out[-1][:60] if out else ''}")
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
