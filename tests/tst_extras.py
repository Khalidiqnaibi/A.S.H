"""tests/tst_extras.py -- macros (devices/macros.py), page areas (devices/uilabels.py), recorded voices (tools/voices.py) and the voice-off switch. No network, no keyboard, no model."""
import io
import os
import sys
import tempfile
import wave

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.daemon.devices import macros as M, uilabels as U
from src.daemon.devices.control import Action
from src.senses.actuators import SpeakActuator
from tools.voices import VoiceLibrary

failures = []


def check(name, ok, detail=""):
    print(("  PASS  " if ok else "  FAIL  ") + name + ("" if ok else f"  {detail}"))
    if not ok:
        failures.append(name)


def wav(seconds):
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(8000)
        w.writeframes(b"\x00\x00" * int(8000 * seconds))
    return b.getvalue()


def test_steps():
    check("plain keys ok", M.check_step({"kind": "keys", "keys": ["ctrl", "s"]}) is None)
    check("never-list refused", M.check_step({"kind": "keys", "keys": ["win", "l"]}) is not None)
    check("ask-first refused", M.check_step({"kind": "keys", "keys": ["alt", "f4"]}) is not None)
    check("long text refused", M.check_step({"kind": "type", "text": "x" * 400}) is not None)
    check("wait capped", M.check_step({"kind": "wait", "seconds": 60}) is not None)
    check("sign-in window not kept", M.from_action(Action("type", arg="hunter2"), "Sign in - Bank")[0] is None)
    check("typing kept elsewhere", M.from_action(Action("type", arg="hello"), "Notes - Notepad")[0] == {"kind": "type", "text": "hello"})
    check("clicks are not kept", M.from_action(Action("mouse", arg="left"), "x") == (None, ""))
    check("app_of", M.app_of("Report - Word") == "Word")


def test_record_and_run():
    clock = [100.0]
    d = tempfile.mkdtemp()
    m = M.Macros(os.path.join(d, "m.json"), clock=lambda: clock[0])
    check("start", m.start("Export PDF", "Report - Word") is None and m.start("again", "x") is not None)
    m.note(Action("keys", keys=("ctrl", "p")), "Report - Word")
    clock[0] += 3.0
    m.note(Action("type", arg="secret"), "Password - Edge")
    m.note(Action("keys", keys=("enter",)), "Report - Word")
    name, n, skipped = m.stop()
    check("saved with a wait and without the secret", name == "export pdf" and n == 3 and bool(skipped), str((name, n, skipped)))
    check("reloads", M.Macros(os.path.join(d, "m.json")).get("export PDF")["window"] == "Word")
    mac = m.get("export pdf")
    done = []
    ok, say = M.run(mac, lambda a, t: done.append(a.kind) or True, lambda: "Report - Word", lambda t: False, lambda: False, lambda: False, sleep=lambda s: None)
    check("runs every step", ok and done == ["keys", "keys"], say)
    ok, say = M.run(mac, lambda a, t: True, lambda: "Browser - Chrome", lambda t: False, lambda: False, lambda: False, sleep=lambda s: None)
    check("stops when the window changed", not ok and "isn't in front" in say, say)
    ok, say = M.run(mac, lambda a, t: True, lambda: "Report - Word", lambda t: True, lambda: False, lambda: False, sleep=lambda s: None)
    check("stops in a blocklisted window", not ok and "blocklist" in say)
    ok, say = M.run(mac, lambda a, t: True, lambda: "Report - Word", lambda t: False, lambda: True, lambda: False, sleep=lambda s: None)
    check("stops when paused", not ok and "paused" in say)
    ok, say = M.run(mac, lambda a, t: True, lambda: "Report - Word", lambda t: False, lambda: False, lambda: True, sleep=lambda s: None)
    check("stop key", not ok and "as asked" in say)
    check("delete", m.delete("export pdf") and m.get("export pdf") is None)


def test_areas():
    d = tempfile.mkdtemp()
    names = U.IconNames(os.path.join(d, "n.json"))
    icon = {"n": 2, "hint": "download", "w": 24, "h": 24}
    check("unnamed first", "3 unnamed" in U.icons_phrase([icon], names, "site.com"))
    names.teach("site.com", icon, "Download")
    check("named after teaching, and kept", U.IconNames(os.path.join(d, "n.json")).name("site.com", icon) == "Download" and "3 Download" in U.icons_phrase([icon], names, "site.com"))
    check("other site unaffected", names.name("other.com", icon) is None)
    sc = [{"n": 0, "name": "page", "below": 0}, {"n": 1, "name": "left sidebar", "below": 300}]
    check("find area", U.find_area(sc, "the sidebar")["n"] == 1 and U.find_area(sc, "menu") is None)


def test_voices():
    lib = VoiceLibrary(tempfile.mkdtemp(), builtin=lambda: ["af_heart"])
    check("no owner refused", not lib.add("dad", wav(5), "this is my voice sample", "")[0])
    check("too short refused", not lib.add("dad", wav(1), "this is my voice sample", "Dad")[0])
    check("built-in name refused", not lib.add("af heart", wav(5), "this is my voice sample", "me")[0])
    check("no transcript refused", not lib.add("dad", wav(5), "hi", "Dad")[0])
    ok, _ = lib.add("Dad", wav(5), "this is my voice sample", "Dad", "said yes on the phone")
    check("kept with consent", ok and lib.has("dad") and lib.get("dad")[1]["consent"]["from"] == "Dad")
    check("deleted", lib.delete("dad") and not lib.has("dad"))


def test_voice_off():
    sp = SpeakActuator(tts_engine=None)
    sp.set_voice_off(True)
    r = sp.act("hello")
    check("voice off: ok, nothing synthesised", r.get("ok") and "off" in r.get("result", "") and sp.voice_off)
    sp.set_voice_off(False)
    check("voice on again: no engine now means an error", sp.act("hello").get("ok") is False)


def main():
    for t in (test_steps, test_record_and_run, test_areas, test_voices, test_voice_off):
        t()
    print("FAILED: " + ", ".join(failures) if failures else "all passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
