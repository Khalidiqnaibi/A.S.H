"""tst_startupline.py -- at start ASH says what it senses and which of its hands are switched off, in words.
6 Dec live run: app, keyboard and media control were off and nothing said so until a command failed.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_startupline.py"""
import os
import sys
import tempfile
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_modellast as tm  # noqa: E402

check = tw.check


def main():
    rt = tm.rig()
    rt.periphery = types.SimpleNamespace(active_sensors=lambda: [types.SimpleNamespace(name="active_window"), types.SimpleNamespace(name="microphone")], sensors={})
    rt.desktop = types.SimpleNamespace(cfg=types.SimpleNamespace(enabled=False))
    rt.control = types.SimpleNamespace(cfg=types.SimpleNamespace(enabled=True))
    rt.media = None
    line = rt.startup_line()
    check("the senses in words", "the window you're in and the microphone" in line and "active_window" not in line, line)
    check("what is off, in words", "Switched off: opening and closing apps and music keys." in line and "keyboard" not in line, line)
    rt.desktop.cfg.enabled = True
    rt.media = types.SimpleNamespace(cfg=types.SimpleNamespace(enabled=True))
    check("all on: nothing said as off", "Switched off" not in rt.startup_line(), rt.startup_line())
    import ashd
    src = open(ashd.__file__, encoding="utf-8").read()
    check("the daemon says it at start", "runtime.say_startup()" in src)
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
