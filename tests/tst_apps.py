"""
tst_apps.py -- one registry of apps for open / switch to / close: installed apps, open windows and what was taught.

Run:  PYTHONIOENCODING=utf-8 python tests/tst_apps.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
import tst_inventory as ti  # noqa: E402
from src.daemon.devices.apps import Registry  # noqa: E402

check = tw.check


def reg(windows=(("Claude", "claude.exe"),), habits=()):
    inv = ti.mk()
    inv.items = list(ti.ITEMS) + [{"name": "Claude", "kind": "app", "open": "shell:AppsFolder\Claude_x!Claude"}]
    inv.at = inv.t[0]
    return Registry(inv, windows=lambda: list(windows), habits=lambda: list(habits))


def a1_lookup():
    print("\n=== A1. Which app ===")
    r = reg()
    check("by name: the installed app, what opens it, and its open window as the process", r.lookup("claude") == ("Claude", "shell:AppsFolder\Claude_x!Claude", "win:claude.exe"), str(r.lookup("claude")))
    check("a built-in alias ('Claude desktop')", r.lookup("claude desktop")[0] == "Claude")
    check("how it sounds ('cloud')", r.lookup("cloud")[0] == "Claude")
    check("not open: no process, still openable", reg(windows=()).lookup("claude")[2] == "")
    check("what was taught wins ('when I say the assistant I mean Claude')", reg(habits=[("the assistant", "claude")]).lookup("the assistant")[0] == "Claude")
    check("an unknown name: none", r.lookup("zxqv") is None and r.lookup("it") is None and Registry(None).lookup("claude") is None)
    check("a game is found too (open it by name)", r.lookup("cyberpunk")[0] == "Cyberpunk 2077")


def a2_desktop():
    print("\n=== A2. Through the desktop rules: open, switch, close ===")
    import tst_desktop as td
    d = td.drig()
    r = reg()
    d.extra = r.lookup
    d.ex_.procs.add("win:claude.exe")      # (the real executor strips the prefix; the fake matches it whole)
    check("switch to Claude (a Store app the built-in list does not have)", d.hear("switch to claude") == "Switching to Claude." and d.ex_.focused[-1] == "win:claude.exe", f"{d.ex_.focused}")
    check("open Claude: opened through its own launcher", d.hear("open claude").startswith("Opening") and d.ex_.opened[-1].startswith("shell:AppsFolder"), str(d.ex_.opened))
    check("close Claude asks first (as for any app)", "Close" in d.hear("close claude") and not d.ex_.closed)
    check("and a yes closes ITS window (win: prefix), never every process of that name", d.hear("yes") is not None and d.ex_.closed == ["win:claude.exe"], str(d.ex_.closed))
    check("an app the built-in list knows is still its own", d.hear("switch to chrome") == "Switching to chrome." and d.ex_.focused[-1] == "chrome.exe")
    check("a thing that is not an app is still left to the brain", d.hear("switch to the other tab") is None)


if __name__ == "__main__":
    a1_lookup()
    a2_desktop()
    print("\n" + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
