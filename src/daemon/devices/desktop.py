"""
src/daemon/devices/desktop.py

Doing things on the desktop: opening, switching to and closing apps, and
running a routine the user kept.

    "open Outlook", "launch Spotify"     opened, no question asked
    "switch to Chrome", "go to Teams"    brought to the front if it is running
    "close Word"                         ASH asks first ("Close Word? Anything
                                         unsaved may be lost."), and only a
                                         yes within a minute does it; closing
                                         is a polite request to the app, never
                                         a kill, so the app can still ask to
                                         save
    "run my morning check"               the steps of a routine kept through
                                         wondering (routines.py), opened in order

Only names it knows as apps are taken (a built-in list plus `apps` in
daemon.json), so "open the readme" or "run the tests" still go to the brain
and its tools. Nothing is typed into windows and nothing is deleted. The
machine is reached through an `Executor`, so tests hand in their own.
"""

from __future__ import annotations

import logging
import os
import re
from difflib import SequenceMatcher
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..voice.phrasing import Fresh

logger = logging.getLogger("ash.daemon.devices.desktop")

# spoken name -> (what to start, the process it runs as). Several processes
# are separated by "|": the new Outlook for Windows runs as olk.exe, the
# classic one as outlook.exe, and either is "Outlook".
APPS: Dict[str, Tuple[str, str]] = {
    "outlook": ("outlook", "outlook.exe|olk.exe"), "teams": ("ms-teams:", "ms-teams.exe"),
    "chrome": ("chrome", "chrome.exe"), "google chrome": ("chrome", "chrome.exe"),
    "edge": ("msedge", "msedge.exe"), "firefox": ("firefox", "firefox.exe"), "opera": ("opera", "opera.exe"),
    # "open the browser": any of them counts as running; Chrome is what gets started (add desktop.apps to change it)
    "browser": ("chrome", "chrome.exe|msedge.exe|firefox.exe"), "web browser": ("chrome", "chrome.exe|msedge.exe|firefox.exe"),
    "the browser": ("chrome", "chrome.exe|msedge.exe|firefox.exe"),
    "word": ("winword", "winword.exe"), "excel": ("excel", "excel.exe"),
    "powerpoint": ("powerpnt", "powerpnt.exe"), "notepad": ("notepad", "notepad.exe"),
    "calculator": ("calc", "calculatorapp.exe"), "spotify": ("spotify:", "spotify.exe"),
    "slack": ("slack:", "slack.exe"), "discord": ("discord:", "discord.exe"), "zoom": ("zoommtg:", "zoom.exe"),
    "vs code": ("code", "code.exe"), "vscode": ("code", "code.exe"), "visual studio code": ("code", "code.exe"),
    "file explorer": ("explorer", "explorer.exe"), "explorer": ("explorer", "explorer.exe"),
    "terminal": ("wt", "windowsterminal.exe"), "paint": ("mspaint", "mspaint.exe"),
    "whatsapp": ("whatsapp:", "whatsapp.root.exe|whatsapp.exe"),          # the Store app runs as WhatsApp.Root.exe (29 Dec: open, and "I don't see it running yet")
    "telegram": ("tg:", "telegram.exe"),
    "obsidian": ("obsidian:", "obsidian.exe"), "pycharm": ("pycharm64", "pycharm64.exe"),
    # Windows' own tools (4 Dec: "Open Task Manager." went to the language model)
    "task manager": ("taskmgr", "taskmgr.exe"), "settings": ("ms-settings:", "systemsettings.exe"), "control panel": ("control", "control.exe"),
    "snipping tool": ("ms-screenclip:", "snippingtool.exe|screenclippinghost.exe"), "camera": ("microsoft.windows.camera:", "windowscamera.exe"),
    "clock": ("ms-clock:", "time.exe"), "calendar": ("outlookcal:", "olk.exe|hxcalendarappimm.exe"),
}

# What the recogniser hears for an app's name, said the way it is heard: 4-5 Dec "Close the cloud.", "Switch to cloud.", "Open Cloud, then shut down" were all Claude.
# Only used when the heard name is not itself an app ASH knows.
SOUNDS_LIKE: Dict[str, str] = {"cloud": "claude", "clod": "claude", "clawed": "claude", "claud": "claude", "the cloud": "claude",
                               "obra": "opera", "indiscone": "discord", "this cord": "discord", "spot if i": "spotify", "chrome book": "chrome"}

_OPEN = re.compile(r"^\s*(?:please\s+|can you\s+|could you\s+)?(?:open|launch|start|fire up|bring up)\s+"
                   r"(?:up\s+)?(?:the\s+|my\s+)?(?P<t>[\w .+\-]{2,40}?)(?:\s+(?:app|application|program))?"
                   r"(?:\s+(?:please|for me|now))?\s*[.!]?\s*$", re.I)
_SWITCH = re.compile(r"^\s*(?:please\s+)?(?:switch|go|take me|change)\s+(?:back\s+)?to\s+(?:the\s+|my\s+)?"
                     r"(?P<t>[\w .+\-]{2,40}?)(?:\s+(?:app|window))?\s*[.!]?\s*$", re.I)
_CLOSE = re.compile(r"^\s*(?:please\s+|can you\s+|could you\s+)?(?:close|quit|exit|shut down)\s+"
                    r"(?:the\s+|my\s+)?(?P<t>[\w .+\-]{2,40}?)(?:\s+(?:app|application|program|window))?"
                    r"(?:\s+(?:please|for me|now))?\s*[.!]?\s*$", re.I)
_ROUTINE = re.compile(r"^\s*(?:please\s+)?(?:run|do|start|open|launch)\s+(?:my|the|our)\s+(?P<t>[\w '\-]{2,40}?)"
                      r"(?:\s+routine)?\s*[.!]?\s*$", re.I)
_YES = re.compile(r"^\s*(?:yes|yeah|yep|yup|sure|ok(?:ay)?|do it|go ahead|close it|please)\b", re.I)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower().strip(" .!?"))


def pick_window(cands) -> Optional[int]:
    """The window to bring forward among a program's visible, titled windows: the main one -- not a tool window or an owned pop-up, the biggest.
    28 Nov: 'Switch to Opera' took the first titled window of opera.exe (a helper), and Windows refused it."""
    real = [c for c in cands if not c.get("tool") and not c.get("owned")] or list(cands)
    return max(real, key=lambda c: c.get("area", 0))["hwnd"] if real else None


class Executor:
    """Does it on Windows. Every method returns True if it worked."""

    def open(self, target: str) -> bool:
        try:
            if sys.platform.startswith("win"):
                if target.endswith(":") or target.lower().startswith(("http://", "https://", "ms-settings:", "shell:")):
                    os.startfile(target)                            # a protocol handler, or a page (cmd's `start` splits a URL at every '&')
                else:
                    subprocess.Popen(["cmd", "/c", "start", "", target], shell=False,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return True
            exe = shutil.which(target)
            if exe:
                subprocess.Popen([exe], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return True
        except Exception:
            logger.exception("Could not open %s", target)
        return False

    def windows(self) -> List[Tuple[str, str]]:
        """(title, process name) of the visible, titled top-level windows."""
        if not sys.platform.startswith("win"):
            return []
        try:
            import ctypes
            import ctypes.wintypes as wt
            import psutil
            user32 = ctypes.windll.user32
            out: List[Tuple[str, str]] = []

            @ctypes.WINFUNCTYPE(ctypes.c_bool, wt.HWND, wt.LPARAM)
            def cb(hwnd, _l):
                n = user32.GetWindowTextLengthW(hwnd)
                if n and user32.IsWindowVisible(hwnd) and not (user32.GetWindowLongW(hwnd, -20) & 0x80):
                    buf = ctypes.create_unicode_buffer(n + 1)
                    user32.GetWindowTextW(hwnd, buf, n + 1)
                    pid = wt.DWORD()
                    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                    try:
                        out.append((buf.value, psutil.Process(pid.value).name().lower()))
                    except Exception:
                        pass
                return True
            user32.EnumWindows(cb, 0)
            return out
        except Exception:
            logger.exception("Listing windows failed")
            return []

    def focus_title(self, title: str) -> bool:
        """Bring forward the visible window whose title is exactly `title` (ASH's own console, "A.S.H"), and check it is in front."""
        if not sys.platform.startswith("win"):
            return False
        try:
            import ctypes
            import ctypes.wintypes as wt
            user32 = ctypes.windll.user32
            found = []

            @ctypes.WINFUNCTYPE(ctypes.c_bool, wt.HWND, wt.LPARAM)
            def cb(hwnd, _l):
                n = user32.GetWindowTextLengthW(hwnd)
                if n and user32.IsWindowVisible(hwnd):
                    buf = ctypes.create_unicode_buffer(n + 1)
                    user32.GetWindowTextW(hwnd, buf, n + 1)
                    if buf.value.strip().lower() == title.strip().lower():
                        found.append(hwnd)
                return True
            user32.EnumWindows(cb, 0)
            if not found:
                return False
            user32.ShowWindow(found[0], 9)            # SW_RESTORE
            return self._bring_front(user32, ctypes, found[0])
        except Exception:
            logger.exception("Could not bring %r forward", title)
            return False

    @staticmethod
    def _bring_front(user32, ctypes, hwnd) -> bool:
        """Windows only lets the foreground program take the foreground: a key press from us and a brief share of the front window's input queue make it
        allow this. Checked afterwards, so 'Switching to X' is only said when X is really in front."""
        try:
            fg = user32.GetForegroundWindow()
            cur = ctypes.windll.kernel32.GetCurrentThreadId()
            fg_tid = user32.GetWindowThreadProcessId(fg, None) if fg else 0
            user32.keybd_event(0x12, 0, 0, 0)               # Alt down/up releases the foreground lock
            user32.keybd_event(0x12, 0, 2, 0)
            attached = bool(fg_tid and fg_tid != cur and user32.AttachThreadInput(cur, fg_tid, True))
            try:
                user32.BringWindowToTop(hwnd)
                user32.SetForegroundWindow(hwnd)
            finally:
                if attached:
                    user32.AttachThreadInput(cur, fg_tid, False)
            time.sleep(0.15)
            return user32.GetForegroundWindow() == hwnd
        except Exception:
            logger.exception("Bringing a window forward failed")
            return False

    def running(self, process: str) -> bool:
        try:
            import psutil
            p = process.lower().removeprefix("win:")
            return any((x.info.get("name") or "").lower() == p for x in psutil.process_iter(["name"]))
        except Exception:
            return False

    def close(self, process: str) -> bool:
        """A polite close (WM_CLOSE via taskkill without /F): the app may
        still ask to save. Never a kill."""
        try:
            if process.lower().startswith("win:"):
                # an app found by its window (a Store app): close ITS main window -- never taskkill by image name, which would also reach
                # another program of the same name (Claude Code's own claude.exe)
                import ctypes
                hwnd = self._main_hwnd(process)
                return bool(hwnd and ctypes.windll.user32.PostMessageW(hwnd, 0x0010, 0, 0))         # WM_CLOSE: the app may still ask to save
            if sys.platform.startswith("win"):
                r = subprocess.run(["taskkill", "/IM", process], capture_output=True, timeout=10)
                return r.returncode == 0
            import psutil
            n = 0
            for x in psutil.process_iter(["name"]):
                if (x.info.get("name") or "").lower() == process.lower():
                    x.terminate()
                    n += 1
            return n > 0
        except Exception:
            logger.exception("Could not close %s", process)
            return False

    def _main_hwnd(self, process: str):
        """The main window of a program (not a tool window or a pop-up, the biggest), or None. `process` may carry a 'win:' prefix."""
        if not sys.platform.startswith("win"):
            return None
        import ctypes
        import ctypes.wintypes as wt
        import psutil
        name = process.lower().removeprefix("win:")
        pids = {x.pid for x in psutil.process_iter(["name"]) if (x.info.get("name") or "").lower() == name}
        if not pids:
            return None
        user32 = ctypes.windll.user32
        cands = []

        @ctypes.WINFUNCTYPE(ctypes.c_bool, wt.HWND, wt.LPARAM)
        def cb(hwnd, _l):
            pid = wt.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            if pid.value in pids and user32.IsWindowVisible(hwnd) and user32.GetWindowTextLengthW(hwnd):
                r = wt.RECT()
                user32.GetWindowRect(hwnd, ctypes.byref(r))
                cands.append({"hwnd": hwnd, "area": max(0, r.right - r.left) * max(0, r.bottom - r.top),
                              "tool": bool(user32.GetWindowLongW(hwnd, -20) & 0x80), "owned": bool(user32.GetWindow(hwnd, 4))})
            return True
        user32.EnumWindows(cb, 0)
        return pick_window(cands)

    def foreground(self) -> Optional[str]:
        """The process name of the window in front (lower case), or None when it cannot be read: what a switch is checked against."""
        if not sys.platform.startswith("win"):
            return None
        try:
            import ctypes
            import ctypes.wintypes as wt
            import psutil
            user32 = ctypes.windll.user32
            hwnd = user32.GetForegroundWindow()
            if not hwnd:
                return None
            pid = wt.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            return (psutil.Process(pid.value).name() or "").lower()
        except Exception:
            return None

    def focus_alt(self, process: str) -> bool:
        """The second way to bring a window forward: minimise what is in front, then restore the target."""
        try:
            import ctypes
            user32 = ctypes.windll.user32
            fg = user32.GetForegroundWindow()
            if fg:
                user32.ShowWindow(fg, 6)              # SW_MINIMIZE
            return self.focus(process)
        except Exception:
            logger.exception("The second way to switch to %s failed", process)
            return False

    def focus(self, process: str) -> bool:
        try:
            import ctypes
            hwnd = self._main_hwnd(process)
            if hwnd is None:
                return False
            user32 = ctypes.windll.user32
            user32.ShowWindow(hwnd, 9)            # SW_RESTORE
            return self._bring_front(user32, ctypes, hwnd)
        except Exception:
            logger.exception("Could not switch to %s", process)
            return False


@dataclass
class DesktopConfig:
    enabled: bool = True
    confirm_close: bool = True
    confirm_window_s: float = 60.0
    apps: Dict[str, Any] = field(default_factory=dict)   # extra: name -> target or [target, process]

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "DesktopConfig":
        c = cls()
        for k, v in (d or {}).items():
            if k == "apps" and isinstance(v, dict):
                c.apps = dict(v)
            elif k in ("enabled", "confirm_close"):
                setattr(c, k, bool(v))
            elif k == "verify_s":
                continue
            elif k == "confirm_window_s":
                try:
                    c.confirm_window_s = float(v)
                except (TypeError, ValueError):
                    pass
        return c


class Desktop:
    def __init__(self, cfg: Optional[DesktopConfig] = None, executor: Optional[Executor] = None,
                 knowledge=None, clock: Callable[[], float] = time.time, verify_s: float = 0.0, sleep: Callable[[float], None] = time.sleep):
        self.cfg = cfg or DesktopConfig()
        self.verify_s, self.sleep = verify_s, sleep           # after an open, wait this long for the app to be running before saying it opened (0: don't check)
        self.ex = executor or Executor()
        self.kb = knowledge                       # wondering's Knowledge, for routines
        self.clock = clock
        self.fresh = Fresh()                      # the same acknowledgement twice in a row changes its opening word
        self._pending: Optional[Tuple[str, str, float]] = None   # (name, process, asked at)
        from ..agenda.verify import Verifier
        self.verifier = Verifier(clock=clock)                # reads the front window back after a switch (verify.py)
        self.on_act: Optional[Callable[[str, Callable[[], None]], None]] = None   # told of each open/close with the way back (the runtime's "undo that")
        self.stats = {"opened": 0, "closed": 0, "switched": 0, "routines": 0, "failed": 0, "unseen": 0}
        self.extra: Optional[Callable[[str], Optional[Tuple[str, str, str]]]] = None     # apps.Registry.lookup: installed / open apps the built-in list does not have
        self.used: Dict[str, int] = {}                      # app name -> how many times it was asked for (the recogniser leans towards the ones you use)
        self.apps: Dict[str, Tuple[str, str]] = dict(APPS)
        for name, v in self.cfg.apps.items():
            if isinstance(v, (list, tuple)) and len(v) == 2:
                self.apps[_norm(name)] = (str(v[0]), str(v[1]).lower())
            elif isinstance(v, str):
                self.apps[_norm(name)] = (v, os.path.basename(v).lower()
                                          if v.lower().endswith(".exe") else f"{_norm(name)}.exe")

    @staticmethod
    def _skeleton(word: str) -> str:
        """How a word sounds, roughly: vowels and soft letters dropped, voiced/unvoiced pairs folded (b~p, d~t, g~k, v~f, z~s), repeats collapsed."""
        from ..nlu.phonetic import skeleton
        return skeleton(word)

    def _fuzzy_app(self, n: str) -> Optional[str]:
        """An app name as the microphone heard it: "Obra" for Opera, "chorme" for Chrome. One word, four letters or more, and ONE known app
        that sounds the same (or is a single typo away) -- never a guess between two (those are asked about: _fuzzy_candidates)."""
        found = self._fuzzy_candidates(n)
        return found[0] if len(found) == 1 else None

    def _loose_candidate(self, n: str) -> Optional[str]:
        """The one known app a two- or three-word mishearing is near enough to ask about: the words run together, the ending the same, about two thirds alike."""
        if " " not in n or not 2 <= len(n.split()) <= 3:
            return None
        joined = n.replace(" ", "")
        found = [k for k in self.apps if " " not in k and len(k) >= 5 and abs(len(k) - len(joined)) <= 4 and joined[-2:] == k[-2:] and SequenceMatcher(None, joined, k).ratio() >= 0.65]
        return found[0] if len(found) == 1 else None

    def _fuzzy_candidates(self, n: str) -> List[str]:
        if " " in n and 2 <= len(n.split()) <= 3:
            # 28 Nov: the microphone split one name into two words: "which took this cord" for "switch to discord". The words run together, compared with the
            # apps it knows -- and the ending must agree, so "chrome tabs" is not "chrome".
            joined = n.replace(" ", "")
            found = set()
            for key in self.apps:
                if " " in key or len(key) < 5 or abs(len(key) - len(joined)) > 3:
                    continue
                if joined[-4:] == key[-4:] and SequenceMatcher(None, joined, key).ratio() >= 0.78:
                    found.add(key)
            return sorted(found)
        if " " in n or len(n) < 4:
            return []
        sk = self._skeleton(n)
        found = set()
        for key in self.apps:
            if " " in key or len(key) < 4 or abs(len(key) - len(n)) > 2:
                continue
            same_sound = len(sk) >= 2 and sk == self._skeleton(key) and key[0] == n[0]
            one_typo = len(key) >= 5 and len(n) >= 5 and SequenceMatcher(None, n, key).ratio() >= 0.83
            if same_sound or one_typo:
                found.add(key)
        return sorted(found)

    def top_apps(self, n: int = 5) -> List[str]:
        """The apps asked for most, most first."""
        return [k for k, _ in sorted(self.used.items(), key=lambda kv: -kv[1])[:n]]

    def _app(self, name: str) -> Optional[Tuple[str, str, str]]:
        n = _norm(name)
        heard = n
        if n not in self.apps and n in SOUNDS_LIKE:
            n = SOUNDS_LIKE[n]                         # heard "cloud", meant Claude
            if n not in self.apps and self.extra is not None:
                try:
                    got = self.extra(n)
                except Exception:
                    got = None
                if got is not None:
                    self.used[_norm(got[0])] = self.used.get(_norm(got[0]), 0) + 1
                    return got
        if n not in self.apps:
            n = self._fuzzy_app(n) or n
        if n in self.apps:
            self.used[n] = self.used.get(n, 0) + 1
            t, p = self.apps[n]
            return (n.title() if n != heard else name.strip(" .!?")), t, p      # a misheard name is answered with the real one ("Opening Discord", not "Opening this cord")
        if self.extra is not None and len(n) >= 3 and not re.match(r"^(?:the|a|an|my|it|that|this|some|something|up|me|files?|notes?|tab|window|next|previous|back|desktop)\b", n):
            try:
                got = self.extra(name)
            except Exception:
                got = None
            if got is not None:
                self.used[_norm(got[0])] = self.used.get(_norm(got[0]), 0) + 1
                return got
        return None

    def _routine(self, name: str) -> Optional[Dict[str, Any]]:
        if self.kb is None:
            return None
        try:
            return self.kb.procedure(re.sub(r"^(?:the|my|our)\s+", "", _norm(name)))
        except Exception:
            return None

    # A phrase the recogniser was this unsure of (average log-probability, 0 = certain) is said back before it opens or switches anything.
    DOUBT = -0.6

    def hear(self, text: str, now: Optional[float] = None, conf: Optional[float] = None) -> Optional[str]:
        """A desktop command: returns what to say back, or None if the
        sentence is not one this handles."""
        if not self.cfg.enabled:
            # Off: "close chrome" / "open spotify" is said to be off. It went on to the language model, which answered "Close Chrome for you, User." as if it had been done.
            low = _norm((text or "").strip())
            m = re.match(r"^(?:please\s+|ash\s+)*(?:open|close|launch|quit|exit|start|run)\s+(?:up\s+)?(?:the\s+)?(?P<app>[a-z0-9 .]{2,30})$", low)
            if m and m.group("app").strip() in self.apps:
                return "App control is switched off, so I have not done that."
            return None
        now = self.clock() if now is None else now
        t = (text or "").strip()
        if not t or len(t) > 80:
            return None

        # the answer to "Did you mean Chrome or Opera?"
        ch = getattr(self, "_choose", None)
        if ch is not None:
            self._choose = None
            if now - ch[2] <= self.cfg.confirm_window_s:
                low = _norm(t)
                names = ch[1]
                pick = next((x for x in names if low == x or low == "the " + x or low.startswith(x + " ")), None)
                if pick is None:
                    ords = {"first": 0, "1st": 0, "one": 0, "second": 1, "2nd": 1, "two": 1, "third": 2, "last": len(names) - 1}
                    w = low.replace("the ", "").replace(" one", "").strip()
                    if w in ords and ords[w] < len(names):
                        pick = names[ords[w]]
                if pick is not None:
                    return self.hear(f"{ch[0]} {pick}", now)
                if re.match(r"^\s*(?:neither|none|no|nope|nah|never\s*mind|cancel)\b", t, re.I) or _yesno.is_no(t):
                    return "Okay."

        # the answer to "Did you say 'open notepad'?"
        sb = getattr(self, "_say_back", None)
        if sb is not None:
            self._say_back = None
            if now - sb[1] <= self.cfg.confirm_window_s:
                if _YES.match(t) or _yesno.is_yes(t):
                    return self.hear(sb[0], now)
                if re.match(r"^\s*(?:no|nope|nah|don'?t|cancel|never\s*mind)\b", t, re.I) or _yesno.is_no(t):
                    return "Okay, never mind."

        # the answer to "Close Word?"
        p = self._pending
        if p is not None:
            self._pending = None
            if now - p[2] <= self.cfg.confirm_window_s and _YES.match(t):
                return self._do_close(p[0], p[1])
            if now - p[2] <= self.cfg.confirm_window_s and (re.match(r"^\s*(?:no|nope|nah|don'?t|cancel|leave it)\b",
                                                                      t, re.I) or _yesno.is_no(t)):
                return "Okay, I'll leave it open."

        if conf is not None and conf < self.DOUBT and (_ROUTINE.match(t) or _OPEN.match(t) or _SWITCH.match(t)):
            if (_OPEN.match(t) or _SWITCH.match(t)) and self._app((_OPEN.match(t) or _SWITCH.match(t)).group("t")) is None:
                return None                       # not an app of ours: nothing to act on, nothing to ask
            self._say_back = (t, now)
            return f"Did you say “{t.rstrip('.!?')}”?"
        m = _ROUTINE.match(t)
        if m:
            r = self._routine(m.group("t"))
            if r is not None:
                opened = [s for s in r["steps"] if self._open_one(s)]
                self.stats["routines"] += 1
                if not opened:
                    return f"I couldn't open anything for {r['name']}."
                return f"Running {r['name']}: opening " + ", then ".join(opened) + "."
        m = _OPEN.match(t)
        if m:
            app = self._app(m.group("t"))
            if app is None:
                return self._which(m.group("t"), "open", now)
            ok = self._open_one(m.group("t"))
            if ok:
                proc = (app[2] or "").split("|")[0]
                if proc:                                        # the way back is a polite close, which asks to save if there is anything to save
                    self._acted(f"opening {app[0]}", lambda p=proc: self.ex.close(p))
                if proc and self.verify_s > 0 and not self._seen(app[2]):
                    self.stats["unseen"] += 1
                    return f"I asked Windows to open {app[0]}, but I don't see it running yet."
            return (self.fresh.apply(f"Opening {app[0]}.", self.clock()) if ok else f"I couldn't open {app[0]}.")
        m = _SWITCH.match(t)
        if m:
            app = self._app(m.group("t"))
            if app is None:
                return self._which(m.group("t"), "switch to", now)
            proc = self._running(app[2])
            if proc is None:
                return f"{app[0]} isn't open. Want me to open it? Say \"open {app[0]}\"."
            before = self.ex.foreground() if hasattr(self.ex, "foreground") else None
            want = proc.lower().removeprefix("win:")

            def in_front():
                fg = self.ex.foreground() if hasattr(self.ex, "foreground") else None
                return None if fg is None else fg == want            # None: the front window cannot be read, so the executor's own word is believed
            out = self.verifier.run(f"bring {app[0]} to the front", [lambda: self.ex.focus(proc), lambda: self.ex.focus_alt(proc) if hasattr(self.ex, "focus_alt") else False], in_front)
            self.stats["switched" if out.ok else "failed"] += 1
            if out.ok and before and before != want:
                self._acted(f"switching to {app[0]}", lambda b=before: self.ex.focus(b))
            return (self.fresh.apply(out.say(f"Switching to {app[0]}."), self.clock()) if out.ok
                    else f"I tried twice to bring {app[0]} to the front and it is still not in front.")
        m = _CLOSE.match(t)
        if m:
            app = self._app(m.group("t"))
            if app is None:
                return None
            proc = self._running(app[2])
            if proc is None:
                return f"{app[0]} isn't open."
            if self.cfg.confirm_close:
                self._pending = (app[0], proc, now)
                return f"Close {app[0]}? Anything unsaved there may be lost. Say yes to close it."
            return self._do_close(app[0], proc)
        return None

    def _which(self, spoken: str, verb: str, now: float) -> Optional[str]:
        """Two or three apps sound like what was heard: asked which, once, rather than guessed at or sent to the model. None when it is not that."""
        cands = self._fuzzy_candidates(_norm(spoken))
        if not cands:
            one = self._loose_candidate(_norm(spoken))
            if one:                                                    # "this card", "this chord" for Discord (8 Dec 14:50): one near name is offered, never acted on
                self._say_back = (f"{verb} {one}", now)
                return f"Did you mean {one.title()}?"
        if not (2 <= len(cands) <= 3):
            return None
        self._choose = (verb, cands, now)
        shown = [c.title() for c in cands]
        return "Did you mean " + ", ".join(shown[:-1]) + " or " + shown[-1] + "?"

    def _running(self, procs: str) -> Optional[str]:
        """The one of an app's processes ("outlook.exe|olk.exe") that is running."""
        for p in (procs or "").split("|"):
            if p and self.ex.running(p):
                return p
        return None

    def _seen(self, procs: str) -> bool:
        """The app's process shows up within verify_s (an open that returns True only means it was asked)."""
        waited = 0.0
        while True:
            if self._running(procs):
                return True
            if waited >= self.verify_s:
                return False
            self.sleep(0.25)
            waited += 0.25

    def _open_one(self, name: str) -> bool:
        app = self._app(name)
        target = app[1] if app else name
        ok = self.ex.open(target)
        self.stats["opened" if ok else "failed"] += 1
        return ok

    def _acted(self, label: str, back: Callable[[], Any]) -> None:
        if self.on_act is not None:
            try:
                self.on_act(label, back)
            except Exception:
                pass

    def _do_close(self, name: str, process: str) -> str:
        ok = self.ex.close(process)
        self.stats["closed" if ok else "failed"] += 1
        if ok:
            target = next((a[0] for a in self.apps.values() if process in (a[1] or "").split("|")), "")
            if target:
                self._acted(f"closing {name}", lambda t=target: self.ex.open(t))
        return self.fresh.apply(f"Closing {name}.", self.clock()) if ok else f"I couldn't close {name}."

    def status(self) -> Dict[str, Any]:
        return {"enabled": self.cfg.enabled, "apps": len(self.apps), **self.stats}


# Any ordinary yes (ye, yea, okay, do it, please...) answers a question, not only the words listed above (yesno.py).
from ..nlu import yesno as _yesno  # noqa: E402
_YES = _yesno.yes_or(_YES)
