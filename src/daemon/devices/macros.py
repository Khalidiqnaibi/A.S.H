"""
src/daemon/devices/macros.py

Macros: key presses and typed text ASH did while the person had it recording, saved under a name and replayed by name. They are built from what ASH itself did (control.py), not from watching the
keyboard, so there is no keylogger: nothing is recorded unless the person said "start recording", only ASH's own key and text actions are kept, and text typed into a window that looks like a
sign-in or password box is never kept or replayed.

Replay is as careful as a voice command, and more: every step is checked against the same never-press list as control.py, the window that was in front when recording began must still be in front
before each step, a blocklisted window stops it, paused sensors stop it, saying "stop the macro" or pressing the Pause key stops it, and it is capped in steps and in seconds.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger("ash.daemon.devices.macros")

MAX_STEPS = 30
MAX_WAIT = 10.0
MAX_TYPE = 300
MAX_RUN_SECONDS = 90.0
SETTLE = 0.25                           # between two steps: a window needs a moment to take the last one
_SECRET_TITLE = re.compile(r"password|passcode|sign[\s-]?in|log[\s-]?in|credential|two[\s-]?factor|2fa|one[\s-]time|verification code|\bpin\b", re.I)


def secret_window(title: str) -> bool:
    return bool(_SECRET_TITLE.search(title or ""))


def app_of(title: str) -> str:
    """The part of a window title that names the program: "Report - Word" -> "Word"."""
    t = (title or "").strip()
    return re.split(r"\s+[-\u2013\u2014]\s+", t)[-1].strip() if t else ""


def key_of(name: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", (name or "").lower())).strip()[:40]


def check_step(step: Dict[str, Any]) -> Optional[str]:
    """Why a step may not be in a macro, or None."""
    kind = step.get("kind")
    if kind == "wait":
        try:
            return None if 0 < float(step.get("seconds", 0)) <= MAX_WAIT else "a wait is up to 10 seconds"
        except (TypeError, ValueError):
            return "a wait needs a number of seconds"
    if kind == "type":
        t = step.get("text")
        return None if isinstance(t, str) and 0 < len(t) <= MAX_TYPE else "typed text is 1 to 300 characters"
    if kind == "keys":
        from .control import _ASK_FIRST, _NEVER
        keys = step.get("keys")
        if not isinstance(keys, list) or not 1 <= len(keys) <= 4 or not all(isinstance(k, str) and 1 <= len(k) <= 12 for k in keys):
            return "keys are one to four key names"
        combo = tuple(k.lower() for k in keys)
        sharp = {tuple(sorted(x)) for x in _NEVER} | {tuple(sorted(x)) for x in _ASK_FIRST}
        if tuple(sorted(combo)) in sharp or combo in _NEVER or combo in _ASK_FIRST:
            return "I don't put that key in a macro: it is one I only press when asked, one at a time"
        try:
            return None if 1 <= int(step.get("repeat", 1)) <= 20 else "repeat is 1 to 20"
        except (TypeError, ValueError):
            return "repeat must be a number"
    return "only key presses, typed text and waits can be in a macro"


def from_action(a: Any, title: str) -> Tuple[Optional[Dict[str, Any]], str]:
    """(step, "") for something ASH did that a macro may keep; (None, why) otherwise ("" for what is simply not a key or text)."""
    if a.kind == "keys":
        step: Dict[str, Any] = {"kind": "keys", "keys": [str(k).lower() for k in a.keys], "repeat": max(1, min(int(a.repeat or 1), 20))}
    elif a.kind == "type":
        if secret_window(title):
            return None, "I did not keep what was typed in a sign-in window"
        step = {"kind": "type", "text": str(a.arg)[:MAX_TYPE]}
    else:
        return None, ""
    bad = check_step(step)
    return (None, bad) if bad else (step, "")


def to_action(step: Dict[str, Any]) -> Any:
    from .control import Action
    if step["kind"] == "keys":
        return Action("keys", keys=tuple(step["keys"]), repeat=int(step.get("repeat", 1)))
    return Action("type", arg=str(step["text"]))


def pause_key_down() -> bool:
    """The Pause/Break key is held (Windows). It is the stop key: nothing else in a macro uses it."""
    if not sys.platform.startswith("win"):
        return False
    try:
        import ctypes
        return bool(ctypes.windll.user32.GetAsyncKeyState(0x13) & 0x8000)
    except Exception:
        return False


class Macros:
    def __init__(self, path: Optional[str] = None, clock: Callable[[], float] = time.time):
        self.path, self.clock = path, clock
        self.items: Dict[str, Dict[str, Any]] = {}
        self.rec: Optional[Dict[str, Any]] = None
        if path and os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as fh:
                    raw = json.load(fh)
                self.items = {k: v for k, v in raw.items() if isinstance(v, dict) and isinstance(v.get("steps"), list)} if isinstance(raw, dict) else {}
            except (OSError, ValueError):
                logger.debug("macros not read", exc_info=True)

    def _save(self) -> None:
        if not self.path:
            return
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)) or ".", exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(self.items, fh, ensure_ascii=False, indent=1)
            os.replace(tmp, self.path)
        except OSError:
            logger.debug("macros not written", exc_info=True)

    def names(self) -> List[str]:
        return sorted(self.items)

    def get(self, name: str) -> Optional[Dict[str, Any]]:
        return self.items.get(key_of(name))

    def delete(self, name: str) -> bool:
        if self.items.pop(key_of(name), None) is None:
            return False
        self._save()
        return True

    # -- recording -------------------------------------------------------------------------------------------------------------------------------------------
    def start(self, name: str, window: str) -> Optional[str]:
        k = key_of(name)
        if not k:
            return "I need a name for it."
        if self.rec is not None:
            return f"I'm already recording “{self.rec['name']}”."
        self.rec = {"name": k, "window": app_of(window) if "-" in window else (window or "").strip(), "steps": [], "skipped": [], "last": None}
        return None

    def note(self, a: Any, title: str) -> None:
        """Called by Control for everything it is about to do, while recording."""
        r = self.rec
        if r is None:
            return
        step, why = from_action(a, title)
        if step is None:
            if why and why not in r["skipped"]:
                r["skipped"].append(why)
            return
        if len(r["steps"]) >= MAX_STEPS:
            if "a macro holds up to 30 steps" not in r["skipped"]:
                r["skipped"].append("a macro holds up to 30 steps")
            return
        now = self.clock()
        if r["last"] is not None and now - r["last"] >= 1.5 and len(r["steps"]) < MAX_STEPS - 1:
            r["steps"].append({"kind": "wait", "seconds": round(min(now - r["last"], 5.0), 1)})
        r["last"] = now
        r["steps"].append(step)

    def stop(self, save: bool = True) -> Tuple[str, int, List[str]]:
        r, self.rec = self.rec, None
        if r is None:
            return "", 0, []
        steps = list(r["steps"])
        while steps and steps[-1]["kind"] == "wait":
            steps.pop()
        if all(s["kind"] == "wait" for s in steps):
            steps = []
        if save and steps:
            self.items[r["name"]] = {"steps": steps, "window": r["window"], "made": round(self.clock(), 1)}
            self._save()
        return r["name"], len(steps) if save else 0, r["skipped"]


def run(m: Dict[str, Any], perform: Callable[[Any, str], bool], front: Callable[[], str], blocked: Callable[[str], bool], paused: Callable[[], bool],
        stop_now: Callable[[], bool], clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep) -> Tuple[bool, str]:
    """Replays a macro. `perform(action, title)` does one step and says whether it worked. Every check is made before every step."""
    t0 = clock()
    steps = list(m.get("steps") or [])
    want = str(m.get("window") or "").lower()
    for i, s in enumerate(steps, 1):
        if paused():
            return False, f"Stopped at step {i}: my sensors are paused."
        if stop_now():
            return False, f"Stopped at step {i}, as asked."
        if clock() - t0 > MAX_RUN_SECONDS:
            return False, f"Stopped at step {i}: it ran longer than {int(MAX_RUN_SECONDS)} seconds."
        bad = check_step(s)
        if bad:
            return False, f"Stopped at step {i}: {bad}."
        if s["kind"] == "wait":
            sleep(min(MAX_WAIT, float(s["seconds"])))
            continue
        title = front()
        if want and want not in (title or "").lower():
            return False, f"Stopped at step {i}: {m.get('window')} isn't in front."
        if blocked(title):
            return False, f"Stopped at step {i}: that window is on the privacy blocklist."
        if s["kind"] == "type" and secret_window(title):
            return False, f"Stopped at step {i}: that looks like a sign-in window, and I don't type into those from a macro."
        if not perform(to_action(s), title):
            return False, f"Stopped at step {i}: it didn't work."
        sleep(SETTLE)
    return True, f"Done: {len(steps)} step{'s' if len(steps) != 1 else ''}."
