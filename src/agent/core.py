"""
src/agent/core.py

The agent's rules. Every request goes through Agent.handle: stop button, then the permission for that one operation
(read from disk each time, so taking it away works at once), then the action, then the activity log. The brain's own
idea of what it may do is never consulted.

Note what "control mouse and keyboard" means: whoever types on a computer can do what its user can. The narrower
switches limit the agent's own operations; they cannot fence in a keyboard.
"""

from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Dict, Optional

DEFAULTS: Dict[str, Any] = {"view_screen": False, "control_input": False, "open_apps": False, "power": False,
                            "read_folders": [], "apps": {}, "stopped": False}
NEEDS = {"open_app": "open_apps", "snapshot": "view_screen", "find_text": "view_screen", "find_all": "view_screen",
         "screen_items": "view_screen", "lines": "view_screen", "keys": "control_input", "type_text": "control_input",
         "click": "control_input", "move": "control_input", "scroll": "control_input", "list_dir": "read_folders",
         "read_file": "read_folders", "power": "power"}
POWER = {"lock": ["rundll32.exe", "user32.dll,LockWorkStation"], "sleep": ["rundll32.exe", "powrprof.dll,SetSuspendState", "0,1,0"],
         "shut down": ["shutdown", "/s", "/t", "30"], "restart": ["shutdown", "/r", "/t", "30"]}
MAX_FILE = 200_000


class Refused(Exception):
    pass


class Agent:
    def __init__(self, folder: str, control: Any = None, opener: Any = None,
                 run: Callable[..., Any] = subprocess.Popen, grab: Optional[Callable[[], Any]] = None):
        self.folder = folder
        self.perm_path = os.path.join(folder, "permissions.json")
        self.log_path = os.path.join(folder, "activity.jsonl")
        self._control, self._opener, self._run, self._grab = control, opener, run, grab
        self.locked = False                  # the permissions window is open: remote input must not be able to click in it
        self._lock = threading.RLock()
        os.makedirs(folder, exist_ok=True)

    # -- permissions -----------------------------------------------------------------------------
    def perms(self) -> Dict[str, Any]:
        p = dict(DEFAULTS)
        if not os.path.exists(self.perm_path):
            return p
        try:
            with open(self.perm_path, encoding="utf-8") as fh:
                p.update(json.load(fh))
        except (OSError, ValueError, TypeError):
            return dict(DEFAULTS, stopped=True)          # unreadable: nothing is allowed
        return p

    def save_perms(self, **changes: Any) -> None:
        with self._lock:
            p = self.perms()
            p.update(changes)
            tmp = self.perm_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(p, fh, indent=2)
            os.replace(tmp, self.perm_path)

    def stop(self) -> None:
        self.save_perms(stopped=True)
        self.log("stop", "stop button", "stopped")

    def log(self, op: str, detail: str, result: str) -> None:
        row = {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "op": op[:40], "detail": detail[:200], "result": result[:200]}
        with self._lock, open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    def capabilities(self) -> Dict[str, bool]:
        p = self.perms()
        live = not p["stopped"] and not self.locked
        return {k: live and bool(p[k]) for k in ("view_screen", "control_input", "open_apps", "power", "read_folders")}

    # -- one request -----------------------------------------------------------------------------
    def handle(self, req: Dict[str, Any]) -> Dict[str, Any]:
        op = str(req.get("op", ""))
        args = req.get("args") if isinstance(req.get("args"), dict) else {}
        # what was typed is never written down, only how much
        detail = f"{len(str(args.get('text', '')))} characters" if op == "type_text" else json.dumps(args, ensure_ascii=False)
        if op == "capabilities":
            return {"ok": True, "value": self.capabilities()}
        try:
            need = NEEDS.get(op)
            if need is None:
                raise Refused("I don't know that operation")
            p = self.perms()
            if p["stopped"]:
                raise Refused("remote access is stopped on this device")
            if self.locked:
                raise Refused("its permissions are being edited right now")
            if not p[need]:
                raise Refused(f"'{need.replace('_', ' ')}' is not allowed on this device")
            value = getattr(self, "_op_" + op)(args, p)
            self.log(op, detail, "done" if value not in (False, None) else "failed")
            return {"ok": True, "value": value}
        except Refused as e:
            self.log(op, detail, f"refused: {e}")
            return {"ok": False, "error": str(e)}
        except Exception as e:
            self.log(op, detail, f"error: {type(e).__name__}")
            return {"ok": False, "error": "that failed on the device"}

    # -- operations ------------------------------------------------------------------------------
    def control(self):
        if self._control is None:
            from src.daemon.devices.control import ControlExecutor
            self._control = ControlExecutor()
        return self._control

    def _op_open_app(self, a, p):
        from src.daemon.devices.desktop import APPS, Executor
        name = " ".join(str(a.get("name", "")).lower().split())
        extra = p.get("apps") or {}
        # exact names only: what the brain sends is never handed to a shell
        target = extra.get(name) or (APPS[name][0] if name in APPS else None)
        if not target:
            raise Refused(f"'{name[:40]}' is not in this device's app list")
        self._opener = self._opener or Executor()
        return bool(self._opener.open(target))

    def _op_keys(self, a, p):
        combo = tuple(str(k).lower() for k in a.get("combo", []))[:5]
        if "win" in combo and not p["open_apps"]:
            raise Refused("the Windows key needs 'open apps'")
        return bool(combo) and self.control().keys(combo)

    def _op_type_text(self, a, p):
        return self.control().type_text(str(a.get("text", ""))[:300])

    def _op_click(self, a, p):
        at = a.get("at")
        return self.control().click(str(a.get("kind", "click")), (int(at[0]), int(at[1])) if at else None)

    def _op_move(self, a, p):
        arg = a.get("arg")
        return self.control().move(tuple(arg) if isinstance(arg, list) else arg)

    def _op_scroll(self, a, p):
        return self.control().scroll(max(-50, min(50, int(a.get("clicks", 0)))))

    def _op_find_text(self, a, p):
        return self.control().find_text(str(a.get("phrase", ""))[:100])

    def _op_find_all(self, a, p):
        return self.control().find_all(str(a.get("phrase", ""))[:100])

    def _op_screen_items(self, a, p):
        return self.control().screen_items(max(1, min(60, int(a.get("limit", 12)))))

    def _op_lines(self, a, p):
        return self.control().lines()[:300]

    def _op_snapshot(self, a, p):
        if self._grab is None:
            from PIL import ImageGrab
            self._grab = ImageGrab.grab
        img = self._grab().convert("RGB")
        img.thumbnail((1280, 1280))
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=70)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def _allowed_path(self, path: str, p) -> str:
        real = os.path.realpath(path)
        for folder in p["read_folders"]:
            root = os.path.realpath(os.path.expanduser(str(folder)))
            try:
                if os.path.commonpath([os.path.normcase(real), os.path.normcase(root)]) == os.path.normcase(root):
                    return real
            except ValueError:
                continue
        raise Refused("that is outside the folders this device shares")

    def _op_list_dir(self, a, p):
        path = str(a.get("path", ""))
        if not path:
            return list(p["read_folders"])
        return sorted(os.listdir(self._allowed_path(path, p)))[:200]

    def _op_read_file(self, a, p):
        with open(self._allowed_path(str(a.get("path", "")), p), "rb") as fh:
            return fh.read(MAX_FILE).decode("utf-8", "replace")

    def _op_power(self, a, p):
        cmd = POWER.get(str(a.get("action", "")))
        if cmd is None:
            raise Refused("unknown power action")
        if not sys.platform.startswith("win"):
            return False
        self._run(cmd)
        return True
