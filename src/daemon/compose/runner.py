"""
src/daemon/compose/runner.py

The plan running. A task is a watch that lasts hours: on every tick the camera and/or the microphone are read, what they show is written to the ledger, and when the time is up (or the person
is back) the report is built from the ledger and nothing else. Tasks are kept in a file, so a restart resumes them.

  camera       the same look guard mode takes (vision/guard.py): someone ASH does not know, or movement; the camera is turned on if it was off, and back off after
  microphone   the level the microphone sensor already measures, against what the room usually sounds like (a rolling median of the last three minutes, and never below the sensor's own noise floor):
               well above it for two seconds in a row is a sound; at most one a minute
"""

from __future__ import annotations

import collections
import json
import logging
import os
import statistics
import time
from typing import Any, Deque, Dict, List, Optional

from . import registry
from .goals import MAX_S

logger = logging.getLogger("ash.daemon.compose.runner")


def _hm(t: float) -> str:
    return time.strftime("%H:%M", time.localtime(t))


class Runner:
    def __init__(self, path: Optional[str] = None, clock=time.time):
        self.path, self.clock = path, clock
        self.tasks: List[Dict[str, Any]] = []
        self._guards: Dict[str, Any] = {}
        self._mic: Dict[str, Dict[str, Any]] = {}
        self._load()

    # -- disk -----------------------------------------------------------------------------------------------------------------------------------------------------
    def _load(self) -> None:
        if not self.path or not os.path.exists(self.path):
            return
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                self.tasks = list(json.load(fh).get("tasks", []))[-50:]
        except (OSError, ValueError):
            self.tasks = []

    def save(self) -> None:
        if not self.path:
            return
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)) or ".", exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump({"tasks": self.tasks[-50:]}, fh)
            os.replace(tmp, self.path)
        except OSError:
            logger.debug("could not save the compose tasks", exc_info=True)

    # -- tasks ----------------------------------------------------------------------------------------------------------------------------------------------------
    def active(self) -> List[Dict[str, Any]]:
        return [t for t in self.tasks if t["status"] == "active"]

    def latest(self) -> Optional[Dict[str, Any]]:
        return self.tasks[-1] if self.tasks else None

    def add(self, goal, sources: List[str], now: float) -> Dict[str, Any]:
        t = {"id": f"w{int(now)}-{len(self.tasks)}", "text": goal.text, "watch": list(sources), "started": now, "until": goal.until or now + MAX_S,
             "status": "active", "seen": 0, "cam_was_on": None}
        self.tasks.append(t)
        self.save()
        return t

    def status(self, now: float) -> str:
        act = self.active()
        if not act:
            return "I'm not watching anything right now."
        t = act[-1]
        names = " and ".join(registry.BLOCKS[b].phrase for b in t["watch"])
        return f"I'm watching with {names} until {_hm(t['until'])}; it started at {_hm(t['started'])}."

    def stop(self, rt, now: float, why: str = "asked") -> List[str]:
        return [self._finish(rt, t, now, why) for t in self.active()]

    def tick(self, rt, now: float) -> List[str]:
        say: List[str] = []
        for t in self.active():
            try:
                if now >= t["until"]:
                    say.append(self._finish(rt, t, now, "time"))
                    continue
                if "room_people" in t["watch"]:
                    self._watch_camera(rt, t, now)
                if "room_sound" in t["watch"]:
                    self._watch_mic(rt, t, now)
                if t.get("returned"):
                    say.append(self._finish(rt, t, now, "back"))
            except Exception:
                logger.exception("A watch failed on a tick")
        return say

    # -- the camera -----------------------------------------------------------------------------------------------------------------------------------------------
    def _guard(self, rt, t: Dict[str, Any], now: float):
        g = self._guards.get(t["id"])
        if g is not None:
            return g
        from ..vision.guard import Guard
        ph = getattr(rt, "phone", None)
        g = Guard(notify=(lambda text: ph.notify(text, alert=True)) if ph is not None else (lambda text: False),
                  can_alert=(ph.can_alert if ph is not None else (lambda: False)), clock=lambda: rt.clock())
        cam = registry.camera_sensor(rt)
        if cam is not None and getattr(getattr(cam, "state", None), "value", "") != "active":
            t["cam_was_on"] = False
            try:
                cam.enable()
            except Exception:
                logger.exception("Watch: turning the camera on failed")
        g.start(now)
        t["seen"] = 0
        self._guards[t["id"]] = g
        return g

    def _watch_camera(self, rt, t: Dict[str, Any], now: float) -> None:
        if rt.privacy.paused:
            rt.obs.mark_off("camera", now)                   # not looking is not "nothing happened"
            return
        g = self._guard(rt, t, now)
        rt.obs.mark_on("camera", now)
        cam = registry.camera_sensor(rt)
        frame = None
        if cam is not None and getattr(getattr(cam, "state", None), "value", "") == "active":
            if time.time() - float(getattr(cam, "last_frame_ts", 0.0) or 0.0) <= 10.0:
                frame = getattr(cam, "last_frame", None)
        stranger = user_here = False
        lk = getattr(rt, "looking", None)
        if lk is not None and lk.cfg.presence:
            stranger = lk.presence.stranger(now)
            user = str(getattr(getattr(rt, "brain", None), "user", "") or "").lower()
            user_here = bool(user) and user in [h.lower() for h in lk.presence.here(now)]
        got = g.look(frame, now, stranger=stranger, user_here=user_here)
        for ts_, what, sent in g.events[t["seen"]:]:
            rt.obs.record("camera", "stranger" if "don't know" in what else "motion", what, t=ts_, task=t["id"], phone=bool(sent))
        t["seen"] = len(g.events)
        if got == "welcome":
            t["returned"] = True

    # -- the microphone ---------------------------------------------------------------------------------------------------------------------------------------------
    def _watch_mic(self, rt, t: Dict[str, Any], now: float) -> None:
        mic = registry.mic_sensor(rt)
        if mic is None or rt.privacy.paused or getattr(getattr(rt, "gate", None), "muted", False):
            rt.obs.mark_off("microphone", now)
            return
        rt.obs.mark_on("microphone", now)
        st = self._mic.setdefault(t["id"], {"hist": collections.deque(maxlen=180), "at": 0.0, "hot": 0, "last": 0.0})
        if now - st["at"] < 1.0:
            return
        st["at"] = now
        rms = float(getattr(mic, "_last_rms", 0.0) or 0.0)
        hist: Deque[float] = st["hist"]
        base = statistics.median(hist) if len(hist) >= 30 else None
        hist.append(rms)
        if base is None:
            return
        floor = float(getattr(mic, "_noise_floor", 0.0) or 0.0)
        st["hot"] = st["hot"] + 1 if rms > max(0.012, 4.0 * max(base, floor)) else 0
        if st["hot"] >= 2 and now - st["last"] >= 60.0:
            st["hot"], st["last"] = 0, now
            what = f"A sound well above the room's usual level (about {rms / max(base, 1e-6):.0f} times)"
            rt.obs.record("microphone", "sound", what, t=now, task=t["id"])
            ph = getattr(rt, "phone", None)
            try:
                if ph is not None and ph.can_alert():
                    ph.notify(f"ASH room watch: {what} ({_hm(now)})", alert=True)
            except Exception:
                logger.debug("phone notify failed", exc_info=True)

    # -- the end ----------------------------------------------------------------------------------------------------------------------------------------------------
    def _finish(self, rt, t: Dict[str, Any], now: float, why: str) -> str:
        t["status"], t["ended"] = "done", now
        g = self._guards.pop(t["id"], None)
        if g is not None and g.active:
            g.stop(now)
        if t.get("cam_was_on") is False:
            cam = registry.camera_sensor(rt)
            if cam is not None:
                try:
                    cam.disable()                            # back to how it was
                except Exception:
                    logger.exception("Watch: turning the camera back off failed")
        for b in t["watch"]:
            rt.obs.mark_off(registry.BLOCKS[b].sensor, now)
        self._mic.pop(t["id"], None)
        self.save()
        srcs = tuple(registry.BLOCKS[b].sensor for b in t["watch"])
        head = "Welcome back. " if why == "back" else ""
        return head + "Here's the report for the time you were away. " + rt.obs.say(t["started"], now, srcs)