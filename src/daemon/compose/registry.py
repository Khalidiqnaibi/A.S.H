"""
src/daemon/compose/registry.py

The blocks a goal is built from. A block is a SOURCE of observations (what the camera sees, what the microphone hears) with what it needs to work and a way to say why it cannot right now.
Adding a source = adding a Block here and a watcher for it in runner.py; goals.py says which words ask for which block.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple


@dataclass(frozen=True)
class Block:
    name: str
    kind: str                      # "source"
    provides: Tuple[str, ...]      # the kinds of observation it records
    sensor: str                    # ledger name of the sensor it uses: "camera" | "microphone"
    phrase: str                    # how a plan names it


BLOCKS: Dict[str, Block] = {
    "room_people": Block("room_people", "source", ("stranger", "motion"), "camera", "the camera"),
    "room_sound": Block("room_sound", "source", ("sound",), "microphone", "the microphone"),
}


def camera_sensor(rt: Any) -> Any:
    return getattr(getattr(rt, "periphery", None), "sensors", {}).get("camera")


def mic_sensor(rt: Any) -> Any:
    for s in getattr(getattr(rt, "periphery", None), "sensors", {}).values():
        if hasattr(s, "_last_rms"):
            return s
    return None


def presence_known(rt: Any) -> bool:
    lk = getattr(rt, "looking", None)
    return bool(lk is not None and lk.cfg.presence)


def unavailable(rt: Any, name: str) -> Optional[str]:
    """Why this block cannot be used right now, or None."""
    if rt.privacy.paused:
        return "privacy mode is on"
    k = getattr(rt, "kids", None)
    if k is not None and getattr(k, "active", False):
        return "kids mode is on"
    if name == "room_people":
        if camera_sensor(rt) is None:
            return "there is no camera"
        if not getattr(rt.cfg, "guard", False):
            return "guard mode is switched off in the config"
    elif name == "room_sound":
        if mic_sensor(rt) is None:
            return "there is no microphone"
        if getattr(getattr(rt, "gate", None), "muted", False):
            return "the microphone is muted"
    return None