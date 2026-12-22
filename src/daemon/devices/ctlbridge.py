"""
src/daemon/devices/ctlbridge.py

The runtime side of ctlmore.py: one handler, `handle(rt, ev, now)`, for what the person says ABOUT or AFTER a control action. ambient.py holds only the call (`_ctlmore_request`).

  why / correction / "that was wrong"   about the last control action (Control.last), within two minutes: says what ASH did and offers to try again or undo; the wording that led to a wrong action is
                                         kept as a negative seed (rt._teach_meaning(.., "none")) when it was reached by meaning or by sound
  three "never mind"s                   one question, the answer kept (not consumed)
  frustration remark                    one short sorry, repair mode on, quiet for two minutes -- never the language model
  bare number                           within 20 s of a volume line it is the volume; within 3 min of "number the screen" it is "click <n>"
  keep pressing <key> until you see X   presses, reads the screen after each press (the executor's find_text), stops when X is there or after 15
  read me that list / what's on the screen
  make a <mood> face                    the canonical line is handed to the face rule (the mood word was put right by sound in meaning_ctl)
"""
from __future__ import annotations

import logging
import re
import time
from typing import Optional

from . import ctlmore

logger = logging.getLogger("ash.daemon.devices.ctlbridge")

MAX_PRESSES = 15
_VOL_WORDS = re.compile(r"\bvolume\b|\b(?:louder|quieter|softer)\b|\bturn\s+(?:it\s+)?(?:up|down)\b", re.I)
_NUMBER_WORDS = re.compile(r"\bnumber\s+the\s+screen\b|\bwhat\s+can\s+i\s+click\b", re.I)


def _say(rt, ev, line: str, outcome: str = "desktop") -> bool:
    rt._wonder_say(ev, type("R", (), {"say": line, "outcome": outcome})())
    return True


def _last(rt, now: float, age: float = 120.0):
    c = getattr(rt, "control", None)
    rec = getattr(c, "last", None) if c is not None else None
    return rec if rec and now - float(rec.get("at") or 0.0) <= age else None


def handle(rt, ev, now: float) -> bool:
    if not rt._user_source(ev) or rt._is_guest(ev) or not rt._meant_for_ash(ev):
        return False
    text = str(getattr(ev, "text", "") or "").strip()
    meta = getattr(ev, "meta", None) or {}
    heard = str(meta.get("heard_as") or text).strip()
    loose = bool(meta.get("read_as"))
    if not text:
        return False
    if _VOL_WORDS.search(heard):
        rt._vol_ctx = now
    if _NUMBER_WORDS.search(heard):
        rt._num_ctx = now
    # -- what the meaning router (or a line that says it plainly) hands over --------------------------------------------------------------
    sq = ctlmore.sequence_parse(text)
    if sq is not None and not loose:
        return _sequence(rt, ev, now, sq)
    rp = ctlmore.repeat_parse(text)
    if rp is not None:
        return _repeat(rt, ev, now, *rp)
    if re.match(r"^read me (?:that list|what's on the screen)$", text, re.I):
        return _read(rt, ev, now, text.lower().endswith("screen"))
    if loose and meta.get("read_as") == "meaning" and text.lower() == "why did you do that":
        return _why(rt, ev, now, ctlmore.kind(heard) or "why")
    if loose:
        return False
    say = _screens_and_music(rt, text)
    if say is not None:
        return _say(rt, ev, say)
    # -- only what was really said below here ----------------------------------------------------------------------------------------------
    nm = getattr(rt, "_nevermind", None)
    if nm is None:
        nm = rt._nevermind = ctlmore.Nevermind()
    n_answers = len(nm.answers)
    ask = nm.hear(text, now)
    if len(nm.answers) > n_answers:
        try:
            rt.corpus.add(nm.answers[-1], "after_nevermind")          # what the person was after, kept as a seed for the next time
        except Exception:
            logger.debug("could not keep the answer", exc_info=True)
    if ask:
        return _say(rt, ev, ask, "followup")
    if ctlmore.frustration(text):
        return _frustrated(rt, ev, now, text)
    k = ctlmore.kind(text)
    if k and _last(rt, now) is not None:
        return _why(rt, ev, now, k)
    if k in ("correction", "wrong") and re.search(r"\bnot\s+what\s+i\s+(?:meant|said|asked)\b", text, re.I):
        return _say(rt, ev, "Sorry -- what did you mean? Say it again and I'll try it another way.", "followup")      # nothing of mine to undo: asked, not sent to the model
    n = ctlmore.bare_number(text)
    if n is not None:
        if now - float(getattr(rt, "_vol_ctx", -1e9)) <= 20.0:
            rt._vol_ctx = now
            _bt, _net, _awake, vol = rt._devices()
            return _say(rt, ev, vol.answer("set", n))
        c = getattr(rt, "control", None)
        if c is not None and c._numbered and now - float(getattr(rt, "_num_ctx", -1e9)) <= 60.0 and 1 <= n <= len(c._numbered):
            return bool(rt._rules(rt._as_said(ev, f"click {n}", "number"), now))
    mood = ctlmore.mood_face(text)
    if mood and len(mood) == 1 and text.lower().find(mood[0]) < 0:
        return bool(rt._rules(rt._as_said(ev, f"make a {mood[0]} face", "heard"), now))
    return False


def _why(rt, ev, now: float, k: str) -> bool:
    rec = _last(rt, now)
    if rec is None:
        return False
    said = ctlmore.describe(rec)
    if rec.get("read_as") in ("meaning", "heard", "nearest") and rec.get("heard"):
        try:
            rt._teach_meaning(str(rec["heard"]), "none")              # a negative seed: that wording was not this
        except Exception:
            logger.debug("negative seed failed", exc_info=True)
    rt.stats["ctl_why"] = rt.stats.get("ctl_why", 0) + 1
    if k == "wrong" and ctlmore.undo_for(rec):
        u = ctlmore.undo_for(rec)
        rt._dym = (u, now)
        return _say(rt, ev, f"{said} Want me to undo it?", "followup")
    if rec.get("text"):
        rt._dym = (str(rec["text"]), now)
        alt = " by clicking the arrow" if tuple(rec.get("keys") or ()) in (("alt", "left"), ("alt", "right")) else ""
        return _say(rt, ev, f"{said} Want me to try again{alt}?", "followup")
    return _say(rt, ev, f"{said} Tell me what you wanted instead.", "followup")


def _frustrated(rt, ev, now: float, text: str) -> bool:
    rec = _last(rt, now, 600.0)
    act = ctlmore.describe(rec) if rec else ""
    last_said = str(getattr(rt, "_last_out", "") or "")
    r = getattr(rt, "repair", None)
    if r is not None:
        r.until = max(r.until, now + 600.0)
        r.entered_at = now
        r.stats["entered"] = r.stats.get("entered", 0) + 1
    say = ctlmore.frustration_reply(last_said, act.replace("I ", "I ", 1) if act else "")
    rt.gate.mute(True)
    rt._quiet_until = now + 120.0
    rt._quiet_epoch = rt.gate.mute_epoch
    rt.stats["frustration_repair"] = rt.stats.get("frustration_repair", 0) + 1
    return _say(rt, ev, say, "moment")


def _guard(rt, now: float) -> str:
    """Why keys must not be pressed right now ('' when they may)."""
    c = getattr(rt, "control", None)
    if c is None or not c.cfg.enabled:
        return "I'm not allowed to control the keyboard here."
    if rt.privacy.paused:
        return "I'm paused for privacy, so I'm not touching the keyboard."
    try:
        title = rt._front_title()
        aw = getattr(rt.periphery, "sensors", {}).get("active_window")
        if aw is not None and title and aw.is_blocked(title):
            return "That window is on the privacy blocklist, so I won't press keys in it."
    except Exception:
        pass
    if not c._rate_ok(now):
        return "That's a lot of key presses in a minute -- I've stopped for a moment."
    return ""


def _act(rt, text: str) -> str:
    """One ordinary command ("switch to terminal") through the same rules as when it is said alone, its reply kept instead of spoken."""
    from src.senses.base import Modality, SensorEvent
    sub = SensorEvent(source="console", modality=Modality.TEXT, text=text, addressed=True, salience=0.9, urgency=0.6)
    rt._capture = []
    try:
        for name in ("_media_request", "_control_request", "_desktop_request"):
            if getattr(rt, name)(sub, rt.clock()):
                break
        return " ".join(x for x in (rt._capture or []) if x)
    finally:
        rt._capture = None


def _sequence(rt, ev, now: float, steps) -> bool:
    """A request with a condition, step by step: switch, press until the text is on the screen (at most MAX_PRESSES), press. It stops where a step fails and says where; a step that
    waits for something never lets the later steps run blind (the 'enter' after 'until you see iwr' is only pressed once iwr is there)."""
    why = _guard(rt, now)
    if why:
        return _say(rt, ev, why)
    ex = rt.control.ex
    sleep = getattr(rt, "_ctl_sleep", time.sleep)
    did = []
    for i, st in enumerate(steps, 1):
        if st[0] == "focus":
            said = _act(rt, "switch to " + st[1])
            if re.search(r"couldn't|can't|cannot|no window|not (?:open|running|found)|don't see", said, re.I) or not said:
                return _say(rt, ev, f"I couldn't switch to {st[1]}" + (f" ({said[:80]})" if said else "") + f", so I stopped before step {i}.")
            did.append(f"switched to {st[1]}")
            sleep(0.6)
        elif st[0] == "until":
            key, what = st[1], st[2]
            found, n = False, 0
            for n in range(MAX_PRESSES + 1):
                if ex.find_text(what) is not None:
                    found = True
                    break
                if n == MAX_PRESSES:
                    break
                if not ex.keys((key,)):
                    return _say(rt, ev, "I couldn't reach the keyboard, so I stopped" + (" after " + ", ".join(did) if did else "") + ".")
                sleep(0.25)
            if not found:
                return _say(rt, ev, f"I pressed {key} {MAX_PRESSES} times and still can't see {what} on the screen, so I did not go on to the next step" + (f" ({', '.join(did)} first)" if did else "") + ".", "followup")
            did.append(f"pressed {key} {n} time{'s' if n != 1 else ''} until {what} was there")
        else:
            if not ex.keys((st[1],)):
                return _say(rt, ev, "I couldn't reach the keyboard, so I stopped" + (" after " + ", ".join(did) if did else "") + ".")
            did.append(f"pressed {st[1]}")
    c = rt.control
    c.last = {"kind": "keys", "keys": tuple(st[1] for st in steps if st[0] != "focus"), "at": now, "title": rt._front_title(), "text": str(getattr(ev, "text", "")), "heard": str(getattr(ev, "text", "")), "read_as": None}
    return _say(rt, ev, "Done: " + ", then ".join(did) + ".")


def _repeat(rt, ev, now: float, key: str, what: str) -> bool:
    c = getattr(rt, "control", None)
    if c is None or not c.cfg.enabled:
        return False
    if rt.privacy.paused:
        return _say(rt, ev, "I'm paused for privacy, so I'm not touching the keyboard.")
    ex = c.ex
    title = rt._front_title()
    try:
        aw = getattr(rt.periphery, "sensors", {}).get("active_window")
        if aw is not None and title and aw.is_blocked(title):
            return _say(rt, ev, "That window is on the privacy blocklist, so I won't press keys in it.")
    except Exception:
        pass
    if not c._rate_ok(now):
        return _say(rt, ev, "That's a lot of key presses in a minute -- I've stopped for a moment.")
    for n in range(MAX_PRESSES + 1):
        if ex.find_text(what) is not None:
            c.last = {"kind": "keys", "keys": (key,), "at": now, "title": title, "text": f"keep pressing {key} until you see {what}", "heard": str((getattr(ev, "meta", None) or {}).get("heard_as") or ev.text),
                      "read_as": (getattr(ev, "meta", None) or {}).get("read_as")}
            return _say(rt, ev, f"I see {what} -- stopped after {n} press{'es' if n != 1 else ''}.")
        if n == MAX_PRESSES:
            break
        if not ex.keys((key,)):
            return _say(rt, ev, "I couldn't reach the keyboard.")
    return _say(rt, ev, f"I pressed {key} {MAX_PRESSES} times and still can't see {what}. Want me to keep going?", "followup")


def _read(rt, ev, now: float, screen: bool) -> bool:
    items = []
    if not screen:
        out = str(getattr(rt, "_last_out", "") or "")
        parts = [p.strip(" .") for p in re.split(r"\s*(?:;|,|\n|\d+[.)]\s)\s*", out) if p.strip(" .")]
        if len(parts) >= 3:
            return _say(rt, ev, ctlmore.read_lines(parts), "answer")
        screen = True
    c = getattr(rt, "control", None)
    if c is not None and hasattr(c.ex, "screen_items"):
        try:
            items = [t for t, _x, _y in c.ex.screen_items(12)]
        except Exception:
            logger.debug("could not read the screen", exc_info=True)
    if not items:
        return _say(rt, ev, "I can't read anything on the screen right now.")
    return _say(rt, ev, "On the screen: " + ctlmore.read_lines(items), "answer")


def _screens_and_music(rt, text: str):
    """Which screen (monitors.py) and music by position / what's playing (musicctl.py); None when the line is neither. Tests set rt.monitors / rt.music to fakes; nothing real is moved or clicked there."""
    from . import monitors, musicctl
    if monitors.parse(text) is not None:
        mo = getattr(rt, "monitors", None)
        if mo is None:
            mo = rt.monitors = monitors.Monitors()
        title = rt._front_title()
        blocked = False
        try:
            aw = getattr(rt.periphery, "sensors", {}).get("active_window")
            blocked = bool(aw is not None and title and aw.is_blocked(title))
        except Exception:
            pass
        return mo.hear(text, privacy_blocked=blocked)
    if musicctl.parse(text) is not None:
        mu = getattr(rt, "music", None)
        c = getattr(rt, "control", None)
        if mu is None and c is not None:
            from .desktop import Executor
            mu = rt.music = musicctl.Music(c.ex, Executor().windows)
        if mu is not None and not rt.privacy.paused:
            return mu.hear(text, rt._front_title())
    return None
