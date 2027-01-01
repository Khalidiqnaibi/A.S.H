"""
src/daemon/compose/builtin.py

The blocks that exist today. Each wraps something ASH already had: the camera look from guard mode, the microphone level, the machine probe the watcher uses (battery, CPU, processes, folders),
the pipeline's own way of running a read-only route or a command, the phone, speech, and the ledger's report. To teach ASH to build tasks out of something new, register a block here;
nothing else changes.
"""

from __future__ import annotations

import collections
import logging
import os
import re
import statistics
import time
from typing import Any, Dict, List, Optional

from .blocks import Block, Ctx, Param, Registry
from .times import hm, parse_time

logger = logging.getLogger("ash.daemon.compose.builtin")

PARTIAL = (".crdownload", ".part", ".tmp", ".partial", ".download")
ROUTES = {"weather": "_weather_request", "calendar": "_calendar_request", "email": "_email_request", "timetable": "_timetable_request",
          "pc_status": "_pcdoctor_request", "weekly_review": "_weekly_request"}
ROUTE_Q = {"weather": "what's the weather", "calendar": "what's on my calendar today", "email": "any new email", "timetable": "what lectures do i have today",
           "pc_status": "how is my computer doing", "weekly_review": "give me the weekly review"}


# ---- what the machine offers ----------------------------------------------------------------------------------------------------------------------------------
def probe_of(rt: Any) -> Any:
    p = getattr(rt, "compose_probe", None)
    if p is None:
        from ..agenda.watch import Probe
        p = Probe()
    return p


def camera_sensor(rt: Any) -> Any:
    return getattr(getattr(rt, "periphery", None), "sensors", {}).get("camera")


def mic_sensor(rt: Any) -> Any:
    for s in getattr(getattr(rt, "periphery", None), "sensors", {}).values():
        if hasattr(s, "_last_rms"):
            return s
    return None


def _private(rt: Any) -> Optional[str]:
    if rt.privacy.paused:
        return "privacy mode is on"
    k = getattr(rt, "kids", None)
    if k is not None and getattr(k, "active", False):
        return "kids mode is on"
    return None


def _needs_camera(rt: Any) -> Optional[str]:
    why = _private(rt)
    if why:
        return why
    if camera_sensor(rt) is None:
        return "there is no camera"
    if not getattr(rt.cfg, "guard", False):
        return "guard mode is switched off in the config"
    return None


def _needs_mic(rt: Any) -> Optional[str]:
    why = _private(rt)
    if why:
        return why
    if mic_sensor(rt) is None:
        return "there is no microphone"
    if getattr(getattr(rt, "gate", None), "muted", False):
        return "the microphone is muted"
    return None


def _needs_probe(method: str, what: str):
    def check(rt: Any) -> Optional[str]:
        try:
            ok = getattr(probe_of(rt), method)() is not None
        except Exception:
            ok = False
        return None if ok else f"I can't read {what} on this machine"
    return check


def _needs_phone(rt: Any) -> Optional[str]:
    ph = getattr(rt, "phone", None)
    try:
        return None if ph is not None and ph.can_alert() else "there is no phone to message"
    except Exception:
        return "there is no phone to message"


# ---- sources --------------------------------------------------------------------------------------------------------------------------------------------------
def _camera_poll(ctx: Ctx, params: Dict[str, Any], st: Dict[str, Any], now: float) -> List[Dict[str, Any]]:
    rt = ctx.rt
    if rt.privacy.paused:
        ctx.obs.mark_off("camera", now)                      # not looking is not "nothing happened"
        return []
    cam = camera_sensor(rt)
    g = st.get("guard")
    if g is None:
        from ..vision.guard import Guard
        g = Guard(notify=lambda text: False, can_alert=lambda: False, clock=lambda: rt.clock())      # what to do about it is the plan's business, not guard mode's
        if cam is not None and getattr(getattr(cam, "state", None), "value", "") != "active":
            st["cam_was_on"] = False
            try:
                cam.enable()
            except Exception:
                logger.exception("Camera watch: turning the camera on failed")
        g.start(now)
        st["guard"], st["seen"] = g, 0
    ctx.obs.mark_on("camera", now)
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
    out: List[Dict[str, Any]] = []
    for ts_, what, _sent in g.events[st["seen"]:]:
        out.append({"kind": "stranger" if "don't know" in what else "motion", "what": what, "t": ts_, "data": {}})
    st["seen"] = len(g.events)
    if got == "welcome":
        out.append({"kind": "back", "what": "You came back", "t": now, "data": {}})
    return out


def _camera_close(ctx: Ctx, params: Dict[str, Any], st: Dict[str, Any], now: float) -> None:
    g = st.get("guard")
    if g is not None and g.active:
        g.stop(now)
    if st.get("cam_was_on") is False:
        cam = camera_sensor(ctx.rt)
        if cam is not None:
            try:
                cam.disable()                                # back to how it was
            except Exception:
                logger.exception("Camera watch: turning the camera back off failed")
    ctx.obs.mark_off("camera", now)


def _mic_poll(ctx: Ctx, params: Dict[str, Any], st: Dict[str, Any], now: float) -> List[Dict[str, Any]]:
    rt = ctx.rt
    mic = mic_sensor(rt)
    if mic is None or rt.privacy.paused or getattr(getattr(rt, "gate", None), "muted", False):
        ctx.obs.mark_off("microphone", now)
        return []
    ctx.obs.mark_on("microphone", now)
    hist = st.setdefault("hist", collections.deque(maxlen=180))
    if now - st.get("at", 0.0) < 1.0:
        return []
    st["at"] = now
    rms = float(getattr(mic, "_last_rms", 0.0) or 0.0)
    base = statistics.median(hist) if len(hist) >= 30 else None       # what the room usually sounds like: the last three minutes
    hist.append(rms)
    if base is None:
        return []
    floor = float(getattr(mic, "_noise_floor", 0.0) or 0.0)
    k = float(params.get("sensitivity") or 4.0)
    st["hot"] = st.get("hot", 0) + 1 if rms > max(0.012, k * max(base, floor)) else 0
    if st["hot"] >= 2 and now - st.get("last", 0.0) >= 60.0:         # two seconds in a row, at most one a minute
        st["hot"], st["last"] = 0, now
        return [{"kind": "sound", "what": f"A sound well above the room's usual level (about {rms / max(base, 1e-6):.0f} times)", "t": now, "data": {}}]
    return []


def _mic_close(ctx: Ctx, params: Dict[str, Any], st: Dict[str, Any], now: float) -> None:
    ctx.obs.mark_off("microphone", now)


def _value_event(label: str, v: float, now: float, **data: Any) -> List[Dict[str, Any]]:
    return [{"kind": "value", "value": float(v), "what": label, "t": now, "data": data}]


def _battery_poll(ctx: Ctx, params, st, now):
    b = ctx.probe.battery()
    if b is None:
        return []
    return _value_event(f"Battery at {float(b[0]):.0f}%" + (" (charging)" if b[1] else ""), b[0], now, plugged=bool(b[1]))


def _cpu_poll(ctx: Ctx, params, st, now):
    v = ctx.probe.cpu()
    return [] if v is None else _value_event(f"CPU at {float(v):.0f}%", v, now)


def _idle_poll(ctx: Ctx, params, st, now):
    fn = getattr(ctx.rt, "_idle_seconds", None)
    v = fn() if callable(fn) else None
    return [] if v is None else _value_event(f"You've been idle for {int(v)} seconds", v, now)


def _process_poll(ctx: Ctx, params, st, now):
    running = ctx.probe.processes()
    if running is None:
        return []
    from ..agenda.watch import _proc_matches
    up = bool(_proc_matches(str(params["name"]), running))
    prev, st["up"] = st.get("up"), up
    if prev is None or prev == up:
        return []
    kind = "started" if up else "stopped"
    return [{"kind": kind, "what": f"{params['name']} {kind}", "t": now, "data": {}}]


def _folder_poll(ctx: Ctx, params, st, now):
    path = os.path.expanduser(str(params.get("path") or "~/Downloads"))
    listing = ctx.probe.listdir(path)
    if listing is None:
        return []
    if st.get("known") is None:
        st["known"], st["pending"] = set(listing), {}
        return []
    known, pend, out = st["known"], st["pending"], []
    for name, (size, _mt) in listing.items():
        if name in known or name.lower().endswith(PARTIAL):
            continue
        if size > 0 and pend.get(name) == size:             # the same size on two looks in a row: finished writing
            known.add(name)
            pend.pop(name, None)
            out.append({"kind": "new_file", "what": f"{name} finished downloading", "t": now, "data": {"name": name, "path": path}})
        else:
            pend[name] = size
    return out


def _file_poll(ctx: Ctx, params, st, now):
    path = os.path.expanduser(str(params["path"]))
    m = ctx.probe.mtime(path)
    if m is None:
        return []
    prev, st["m"] = st.get("m"), m
    if prev is None or prev == m:
        return []
    return [{"kind": "changed", "what": f"{os.path.basename(path)} changed", "t": now, "data": {"path": path}}]


# ---- steps ----------------------------------------------------------------------------------------------------------------------------------------------------
def _say(ctx: Ctx, params, st, now):
    return {"text": params["text"], "ok": ctx.say(params["text"])}


def _notify(ctx: Ctx, params, st, now):
    return {"text": params["text"], "ok": ctx.phone(params["text"])}


def _route(ctx: Ctx, params, st, now):
    what = params["what"]
    out = ctx.route(ROUTES[what], params.get("question") or ROUTE_Q[what])
    return {"text": out, "ok": bool(out)}


def _ask(ctx: Ctx, params, st, now):
    out = ctx.ask(params["text"])
    return {"text": out, "ok": bool(out)}


def _command(ctx: Ctx, params, st, now):
    out = ctx.act(params["text"])
    return {"text": out, "ok": bool(out)}


def _skills_of(rt: Any) -> Any:
    make = getattr(rt, "_skills_obj", None)
    return make() if callable(make) else None


def _usable_skills(rt: Any) -> List[str]:
    """Taught skills a task may use: they have worked often enough to be trusted, and need nothing filled in."""
    sk = _skills_of(rt)
    if sk is None:
        return []
    return sorted(n for n, s in list(sk.skills.items()) if not s.get("slots") and sk.trusted(n))


def _find_skill(rt: Any, name: str) -> Optional[str]:
    want = str(name).strip().lower()
    return next((n for n in _usable_skills(rt) if n.lower() == want), None)      # exact name only: a near match could run the wrong thing


def _needs_skills(rt: Any) -> Optional[str]:
    why = _private(rt)
    if why:
        return why
    return None if _usable_skills(rt) else "no taught skill has worked often enough yet"


def _check_skill(rt: Any, params: Dict[str, Any]) -> Optional[str]:
    if _find_skill(rt, params.get("name", "")):
        return None
    return f"{params.get('name')!r} is not a taught skill I can use in a task"


def _skill_listing(rt: Any) -> str:
    names = _usable_skills(rt)[:30]
    return "Taught skills run_skill can use (exact names): " + "; ".join(names) if names else ""


def _run_skill(ctx: Ctx, params, st, now):
    why = _needs_skills(ctx.rt)                                    # asked again at run time: privacy, kids mode or trust may have changed
    name = None if why else _find_skill(ctx.rt, params["name"])
    if name is None:
        return {"text": f"I didn't run {params['name']}: {why or 'it is no longer a skill I trust'}.", "ok": False}
    sk = _skills_of(ctx.rt)
    res = sk.run(ctx.rt._skill_hands(), name, {}, ctx.say)
    return {"text": sk.outcome_line(name, res, {}), "ok": bool(res["ok"])}


def _needs_macros(rt: Any) -> Optional[str]:
    why = _private(rt)
    if why:
        return why
    names = getattr(rt, "_macro_names", None)
    return None if callable(names) and names() else "no macro has been saved yet"


def _check_macro(rt: Any, params: Dict[str, Any]) -> Optional[str]:
    names = getattr(rt, "_macro_names", None)
    from ..devices.macros import key_of
    return None if callable(names) and key_of(params.get("name", "")) in names() else f"{params.get('name')!r} is not a macro I have"


def _macro_listing(rt: Any) -> str:
    names = getattr(rt, "_macro_names", None)
    got = names()[:30] if callable(names) else []
    return "Macros run_macro can use (exact names): " + "; ".join(got) if got else ""


def _run_macro(ctx: Ctx, params, st, now):
    why = _needs_macros(ctx.rt)                                    # asked again at run time
    if why:
        return {"text": f"I didn't run {params['name']}: {why}.", "ok": False}
    ok, text = ctx.rt._macro_run(params["name"], now, wait=True)
    return {"text": text, "ok": bool(ok)}


def _report(ctx: Ctx, params, st, now):
    what = params.get("what") or "everything"
    if what == "everything":
        known = [x for x in ctx.obs.sources() if x in ("camera", "microphone")]
        srcs = tuple(known) if known else ("camera", "microphone")        # only the sensors that were ever used, so a camera-only watch does not report on a microphone
    else:
        srcs = (what,)
    t0 = ctx.start if str(params.get("from") or "start") == "start" else parse_time(params["from"], now, past=True)
    t1 = now if str(params.get("to") or "now") == "now" else parse_time(params["to"], now, past=True)
    if t0 is None or t1 is None or t1 <= t0:
        return {"text": "I couldn't work out which stretch of time you meant.", "ok": False}
    return {"text": ctx.obs.say(t0, t1, srcs), "ok": True}


def _find_file(ctx: Ctx, params, st, now):
    hits = ctx._pipe().find_files(params["query"])
    if not hits:
        return {"text": f"I couldn't find a file for {params['query']}.", "ok": False}
    return {"text": str(hits[0]), "ok": True}


def _read_file(ctx: Ctx, params, st, now):
    body = str(ctx._pipe().read_file(params["path"]) or "")
    return {"text": body, "ok": True} if body.strip() else {"text": "I couldn't read any text from that file.", "ok": False}


def _pick_lines(ctx: Ctx, params, st, now):
    """The lines that mention what was asked for, each with the two that follow it (a heading says little by itself)."""
    words = [w[:5] for w in re.findall(r"[a-z0-9]{3,}", params["about"].lower())]
    lines = [l.strip() for l in params["text"].splitlines() if l.strip()]
    keep = set()
    for i, line in enumerate(lines):
        if any(re.search(r"\b" + re.escape(w), line.lower()) for w in words):
            keep.update(range(i, min(i + 3, len(lines))))
    if not keep:
        return {"text": f"Nothing there mentions {params['about']}.", "ok": False}
    return {"text": "\n".join(lines[i] for i in sorted(keep))[:4000], "ok": True}


def _copy_text(ctx: Ctx, params, st, now):
    ok = bool(ctx._pipe().copy(params["text"]))
    return {"text": "Copied it to the clipboard." if ok else "I couldn't copy it.", "ok": ok}


def _read_page(ctx: Ctx, params, st, now):
    """What is in front, line by line: the structured screen when it is switched on, else the page or the screen reader."""
    shot = getattr(getattr(ctx.rt, "periphery", None), "sensors", {}).get("screenshot")
    source = getattr(shot, "structured", None)
    screen = source() if source is not None else None
    body = "\n".join(t for t, _x, _y in screen.lines()) if screen is not None else ""
    if not body:
        pipe = ctx._pipe()
        body = str(pipe.read_page() or pipe.read_screen() or "")
    return {"text": body[:20000], "ok": True} if body.strip() else {"text": "I couldn't read the page in front.", "ok": False}


_AMOUNT = re.compile(r"[$€£₪]\s?\d[\d,]*(?:\.\d+)?|\d[\d,]*(?:\.\d+)?(?:\s?(?:[$€£₪]|USD|EUR|GBP|ILS|JOD|NIS)\b)?")


def _find_value(ctx: Ctx, params, st, now):
    """The number beside a label ("Total"), on its line or the next. Two different ones are asked about, never guessed between."""
    label = re.compile(r"\b" + re.escape(params["label"]) + r"\b", re.I)
    lines = [l.strip() for l in params["text"].splitlines() if l.strip()]
    found: Dict[str, str] = {}
    for i, line in enumerate(lines):
        m = label.search(line)
        if not m:
            continue
        v = _AMOUNT.search(line, m.end()) or (_AMOUNT.search(lines[i + 1]) if i + 1 < len(lines) else None)
        if v:
            found.setdefault(v.group(0).strip(), line[:60])
    if not found:
        return {"text": f"I couldn't find a value for {params['label']}.", "ok": False}
    if len(found) > 1:
        options = list(found)[:5]
        return {"text": f"I see more than one {params['label']}: " + "; ".join(f"{n}. {v}" for n, v in enumerate(options, 1)) + ". Which one?", "ok": False, "ask": options}
    return {"text": next(iter(found)), "ok": True}


def _can_note(rt: Any, params) -> Optional[str]:
    return None if getattr(rt, "notes", None) is not None else "Notes aren't set up."


def _append_note(ctx: Ctx, params, st, now):
    ok = bool(ctx._pipe().note(params["text"]))
    return {"text": f"Added to your notes: {params['text'][:200]}" if ok else "I couldn't add that to your notes.", "ok": ok}


def _noted(ctx: Ctx, params, res) -> Optional[str]:
    """Read the note back."""
    items = getattr(getattr(ctx.rt, "notes", None), "items", None) or []
    return None if items and items[-1].said == params["text"][:600] else "I added the note but couldn't read it back."


def register(reg: Registry) -> None:
    from ..devices import remote
    remote.register_blocks(reg)                 # what other paired PCs can do
    A = reg.add
    A(Block("camera_people", "source", "Watches the camera and notices someone ASH does not know (when presence recognition is on), movement in front of the camera, and when the person comes back.",
            ("tell me if anyone gets into the room", "watch the door while I'm out"), (), ("stranger", "motion"), "read", "camera", "the camera notices movement or someone I don't know",
            _needs_camera, _camera_poll, None, _camera_close))
    A(Block("mic_sound", "source", "Listens through the microphone for a sound well above what the room usually sounds like: a knock, a bang, voices.",
            ("tell me if you hear a knock", "let me know if it gets noisy"), (Param("sensitivity", "number", False, "how many times above usual counts; default 4"),), ("sound",), "read", "microphone",
            "the microphone hears a sound well above the room's usual level", _needs_mic, _mic_poll, None, _mic_close))
    A(Block("battery_percent", "source", "The battery charge in percent (a number that can cross a threshold).", ("tell me when the battery drops below 20%",), (), ("value",), "read", "",
            "the battery level", _needs_probe("battery", "the battery"), _battery_poll))
    A(Block("cpu_percent", "source", "How busy the processor is in percent (a number that can cross a threshold).", ("tell me if the CPU stays above 90%",), (), ("value",), "read", "",
            "the CPU load", _needs_probe("cpu", "the CPU load"), _cpu_poll))
    A(Block("idle_seconds", "source", "How many seconds the person has not touched the keyboard or mouse (a number that can cross a threshold).", ("if I've been idle for ten minutes",), (), ("value",), "read", "",
            "the time you've been idle", lambda rt: None if callable(getattr(rt, "_idle_seconds", None)) else "idle time is not available", _idle_poll))
    A(Block("process_running", "source", "Notices when a named program starts or stops running.", ("tell me when chrome closes",), (Param("name", "text", True, "the program's name"),), ("started", "stopped"), "read", "",
            "{name} starts or stops", _needs_probe("processes", "running programs"), _process_poll))
    A(Block("folder_new_files", "source", "Notices when a new file has finished appearing in a folder (a download finishing).", ("when the download finishes",),
            (Param("path", "text", False, "the folder; default the Downloads folder", (), "~/Downloads"),), ("new_file",), "read", "", "a file finishes downloading into {path}",
            None, _folder_poll))
    A(Block("file_changed", "source", "Notices when a particular file is changed.", ("tell me when report.docx changes",), (Param("path", "text", True, "the file"),), ("changed",), "read", "",
            "{path} changes", None, _file_poll))
    A(Block("find_file", "step", "Finds a file on this computer by what it is about and gives its path.", ("find the lease", "where is my contract"),
            (Param("query", "text", True, "what the file is"),), (), "read", "", "find the file for \u201c{query}\u201d", _private, None, _find_file))
    A(Block("read_file", "step", "Reads the text of a file.", ("open the document and read it",),
            (Param("path", "text", True, "the path, usually a find_file result"),), (), "read", "", "read it", _private, None, _read_file))
    A(Block("pick_lines", "step", "Keeps only the parts of a text that are about something.", ("pull out the pet rules", "extract the part about payments"),
            (Param("text", "text", True, "usually a read_file result"), Param("about", "text", True, "the subject")), (), "read", "", "pick out what it says about {about}", None, None, _pick_lines))
    A(Block("copy_text", "step", "Puts a text on the clipboard.", ("and copy it", "put that on my clipboard"),
            (Param("text", "text", True, "what to copy"),), (), "act", "", "copy it to the clipboard", _private, None, _copy_text))
    A(Block("read_page", "step", "Reads the page or window in front.", ("from this page", "on this screen"),
            (), (), "read", "", "read the page", _private, None, _read_page))
    A(Block("find_value", "step", "Finds the number or amount beside a label in a text.", ("the total", "what is the price"),
            (Param("text", "text", True, "usually a read_page result"), Param("label", "text", True, "the label, such as Total")), (), "read", "", "find the {label}", None, None, _find_value))
    A(Block("append_note", "step", "Adds a line to the person's notes.", ("put it in my notes", "note that down"),
            (Param("text", "text", True, "what to note"),), (), "act", "", "add it to your notes", _private, None, _append_note, requires=_can_note, verify=_noted))
    A(Block("say", "step", "Tells the person something, aloud or on screen.", ("tell me", "let me know"), (Param("text", "text", True, "what to say"),), (), "say", "", "tell you \u201c{text}\u201d", None, None, _say))
    A(Block("notify_phone", "step", "Sends a message to the person's phone.", ("message my phone", "text me"), (Param("text", "text", True, "the message"),), (), "say", "", "message your phone \u201c{text}\u201d",
            _needs_phone, None, _notify))
    A(Block("run_route", "step", "Looks something up with one of ASH's own read-only features: the weather, the calendar, new email, the timetable, how the computer is doing, the weekly review.",
            ("summarize my new email", "check the weather"), (Param("what", "choice", True, "which", tuple(ROUTES)), Param("question", "text", False, "how to ask it")), (), "read", "", "check the {what}",
            None, None, _route))
    A(Block("ask_ash", "step", "Asks ASH one of its own questions about itself or the machine and takes the answer.", ("ask yourself how much memory is free",), (Param("text", "text", True, "the question"),), (),
            "read", "", "ask myself \u201c{text}\u201d", None, None, _ask))
    A(Block("do_command", "step", "Runs one command on the computer: open or close a program, press keys, switch windows, control the music.", ("close the browser", "pause the music"),
            (Param("text", "text", True, "the command, as you would say it"),), (), "act", "", "run the command \u201c{text}\u201d on the computer", None, None, _command))
    A(Block("run_skill", "step", "Does something the person taught ASH, by the skill's name.", ("do my morning setup",),
            (Param("name", "text", True, "the skill's exact name"),), (), "act", "", "do what you taught me: {name}", _needs_skills, None, _run_skill,
            check=_check_skill, listing=_skill_listing))
    A(Block("run_macro", "step", "Replays a saved macro: key presses and typed text the person had ASH record, by the macro's name.", ("run my export macro",),
            (Param("name", "text", True, "the macro's exact name"),), (), "act", "", "run the macro: {name}", _needs_macros, None, _run_macro,
            check=_check_macro, listing=_macro_listing))
    A(Block("ledger_report", "step", "Reads out what was recorded by the watching blocks (the camera, the microphone) in a stretch of time, including how much of that time they were on. Also answers 'did anything happen while I was out'.",
            ("give me a while-you-were-away report", "who came in last night"),
            (Param("what", "choice", False, "which sensor", ("camera", "microphone", "everything"), "everything"), Param("from", "text", False, "start | now | HH:MM | -2h; default: when this task started"),
             Param("to", "text", False, "now | HH:MM | -2h; default now")), (), "read", "", "read out a report of what was recorded", None, None, _report))
