"""
src/daemon/learn/videojob.py

Learning a video as a job, not a snippet. 3 Dec: a pasted video was "learned" as its first 300 characters and called done. A video is read in full:

  1. the transcript with its times (captions; else a local transcription when one is supplied -- slow, said so up front)
  2. frames at the moments that matter (every `every_s` seconds, plus where the speaker points at the screen: "as you can see", "this slide", "look at"), each read for its text
  3. both laid on one timeline and cut into sections; the screen text the speech never said (slides, code, numbers) is kept beside what was said
  4. the points of each section are picked by rule (numbers, commands, definitions, steps, stressed words), no model
  5. a coverage report says what was read and what was not, and nothing is stored until the person says yes

Everything heavy is injected (`transcribe`, `grab`, `ocr`, `resource_ok`), so this is testable without a video, and the runtime decides when the machine can afford it.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional, Tuple

_POINTING = re.compile(r"\b(as you can see|you can see|look at|looking at|this slide|on (?:the |your )?screen|right here|over here|here we have|this (?:diagram|chart|graph|table|code)|as shown|shown here)\b", re.I)
_KEY = re.compile(r"\b(important|remember|key|note that|the point|always|never|must|step \d+|first|second|third|finally|because|means|is called|defined as)\b|\d|`|\b[a-z]+_[a-z_]+\b|--?[a-z]{2,}", re.I)


def pointing_times(cues: List[Tuple[float, str]]) -> List[float]:
    """The moments the speaker points at something on the screen."""
    return [float(t) for t, s in cues if _POINTING.search(s or "")]


def sample_times(cues: List[Tuple[float, str]], duration: float, every_s: float = 45.0, cap: int = 120) -> List[float]:
    """Where to look: every `every_s` seconds, plus a moment after each time the speaker points at the screen. Sorted, no two closer than 8 s, at most `cap`."""
    point = [round(t + 1.5, 1) for t in pointing_times(cues) if 0 <= t + 1.5 <= max(duration, 0)]
    regular = [i * every_s for i in range(int(max(duration, 0) // every_s) + 1)]
    out: List[float] = sorted(point)
    for t in regular:                                                        # a regular sample too close to a pointing moment is dropped, never the other way round
        if all(abs(t - x) >= 8.0 for x in out):
            out.append(round(t, 1))
    out.sort()
    if len(out) > cap:                                                       # keep the pointing moments first, then thin the rest evenly
        step = len(out) / cap
        out = [out[int(i * step)] for i in range(cap)]
    return out


def _words(s: str) -> set:
    return set(re.findall(r"[a-z0-9_]{3,}", (s or "").lower()))


def _same(a: str, b: str) -> bool:
    wa, wb = _words(a), _words(b)
    return bool(wa and wb) and len(wa & wb) / max(1, min(len(wa), len(wb))) >= 0.8


def clock(sec: float) -> str:
    sec = int(max(0, sec))
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}" if sec >= 3600 else f"{sec // 60}:{sec % 60:02d}"


def sections(cues: List[Tuple[float, str]], frames: List[Tuple[float, str]], span_s: float = 120.0) -> List[Dict[str, Any]]:
    """The timeline cut into sections of about `span_s`: what was said, and the screen text that the speech did not already say (a frame repeating the previous one is dropped)."""
    ends = [t for t, _ in cues] + [t for t, _ in frames]
    if not ends:
        return []
    out: List[Dict[str, Any]] = []
    top = max(ends)
    start = 0.0
    last_screen = ""
    while start <= top:
        end = start + span_s
        said = " ".join(s.strip() for t, s in cues if start <= t < end and s.strip())
        screen: List[str] = []
        for t, s in frames:
            s = " ".join((s or "").split())
            if start <= t < end and len(s) >= 12 and not _same(s, last_screen) and not _same(s, said):
                screen.append(s)
                last_screen = s
        if said or screen:
            out.append({"from": start, "to": min(end, top), "said": said, "screen": screen})
        start = end
    return out


def points(sec: Dict[str, Any], limit: int = 4) -> List[str]:
    """The sentences of a section worth keeping: those with a number, a command, a definition, a step or a stressed word; else the opening ones."""
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", sec.get("said", "")) if len(s.strip()) >= 25]
    scored = sorted(((len(_KEY.findall(s)), -i, s) for i, s in enumerate(sents)), reverse=True)
    picked = [s for n, _, s in scored if n > 0][:limit] or sents[:2]
    order = {s: i for i, s in enumerate(sents)}
    return sorted(picked, key=lambda s: order[s])


def run(cues: List[Tuple[float, str]], duration: float, grab: Optional[Callable[[float], Any]] = None, ocr: Optional[Callable[[Any], str]] = None,
        resource_ok: Optional[Callable[[], bool]] = None, every_s: float = 45.0, title: str = "", source: str = "captions") -> Dict[str, Any]:
    """Read the whole video. `grab(t)` returns the frame at t seconds, `ocr(frame)` its text; either missing means no frame reading, and the report says so.
    `resource_ok()` is asked before every frame: when the machine is struggling the job stops there and says how far it got."""
    times = sample_times(cues, duration, every_s) if (grab and ocr) else []
    frames: List[Tuple[float, str]] = []
    stopped_at: Optional[float] = None
    failed = 0
    for t in times:
        if resource_ok is not None and not resource_ok():
            stopped_at = t
            break
        try:
            frames.append((t, ocr(grab(t)) or ""))
        except Exception:
            failed += 1
    secs = sections(cues, frames)
    for s in secs:
        s["points"] = points(s)
    return {"title": title, "source": source, "duration": duration, "sections": secs, "frames_read": len(frames), "frames_failed": failed, "frames_planned": len(times),
            "stopped_at": stopped_at, "speech_s": len(cues), "frames_possible": bool(grab and ocr)}


def coverage(job: Dict[str, Any]) -> str:
    """What was read and what was not, in words."""
    n = sum(len(s["points"]) for s in job["sections"])
    said = f"read {len(job['sections'])} sections of the {job['source']}" if job["speech_s"] else "no speech to read (no captions, no transcript)"
    if not job["frames_possible"]:
        look = "I did not look at the screen (only the words were available, not the picture)"
    elif job["stopped_at"] is not None:
        look = f"I looked at {job['frames_read']} of {job['frames_planned']} planned frames and stopped at {clock(job['stopped_at'])} because the machine was struggling"
    else:
        look = f"I looked at {job['frames_read']} frames" + (f" ({job['frames_failed']} unreadable)" if job["frames_failed"] else "")
    return f"{said.capitalize()} ({clock(job['duration'])} long); {look}. {n} points picked."


def say(job: Dict[str, Any]) -> str:
    """The reply: coverage first, then the points by time, then the question. Nothing is kept until yes."""
    if not job["sections"]:
        return "I couldn't get anything from that video: no captions and nothing readable on the screen, so I kept nothing. " + coverage(job)
    lines = []
    for s in job["sections"][:6]:
        p = "; ".join(x.rstrip(".") for x in s["points"][:2]) or (s["screen"][0] if s["screen"] else "")
        if p:
            lines.append(f"{clock(s['from'])} {p[:140]}")
    more = f" (+{len(job['sections']) - 6} more sections)" if len(job["sections"]) > 6 else ""
    return f"{coverage(job)} Here is what I'd keep:\n" + "\n".join(lines) + more + "\nShall I keep it all, or only some of it?"


def keep(job: Dict[str, Any], save: Callable[[str, str, str], None]) -> int:
    """After a yes: each section is saved as its own lesson, with its time, named from the video's title. Returns how many."""
    n = 0
    for s in job["sections"]:
        body = " ".join(s["points"]) + ((" On screen: " + " | ".join(s["screen"][:3])) if s["screen"] else "")
        if body.strip():
            save(f"{job['title'] or 'video'} @{clock(s['from'])}", body[:600], "the video's " + job["source"])
            n += 1
    return n
