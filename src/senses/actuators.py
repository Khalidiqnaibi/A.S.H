"""
src/senses/actuators.py

Everything that changes the world.

Each actuator declares an `action_class` that maps onto the brain's
`ActionClass` enum, and that is what determines who gets to veto it:

    notify / speak      -> mutation     (VLA has standing, low stakes)
    clipboard / focus   -> mutation
    launch / keystroke  -> irreversible (typing cannot be un-typed)
    motor / gpio        -> physical     (VLA veto + grounding requirement)

`dry_run=True` is the default on every one of them. An always-on process with
synthetic keyboard control is exactly the kind of thing that should have to be
switched on deliberately, once you've watched the logs and seen what it *would*
have done.

The keystroke and click actuators additionally refuse to operate on a window
whose title is on the blocklist -- the same list the screenshot sensor uses.
Automating a click inside a password manager is not a thing that should be
one classifier misfire away.
"""

from __future__ import annotations

import logging
import os
import platform
import re
import shlex
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional

from .base import Actuator, Capability, State

logger = logging.getLogger("ash.senses.actuators")

try:
    import winsound
    _HAS_WINSOUND = True
except ImportError:
    winsound = None
    _HAS_WINSOUND = False


class NotifyActuator(Actuator):
    """Says something in ASH's own window -- never an operating-system popup, so it cannot hijack focus or talk over a
    meeting."""

    capability = Capability(
        name="notify", description="Show a line in the A.S.H window (no desktop popup).",
    )
    action_class = "mutation"
    reversible = True
    intents = ["notify", "notification", "remind_me", "alert_user"]

    def probe_backend(self) -> Optional[str]:
        s = platform.system()
        if s == "Windows":
            return "win"
        if s == "Darwin":
            return "osascript"
        from shutil import which
        return "notify-send" if which("notify-send") else None

    def act(self, args: Any) -> Dict[str, Any]:
        # No operating-system popup of any kind (a message box, a toast, notify-send): everything ASH says is shown in its own
        # window, which keeps a history and replays it to a window opened late. This used to raise a blocking MessageBox
        # whenever the window was closed.
        return {"ok": True, "result": "shown in the A.S.H window"}


class SpeakActuator(Actuator):
    """Text to speech via the TTS engine ASH already ships with."""

    capability = Capability(name="speak", description="Say something out loud.")
    action_class = "mutation"
    reversible = False      # you cannot un-say a thing in a quiet room
    intents = ["speak", "say", "talk"]
    # Not a tool the brain routes to. Every answer is already spoken by the
    # daemon's response sink; as a tool, chit-chat ("yo, what's up, ash?")
    # classified as `talk` and the actuator read the user's own words aloud,
    # then the real answer was spoken after it.
    routable = False

    def __init__(self, tts_engine=None, player=None, **kw):
        self.tts = tts_engine
        # player(wav_bytes, stop_event): plays one WAV, returning when it is
        # done or as soon as stop_event is set. Swappable for tests.
        self.player = player or _play_wav
        self._stop = threading.Event()
        self._gen = 0                      # which line is current; an older one stops
        self._lock = threading.Lock()
        self.speaking = False
        self.ended_at = 0.0                # when ASH last went quiet (wall clock)
        self.default_voice = None          # a voice the person chose ("use the voice bm_george"); a line with its own voice still wins
        self.voice_off = False             # the person turned the voice off: replies are still shown as text, nothing is synthesised or played (not the same as the gate's mute, which stops ASH volunteering)
        self.speed = 1.0                   # how fast it talks; the daemon follows the emotion state with it (slower when low, brisker when keen)
        super().__init__(**kw)

    def set_voice_off(self, on: bool) -> None:
        self.voice_off = bool(on)
        if on:
            self.stop()                    # whatever is being said is cut off now

    def stop(self) -> bool:
        """Cut ASH off mid-sentence. True if it was saying something."""
        with self._lock:
            was = self.speaking
            self._gen += 1
            self._stop.set()
            if was:
                self.speaking = False
                self.ended_at = time.time()
                _echo_done()
        return was

    def _speed_kw(self) -> Dict[str, float]:
        """The speed only when it is not the usual one (an engine that does not take it is not handed it)."""
        return {} if abs(float(self.speed) - 1.0) < 0.01 else {"speed": float(self.speed)}

    def act(self, args: Any) -> Dict[str, Any]:
        # A line, or {"text": ..., "voice": ...} for a character voice (games).
        voice = None
        if isinstance(args, dict):
            text, voice = str(args.get("text", "")), (args.get("voice") or None)
        else:
            text = args if isinstance(args, str) else str(args)
        voice = voice or self.default_voice
        if self.voice_off:
            return {"ok": True, "result": "voice is off: shown as text"}
        if self.tts is None or getattr(self.tts, "engine", True) is None:
            return {"ok": False, "error": "no TTS engine attached"}
        text = speakable(text)
        # A new line replaces whatever is still being said.
        with self._lock:
            self._gen += 1
            gen = self._gen
            self._stop.set()
            stop = self._stop = threading.Event()
            self.speaking = True
        _echo_said(text)                      # so the microphone knows its own voice

        # tts.py's stream_audio() only *synthesizes* -- it yields the reply
        # as one WAV and never plays it. app.py's web frontend
        # forwards those bytes to a browser over a socket, which is what
        # actually makes sound there; this actuator used to just count the
        # chunks and throw the audio away, so the daemon synthesized speech
        # and never played a single sample of it. That is the whole reason
        # ASH has been silent: not a missing engine (Kokoro loads fine), a
        # missing speaker.
        #
        # Playback runs on its own thread, for the same reason
        # NotifyActuator's MessageBoxW got moved off-thread:
        # _respond() runs synchronously on the ambient loop's own thread, and
        # a multi-second blocking play() call there would freeze sensing and
        # attention for the whole time ASH is talking.
        #
        # It plays asynchronously and waits on an event, so "stop" can cut it
        # off mid-sentence (speech.py); a blocking SND_MEMORY play could not
        # be interrupted at all.
        # Sentence by sentence (tools/tts.py): one thread makes the next chunk while this one plays the current
        # one, so the first words come out after one sentence is synthesized, not the whole reply.
        import queue as _queue
        chunks_q: "_queue.Queue" = _queue.Queue(maxsize=2)
        DONE = object()

        def _put(item) -> bool:
            """Hand a chunk to the player -- unless the line was cut off, when nobody is listening any more. A plain put()
            on a full queue blocked for ever once the player had left (every interrupted long answer leaked a thread and
            two or three synthesised sentences)."""
            while not stop.is_set():
                try:
                    chunks_q.put(item, timeout=0.25)
                    return True
                except _queue.Full:
                    continue
            return False

        def _make():
            try:
                made = 0
                if voice:
                    try:
                        for wav in self.tts.stream_audio(text, voice=voice, **self._speed_kw()):
                            if stop.is_set():
                                return
                            if not _put(wav):
                                return
                            made += 1
                    except Exception:
                        logger.warning("Voice %r failed; using the usual one", voice)
                if not made:
                    for wav in self.tts.stream_audio(text, **self._speed_kw()):
                        if stop.is_set():
                            return
                        if not _put(wav):
                            return
            except Exception:
                logger.exception("TTS synthesis failed")
            finally:
                _put(DONE)

        def _play():
            n = 0
            threading.Thread(target=_make, daemon=True, name="ash-tts-make").start()
            try:
                while True:
                    try:
                        wav_bytes = chunks_q.get(timeout=0.25)
                    except _queue.Empty:
                        if stop.is_set():
                            break
                        continue
                    if wav_bytes is DONE or stop.is_set():
                        break
                    n += 1
                    try:
                        self.player(wav_bytes, stop)
                    except Exception:
                        logger.exception("TTS playback failed for chunk %d", n)
            except Exception:
                logger.exception("TTS playback failed")
            finally:
                with self._lock:
                    if self._gen == gen:           # not replaced by a newer line
                        self.speaking = False
                        self.ended_at = time.time()
                        _echo_done()

        threading.Thread(target=_play, daemon=True).start()
        return {"ok": True, "result": f"speaking {len(text)} chars (async)"}


# What is fine on a screen and wrong out loud: where a setting lives, a file's path, an emoji, a slash between lines of a
# song, an arrow. The text the console shows keeps all of it (the person reading may be the one who has to fix it).
_CONFIG_ROOTS = ("sensors|actuators|privacy|game_mode|taste|vision|phone|email|play|ui|face|attention|runtime|llm|activity|"
                 "follow_ups|wonder|moments|care|weather|calendar|inbox|browser_tabs|now_playing")
_CONFIG_PAREN = re.compile(r"\s*\([^()]*(?:daemon\.json|\b(?:" + _CONFIG_ROOTS + r")\.[a-z_]+)[^()]*\)", re.I)
_CONFIG_KEY = re.compile(r"\b(?:" + _CONFIG_ROOTS + r")\.([a-z]+(?:_[a-z]+)*)\b")
_PATH = re.compile(r"(?:[A-Za-z]:\\|~[/\\]|/(?:home|Users|var|tmp|etc)/)[^\s\"'<>|]*[^\s\"'<>|.,;:!?]")
# Words ASH says wrong, taught aloud ("Lieth is pronounced leeth"): replaced, as whole words, just before speaking. Kept in state/pronounce.json.
LEXICON: Dict[str, str] = {}


def load_lexicon(path: str) -> None:
    try:
        import json
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f) or {}
        LEXICON.clear()
        LEXICON.update({str(k).lower(): str(v) for k, v in d.items() if k and v})
    except Exception:
        pass


def _say_as(text: str) -> str:
    if not LEXICON:
        return text
    rx = re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted(LEXICON, key=len, reverse=True)) + r")\b", re.I)
    return rx.sub(lambda m: LEXICON.get(m.group(1).lower(), m.group(1)), text)


_PICTOGRAPH = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200D\u266A\u266B]")


def speakable(text: str) -> str:
    """One line to speak: list markers and line breaks become pauses. The
    phonemizer counts lines in and out, and warned ("words count mismatch")
    on every answer with a numbered list -- and read "1." as "one dot"."""
    t = _CONFIG_PAREN.sub("", text or "")                    # "(email.allow_send in daemon.json)" -- not for the ear
    t = _PATH.sub("your files", t)                           # "saved to C:\\Users\\...\\x.json"
    t = _CONFIG_KEY.sub(lambda m: m.group(1).replace("_", " "), t)        # sensors.browser_tabs -> browser tabs
    t = re.sub(r"\bpython ashctl\.py\s+([a-z ]+?)(?=[\"\u201d'.,;)]|$)", r"the \1 command", t)
    t = re.sub(r"\bdaemon\.json\b", "the settings file", t)
    t = _PICTOGRAPH.sub("", t)                               # emoji, music notes: read aloud or silently dropped
    t = re.sub(r"\s*(?:\u2192|->|=>)\s*", ", then ", t)          # "a -> b -> c"
    t = re.sub(r"\s+/\s+", ", ", t)                         # a song's lines, a screen's: "line one / line two"
    t = re.sub(r"\n\s*(?:\d{1,2}[.)]|[-*\u2022])\s+", ". ", "\n" + t).lstrip(". ")
    t = re.sub(r"\*\*|__|`", "", t)                       # markdown emphasis and code ticks
    # "Okay -- dropped it.": a dash is a pause. The phonemizer split "--" into a word of its own and warned "words count mismatch" on nearly
    # every line ASH said (227 times on 26 Nov); a comma is the same pause, spoken the same.
    t = re.sub(r"\s*(?:--|\u2014|\s\u2013\s)\s*", ", ", t)
    t = re.sub(r",\s*([,.!?])", r"\1", t)
    t = re.sub(r"\s*\n+\s*", " ", t)
    t = re.sub(r"([.!?:;])\s*\.\s", r"\1 ", t)               # "intro:. first" -> "intro: first"
    return _say_as(re.sub(r"\s{2,}", " ", t).strip())


def _echo_said(text: str):
    try:
        from .echo import guard
        guard.said(text)
    except Exception:
        logger.debug("echo guard: said failed", exc_info=True)


def _echo_done():
    try:
        from .echo import guard
        guard.done()
    except Exception:
        logger.debug("echo guard: done failed", exc_info=True)


def _wav_seconds(wav: bytes) -> float:
    """How long a WAV plays, from its header; a guess if it cannot be read."""
    import io
    import wave
    try:
        with wave.open(io.BytesIO(wav)) as w:
            return w.getnframes() / float(w.getframerate() or 1)
    except Exception:
        return max(1.0, len(wav) / 48000.0)


def _play_wav(wav: bytes, stop: threading.Event):
    """Play one WAV, returning when it ends or as soon as `stop` is set."""
    if not _HAS_WINSOUND:
        logger.warning("No audio playback backend on this platform -- TTS synthesized but not played")
        return
    import tempfile
    secs = _wav_seconds(wav)
    fd, path = tempfile.mkstemp(prefix="ash-say-", suffix=".wav")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(wav)
        # SND_MEMORY cannot be asynchronous, and a synchronous play cannot
        # be stopped: play the file asynchronously and wait on the event.
        winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
        if stop.wait(secs + 0.15):
            winsound.PlaySound(None, 0)
    finally:
        threading.Timer(2.0, _unlink_quietly, (path,)).start()   # the sound may still hold it a moment


def _unlink_quietly(path: str):
    try:
        os.unlink(path)
    except OSError:
        pass


class LaunchActuator(Actuator):
    """Start an application or open a file/URL.

    Allowlisted. An open-ended "run whatever string the classifier produced"
    is a remote code execution primitive with extra steps, so the allowlist is
    not optional and is empty by default.
    """

    capability = Capability(name="launch", description="Open an allowlisted app, file, or URL.")
    action_class = "irreversible"
    reversible = False
    intents = ["launch_app", "open_app", "open_url"]

    def __init__(self, allowlist: Optional[List[str]] = None, allow_urls: bool = True, **kw):
        self.allowlist = [a.lower() for a in (allowlist or [])]
        self.allow_urls = allow_urls
        super().__init__(**kw)

    def act(self, args: Any) -> Dict[str, Any]:
        target = (args if isinstance(args, str) else str((args or {}).get("target", ""))).strip()
        if not target:
            return {"ok": False, "error": "no target"}

        is_url = target.startswith(("http://", "https://"))
        if is_url and not self.allow_urls:
            return {"ok": False, "error": "URL launching disabled"}
        if not is_url and not any(a in target.lower() for a in self.allowlist):
            return {"ok": False,
                    "error": f"'{target}' is not on the launch allowlist ({len(self.allowlist)} entries)"}

        s = platform.system()
        try:
            if s == "Windows":
                os.startfile(target)  # type: ignore[attr-defined]
            elif s == "Darwin":
                subprocess.Popen(["open", target])
            else:
                subprocess.Popen(["xdg-open", target])
            return {"ok": True, "result": f"launched {target}"}
        except Exception as e:
            return {"ok": False, "error": str(e)}


class InputActuator(Actuator):
    """Synthetic keyboard and mouse.

    The most dangerous thing in this file. Three guards:
      * dry_run default
      * window-title blocklist checked immediately before every action
      * a rate limit, because a stuck loop typing into a terminal is a very
        bad afternoon
    """

    capability = Capability(
        name="input", description="Type text, press keys, click.",
        requires=["pyautogui"],
    )
    action_class = "irreversible"
    reversible = False
    intents = ["type_text", "press_key", "click_mouse"]

    def __init__(self, window_sensor=None, max_per_minute: int = 30, **kw):
        self.window_sensor = window_sensor
        self.max_per_minute = max_per_minute
        self._recent: List[float] = []
        super().__init__(**kw)

    def _rate_ok(self) -> bool:
        now = time.time()
        self._recent = [t for t in self._recent if now - t < 60]
        if len(self._recent) >= self.max_per_minute:
            return False
        self._recent.append(now)
        return True

    def act(self, args: Any) -> Dict[str, Any]:
        import pyautogui

        if not self._rate_ok():
            return {"ok": False, "error": f"rate limit: >{self.max_per_minute} inputs/min"}

        if self.window_sensor is not None:
            title, _ = self.window_sensor.current()
            if self.window_sensor.is_blocked(title):
                return {"ok": False, "error": "target window is on the privacy blocklist"}

        spec = args if isinstance(args, dict) else {"type": str(args)}
        pyautogui.FAILSAFE = True

        if "type" in spec:
            pyautogui.typewrite(str(spec["type"])[:2000], interval=0.01)
            return {"ok": True, "result": f"typed {len(str(spec['type']))} chars"}
        if "key" in spec:
            keys = spec["key"] if isinstance(spec["key"], list) else [spec["key"]]
            pyautogui.hotkey(*keys)
            return {"ok": True, "result": f"pressed {'+'.join(keys)}"}
        if "click" in spec:
            x, y = spec["click"]
            pyautogui.click(x, y)
            return {"ok": True, "result": f"clicked ({x}, {y})"}
        return {"ok": False, "error": "expected one of: type, key, click"}


class ClipboardActuator(Actuator):
    """Read/write the clipboard. Reversible enough to be low-stakes, but it
    is still a mutation the user can observe, so it goes to the board."""

    capability = Capability(name="clipboard", description="Read or set the clipboard.")
    action_class = "mutation"
    reversible = True
    intents = ["clipboard", "copy_text", "paste_text"]

    def act(self, args: Any) -> Dict[str, Any]:
        try:
            import pyperclip
        except Exception:
            return {"ok": False, "error": "pyperclip not installed"}
        if args in (None, "", "read"):
            return {"ok": True, "result": pyperclip.paste()[:4000]}
        pyperclip.copy(str(args))
        return {"ok": True, "result": f"copied {len(str(args))} chars"}


class MotorActuator(Actuator):
    """Serial/GPIO motor control.

    `action_class = "physical"` is what puts this under the VLA's grounding
    requirement: without a fresh vision percept, the VLA vetoes and the motor
    does not move. That rule lives in the brain, not here, which is the point
    -- a new actuator inherits the safety model by declaring its class.

    Commands are sent as newline-terminated strings, which matches the
    firmware convention `SerialSensor` reads.
    """

    capability = Capability(name="motor", description="Drive a motor over serial.",
                            requires=["serial"])
    action_class = "physical"
    reversible = False
    intents = ["move_motor", "actuate", "drive_motor"]

    def __init__(self, port: str = "/dev/ttyUSB0", baud: int = 115200,
                 limits: Optional[Dict[str, Any]] = None, **kw):
        self.port, self.baud = port, baud
        self.limits = limits or {}
        self._ser = None
        super().__init__(**kw)

    def _open(self):
        import serial
        if self._ser is None or not self._ser.is_open:
            self._ser = serial.Serial(self.port, self.baud, timeout=1.0)
            time.sleep(1.8)   # most boards reset on port open
        return self._ser

    def act(self, args: Any) -> Dict[str, Any]:
        spec = args if isinstance(args, dict) else {"cmd": str(args)}

        # Clamp before sending. Firmware should validate too, but a bounds
        # check on this side means a hallucinated angle never reaches a servo.
        for k, (lo, hi) in self.limits.items():
            if k in spec:
                spec[k] = max(lo, min(hi, float(spec[k])))

        cmd = spec.get("cmd") or " ".join(f"{k}={v}" for k, v in spec.items())
        ser = self._open()
        ser.write((cmd + "\n").encode())
        ser.flush()
        reply = ser.readline().decode("utf-8", errors="replace").strip()
        return {"ok": True, "result": f"sent {cmd!r}", "reply": reply}

    def close(self):
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass


class ShellActuator(Actuator):
    """Run an allowlisted shell command.

    Present because "PC actions" realistically means this eventually, and it
    is far better to have one audited, allowlisted, non-shell-interpolating
    implementation than five ad-hoc `os.system` calls scattered around. The
    allowlist matches the *first token only* and there is no shell=True.
    """

    capability = Capability(name="shell", description="Run an allowlisted command.")
    action_class = "irreversible"
    reversible = False
    intents = ["run_command", "shell_command"]

    def __init__(self, allowlist: Optional[List[str]] = None, timeout: float = 20.0, **kw):
        self.allowlist = set(a.lower() for a in (allowlist or []))
        self.timeout = timeout
        super().__init__(**kw)

    def act(self, args: Any) -> Dict[str, Any]:
        cmd = args if isinstance(args, str) else str((args or {}).get("cmd", ""))
        parts = shlex.split(cmd)
        if not parts:
            return {"ok": False, "error": "empty command"}
        if parts[0].lower() not in self.allowlist:
            return {"ok": False,
                    "error": f"'{parts[0]}' not in shell allowlist {sorted(self.allowlist)}"}
        try:
            out = subprocess.run(parts, capture_output=True, text=True, timeout=self.timeout)
            return {"ok": out.returncode == 0, "result": out.stdout[-4000:],
                    "stderr": out.stderr[-1000:], "code": out.returncode}
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": f"timed out after {self.timeout}s"}
