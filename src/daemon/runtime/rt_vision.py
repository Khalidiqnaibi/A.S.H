"""AmbientRuntime: vision (moved from ambient.py)."""

from __future__ import annotations

import logging
from src.senses.base import Modality
from src.senses.base import SensorEvent
from ..devices import browsing as browsing_mod
from ..agenda import net as net_mod
import os
import re
import tempfile
import threading
import time
import types
from ..vision import watching as watching_mod

logger = logging.getLogger("ash.daemon.ambient")


class VisionMixin:
    # ---- presence.py: reopen after a crash, "I was updated", a self test, banter -----------------------------------------------------------------------
    def _presence(self):
        P = getattr(self, "_presence_state", None)
        if P is None:
            from ..companion import presence as pr
            base = getattr(self.cfg, "life_dir", None)
            P = self._presence_state = types.SimpleNamespace(apps=pr.OpenApps(os.path.join(base, "openapps.json") if base else None, clock=lambda: self.clock()),
                                                             banter=pr.Banter(clock=time.time), started=False, pending=None)
        return P

    def _presence_request(self, ev, now: float) -> bool:
        if self._voice_request(ev, now):
            return True
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        text = str(getattr(ev, "text", "") or "").strip()
        if not text or len(text) > 100 or not self._meant_for_ash(ev):
            return False
        from ..companion import presence as pr
        from ..nlu import yesno
        P = self._presence()

        def say(line: str, outcome: str = "desktop") -> bool:
            self._wonder_say(ev, type("R", (), {"say": line, "outcome": outcome})())
            return True
        if P.pending is not None and now - P.pending["at"] <= 300.0 and (yesno.is_yes(text) or yesno.is_no(text)):
            pend, P.pending = P.pending, None
            if yesno.is_no(text):
                return say("Okay, I'll leave them.")
            opened = []
            for a in pend["apps"][-5:]:
                try:
                    if self.desktop is not None and self.desktop.ex.open(a):
                        opened.append(a)
                except Exception:
                    pass
            return say(("Reopening " + ", ".join(opened) + ".") if opened else "I couldn't reopen them from here.")
        if pr.asks_smoke(text):
            rows = pr.smoke(getattr(self, "_smoke_checks", None) or pr.default_checks(self))
            return say(pr.smoke_say(rows), "answer")
        got = P.banter.hear(text)
        if got:
            return say(got, "moment")
        return False

    def _read_video_words(self):
        """(title, words, source) of the video in front -- captions when YouTube gives them, else title and description (youtube.py) -- online only, through net.py; ('', '', '') when not."""
        from ..learn import youtube
        url = self._front_url()
        if not url or not youtube.is_video(url) or not net_mod.online():
            return "", "", ""

        def fetch(u, why):
            r = net_mod.fetch(u, why, 10.0, headers={"Accept-Language": "en"}, limit=3_000_000)
            if not r.ok:
                raise OSError(r.status)
            return r.text
        got = youtube.learnable(url, fetch)
        title = re.sub(r"\s*[-|]\s*(?:YouTube|Opera|Chrome|Edge|Brave|Firefox).*$", "", (got.get("title") or self._front_title() or "").strip())[:80]
        return title, got.get("text", ""), got.get("source", "")

    def _screen_texts(self, n: int = 40):
        """The text of what is on screen, item by item, from the control layer's reader ([] when it has none)."""
        try:
            return [t for t, _x, _y in self.control.ex.screen_items(n)]
        except Exception:
            return []

    def _scene_event(self, kind: str, now: float) -> str:
        """Something happened (a lecture began): the scene the person tied to it (cfg.scene_triggers) is switched on, and what really happened is said; '' when no scene is tied to it, scenes are off, or one is already on."""
        name = (getattr(self.cfg, "scene_triggers", None) or {}).get(kind)
        sc = self.scenes
        if not name or sc is None or sc.current is not None:
            return ""
        scene = sc.find(name)
        if scene is None:
            return ""
        done = []
        if scene.quiet_min > 0:
            self.gate.mute(True)
            self._quiet_until = now + scene.quiet_min * 60.0
            self._quiet_epoch = self.gate.mute_epoch
            done.append(f"quiet for {int(scene.quiet_min)} minutes")
        if scene.face:
            self._scene_face(scene.face)
        opened = []
        if scene.apps and self.desktop is not None:
            for a in scene.apps:
                try:
                    if self.desktop._open_one(a):
                        opened.append(a)
                except Exception:
                    pass
        if opened:
            done.append("opened " + ", ".join(opened))
        sc.current = scene.name
        self._scene_started_by = kind
        return f" {scene.name.capitalize()} mode is on too" + (" -- " + " and ".join(done) if done else "") + ". Say “end {0} mode” to stop it.".format(scene.name)

    def _scene_event_end(self, kind: str) -> str:
        """The scene a trigger began ends with it ('' when it was not this one that started it)."""
        sc = self.scenes
        if sc is None or sc.current is None or getattr(self, "_scene_started_by", None) != kind:
            return ""
        name = sc.current
        sc.current = None
        self._scene_started_by = None
        self._quiet_until = None
        self.gate.mute(False)
        return f" {name.capitalize()} mode is off again."

    def _scene_request(self, ev, now: float) -> bool:
        """"Work mode" / "wind down" / "end work mode": quiet, a face and apps in
        one phrase. Only said to ASH; the reply names what really happened."""
        sc = self.scenes
        if sc is None or not self._user_source(ev) or not self._meant_for_ash(ev):
            return False
        from src.senses.mic import MicrophoneSensor
        got = sc.parse(MicrophoneSensor.strip_address(str(getattr(ev, "text", "") or "")))
        if got is None:
            return False
        kind, scene = got
        if kind == "list":
            return self._control_say(ev, sc.listing())
        if kind == "end":
            if sc.current is None and getattr(self, "_quiet_until", None) is None:
                return self._control_say(ev, "No scene is on.")
            sc.current = None
            self._quiet_until = None
            self.gate.mute(False)
            self._scene_face("happy")
            return self._control_say(ev, "Okay, I'm back.")
        done = []
        if scene.quiet_min > 0:
            self.gate.mute(True)
            self._quiet_until = now + scene.quiet_min * 60.0
            self._quiet_epoch = self.gate.mute_epoch
            done.append(f"quiet for {int(scene.quiet_min)} minutes")
        if scene.face:
            self._scene_face(scene.face)
        opened, failed = [], []
        if scene.apps and self.desktop is not None:
            for a in scene.apps:
                try:
                    (opened if self.desktop._open_one(a) else failed).append(a)
                except Exception:
                    failed.append(a)
        if opened:
            done.append("opened " + ", ".join(opened))
        sc.current = scene.name
        parts = [scene.say.strip()] if scene.say.strip() else [f"{scene.name.capitalize()} on."]
        if done:
            parts.append("I " + (done[0] if done[0].startswith("opened") else "went " + done[0]) + (
                " and " + " and ".join(done[1:]) if len(done) > 1 else "") + ".")
        if failed:
            parts.append("I couldn't open " + ", ".join(failed) + ".")
        return self._control_say(ev, " ".join(parts))

    def _scene_face(self, name: str):
        try:
            player = getattr(getattr(self, "face", None), "player", None)
            if player is not None:
                player.play(name, force=True)
        except Exception:
            logger.debug("Scene face failed", exc_info=True)

    def _transcribe_video(self, url: str) -> str:
        """The video's words from its sound: downloaded by yt-dlp to a temporary folder, transcribed by faster-whisper, folder deleted. '' when either is not
        installed, when privacy is on, or when it fails. Injectable (self._video_transcriber) so tests download nothing."""
        fn = getattr(self, "_video_transcriber", None)
        if fn is not None:
            return fn(url) or ""
        from ..learn import videofetch
        have = videofetch.available()
        if not (have.get("download") and have.get("transcribe")) or self.privacy.paused:
            return ""
        import shutil
        import tempfile
        d = tempfile.mkdtemp(prefix="ash-video-")
        try:
            path = videofetch.download(url, d, want="audio")
            if not path:
                return ""
            return " ".join(t for _, t in videofetch.transcribe(path))[:20000]
        except Exception:
            logger.exception("Transcribing a video failed")
            return ""
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def _front_url(self) -> str:
        """The address of the tab in front, when the browser-tabs sensor has one ('' otherwise)."""
        try:
            bt = self.periphery.sensors.get("browser_tabs") if getattr(self, "periphery", None) is not None else None
            url = str(getattr(bt, "front_url", "") or "")
        except Exception:
            url = ""
        return url or self._address_bar_url()

    def _address_bar_url(self) -> str:
        """The address read off the browser's own address bar (control.address_bar) when the tabs extension gave none -- only for a video or streaming page, only when asked, never in a
        blocked window or with privacy on, and remembered for the same title for a minute."""
        title = self._front_title()
        c = getattr(self, "control", None)
        cb = getattr(self, "clipboard", None)
        if c is None or cb is None or not title or not watching_mod.is_watchable(title) or self.privacy.paused or c.dictation.on:
            return ""
        try:
            aw = self.periphery.sensors.get("active_window")
            if aw is not None and hasattr(aw, "is_blocked") and aw.is_blocked(title):
                return ""
        except Exception:
            pass
        memo = getattr(self, "_bar_memo", None)
        if memo and memo[0] == title and time.time() - memo[2] < 60.0:
            return memo[1]
        try:
            url = c.ex.address_bar(cb.read, cb.write) if hasattr(c.ex, "address_bar") else ""
        except Exception:
            logger.exception("Reading the address bar failed")
            url = ""
        self._bar_memo = (title, url, time.time())
        return url

    def _watching_request(self, ev, now: float) -> bool:
        """"What am I watching?", "who made this?", "save this video", "summarize this video" (watching.py): the pronouns for the page in front."""
        if not self._user_source(ev) or self._is_guest(ev) or not self._meant_for_ash(ev):
            return False
        text = str(getattr(ev, "text", "") or "")
        kind = watching_mod.parse(text)
        if kind is None:
            return False
        title, url = self._front_title(), self._front_url()

        def say(line: str) -> bool:
            self._wonder_say(ev, type("R", (), {"say": line, "outcome": "desktop"})())
            self._last_why = {"kind": "asked", "query": text[:80]}
            return True
        if not watching_mod.is_watchable(title, url):
            return False                                        # "save this" / "who made this" about something that is not a video page: left to the rules that own them
        if kind == "what":
            return say(watching_mod.what_say(title, url))
        if kind == "save":
            if self.notes is None:
                return False
            shown = watching_mod.clean_title(title)
            self.notes.keep_note(f"Video: {shown}" + (f" -- {url}" if url else ""))
            return say(f"Saved “{shown}” to your notes.")
        if kind == "who":
            from urllib.parse import quote
            if not url or not net_mod.online():
                return say(watching_mod.who_say(None, title))
            api = "https://www.youtube.com/oembed?format=json&url=" + quote(url, safe="")
            ack = self.jobs.start("finding who made this", lambda: net_mod.get_json(api, "who made the video in front", 6.0),
                                  lambda r: watching_mod.who_say(r if isinstance(r, dict) else None, title), ack="Checking...")
            return say(ack) if ack else True
        if kind == "gist":
            from src.senses.base import Modality, SensorEvent
            sub = SensorEvent(source=getattr(ev, "source", "console"), modality=Modality.TEXT, text="read the video, summarize it, tell me",
                              addressed=True, salience=0.9, urgency=0.6)
            return bool(self._pipeline_request(sub, now))
        return False

    def _front_title(self) -> str:
        """The title of the window in front ('' when the window sensor is off or has nothing)."""
        try:
            aw = getattr(self.periphery, "sensors", {}).get("active_window")
            if aw is not None and hasattr(aw, "current"):
                return str(aw.current()[0] or "")
        except Exception:
            logger.debug("no window title", exc_info=True)
        return ""

    def _make_looker(self):
        """The second look after a key press or a click (actlook.py): the front window's title, the screen reader's lines, the privacy blocklist and the pause, read live."""
        from ..devices.actlook import Looker

        def _lines():
            ex = self.control.ex
            read = getattr(ex, "_seen_lines", None) or getattr(ex, "_ocr_lines", None)   # checking an action needs the picture: the model holds no typed text
            if read is not None:
                return [t for t, _x, _y in read()]
            return [t for t, _x, _y in ex.screen_items(60)] if hasattr(ex, "screen_items") else []

        def _blocked(title):
            aw = getattr(self.periphery, "sensors", {}).get("active_window")
            return bool(aw is not None and title and aw.is_blocked(title))
        def _shape():
            if getattr(self, "_test_no_wait", False):
                return None                        # tests never read the real desktop
            try:
                import ctypes
                from ctypes import wintypes
                u32 = ctypes.windll.user32
                u32.GetForegroundWindow.restype = ctypes.c_void_p
                hwnd = u32.GetForegroundWindow()
                r = wintypes.RECT()
                if not hwnd or not u32.GetWindowRect(ctypes.c_void_p(hwnd), ctypes.byref(r)):
                    return None
                return (hwnd, r.left, r.top, r.right, r.bottom)
            except (AttributeError, OSError):      # not Windows
                return None
        return Looker(self._front_title, _lines, _blocked, lambda: bool(self.privacy.paused), lambda s: time.sleep(s) if s > 0 and not getattr(self, "_test_no_wait", False) else None,
                      shape=_shape)

    def _verify_playing(self, say: str, wait_s: float = 1.5) -> str:
        """After the play key: is something playing now? The key only asks; 3 Dec 11:20 'play a song' got 'Playing.' with nothing playing, and 'no u didnt' was right.
        With the now-playing sensor there, it is asked for a little while; something on -> 'Playing <it>.'; nothing -> said plainly. No sensor: the key press is said, not a claim."""
        np = getattr(self.periphery, "sensors", {}).get("now_playing") if getattr(self, "periphery", None) is not None else None
        if np is None or not hasattr(np, "playing_now"):
            return "Pressed play."
        deadline = time.time() + wait_s
        while True:
            try:
                now_on = np.playing_now()
            except Exception:
                now_on = []
            if now_on:
                it = now_on[0]
                name = str(getattr(it, "item", "") if not callable(getattr(it, "item", None)) else it.item())
                return f"Playing {name}." if name else "Playing."
            if time.time() >= deadline:
                from ..devices.control import _VIDEO_TITLE               # the one list of video sites and players: Stremio was missing from the copy here (29 Dec)
                front = str(self._front_title() or "")
                if _VIDEO_TITLE.search(front) or re.search(r"\bvideo\b", front, re.I):
                    return "I pressed play in the window in front; I can't tell from here whether the video is running."      # a video is open: not "open Spotify" (8 Dec 14:44)
                return "I pressed play, but nothing seems to be playing -- is a music app open? Say \u201copen Spotify\u201d, or \u201cplay <a song> on YouTube\u201d."
            time.sleep(0.25)

    _HUD = re.compile(r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:please|can\s+you|could\s+you)[,\s]+)*"
                      r"(?:show|open|bring\s+up|pop\s+up|put\s+up)\s+(?:me\s+)?(?:the\s+|your\s+|a\s+)?"
                      r"(?:hud|heads[-\s]?up(?:\s+(?:display|panel|widget))?|widget|status\s+panel)\s*(?:please)?\s*[.!]?\s*$", re.I)

    def _booth_grab(self):
        """One frame for the photo booth: the camera ASH already uses, or opened for a moment -- never in privacy mode."""
        lk = getattr(self, "looking", None)
        if lk is not None:
            return lk.eye.look()[0]
        from src.vision.eye import Eye
        eye = Eye(sensor=lambda: getattr(self.periphery, "sensors", {}).get("camera"), paused=lambda: self.privacy.paused)
        return eye.look()[0]

    def _booth_request(self, ev, now: float) -> bool:
        """"Take a silly photo": "three, two, one, cheese!", then one frame, a filter, saved. Not in privacy mode, not
        for a guest, only for a line said to ASH."""
        b = self.booth
        if b is None or not self._user_source(ev) or not self._meant_for_ash(ev):
            return False
        from ..vision.photobooth import filter_of
        f = filter_of(str(getattr(ev, "text", "") or ""))
        if f is None:
            return False
        if bool((getattr(ev, "meta", None) or {}).get("guest")):
            say = "Sorry, I only take photos for the person I live with."
        elif self.privacy.paused:
            say = "I'm paused for privacy, so no photos right now."
        else:
            name = b.pick(f)
            say = b.countdown(name)

            def shoot():
                time.sleep(max(0.0, self.cfg.photobooth_delay_s))
                if self.privacy.paused:
                    return                                    # privacy went on during the countdown: no picture
                line = b.take(name)
                try:
                    self.response_sink(line, {"addressed": False, "source": "photobooth", "attention": None,
                                              "pathway": "wonder", "outcome": "photobooth"})
                except Exception:
                    logger.exception("Photo booth line failed")
            if self.cfg.photobooth_delay_s <= 0:
                self._wonder_say(ev, type("R", (), {"say": say, "outcome": "moment"})())
                shoot()
                return True
            threading.Thread(target=shoot, daemon=True, name="ash-photobooth").start()
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "moment"})())
        return True

    def _guard_request(self, ev, now: float) -> bool:
        """"Guard mode on" / "I'm back": the camera watches while you're away (guard.py)."""
        g = self.guard
        if g is None or not self._user_source(ev) or not self._meant_for_ash(ev)                 or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        kind = g.parse(str(getattr(ev, "text", "") or ""))
        if kind is None or (kind == "off" and not g.active):
            return False                        # "I'm back" with no guard on is just conversation
        cam = getattr(self.periphery, "sensors", {}).get("camera")
        if kind == "on":
            if self.privacy.paused:
                say = "I can't watch while privacy mode is on."
            elif cam is None:
                say = "There's no camera for me to watch with."
            else:
                on = getattr(getattr(cam, "state", None), "value", "") == "active"
                g.camera_was_on = on
                if not on:
                    try:
                        cam.enable()
                    except Exception:
                        logger.exception("Guard: turning the camera on failed")
                say = g.start(now)
        else:
            say = self._guard_end(now, welcome=False)
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        return True

    def _guard_end(self, now: float, welcome: bool) -> str:
        g = self.guard
        say = g.stop(now, welcome=welcome)
        cam = getattr(self.periphery, "sensors", {}).get("camera")
        if cam is not None and g.camera_was_on is False:
            try:
                cam.disable()                    # back to how it was
            except Exception:
                logger.exception("Guard: turning the camera back off failed")
        g.camera_was_on = None
        return say

    def _guard_step(self, now: float):
        """While guarding: one look at the camera sensor's latest frame every couple of seconds (never a new capture,
        never kept). The user's own face coming back ends it with a summary."""
        g = self.guard
        if g is None or not g.active or self.privacy.paused:
            return
        cam = getattr(self.periphery, "sensors", {}).get("camera")
        frame = None
        if cam is not None and getattr(getattr(cam, "state", None), "value", "") == "active":
            ts = float(getattr(cam, "last_frame_ts", 0.0) or 0.0)
            if time.time() - ts <= 10.0:
                frame = getattr(cam, "last_frame", None)
        stranger = user_here = False
        lk = self.looking
        if lk is not None and lk.cfg.presence:
            stranger = lk.presence.stranger(now)
            user = str(getattr(self.brain, "user", "") or "").lower()
            user_here = bool(user) and user in [h.lower() for h in lk.presence.here(now)]
        try:
            got = g.look(frame, now, stranger=stranger, user_here=user_here)
        except Exception:
            logger.exception("Guard look failed")
            return
        if got == "welcome":
            line = self._guard_end(now, welcome=True)
            try:
                self.response_sink(line, {"addressed": False, "source": "guard", "attention": None,
                                          "pathway": "wonder", "outcome": "guard"})
            except Exception:
                logger.exception("Guard welcome failed")

    def _presence_step(self, now: float):
        """Every few seconds, who is in view: read from the camera sensor's own latest frame (never a new capture, never
        kept). Only while the camera is on, not paused for privacy, and vision.presence is switched on."""
        lk = self.looking
        self._presence_collect()
        if lk is None or not lk.cfg.presence or self.privacy.paused:
            return
        if now - getattr(self, "_presence_at", 0.0) < lk.cfg.presence_interval_s:
            return
        self._presence_at = now
        cam = getattr(self.periphery, "sensors", {}).get("camera")
        if cam is None or getattr(getattr(cam, "state", None), "value", "") != "active":
            return
        frame, ts = getattr(cam, "last_frame", None), float(getattr(cam, "last_frame_ts", 0.0) or 0.0)
        if frame is None or time.time() - ts > 10.0:
            return
        if lk.cfg.presence_background:
            # The detector can take a good part of a second on a CPU: never on the loop. One reading at a time; the
            # frame is copied (the camera thread keeps writing); its answer is picked up on a later step.
            if self._presence_job is not None:
                if time.time() - self._presence_job_at > lk.cfg.presence_timeout_s:
                    # Stuck. Never wait on it: let go of that thread, count it, and start afresh on a new one.
                    logger.error("Presence reading took over %.0f s; abandoning it", lk.cfg.presence_timeout_s)
                    self.presence_stuck += 1
                    self._presence_job = None
                    old, self._presence_exec = self._presence_exec, None
                    if old is not None:
                        old.shutdown(wait=False, cancel_futures=True)
                else:
                    return
            try:
                snap = frame.copy()
            except Exception:
                return
            self._presence_job = self._presence_pool().submit(lk.watch, snap, now)
            self._presence_job_at = time.time()
            return
        try:
            events = lk.watch(frame, now)
        except Exception:
            logger.exception("Presence reading failed")
            return
        self._presence_events(lk, events)

    def _presence_pool(self):
        if self._presence_exec is None:
            from concurrent.futures import ThreadPoolExecutor
            self._presence_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ash-presence")
        return self._presence_exec

    def _presence_collect(self):
        """Pick up a finished background reading, if there is one, and act on what it found."""
        job = self._presence_job
        if job is None or not job.done():
            return
        self._presence_job = None
        try:
            events = job.result()
        except Exception:
            logger.exception("Presence reading failed")
            return
        if not self.privacy.paused:
            self._presence_events(self.looking, events)

    def _presence_events(self, lk, events):
        for kind, who in events:
            self.stats["presence_" + kind] = self.stats.get("presence_" + kind, 0) + 1
            line = lk.announcement(kind, who, str(getattr(self.brain, "user", "") or ""))
            if line and not (self.gate.muted or self.privacy.paused) and getattr(self, "_quiet_until", None) is None:
                try:
                    self.response_sink(line, {"addressed": False, "source": "presence", "attention": None,
                                              "pathway": "wonder", "outcome": "presence"})
                except Exception:
                    logger.exception("Presence announcement failed")

    # A question about the SCREEN ("what do you see on my screen", "what's on my screen", "what about now" right after one) is the screen's,
    # never the camera's: 4 Dec 19:05-19:14 answered "I see a person" / "I don't see anyone in front of the camera" to each of them.
    _SCREEN_Q = re.compile(
        r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:can|could|would)\s+you\s+)?(?:please\s+)?(?:what\s+(?:do|can|could)\s+you\s+see\s+(?:on|in)\s+(?:my|the|this)\s+(?:screen|display|monitor)"
        r"|what(?:'s|\s+is)\s+(?:on|in)\s+(?:my|the|this)\s+(?:screen|display|monitor)|(?:look|have\s+a\s+look|take\s+a\s+look)\s+(?:at|on)\s+(?:my|the|this)\s+(?:screen|display|monitor))"
        r"(?:[,\s]+ash)?(?:\s+(?:now|right\s+now|please))*\s*[?.!]*\s*$", re.I)

    _SCREEN_AGAIN = re.compile(r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:what\s+about\s+now|and\s+now|how\s+about\s+now|now\??|look\s+again)\s*[?.!]*\s*$", re.I)

    def _screen_question(self, ev, now: float) -> bool:
        """Plan for a screen question: take the screenshot (asking is the consent), read it, answer -- or say exactly which step could not be done.
        It never falls back to the camera."""
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        text = str(getattr(ev, "text", "") or "")
        again = bool(self._SCREEN_AGAIN.match(text)) and getattr(self, "_last_sense", "") == "screen" and self.clock() - getattr(self, "_last_sense_t", 0.0) < 300
        if not (again or (len(text) <= 90 and self._SCREEN_Q.match(text))):
            return False
        return self._look_at_screen(ev, text)

    _ABOUT_SCREEN = re.compile(r"\b(?:(?:on|at|in)\s+(?:my|the|this)\s+screen|in\s+front\s+of\s+me|(?:this|the|my)\s+(?:diagram|code|page|document|essay|slide|sheet|spreadsheet|file|window|error)\s+(?:here|in\s+front|on\s+(?:my|the)\s+screen|i'?m\s+(?:on|in|looking\s+at|working\s+on))|look\s+at\s+(?:my|the|this)\s+screen|(?:my|the)\s+current\s+(?:screen|window|page|tab)|on\s+this\s+(?:diagram|page|code|document|slide|sheet)|what\s+i'?m\s+(?:looking\s+at|working\s+on)\s+(?:now|right\s+now))\b", re.I)

    def _screen_context(self, ev) -> None:
        """'What do you think of the diagram in front of me?' / 'Look at my screen and tell me what you think of my code': a writing request about what is on the screen.
        The model may write the answer, but only after ASH has read the screen and handed it what is there (4 Dec 19:14, 19:37, 19:53: it answered without
        seeing anything). Not a rule: the line goes on; this only gathers the facts first."""
        try:
            self.brain.screen_note = ""
        except Exception:
            return
        if not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return
        text = str(getattr(ev, "text", "") or "")
        if len(text) > 240 or not self._ABOUT_SCREEN.search(text):
            return
        sc = self.periphery.sensors.get("screenshot") if getattr(self, "periphery", None) is not None else None
        if sc is None or not hasattr(sc, "look_now"):
            self.brain.screen_note = "[You cannot see the person's screen: there is no screen reader here. Say so plainly; do not describe it.]"
            return
        try:
            v = sc.look_now()
        except Exception:
            logger.exception("Reading the screen for the model failed")
            v = {"ok": False}
        who = (v.get("subject") or v.get("title") or "").strip()
        body = " ".join(str(v.get("text") or "").split())[:900]
        if not v.get("ok", True) or v.get("withheld") or not body:
            why = "it is a private or blocked window" if v.get("withheld") else "no text could be read from it" if v.get("ok", True) else "the screen could not be read"
            self.brain.screen_note = f"[You tried to read the person's screen{(' (' + who + ')') if who else ''} and {why}. Say exactly that; do not describe what is not known.]"
            return
        self.brain.screen_note = f"[What is on the person's screen now, read just now{(' -- ' + who) if who else ''}: \u201c{body}\u201d. Answer from this and say it is what you read.]"
        self._last_sense, self._last_sense_t = "screen", self.clock()

    def _look_at_screen(self, ev, text: str) -> bool:
        sc = self.periphery.sensors.get("screenshot") if getattr(self, "periphery", None) is not None else None
        if sc is None or not hasattr(sc, "look_now"):
            if self._SCREEN_Q.match(text) or self._SCREEN_AGAIN.match(text):
                self._wonder_say(ev, type("R", (), {"say": "I have no screen reader on this machine, so I can only tell you the name of the window in front.", "outcome": "desktop"})())
                return True
            if self._READ_ALOUD.match(text) and not re.search(r"\bscreen\b", text, re.I):
                # "Read that for me" with no screen reader went to the model, which cannot see the screen (6 Dec probe; 222 in ideas-2026-12-06-more.md). What was
                # copied is the nearest thing ASH can read; with nothing copied it says how to give it the text.
                cb = getattr(self, "clipboard", None)
                said = ""
                try:
                    said = cb.say_contents() if cb is not None else ""
                except Exception:
                    logger.debug("clipboard read failed", exc_info=True)
                if said and not said.startswith("Your clipboard is empty"):
                    say = "I can't read the screen here, so here's what you copied. " + said
                else:
                    say = "I have no screen reader on this machine. Copy the text and say “read my clipboard”, and I'll read it out."
                self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
                self._last_why = {"kind": "asked", "query": text[:80]}
                return True
            return False                                   # no screen reader: it goes where it did
        self._last_sense, self._last_sense_t = "screen", self.clock()
        try:
            v = sc.look_now()
        except Exception:
            logger.exception("Reading the screen failed")
            return False
        who = (v.get("subject") or v.get("title") or "").strip()
        if not v.get("ok", True):
            say = "I can't read the screen right now."
        elif v.get("withheld"):
            say = "I don't read that window -- it's private or blocked."
        elif not v.get("reader", True):
            say = "I don't have a screen reader installed, so I can only see the window's name."
        elif not (v.get("text") or "").strip():
            say = "I couldn't make out any text there."
        else:
            body = " ".join(str(v["text"]).split())
            if len(body) > 420:
                cut = body[:420]
                end = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
                body = (cut[:end + 1] if end > 150 else cut.rsplit(" ", 1)[0] + "...")
            say = (f"{who}: " if who else "") + body
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        self._last_why = {"kind": "asked", "query": text[:80]}
        return True

    def _look_request(self, ev, now: float) -> bool:
        """"Look around", "what am I holding?", "who's this?": the camera, asked, answered by rule. Not for a guest's
        voice, and only on a line meant for ASH -- overheard speech never opens the camera."""
        lk = self.looking
        if lk is None or not self._user_source(ev) or not self._meant_for_ash(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        text = str(getattr(ev, "text", "") or "")
        if not lk.wants(text):
            # "Look now." / "Look." matched nothing and got no answer at all; "What can you see Ash?" was read as the nearest command,
            # "look at me", and answered "I don't see anyone in front of the camera". A bare look is a look around; a bare "what can you see"
            # is the camera's when the camera is on and the screen is not being read (the screen's, as before, otherwise).
            def active(name):
                return getattr(getattr(self.periphery.sensors.get(name), "state", None), "value", "") == "active"
            if self._BARE_LOOK.match(text) or (self._BARE_SEE.match(text) and active("camera") and not active("screenshot")):
                text = "look around"
            elif self._BARE_SEE.match(text) and not active("camera") and not active("screenshot"):
                # 4 Dec 12:58, 12:59 and 19:05: "What do you see?" with the camera and screen capture both off went to the model, which made something up.
                self._wonder_say(ev, type("R", (), {"say": "My camera and screen capture are both off, so I'm not seeing anything right now. Say \u201clook around\u201d and I'll "
                                                          "take one picture, or \u201cwhat's on my screen\u201d and I'll read the screen.", "outcome": "desktop"})())
                return True
            else:
                return False
        try:
            say = lk.hear(text, now)
        except Exception:
            logger.exception("Looking failed")
            return False
        if not say:
            return False
        try:
            # With the camera switched off, "look around" opens it for that one picture. Said, so "I see a shield" is not a mystery
            # to someone who believes the camera is off.
            cam = self.periphery.sensors.get("camera")
            cam_on = bool(cam is not None and getattr(getattr(cam, "state", None), "value", "") == "active")
            if lk.last_look.get("how") == "camera" and not cam_on and say.startswith(("I see", "I looked")):
                say = "The camera is off, so I took one picture just now. " + say
        except Exception:
            logger.debug("one-shot note not added", exc_info=True)
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        return True

    def _browsing_request(self, ev, now: float) -> bool:
        """"What have I been browsing?", "when do I focus best?", "stop watching my tabs", "forget my browsing":
        from the ledger, by rule, never from the model. Not for a guest's voice."""
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        text = str(getattr(ev, "text", "") or "")
        if browsing_mod.parse(text) is None:
            return False
        try:
            say = self.browsing.hear(text, now)
        except Exception:
            logger.exception("Browsing request failed")
            return False
        if not say:
            return False
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        return True

    def _track_playing(self, ev) -> None:
        """Remember what the now-playing sensor says is on, until it says it stopped."""
        m = getattr(ev, "meta", None) or {}
        if m.get("event") == "stopped":
            self._playing = None
            sp = getattr(self, "_speech_paused", None)
            if sp is not None:
                sp["stopped_seen"] = True                        # the sensor confirmed the pause took: only then is the one press back safe
        elif m.get("item"):
            self._playing = {"item": str(m["item"]), "title": str(m.get("title") or ""), "artist": str(m.get("artist") or ""),
                             "kind": str(m.get("kind") or ""), "player": str(m.get("player") or ""),
                             "at": float(getattr(ev, "ts", 0) or 0) or self.clock()}

    _WHATS_PLAYING = re.compile(
        r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:so\s+)?(?:what(?:'s|\s+is|\s+song\s+is|\s+track\s+is)?\s+(?:this\s+)?(?:song|track|tune|"
        r"music|video|show)?\s*(?:that'?s\s+)?(?:playing|on)(?:\s+right\s+now|\s+now)?|what\s+(?:song|track|tune|video|show)\s+"
        r"(?:is\s+)?(?:this|playing|on)|what\s+(?:am\s+i|are\s+we)\s+(?:listening\s+to|watching)|what(?:'s|\s+is)\s+this\s+"
        r"(?:song|track|tune|video|show)|who(?:'s|\s+is)\s+(?:this|singing|playing)|who\s+sings\s+this)\s*\??\W*$", re.I)

    def _playing_request(self, ev, now: float) -> bool:
        """"What's playing?", "what song is this?": from the player window the sensor last saw, no model."""
        if not self._user_source(ev) or bool((getattr(ev, "meta", None) or {}).get("guest")):
            return False
        if not self._WHATS_PLAYING.match(str(getattr(ev, "text", "") or "").strip()):
            return False
        p = self._playing
        if not p:
            say = "I don't see anything playing."
        else:
            on = f" on {p['player']}" if p.get("player") else ""
            say = f"That's {p['title']} by {p['artist']}{on}." if p.get("artist") else f"That's {p['title'] or p['item']}{on}."
            fe = self.taste.feeling(p["item"]) if self.taste is not None else 0.0
            if fe >= 0.3:
                say += " You like it."
            elif fe <= -0.3:
                say += " You don't like it, as I remember."
        self._wonder_say(ev, type("R", (), {"say": say, "outcome": "desktop"})())
        return True

    def _read_label(self, name: str, seeds, text: str, accept: float = 0.55, margin: float = 0.05):
        ch = self.chooser(name, seeds, accept=accept, margin=margin)
        v = ch.classify(text) if ch is not None else None
        return v.label if v is not None and v.label not in (None, "none") else None

    def _dwell_step(self, now: float, idle_s: float):
        """Back from being away: welcomed, once. Reading in one window long enough: a free moment (a question about it)."""
        d = self.dwell
        try:
            back = d.tick(now, idle_s)
            if back is not None and back.away_s >= self.cfg.dwell_welcome_min_s:
                self._welcome_due = back                    # said at their first pause: never over typing
                self._prewarm_model()                       # they are back: the first question should not pay for loading the model
            wb = self._welcome_due
            if wb is not None and now - wb.at > 600.0:
                self._welcome_due = None
            elif wb is not None and 5.0 <= idle_s <= 120.0:
                self._welcome_due = None
                env = self._wonder_env(now, idle_s)
                if not (env.muted or env.paused or env.quiet_hours or self._stranger_hold(now)):
                    text = d.welcome_back(wb)
                    try:
                        from ..companion import away
                        extra = away.digest(self, wb.since, now, welcome=True)     # only when something happened (away.py)
                        if extra:
                            text = f"{text} {extra}"
                    except Exception:
                        logger.debug("away digest failed", exc_info=True)
                    self.submit(SensorEvent(source="flow", modality=Modality.TEXT, text=text, salience=0.6, ts=now, persistable=False,
                                            meta={"offer": "moment", "offer_strength": 0.9, "say": text, "moment": "welcome_back",
                                                  "topic": "welcome_back", "accept_context": f"You had just said: {text}"}))
            elif d.reading(now, idle_s) and now - self._reading_at >= 120.0:
                # Reading is a pause worth using: the free-moment chooser (its own budget, gaps and cool-downs) decides what, if anything.
                self._reading_at = now
                self._free_until = now + (self.wonder.cfg.free_moment_s if self.wonder else 180.0)
        except Exception:
            self.stats["errors"] += 1
            logger.exception("Dwell step failed")

    def _dwell_request(self, ev, now: float) -> bool:
        """"How long have I been on this?" / "what have I been doing today?" / "how long was I away?": from where they were."""
        d = self.dwell
        if d is None or not self._user_source(ev) or not self._meant_for_ash(ev):
            return False
        kind = d.parse(str(getattr(ev, "text", "") or ""))
        if kind is None:
            return False
        self._wonder_say(ev, type("R", (), {"say": d.answer(kind, now), "outcome": "desktop"})())
        self._last_why = {"kind": "asked", "query": str(getattr(ev, "text", ""))[:80]}
        return True
