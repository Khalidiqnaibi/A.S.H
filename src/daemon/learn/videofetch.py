"""
src/daemon/learn/videofetch.py

The heavy half of learning a video (videojob.py does the reading): get the video's audio or a small copy of the picture onto disk, transcribe it, and pull frames out of it. Every tool is OPTIONAL and looked for,
never installed here:

    yt-dlp (python module)   fetches a low-quality copy: audio for a transcript, a small mp4 for frames       pip install yt-dlp
    faster-whisper           transcribes the audio locally (slow on a CPU, and says so first)
    opencv (cv2)             reads frames out of the downloaded mp4
    the screen reader        reads the text in a frame (src/senses/screenread.py)

`available()` says which are missing so ASH can tell the person exactly what would let it do more; nothing is downloaded until a video is asked for, the files go to a temporary folder and are deleted when the job
ends, and every step is injectable so the tests run with no video at all.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import tempfile
from typing import Any, Callable, Dict, List, Optional, Tuple


def _has(mod: str) -> bool:
    try:
        return importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError):
        return False


def available() -> Dict[str, bool]:
    if os.environ.get("ASH_NO_VIDEO_TOOLS"):        # the tests: never a real download, whatever is installed
        return {"download": False, "transcribe": False, "frames": False}
    return {"download": _has("yt_dlp"), "transcribe": _has("faster_whisper"), "frames": _has("cv2")}


def missing_line(have: Optional[Dict[str, bool]] = None) -> str:
    """What would let ASH read the whole video, in words ('' when nothing is missing)."""
    h = have or available()
    need = []
    if not h.get("download"):
        need.append("yt-dlp (to fetch the video)")
    if not h.get("transcribe"):
        need.append("faster-whisper (to transcribe when there are no captions)")
    if not h.get("frames"):
        need.append("opencv (to read frames)")
    return ("To read the video itself I would also need " + ", ".join(need) + " -- pip install them and ask again.") if need else ""


def download(url: str, folder: str, want: str = "video", ydl_factory: Optional[Callable[[Dict[str, Any]], Any]] = None) -> str:
    """Fetch the lowest-quality copy that will do ('audio' or 'video') into `folder`; the file's path, or "" when it could not be had."""
    if ydl_factory is None:
        import yt_dlp  # type: ignore
        ydl_factory = yt_dlp.YoutubeDL
    # A video can carry dubbed tracks (7 Dec: an English talk came down as its German dub); the English or the original track first.
    fmt = "worstaudio[language^=en]/worstaudio[format_note*=original]/worstaudio/worst" if want == "audio" else "worst[ext=mp4][height>=240]/worst[ext=mp4]/worst"
    opts = {"format": fmt, "outtmpl": os.path.join(folder, want + ".%(ext)s"), "quiet": True, "noprogress": True, "no_warnings": True, "noplaylist": True, "socket_timeout": 20, "retries": 2, "max_filesize": 700 * 1024 * 1024}
    try:
        with ydl_factory(opts) as y:
            y.download([url])
    except Exception:
        return ""
    for f in sorted(os.listdir(folder)):
        if f.startswith(want + "."):
            return os.path.join(folder, f)
    return ""


def transcribe(path: str, model_factory: Optional[Callable[[], Any]] = None) -> List[Tuple[float, str]]:
    """[(start_seconds, text)] from an audio file, locally."""
    if model_factory is None:
        def model_factory():
            from faster_whisper import WhisperModel  # type: ignore
            return WhisperModel("base", device="cpu", compute_type="int8", cpu_threads=2)
    # The multilingual model: an English-only one turns other speech into English-sounding nonsense. Speech in another language is translated to English
    # (what ASH learns in), and greedy decoding conditioned on its own output loops ("we started the first time" over and over), so neither is used.
    model = model_factory()
    opts = dict(beam_size=5, vad_filter=True, condition_on_previous_text=False)
    segs, info = model.transcribe(path, **opts)          # lazy: the language is known before any segment is decoded
    if getattr(info, "language", "en") not in ("en", None):
        segs, info = model.transcribe(path, task="translate", **opts)
    return [(float(s.start), s.text.strip()) for s in segs if s.text.strip()]


class Frames:
    """Frames of a video file by time, read with opencv."""

    def __init__(self, path: str, capture_factory: Optional[Callable[[str], Any]] = None):
        if capture_factory is None:
            import cv2  # type: ignore
            capture_factory = cv2.VideoCapture
            self._pos = cv2.CAP_PROP_POS_MSEC
        else:
            self._pos = 0
        self.cap = capture_factory(path)

    def duration(self) -> float:
        try:
            import cv2  # type: ignore
            n, fps = self.cap.get(cv2.CAP_PROP_FRAME_COUNT), self.cap.get(cv2.CAP_PROP_FPS)
            return float(n / fps) if fps else 0.0
        except Exception:
            return 0.0

    def grab(self, t: float):
        self.cap.set(self._pos, float(t) * 1000.0)
        ok, img = self.cap.read()
        if not ok:
            raise OSError("no frame at %s" % t)
        return img

    def close(self) -> None:
        try:
            self.cap.release()
        except Exception:
            pass


def read_video(url: str, cues: List[Tuple[float, str]], ocr: Callable[[Any], str], resource_ok: Optional[Callable[[], bool]] = None, title: str = "", have: Optional[Dict[str, bool]] = None,
               ydl_factory=None, model_factory=None, capture_factory=None, say: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
    """The whole job. `cues` are the captions with times ([] when there are none). Returns the videojob result plus "missing" (what was not available) and "transcribed" (True when no captions were used)."""
    from . import videojob
    h = have or available()
    folder = tempfile.mkdtemp(prefix="ash_video_")
    note = (lambda m: say(m)) if say else (lambda m: None)
    try:
        source, transcribed = "captions", False
        if not cues and h.get("download") and h.get("transcribe") and (resource_ok is None or resource_ok()):
            note("No captions, so I'm transcribing the audio here -- that takes a while.")
            audio = download(url, folder, "audio", ydl_factory)
            if audio:
                cues = transcribe(audio, model_factory)
                source, transcribed = "transcript (made here)", True
        grab = None
        duration = (max(t for t, _ in cues) + 5) if cues else 0.0
        fr = None
        if h.get("download") and h.get("frames") and (resource_ok is None or resource_ok()):
            vid = download(url, folder, "video", ydl_factory)
            if vid:
                fr = Frames(vid, capture_factory)
                duration = max(duration, fr.duration())
                grab = fr.grab
        job = videojob.run(cues, duration, grab=grab, ocr=ocr if grab else None, resource_ok=resource_ok, title=title, source=source)
        job["cues"] = cues
        if fr is not None:
            fr.close()
        job["transcribed"] = transcribed
        job["missing"] = missing_line(h)
        return job
    finally:
        shutil.rmtree(folder, ignore_errors=True)
