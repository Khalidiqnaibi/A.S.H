"""
tools/voices.py -- a library of voices recorded from a person, kept on this machine.

A recorded voice is a short clip, what is said in it, who it belongs to, and that they agreed to it being copied. A clip with no named owner who agreed is refused here, not left to the
caller. Nothing leaves the machine: the clips are WAV files and a small JSON file each, in one folder. Turning a clip into speech is the job of an engine (tools/qwen_clone.py); this file only
keeps and checks the clips, and tts.TTSEngine routes a voice name to the engine when the name is in the library.
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import time
import wave
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger("ash.tools.voices")

MIN_SECONDS, MAX_SECONDS = 3.0, 30.0


def key_of(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (name or "").lower()).strip("_")[:30]


def clip_seconds(wav: bytes) -> Optional[float]:
    try:
        with wave.open(io.BytesIO(wav)) as w:
            return w.getnframes() / float(w.getframerate() or 1)
    except (wave.Error, EOFError):
        return None


class VoiceLibrary:
    def __init__(self, folder: str, builtin: Callable[[], List[str]] = lambda: [], clock: Callable[[], float] = time.time):
        self.folder, self.builtin, self.clock = folder, builtin, clock

    def _paths(self, key: str) -> Tuple[str, str]:
        return os.path.join(self.folder, key + ".wav"), os.path.join(self.folder, key + ".json")

    def names(self) -> List[str]:
        try:
            return sorted(f[:-5] for f in os.listdir(self.folder) if f.endswith(".json") and os.path.exists(os.path.join(self.folder, f[:-5] + ".wav")))
        except OSError:
            return []

    def has(self, name: str) -> bool:
        return key_of(name) in self.names()

    def get(self, name: str) -> Optional[Tuple[str, Dict[str, Any]]]:
        k = key_of(name)
        wav, meta = self._paths(k)
        try:
            with open(meta, encoding="utf-8") as fh:
                return wav, json.load(fh)
        except (OSError, ValueError):
            return None

    def add(self, name: str, wav: bytes, transcript: str, consent_from: str, consent_note: str = "") -> Tuple[bool, str]:
        """Keep a clip. (False, why) when it is refused: no named person who agreed, a clip that is too short or too long, a name that is a built-in voice, no transcript."""
        k = key_of(name)
        who = re.sub(r"\s+", " ", consent_from or "").strip()
        if not k:
            return False, "A voice needs a name."
        if k in {key_of(b) for b in self.builtin()}:
            return False, "That name is one of my built-in voices."
        if not who:
            return False, "I only keep a voice when I know whose it is and that they agreed. Say whose voice this is."
        secs = clip_seconds(wav)
        if secs is None:
            return False, "That isn't a WAV recording I can read."
        if not MIN_SECONDS <= secs <= MAX_SECONDS:
            return False, f"The clip is {secs:.1f} seconds; I need between {int(MIN_SECONDS)} and {int(MAX_SECONDS)}."
        if len(re.findall(r"\w+", transcript or "")) < 3:
            return False, "I need the words that are said in the clip."
        try:
            os.makedirs(self.folder, exist_ok=True)
            wav_path, meta_path = self._paths(k)
            with open(wav_path + ".tmp", "wb") as fh:
                fh.write(wav)
            os.replace(wav_path + ".tmp", wav_path)
            meta = {"name": k, "transcript": transcript.strip()[:400], "seconds": round(secs, 1), "made": round(self.clock(), 1),
                    "consent": {"from": who[:60], "note": (consent_note or "")[:200], "at": round(self.clock(), 1)}}
            with open(meta_path + ".tmp", "w", encoding="utf-8") as fh:
                json.dump(meta, fh, ensure_ascii=False, indent=1)
            os.replace(meta_path + ".tmp", meta_path)
        except OSError:
            logger.debug("voice not written", exc_info=True)
            return False, "I couldn't save that clip."
        return True, f"Saved the voice {k}."

    def delete(self, name: str) -> bool:
        k, gone = key_of(name), False
        for p in self._paths(k):
            try:
                os.remove(p)
                gone = True
            except OSError:
                pass
        return gone
