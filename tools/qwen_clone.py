"""
tools/qwen_clone.py -- the second speech engine: speaks in a recorded voice (tools/voices.py).

The model itself is not bundled and its calling convention is not guessed at here. `synth` is the one function that needs writing for the model you install: it takes
(text, reference_wav_path, reference_text, speed) and returns WAV bytes. Until one is given `available()` is False and every recorded voice falls back to the usual built-in one, with a log line;
nothing is downloaded and nothing goes over the network. The model should be a local one (Qwen3-TTS or any other that clones from a few seconds of audio).
"""

from __future__ import annotations

import logging
from typing import Callable, Optional

logger = logging.getLogger("ash.tools.qwen_clone")


class QwenCloneEngine:
    def __init__(self, synth: Optional[Callable[[str, str, str, float], Optional[bytes]]] = None):
        self._synth = synth

    def available(self) -> bool:
        return self._synth is not None

    def speak(self, text: str, sample_path: str, sample_text: str, speed: float = 1.0) -> Optional[bytes]:
        if self._synth is None:
            raise RuntimeError("no voice-cloning model is attached")
        return self._synth(text, sample_path, sample_text, float(speed))
